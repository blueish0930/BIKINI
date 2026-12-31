/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Zero-Waste Sparse CUDA MLS-MPM Solver Backend.
 *
 * Implements persistent VRAM sessions, 4x4x4 positive-octant sparse brick management,
 * Substep-0 SoA compaction (separately compacting N_solid def_F/stress_sym6),
 * adaptive GPU CFL substepping, 6 specialized constitutive models, symmetric 27-neighbor
 * AWAKE/CUSHION/ASLEEP block sleeping, brick-AABB culled SDF colliders, lazy host
 * materialization, and zero-readback VK/GL/CPU viewport splatting.
 *
 * Standalone `nvcc.exe` compatible: zero Blender (`BLI_*`/`BKE_*`/`DNA_*`) headers.
 */

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <GL/gl.h>
#endif

#include <cub/cub.cuh>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mpm_cuda.hh"
#include "mpm_solver_cuda_kernels.cuh"

namespace blender::geometry::cuda {

using namespace mpm_detail;

/* -------------------------------------------------------------------- */
/** \name Immutable Resident VRAM Snapshot Definition (Pooled Backing)
 * \{ */

struct SnapshotSlotBuffers;

struct MpmCudaResidentHandle {
  MpmCudaResidentHandleMeta meta{};
  mutable std::mutex state_mutex;
  uint64_t uid = 0;
  size_t vram_bytes = 0;
  std::unique_ptr<SnapshotSlotBuffers> backing;
  float4 *d_pos_mass = nullptr;
  float4 *d_vel_vol = nullptr;
  float4 *d_apic_r0 = nullptr; /* xyz = C row 0, w = uintBitsToFloat(solid_slot) */
  float4 *d_apic_r1 = nullptr; /* xyz = C row 1, w = plastic_strain */
  float4 *d_apic_r2 = nullptr; /* xyz = C row 2, w = radius */
  int64_t *d_ids = nullptr;
  int32_t *d_mat_ids = nullptr;
  uint8_t *d_flags = nullptr;
  uint8_t *d_sleep_counters = nullptr;
  float *d_def_F[9] = {};  /* 9 SoA planes, each solid_particle_count floats */
  float *d_stress[6] = {}; /* 6 SoA planes (xx,yy,zz,xy,xz,yz), each solid_particle_count floats */
  std::vector<MpmCudaActiveBrickBounds> cached_active_bricks;

  std::unique_ptr<SnapshotSlotBuffers> detach_backing_locked(size_t *r_freed_bytes = nullptr)
  {
    if (r_freed_bytes != nullptr) {
      *r_freed_bytes = vram_bytes;
    }
    vram_bytes = 0;
    d_pos_mass = nullptr;
    d_vel_vol = nullptr;
    d_apic_r0 = nullptr;
    d_apic_r1 = nullptr;
    d_apic_r2 = nullptr;
    d_ids = nullptr;
    d_mat_ids = nullptr;
    d_flags = nullptr;
    d_sleep_counters = nullptr;
    for (int k = 0; k < 9; ++k) {
      d_def_F[k] = nullptr;
    }
    for (int k = 0; k < 6; ++k) {
      d_stress[k] = nullptr;
    }
    return std::move(backing);
  }

  ~MpmCudaResidentHandle();
};

/** \} */

namespace {

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static bool check_cuda(cudaError_t err, const char *ctx, std::string &r_error)
{
  if (err == cudaSuccess) {
    return true;
  }
  r_error = std::string("MPM CUDA error in ") + ctx + ": " + cudaGetErrorString(err);
  return false;
}

static uint32_t next_pow2_u32(uint32_t v)
{
  if (v <= 1u) {
    return 1u;
  }
  --v;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1u;
}

static int grid_blocks(int count, int block_size = 256)
{
  return (count + block_size - 1) / block_size;
}

/* -------------------------------------------------------------------- */
/** \name Geometric Growth Device Buffer & Ping-Pong Particle Buffers
 * \{ */

template<typename T> class GrowBuffer {
  T *ptr_ = nullptr;
  size_t cap_ = 0;

 public:
  GrowBuffer() = default;
  ~GrowBuffer()
  {
    clear();
  }
  GrowBuffer(const GrowBuffer &) = delete;
  GrowBuffer &operator=(const GrowBuffer &) = delete;

  T *data()
  {
    return ptr_;
  }
  const T *data() const
  {
    return ptr_;
  }
  size_t capacity() const
  {
    return cap_;
  }

  void clear()
  {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      cap_ = 0;
    }
  }

  bool ensure(size_t count)
  {
    if (count == 0) {
      return true;
    }
    if (count <= cap_) {
      return true;
    }
    const size_t new_cap = std::max(count, cap_ + cap_ / 2 + 256);
    T *new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, new_cap * sizeof(T)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
    ptr_ = new_ptr;
    cap_ = new_cap;
    return true;
  }

  bool ensure_preserve(size_t count, size_t valid_count, cudaStream_t stream)
  {
    if (count == 0 || count <= cap_) {
      return true;
    }
    const size_t new_cap = std::max(count, cap_ + cap_ / 2 + 256);
    T *new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, new_cap * sizeof(T)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (ptr_ != nullptr && valid_count > 0) {
      if (cudaMemcpyAsync(
              new_ptr, ptr_, valid_count * sizeof(T), cudaMemcpyDeviceToDevice, stream) !=
          cudaSuccess)
      {
        cudaFree(new_ptr);
        cudaGetLastError();
        return false;
      }
      cudaStreamSynchronize(stream);
    }
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
    ptr_ = new_ptr;
    cap_ = new_cap;
    return true;
  }
};

struct ParticleSoABuffers {
  GrowBuffer<float4> pos_mass;
  GrowBuffer<float4> vel_vol;
  GrowBuffer<float4> apic_r0;
  GrowBuffer<float4> apic_r1;
  GrowBuffer<float4> apic_r2;
  GrowBuffer<int64_t> ids;
  GrowBuffer<int32_t> mat_ids;
  GrowBuffer<uint8_t> flags;
  GrowBuffer<uint8_t> sleep_counters;
  GrowBuffer<float> def_F[9];
  GrowBuffer<float> stress[6];

  bool ensure(size_t n_p, size_t n_solid)
  {
    bool ok = pos_mass.ensure(n_p) && vel_vol.ensure(n_p) && apic_r0.ensure(n_p) &&
              apic_r1.ensure(n_p) && apic_r2.ensure(n_p) && ids.ensure(n_p) &&
              mat_ids.ensure(n_p) && flags.ensure(n_p) && sleep_counters.ensure(n_p);
    for (int k = 0; k < 9 && ok; ++k) {
      ok = def_F[k].ensure(n_solid);
    }
    for (int k = 0; k < 6 && ok; ++k) {
      ok = stress[k].ensure(n_solid);
    }
    return ok;
  }

  bool ensure_preserve(size_t n_p,
                       size_t valid_p,
                       size_t n_solid,
                       size_t valid_solid,
                       cudaStream_t stream)
  {
    bool ok = pos_mass.ensure_preserve(n_p, valid_p, stream) &&
              vel_vol.ensure_preserve(n_p, valid_p, stream) &&
              apic_r0.ensure_preserve(n_p, valid_p, stream) &&
              apic_r1.ensure_preserve(n_p, valid_p, stream) &&
              apic_r2.ensure_preserve(n_p, valid_p, stream) &&
              ids.ensure_preserve(n_p, valid_p, stream) &&
              mat_ids.ensure_preserve(n_p, valid_p, stream) &&
              flags.ensure_preserve(n_p, valid_p, stream) &&
              sleep_counters.ensure_preserve(n_p, valid_p, stream);
    for (int k = 0; k < 9 && ok; ++k) {
      ok = def_F[k].ensure_preserve(n_solid, valid_solid, stream);
    }
    for (int k = 0; k < 6 && ok; ++k) {
      ok = stress[k].ensure_preserve(n_solid, valid_solid, stream);
    }
    return ok;
  }

  MpmDeviceParticles view()
  {
    MpmDeviceParticles v{};
    v.pos_mass = pos_mass.data();
    v.vel_vol = vel_vol.data();
    v.apic_r0 = apic_r0.data();
    v.apic_r1 = apic_r1.data();
    v.apic_r2 = apic_r2.data();
    v.ids = ids.data();
    v.mat_ids = mat_ids.data();
    v.flags = flags.data();
    v.sleep_counters = sleep_counters.data();
    for (int k = 0; k < 9; ++k) {
      v.def_F[k] = def_F[k].data();
    }
    for (int k = 0; k < 6; ++k) {
      v.stress[k] = stress[k].data();
    }
    return v;
  }

  void clear()
  {
    pos_mass.clear();
    vel_vol.clear();
    apic_r0.clear();
    apic_r1.clear();
    apic_r2.clear();
    ids.clear();
    mat_ids.clear();
    flags.clear();
    sleep_counters.clear();
    for (int k = 0; k < 9; ++k) {
      def_F[k].clear();
    }
    for (int k = 0; k < 6; ++k) {
      stress[k].clear();
    }
  }
};

/* -------------------------------------------------------------------- */
/** \name Persistent Cross-Frame CUDA MPM Session
 * \{ */

struct MpmCudaSession {
  cudaStream_t stream = nullptr;
  MpmDeviceControl *d_ctrl = nullptr;
  MpmDeviceControl *h_ctrl = nullptr;

  ParticleSoABuffers pt_buf[2];
  int active_buf = 0;

  int32_t particle_count = 0;
  int32_t solid_count = 0;
  int64_t next_id = 0;
  int32_t sim_frame = 0;
  uint64_t version = 0;
  float last_max_speed = 0.0f;
  bool speed_known = false; /* last_max_speed valid (never assume 0 for CFL / topo_stride). */
  GrowBuffer<uint32_t> d_speed_scratch;

  /* Sparse 4x4x4 brick spatial hash & grid pool. */
  uint32_t max_blocks = 0;
  uint32_t hash_capacity = 0;
  uint32_t prev_active_blocks = 0;

  GrowBuffer<uint32_t> hash_keys;
  GrowBuffer<uint32_t> hash_bids;
  GrowBuffer<uint32_t> blk_keys;
  GrowBuffer<uint32_t> active_slots;
  GrowBuffer<uint32_t> neighbor27_lut;

  GrowBuffer<float> grid_mass;
  GrowBuffer<float> grid_mom_x;
  GrowBuffer<float> grid_mom_y;
  GrowBuffer<float> grid_mom_z;
  GrowBuffer<unsigned long long> grid_q64;
  GrowBuffer<float4> grid_vel;

  GrowBuffer<uint32_t> blk_p_count;
  GrowBuffer<uint32_t> blk_p_off;
  GrowBuffer<uint32_t> blk_solid_count;
  GrowBuffer<uint32_t> blk_solid_off;
  GrowBuffer<uint32_t> blk_flags;
  GrowBuffer<uint32_t> blk_col_mask;
  GrowBuffer<uint32_t> blk_state;
  GrowBuffer<uint8_t> blk_has_mass;
  GrowBuffer<uint32_t> blk_chunk_count;
  GrowBuffer<uint32_t> blk_chunk_off;
  GrowBuffer<MpmDeviceChunk> chunks;

  GrowBuffer<uint32_t> p_bin_bid;
  GrowBuffer<uint32_t> p_bin_rank;
  GrowBuffer<uint32_t> p_solid_rank;
  GrowBuffer<uint8_t> cub_temp;
  GrowBuffer<MpmCudaActiveBrickBounds> d_active_bricks;

  /* Materials, forces, colliders, drains, emit staging. */
  GrowBuffer<MpmCudaMaterialParams> d_materials;
  GrowBuffer<MpmCudaForce> d_forces;
  GrowBuffer<MpmCudaColliderMeta> d_colliders;
  GrowBuffer<uint32_t> d_col_hash_keys;
  GrowBuffer<uint32_t> d_col_hash_bids;
  GrowBuffer<float> d_col_phi_bricks;
  GrowBuffer<MpmCudaVec3> d_col_vel_bricks;
  std::vector<uint64_t> cached_collider_keys;
  size_t cached_col_phi_size = 0;
  size_t cached_col_vel_size = 0;

  GrowBuffer<MpmDeviceDrainMeta> d_drains;
  GrowBuffer<uint32_t> d_drain_hash_keys;
  GrowBuffer<uint32_t> d_drain_hash_bids;
  GrowBuffer<float> d_drain_phi_bricks;

  GrowBuffer<MpmCudaVec3> d_emit_pos;
  GrowBuffer<MpmCudaVec3> d_emit_vel;
  GrowBuffer<int32_t> d_emit_mat;
  GrowBuffer<float> d_emit_rad;
  GrowBuffer<float> d_emit_mass;
  GrowBuffer<int64_t> d_emit_id;
  GrowBuffer<int32_t> d_emit_solid_off;
  GrowBuffer<uint64_t> d_emit_occ_keys;
  GrowBuffer<uint32_t> d_emit_occ_pids;

  /* 2-way multi-physics coupling buffers (RBD wrenches & FLIP/Pyro field hash/deposits). */
  GrowBuffer<float4> d_col_wrench_accum;
  GrowBuffer<float4> d_col_coms;
  GrowBuffer<uint64_t> d_flip_hash_keys;
  GrowBuffer<int32_t> d_flip_hash_tiles;
  GrowBuffer<uint64_t> d_pyro_hash_keys;
  GrowBuffer<int32_t> d_pyro_hash_tiles;
  GrowBuffer<float4> d_flip_bucket_pos_w;
  GrowBuffer<float4> d_flip_bucket_imp_r;
  GrowBuffer<float4> d_pyro_bucket_pos_w;
  GrowBuffer<float4> d_pyro_bucket_imp_r;

  /* CUDA Graph cache for 2*topo_stride inner substep cycle (eliminates WDDM launch overhead). */
  cudaGraphExec_t cycle_graph_exec = nullptr;
  uint32_t cg_scan_cap = 0;
  int32_t cg_pt_count = 0;
  int32_t cg_solid_count = 0;
  int32_t cg_topo_stride = 0;
  int32_t cg_orig_buf = -1;
  uint8_t cg_all_solids = 0;
  int32_t cg_num_cols = 0;
  int32_t cg_num_drains = 0;
  int32_t cg_num_mats = 0;
  float cg_dt = 0.0f;
  const void *cg_pt0_ptr = nullptr;
  const void *cg_pt1_ptr = nullptr;
  const void *cg_hash_ptr = nullptr;
  const void *cg_chunks_ptr = nullptr;
  const void *cg_cols_ptr = nullptr;
  const void *cg_forces_ptr = nullptr;

  void invalidate_cycle_graph()
  {
    if (cycle_graph_exec != nullptr) {
      cudaGraphExecDestroy(cycle_graph_exec);
      cycle_graph_exec = nullptr;
    }
  }

  ~MpmCudaSession()
  {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
    }
    invalidate_cycle_graph();
    if (d_ctrl) cudaFree(d_ctrl);
    if (h_ctrl) cudaFreeHost(h_ctrl);
    if (stream) cudaStreamDestroy(stream);
  }

  bool init_stream_and_ctrl(std::string &r_error)
  {
    if (stream == nullptr) {
      if (!check_cuda(
              cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "StreamCreate", r_error))
      {
        return false;
      }
    }
    if (d_ctrl == nullptr) {
      if (!check_cuda(cudaMalloc(&d_ctrl, sizeof(MpmDeviceControl)), "MallocCtrl", r_error)) {
        return false;
      }
    }
    if (h_ctrl == nullptr) {
      if (!check_cuda(cudaHostAlloc(&h_ctrl, sizeof(MpmDeviceControl), cudaHostAllocDefault),
                      "HostAllocCtrl",
                      r_error))
      {
        return false;
      }
    }
    return true;
  }

  bool ensure_brick_pool(uint32_t req_blocks, bool deterministic, std::string &r_error)
  {
    const uint32_t target_blocks = std::min<uint32_t>(
        std::max<uint32_t>(next_pow2_u32(std::max<uint32_t>(req_blocks, 4096u)), 4096u), 262144u);
    const uint32_t target_hash = next_pow2_u32(target_blocks * 4u);

    const bool resized = (target_blocks > max_blocks || target_hash > hash_capacity);
    if (resized) {
      if (!hash_keys.ensure(target_hash) || !hash_bids.ensure(target_hash) ||
          !blk_keys.ensure(target_blocks) || !active_slots.ensure(target_blocks) ||
          !neighbor27_lut.ensure(size_t(target_blocks) * 27) ||
          !grid_vel.ensure(size_t(target_blocks) * 64) || !blk_p_count.ensure(target_blocks) ||
          !blk_p_off.ensure(target_blocks) || !blk_solid_count.ensure(target_blocks) ||
          !blk_solid_off.ensure(target_blocks) || !blk_flags.ensure(target_blocks) ||
          !blk_col_mask.ensure(target_blocks) || !blk_state.ensure(target_blocks) ||
          !blk_has_mass.ensure(target_blocks) || !blk_chunk_count.ensure(target_blocks) ||
          !blk_chunk_off.ensure(target_blocks))
      {
        r_error = "MPM CUDA error: out of VRAM allocating sparse brick pool";
        return false;
      }
      if (!check_cuda(cudaMemsetAsync(hash_keys.data(), 0xFF, target_hash * sizeof(uint32_t), stream),
                      "MemsetHashKeys",
                      r_error))
      {
        return false;
      }
      max_blocks = target_blocks;
      hash_capacity = target_hash;
      prev_active_blocks = 0u;
    }

    if (!deterministic) {
      if (!grid_mass.ensure(size_t(max_blocks) * 64) ||
          !grid_mom_x.ensure(size_t(max_blocks) * 64) ||
          !grid_mom_y.ensure(size_t(max_blocks) * 64) ||
          !grid_mom_z.ensure(size_t(max_blocks) * 64))
      {
        r_error = "MPM CUDA error: out of VRAM allocating grid float buffers";
        return false;
      }
    }
    else {
      if (!grid_q64.ensure(size_t(max_blocks) * 256)) {
        r_error = "MPM CUDA error: out of VRAM allocating deterministic Q64 grid buffers";
        return false;
      }
    }
    return true;
  }

  bool ensure_particle_scratch(size_t n_p)
  {
    return p_bin_bid.ensure(n_p) && p_bin_rank.ensure(n_p) && p_solid_rank.ensure(n_p);
  }
};

}  // namespace

struct SnapshotSlotBuffers {
  ParticleSoABuffers bufs;
};

namespace {

struct SessionManager {
  std::mutex mutex;
  std::unordered_map<uint64_t, std::unique_ptr<MpmCudaSession>> sessions;
  std::mutex pool_mutex;
  std::vector<std::unique_ptr<SnapshotSlotBuffers>> snapshot_pool;
  std::list<uint64_t> resident_lru;
  std::unordered_map<
      uint64_t,
      std::pair<std::weak_ptr<MpmCudaResidentHandle>, std::list<uint64_t>::iterator>>
      resident_entries;
  std::atomic<uint64_t> next_version{1};
  std::atomic<uint64_t> next_handle_uid{1};
  std::atomic<size_t> total_snapshot_vram_bytes{0};
  std::atomic<bool> shutting_down{false};

  static SessionManager &get()
  {
    static SessionManager *inst = new SessionManager();
    return *inst;
  }

  static size_t estimate_slot_vram_bytes(const ParticleSoABuffers &b)
  {
    const size_t pt_cap = b.pos_mass.capacity();
    const size_t solid_cap = b.def_F[0].capacity();
    return pt_cap * (sizeof(float4) * 5u + sizeof(int64_t) + sizeof(int32_t) + sizeof(uint8_t) * 2u) +
           solid_cap * (sizeof(float) * 15u);
  }

  void register_resident_handle(const std::shared_ptr<MpmCudaResidentHandle> &h)
  {
    if (!h || h->uid == 0 || h->vram_bytes == 0) {
      return;
    }
    std::lock_guard<std::mutex> lk(pool_mutex);
    if (shutting_down.load()) {
      return;
    }
    resident_lru.push_back(h->uid);
    resident_entries[h->uid] = {h, std::prev(resident_lru.end())};
    total_snapshot_vram_bytes.fetch_add(h->vram_bytes, std::memory_order_relaxed);
  }

  void unregister_resident_handle(uint64_t uid, size_t freed_bytes)
  {
    if (freed_bytes > 0) {
      size_t cur = total_snapshot_vram_bytes.load(std::memory_order_relaxed);
      while (cur > 0 && !total_snapshot_vram_bytes.compare_exchange_weak(
                            cur,
                            (cur > freed_bytes) ? (cur - freed_bytes) : 0u,
                            std::memory_order_relaxed))
      {
      }
    }
    if (uid == 0) {
      return;
    }
    std::lock_guard<std::mutex> lk(pool_mutex);
    auto it = resident_entries.find(uid);
    if (it != resident_entries.end()) {
      resident_lru.erase(it->second.second);
      resident_entries.erase(it);
    }
  }

  void trim_resident_snapshots(uint64_t keep_uid, size_t max_live_slots = 3u)
  {
    if (shutting_down.load()) {
      return;
    }
    size_t free_b = 0;
    size_t total_b = 0;
    size_t vram_budget = 768ull * 1024ull * 1024ull;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
      vram_budget = std::min<size_t>(total_b / 4u, 768ull * 1024ull * 1024ull);
      if (free_b < 768ull * 1024ull * 1024ull) {
        max_live_slots = std::min<size_t>(max_live_slots, 2u);
        vram_budget = std::min<size_t>(vram_budget, 256ull * 1024ull * 1024ull);
      }
    }

    std::vector<std::pair<uint64_t, std::weak_ptr<MpmCudaResidentHandle>>> candidates;
    {
      std::lock_guard<std::mutex> lk(pool_mutex);
      if (resident_lru.size() <= max_live_slots &&
          total_snapshot_vram_bytes.load(std::memory_order_relaxed) <= vram_budget)
      {
        return;
      }
      candidates.reserve(resident_lru.size());
      for (const uint64_t cid : resident_lru) {
        if (cid == keep_uid) {
          continue;
        }
        auto it = resident_entries.find(cid);
        if (it != resident_entries.end()) {
          candidates.push_back({cid, it->second.first});
        }
      }
    }

    bool synced_device = false;
    size_t live_est = candidates.size() + (keep_uid != 0 ? 1u : 0u);
    for (const auto &cw : candidates) {
      const size_t cur_bytes = total_snapshot_vram_bytes.load(std::memory_order_relaxed);
      if (live_est <= max_live_slots && cur_bytes <= vram_budget) {
        break;
      }
      std::shared_ptr<MpmCudaResidentHandle> cand = cw.second.lock();
      if (!cand) {
        unregister_resident_handle(cw.first, 0);
        if (live_est > 0) {
          --live_est;
        }
        continue;
      }
      if (!synced_device) {
        cudaDeviceSynchronize();
        synced_device = true;
      }
      std::unique_ptr<SnapshotSlotBuffers> evicted;
      size_t freed_bytes = 0;
      {
        std::lock_guard<std::mutex> hlk(cand->state_mutex);
        if (cand->backing) {
          evicted = cand->detach_backing_locked(&freed_bytes);
        }
      }
      unregister_resident_handle(cw.first, freed_bytes);
      if (evicted) {
        release_snapshot_slot(std::move(evicted));
      }
      if (live_est > 0) {
        --live_est;
      }
    }
  }

  std::unique_ptr<SnapshotSlotBuffers> acquire_snapshot_slot()
  {
    std::lock_guard<std::mutex> lk(pool_mutex);
    if (!snapshot_pool.empty()) {
      auto slot = std::move(snapshot_pool.back());
      snapshot_pool.pop_back();
      return slot;
    }
    return std::make_unique<SnapshotSlotBuffers>();
  }

  void release_snapshot_slot(std::unique_ptr<SnapshotSlotBuffers> slot)
  {
    if (!slot) {
      return;
    }
    if (shutting_down.load()) {
      slot->bufs.clear();
      return;
    }
    size_t free_b = 0;
    size_t total_b = 0;
    const bool low_vram = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                           free_b < 768ull * 1024ull * 1024ull);
    std::lock_guard<std::mutex> lk(pool_mutex);
    if (!low_vram && snapshot_pool.size() < 2) {
      snapshot_pool.push_back(std::move(slot));
    }
    else {
      slot->bufs.clear();
    }
  }
};

}  // namespace

MpmCudaResidentHandle::~MpmCudaResidentHandle()
{
  std::unique_ptr<SnapshotSlotBuffers> to_release;
  size_t freed_bytes = 0;
  {
    std::lock_guard<std::mutex> hlk(state_mutex);
    to_release = detach_backing_locked(&freed_bytes);
  }
  SessionManager::get().unregister_resident_handle(uid, freed_bytes);
  if (to_release) {
    SessionManager::get().release_snapshot_slot(std::move(to_release));
  }
}

namespace {

static bool upload_particles_to_session(MpmCudaSession &sess,
                                        const MpmCudaParticlesIO &io,
                                        const std::vector<MpmCudaMaterialParams> &materials,
                                        std::string &r_error)
{
  const int32_t n = int32_t(io.positions.size());
  std::vector<float4> h_pos_mass(n);
  std::vector<float4> h_vel_vol(n);
  std::vector<float4> h_apic_r0(n);
  std::vector<float4> h_apic_r1(n);
  std::vector<float4> h_apic_r2(n);
  std::vector<int64_t> h_ids(n);
  std::vector<int32_t> h_mat_ids(n);
  std::vector<uint8_t> h_flags(n);
  std::vector<uint8_t> h_sleep(n);
  std::vector<float> h_def_F[9];
  std::vector<float> h_stress[6];

  int32_t n_solid = 0;
  float host_max_spd2 = 0.0f;
  for (int32_t i = 0; i < n; ++i) {
    const int32_t mid = (i < int32_t(io.material_ids.size())) ? io.material_ids[i] : 0;
    const int32_t midx = (mid >= 0 && mid < int32_t(materials.size())) ? mid : 0;
    const int32_t model = (!materials.empty()) ? materials[midx].model : MPM_CUDA_MAT_LIQUID;

    const float mass = (i < int32_t(io.masses.size())) ? io.masses[i] : 1.0f;
    const float rad = (i < int32_t(io.radii.size())) ? io.radii[i] : 0.01f;
    const MpmCudaVec3 vel = (i < int32_t(io.velocities.size())) ? io.velocities[i] : MpmCudaVec3{};
    host_max_spd2 = std::max(host_max_spd2, vel.x * vel.x + vel.y * vel.y + vel.z * vel.z);
    const float default_vol = (model == MPM_CUDA_MAT_SAND_DP) ? 0.0f : 1.0f;
    const float vol = (i < int32_t(io.volume_ratios.size())) ? io.volume_ratios[i] : default_vol;
    const float pstrain = (i < int32_t(io.plastic_strains.size())) ? io.plastic_strains[i] : 0.0f;

    uint32_t solid_slot = 0xFFFFFFFFu;
    if (model != MPM_CUDA_MAT_LIQUID) {
      solid_slot = uint32_t(n_solid++);
      int32_t src_slot = (i < int32_t(io.solid_slots.size())) ? io.solid_slots[i] : -1;
      if (src_slot < 0 && io.solid_slots.empty() && i < int32_t(io.def_F.size())) {
        src_slot = i;
      }
      MpmCudaMat3 F{};
      MpmCudaSymMat3 S{};
      if (src_slot >= 0 && src_slot < int32_t(io.def_F.size())) {
        F = io.def_F[src_slot];
      }
      if (src_slot >= 0 && src_slot < int32_t(io.stress_sym6.size())) {
        S = io.stress_sym6[src_slot];
      }
      for (int k = 0; k < 9; ++k) {
        h_def_F[k].push_back(F.m[k]);
      }
      h_stress[0].push_back(S.xx);
      h_stress[1].push_back(S.yy);
      h_stress[2].push_back(S.zz);
      h_stress[3].push_back(S.xy);
      h_stress[4].push_back(S.xz);
      h_stress[5].push_back(S.yz);
    }

    MpmCudaMat3 C{};
    if (i < int32_t(io.apic_c.size())) {
      C = io.apic_c[i];
    }

    float slot_f = 0.0f;
    std::memcpy(&slot_f, &solid_slot, sizeof(float));

    h_pos_mass[i] = make_float4(io.positions[i].x, io.positions[i].y, io.positions[i].z, mass);
    h_vel_vol[i] = make_float4(vel.x, vel.y, vel.z, vol);
    h_apic_r0[i] = make_float4(C.m[0], C.m[1], C.m[2], slot_f);
    h_apic_r1[i] = make_float4(C.m[3], C.m[4], C.m[5], pstrain);
    h_apic_r2[i] = make_float4(C.m[6], C.m[7], C.m[8], rad);
    h_ids[i] = (i < int32_t(io.ids.size())) ? io.ids[i] : int64_t(i);
    h_mat_ids[i] = mid;
    h_flags[i] = (i < int32_t(io.flags.size())) ? io.flags[i] : uint8_t(MPM_CUDA_PFLAG_NONE);
    h_sleep[i] = (i < int32_t(io.sleep_counters.size())) ? io.sleep_counters[i] : uint8_t(0);
  }

  ParticleSoABuffers &buf = sess.pt_buf[sess.active_buf];
  if (!buf.ensure(size_t(n), size_t(n_solid))) {
    r_error = "MPM CUDA error: out of VRAM uploading particles";
    return false;
  }

  const cudaStream_t st = sess.stream;
  if (n > 0) {
    if (!check_cuda(cudaMemcpyAsync(buf.pos_mass.data(), h_pos_mass.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st), "UploadPos", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.vel_vol.data(), h_vel_vol.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st), "UploadVel", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r0.data(), h_apic_r0.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st), "UploadApic0", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r1.data(), h_apic_r1.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st), "UploadApic1", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r2.data(), h_apic_r2.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st), "UploadApic2", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.ids.data(), h_ids.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice, st), "UploadIds", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.mat_ids.data(), h_mat_ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, st), "UploadMatIds", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.flags.data(), h_flags.data(), n * sizeof(uint8_t), cudaMemcpyHostToDevice, st), "UploadFlags", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.sleep_counters.data(), h_sleep.data(), n * sizeof(uint8_t), cudaMemcpyHostToDevice, st), "UploadSleep", r_error))
    {
      return false;
    }
  }
  if (n_solid > 0) {
    for (int k = 0; k < 9; ++k) {
      if (!check_cuda(cudaMemcpyAsync(buf.def_F[k].data(),
                                      h_def_F[k].data(),
                                      size_t(n_solid) * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      st),
                      "UploadF",
                      r_error))
      {
        return false;
      }
    }
    for (int k = 0; k < 6; ++k) {
      if (!check_cuda(cudaMemcpyAsync(buf.stress[k].data(),
                                      h_stress[k].data(),
                                      size_t(n_solid) * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      st),
                      "UploadStress",
                      r_error))
      {
        return false;
      }
    }
  }

  sess.particle_count = n;
  sess.solid_count = n_solid;
  sess.next_id = io.next_id;
  sess.sim_frame = io.sim_frame;
  sess.last_max_speed = std::sqrt(host_max_spd2);
  sess.speed_known = true;
  return check_cuda(cudaStreamSynchronize(st), "UploadSync", r_error);
}

static bool restore_session_from_handle(MpmCudaSession &sess,
                                        const MpmCudaResidentHandle &handle,
                                        std::string &r_error)
{
  std::lock_guard<std::mutex> hlk(handle.state_mutex);
  const int32_t n = handle.meta.particle_count;
  const int32_t n_solid = handle.meta.solid_particle_count;
  if (n > 0 && (handle.d_pos_mass == nullptr || handle.d_apic_r0 == nullptr)) {
    r_error = "MPM CUDA resident handle VRAM was evicted";
    return false;
  }
  ParticleSoABuffers &buf = sess.pt_buf[sess.active_buf];
  if (!buf.ensure(size_t(n), size_t(n_solid))) {
    r_error = "MPM CUDA error: out of VRAM restoring resident handle";
    return false;
  }
  const cudaStream_t st = sess.stream;
  if (n > 0) {
    if (!check_cuda(cudaMemcpyAsync(buf.pos_mass.data(), handle.d_pos_mass, size_t(n) * sizeof(float4), cudaMemcpyDeviceToDevice, st), "RestorePos", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.vel_vol.data(), handle.d_vel_vol, size_t(n) * sizeof(float4), cudaMemcpyDeviceToDevice, st), "RestoreVel", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r0.data(), handle.d_apic_r0, size_t(n) * sizeof(float4), cudaMemcpyDeviceToDevice, st), "RestoreApic0", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r1.data(), handle.d_apic_r1, size_t(n) * sizeof(float4), cudaMemcpyDeviceToDevice, st), "RestoreApic1", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.apic_r2.data(), handle.d_apic_r2, size_t(n) * sizeof(float4), cudaMemcpyDeviceToDevice, st), "RestoreApic2", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.ids.data(), handle.d_ids, size_t(n) * sizeof(int64_t), cudaMemcpyDeviceToDevice, st), "RestoreIds", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.mat_ids.data(), handle.d_mat_ids, size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "RestoreMatIds", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.flags.data(), handle.d_flags, size_t(n) * sizeof(uint8_t), cudaMemcpyDeviceToDevice, st), "RestoreFlags", r_error) ||
        !check_cuda(cudaMemcpyAsync(buf.sleep_counters.data(), handle.d_sleep_counters, size_t(n) * sizeof(uint8_t), cudaMemcpyDeviceToDevice, st), "RestoreSleep", r_error))
    {
      return false;
    }
  }
  if (n_solid > 0 && handle.d_def_F[0] != nullptr && handle.d_stress[0] != nullptr) {
    for (int k = 0; k < 9; ++k) {
      if (!check_cuda(cudaMemcpyAsync(buf.def_F[k].data(),
                                      handle.d_def_F[k],
                                      size_t(n_solid) * sizeof(float),
                                      cudaMemcpyDeviceToDevice,
                                      st),
                      "RestoreF",
                      r_error))
      {
        return false;
      }
    }
    for (int k = 0; k < 6; ++k) {
      if (!check_cuda(cudaMemcpyAsync(buf.stress[k].data(),
                                      handle.d_stress[k],
                                      size_t(n_solid) * sizeof(float),
                                      cudaMemcpyDeviceToDevice,
                                      st),
                      "RestoreStress",
                      r_error))
      {
        return false;
      }
    }
  }
  sess.particle_count = n;
  sess.solid_count = n_solid;
  sess.next_id = handle.meta.next_id;
  sess.sim_frame = handle.meta.sim_frame;
  sess.last_max_speed = 0.0f;
  sess.speed_known = false;
  return check_cuda(cudaStreamSynchronize(st), "RestoreSync", r_error);
}

static bool append_emit_batch_gpu(MpmCudaSession &sess,
                                  const MpmCudaEmitBatch &emit,
                                  const std::vector<MpmCudaMaterialParams> &materials,
                                  int32_t max_particles_cap,
                                  float psep,
                                  int32_t &r_emitted_count,
                                  std::string &r_error)
{
  r_emitted_count = 0;
  if (emit.empty()) {
    return true;
  }
  int32_t emit_n = int32_t(emit.size());
  if (max_particles_cap > 0 && sess.particle_count + emit_n > max_particles_cap) {
    emit_n = std::max(0, max_particles_cap - sess.particle_count);
  }
  if (emit_n <= 0) {
    return true;
  }

  std::vector<int32_t> h_solid_off(emit_n, -1);
  int32_t emit_solids = 0;
  float3 emit_min = make_float3(1e30f, 1e30f, 1e30f);
  float3 emit_max = make_float3(-1e30f, -1e30f, -1e30f);
  float max_emit_rad = 0.5f * psep;
  for (int32_t i = 0; i < emit_n; ++i) {
    const int32_t mid = (i < int32_t(emit.material_ids.size())) ? emit.material_ids[i] : 0;
    const int32_t midx = (mid >= 0 && mid < int32_t(materials.size())) ? mid : 0;
    const int32_t model = (!materials.empty()) ? materials[midx].model : MPM_CUDA_MAT_LIQUID;
    if (model != MPM_CUDA_MAT_LIQUID) {
      h_solid_off[i] = emit_solids++;
    }
    const MpmCudaVec3 &ep = emit.positions[i];
    emit_min.x = std::min(emit_min.x, ep.x);
    emit_min.y = std::min(emit_min.y, ep.y);
    emit_min.z = std::min(emit_min.z, ep.z);
    emit_max.x = std::max(emit_max.x, ep.x);
    emit_max.y = std::max(emit_max.y, ep.y);
    emit_max.z = std::max(emit_max.z, ep.z);
    if (i < int32_t(emit.radii.size())) {
      max_emit_rad = std::max(max_emit_rad, emit.radii[i]);
    }
  }

  const int32_t new_total = sess.particle_count + emit_n;
  const int32_t new_solids = sess.solid_count + emit_solids;
  ParticleSoABuffers &buf = sess.pt_buf[sess.active_buf];
  const cudaStream_t st = sess.stream;

  if (!buf.ensure_preserve(size_t(new_total), size_t(sess.particle_count), size_t(new_solids), size_t(sess.solid_count), st)) {
    r_error = "MPM CUDA error: out of VRAM growing particle buffers for emission";
    return false;
  }

  if (!sess.d_emit_pos.ensure(emit_n) || !sess.d_emit_vel.ensure(emit_n) ||
      !sess.d_emit_mat.ensure(emit_n) || !sess.d_emit_rad.ensure(emit_n) ||
      !sess.d_emit_mass.ensure(emit_n) || !sess.d_emit_id.ensure(emit_n) ||
      !sess.d_emit_solid_off.ensure(emit_n))
  {
    r_error = "MPM CUDA error: out of VRAM allocating emit staging";
    return false;
  }

  if (!check_cuda(cudaMemcpyAsync(sess.d_emit_pos.data(), emit.positions.data(), emit_n * sizeof(MpmCudaVec3), cudaMemcpyHostToDevice, st), "EmitPos", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_vel.data(), emit.velocities.data(), emit_n * sizeof(MpmCudaVec3), cudaMemcpyHostToDevice, st), "EmitVel", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_mat.data(), emit.material_ids.data(), emit_n * sizeof(int32_t), cudaMemcpyHostToDevice, st), "EmitMat", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_rad.data(), emit.radii.data(), emit_n * sizeof(float), cudaMemcpyHostToDevice, st), "EmitRad", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_mass.data(), emit.masses.data(), emit_n * sizeof(float), cudaMemcpyHostToDevice, st), "EmitMass", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_id.data(), emit.ids.data(), emit_n * sizeof(int64_t), cudaMemcpyHostToDevice, st), "EmitId", r_error) ||
      !check_cuda(cudaMemcpyAsync(sess.d_emit_solid_off.data(), h_solid_off.data(), emit_n * sizeof(int32_t), cudaMemcpyHostToDevice, st), "EmitSolidOff", r_error))
  {
    return false;
  }

  /* Continuous-emission non-overlap filter against existing alive particles in the nozzle AABB. */
  const uint64_t *occ_keys_ptr = nullptr;
  const uint32_t *occ_pids_ptr = nullptr;
  uint32_t occ_mask = 0u;
  const float min_sep_cut = 0.65f * std::max(psep, 1e-4f);
  const float cell_h = std::max(min_sep_cut, 1.3f * max_emit_rad);
  const float inv_cell_h = 1.0f / std::max(cell_h, 1e-5f);
  float3 occ_min = make_float3(emit_min.x - cell_h, emit_min.y - cell_h, emit_min.z - cell_h);
  float3 occ_max = make_float3(emit_max.x + cell_h, emit_max.y + cell_h, emit_max.z + cell_h);

  if (sess.particle_count > 0) {
    const uint32_t est_entries = std::max(uint32_t(emit_n) * 8u,
                                          uint32_t(sess.particle_count) * 2u);
    const uint32_t occ_cap = std::min<uint32_t>(
        std::max<uint32_t>(next_pow2_u32(est_entries), 4096u), 2097152u);
    if (sess.d_emit_occ_keys.ensure(occ_cap) && sess.d_emit_occ_pids.ensure(occ_cap)) {
      if (!check_cuda(cudaMemsetAsync(
                          sess.d_emit_occ_keys.data(), 0xFF, occ_cap * sizeof(uint64_t), st),
                      "MemsetEmitOcc",
                      r_error))
      {
        return false;
      }
      occ_mask = occ_cap - 1u;
      occ_keys_ptr = sess.d_emit_occ_keys.data();
      occ_pids_ptr = sess.d_emit_occ_pids.data();
      k_emit_build_occ_hash<<<grid_blocks(sess.particle_count, 256), 256, 0, st>>>(
          sess.particle_count,
          buf.pos_mass.data(),
          buf.flags.data(),
          occ_min,
          occ_max,
          inv_cell_h,
          occ_mask,
          sess.d_emit_occ_keys.data(),
          sess.d_emit_occ_pids.data());
      if (!check_cuda(cudaGetLastError(), "k_emit_build_occ_hash", r_error)) {
        return false;
      }
    }
  }

  k_append_emit<<<grid_blocks(emit_n, 256), 256, 0, st>>>(sess.particle_count,
                                                          emit_n,
                                                          sess.solid_count,
                                                          sess.d_emit_pos.data(),
                                                          sess.d_emit_vel.data(),
                                                          sess.d_emit_mat.data(),
                                                          sess.d_emit_rad.data(),
                                                          sess.d_emit_mass.data(),
                                                          sess.d_emit_id.data(),
                                                          sess.d_emit_solid_off.data(),
                                                          sess.d_materials.data(),
                                                          int32_t(materials.size()),
                                                          occ_keys_ptr,
                                                          occ_pids_ptr,
                                                          occ_mask,
                                                          occ_min,
                                                          inv_cell_h,
                                                          min_sep_cut,
                                                          buf.view());
  if (!check_cuda(cudaGetLastError(), "k_append_emit", r_error)) {
    return false;
  }

  sess.particle_count = new_total;
  sess.solid_count = new_solids;
  if (!emit.ids.empty()) {
    sess.next_id = std::max(sess.next_id, emit.ids[emit_n - 1] + 1);
  }
  r_emitted_count = emit_n;
  return true;
}

static bool upload_colliders_and_drains(MpmCudaSession &sess,
                                        const MpmCudaCollidersIO &colliders,
                                        const std::vector<MpmCudaDrainVolume> &drains,
                                        std::string &r_error)
{
  const cudaStream_t st = sess.stream;

  if (!colliders.colliders.empty()) {
    if (!sess.d_colliders.ensure(colliders.colliders.size())) {
      r_error = "MPM CUDA error: out of VRAM for colliders";
      return false;
    }
    if (!check_cuda(cudaMemcpyAsync(sess.d_colliders.data(),
                                    colliders.colliders.data(),
                                    colliders.colliders.size() * sizeof(MpmCudaColliderMeta),
                                    cudaMemcpyHostToDevice,
                                    st),
                    "UploadCollidersMeta",
                    r_error))
    {
      return false;
    }

    const bool keys_match =
        (!colliders.collider_cache_keys.empty() &&
         colliders.collider_cache_keys == sess.cached_collider_keys &&
         (((colliders.sdf_bricks_omitted || colliders.sdf_phi_bricks.empty()) &&
           sess.cached_col_phi_size > 0) ||
          (colliders.sdf_phi_bricks.size() == sess.cached_col_phi_size &&
           colliders.sdf_vel_bricks.size() == sess.cached_col_vel_size)));

    if (!keys_match) {
      if (!colliders.sdf_hash_keys.empty()) {
        if (!sess.d_col_hash_keys.ensure(colliders.sdf_hash_keys.size()) ||
            !sess.d_col_hash_bids.ensure(colliders.sdf_hash_brick_ids.size()) ||
            !sess.d_col_phi_bricks.ensure(colliders.sdf_phi_bricks.size()))
        {
          r_error = "MPM CUDA error: out of VRAM for collider SDF pool";
          return false;
        }
        if (!check_cuda(cudaMemcpyAsync(sess.d_col_hash_keys.data(),
                                        colliders.sdf_hash_keys.data(),
                                        colliders.sdf_hash_keys.size() * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice,
                                        st),
                        "UploadColHashKeys",
                        r_error) ||
            !check_cuda(cudaMemcpyAsync(sess.d_col_hash_bids.data(),
                                        colliders.sdf_hash_brick_ids.data(),
                                        colliders.sdf_hash_brick_ids.size() * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice,
                                        st),
                        "UploadColHashBids",
                        r_error) ||
            !check_cuda(cudaMemcpyAsync(sess.d_col_phi_bricks.data(),
                                        colliders.sdf_phi_bricks.data(),
                                        colliders.sdf_phi_bricks.size() * sizeof(float),
                                        cudaMemcpyHostToDevice,
                                        st),
                        "UploadColPhi",
                        r_error))
        {
          return false;
        }
      }
      if (!colliders.sdf_vel_bricks.empty()) {
        if (!sess.d_col_vel_bricks.ensure(colliders.sdf_vel_bricks.size())) {
          r_error = "MPM CUDA error: out of VRAM for collider vel bricks";
          return false;
        }
        if (!check_cuda(cudaMemcpyAsync(sess.d_col_vel_bricks.data(),
                                        colliders.sdf_vel_bricks.data(),
                                        colliders.sdf_vel_bricks.size() * sizeof(MpmCudaVec3),
                                        cudaMemcpyHostToDevice,
                                        st),
                        "UploadColVel",
                        r_error))
        {
          return false;
        }
      }
      sess.cached_collider_keys = colliders.collider_cache_keys;
      sess.cached_col_phi_size = colliders.sdf_phi_bricks.size();
      sess.cached_col_vel_size = colliders.sdf_vel_bricks.size();
    }
  }

  if (!drains.empty()) {
    std::vector<MpmDeviceDrainMeta> h_drains;
    std::vector<uint32_t> h_keys;
    std::vector<uint32_t> h_bids;
    std::vector<float> h_phi;
    h_drains.reserve(drains.size());

    for (const MpmCudaDrainVolume &d : drains) {
      MpmDeviceDrainMeta dm{};
      dm.aabb_min = to_f3(d.aabb_min);
      dm.aabb_max = to_f3(d.aabb_max);
      dm.sdf_origin = to_f3(d.sdf_origin);
      dm.sdf_inv_dx = d.sdf_inv_dx;
      if (!d.sdf_hash_keys.empty() && !d.sdf_phi_bricks.empty()) {
        dm.has_sdf = 1u;
        dm.sdf_hash_offset = uint32_t(h_keys.size());
        dm.sdf_hash_mask = uint32_t(d.sdf_hash_keys.size() - 1);
        dm.sdf_brick_offset = uint32_t(h_phi.size() / 64);
        h_keys.insert(h_keys.end(), d.sdf_hash_keys.begin(), d.sdf_hash_keys.end());
        h_bids.insert(h_bids.end(), d.sdf_hash_brick_ids.begin(), d.sdf_hash_brick_ids.end());
        h_phi.insert(h_phi.end(), d.sdf_phi_bricks.begin(), d.sdf_phi_bricks.end());
      }
      h_drains.push_back(dm);
    }

    if (!sess.d_drains.ensure(h_drains.size()) || !sess.d_drain_hash_keys.ensure(h_keys.size()) ||
        !sess.d_drain_hash_bids.ensure(h_bids.size()) ||
        !sess.d_drain_phi_bricks.ensure(h_phi.size()))
    {
      r_error = "MPM CUDA error: out of VRAM for drains";
      return false;
    }
    if (!check_cuda(cudaMemcpyAsync(sess.d_drains.data(),
                                    h_drains.data(),
                                    h_drains.size() * sizeof(MpmDeviceDrainMeta),
                                    cudaMemcpyHostToDevice,
                                    st),
                    "UploadDrains",
                    r_error))
    {
      return false;
    }
    if (!h_keys.empty()) {
      if (!check_cuda(cudaMemcpyAsync(sess.d_drain_hash_keys.data(),
                                      h_keys.data(),
                                      h_keys.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice,
                                      st),
                      "UploadDrainKeys",
                      r_error) ||
          !check_cuda(cudaMemcpyAsync(sess.d_drain_hash_bids.data(),
                                      h_bids.data(),
                                      h_bids.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice,
                                      st),
                      "UploadDrainBids",
                      r_error) ||
          !check_cuda(cudaMemcpyAsync(sess.d_drain_phi_bricks.data(),
                                      h_phi.data(),
                                      h_phi.size() * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      st),
                      "UploadDrainPhi",
                      r_error))
      {
        return false;
      }
    }
  }
  return true;
}

static bool prepare_cub_exclusive_sum(MpmCudaSession &sess,
                                      const uint32_t *d_in,
                                      uint32_t *d_out,
                                      uint32_t count,
                                      size_t &r_temp_bytes,
                                      std::string &r_error)
{
  r_temp_bytes = 0;
  if (count == 0u) {
    return true;
  }
  if (!check_cuda(
          cub::DeviceScan::ExclusiveSum(nullptr, r_temp_bytes, d_in, d_out, count, sess.stream),
          "CubScanSize",
          r_error))
  {
    return false;
  }
  if (!sess.cub_temp.ensure(std::max<size_t>(r_temp_bytes, 256))) {
    r_error = "MPM CUDA error: out of VRAM for CUB scan temp";
    return false;
  }
  return true;
}

static bool enqueue_pooled_snapshot_copies(MpmCudaSession &sess,
                                           int32_t n_copy,
                                           int32_t n_solid_copy,
                                           std::unique_ptr<SnapshotSlotBuffers> &io_slot,
                                           std::string &r_error)
{
  if (n_copy <= 0) {
    return true;
  }
  if (!io_slot) {
    io_slot = SessionManager::get().acquire_snapshot_slot();
  }
  ParticleSoABuffers &dst = io_slot->bufs;
  if (!dst.ensure(size_t(n_copy), size_t(std::max(n_solid_copy, 0)))) {
    r_error = "MPM CUDA error: out of VRAM preparing pooled snapshot slot";
    return false;
  }
  const cudaStream_t st = sess.stream;
  ParticleSoABuffers &src = sess.pt_buf[sess.active_buf];
  auto copy_async = [&](auto *dst_ptr, const auto *src_ptr, size_t cnt, const char *tag) -> bool {
    if (cnt == 0) {
      return true;
    }
    using ElemT = std::remove_pointer_t<decltype(dst_ptr)>;
    return check_cuda(
        cudaMemcpyAsync(dst_ptr, src_ptr, cnt * sizeof(ElemT), cudaMemcpyDeviceToDevice, st),
        tag,
        r_error);
  };
  bool ok =
      copy_async(dst.pos_mass.data(), src.pos_mass.data(), size_t(n_copy), "SnapPos") &&
      copy_async(dst.vel_vol.data(), src.vel_vol.data(), size_t(n_copy), "SnapVel") &&
      copy_async(dst.apic_r0.data(), src.apic_r0.data(), size_t(n_copy), "SnapApic0") &&
      copy_async(dst.apic_r1.data(), src.apic_r1.data(), size_t(n_copy), "SnapApic1") &&
      copy_async(dst.apic_r2.data(), src.apic_r2.data(), size_t(n_copy), "SnapApic2") &&
      copy_async(dst.ids.data(), src.ids.data(), size_t(n_copy), "SnapIds") &&
      copy_async(dst.mat_ids.data(), src.mat_ids.data(), size_t(n_copy), "SnapMatIds") &&
      copy_async(dst.flags.data(), src.flags.data(), size_t(n_copy), "SnapFlags") &&
      copy_async(dst.sleep_counters.data(),
                 src.sleep_counters.data(),
                 size_t(n_copy),
                 "SnapSleep");
  if (ok && n_solid_copy > 0) {
    for (int k = 0; k < 9 && ok; ++k) {
      ok = copy_async(dst.def_F[k].data(), src.def_F[k].data(), size_t(n_solid_copy), "SnapF");
    }
    for (int k = 0; k < 6 && ok; ++k) {
      ok = copy_async(
          dst.stress[k].data(), src.stress[k].data(), size_t(n_solid_copy), "SnapStress");
    }
  }
  return ok;
}

static std::shared_ptr<const MpmCudaResidentHandle> build_resident_handle_from_slot(
    const MpmCudaSession &sess,
    const MpmCudaSolverConfig &config,
    std::unique_ptr<SnapshotSlotBuffers> slot,
    const std::vector<MpmCudaActiveBrickBounds> *active_bricks)
{
  auto handle = std::make_shared<MpmCudaResidentHandle>();
  int dev = 0;
  cudaGetDevice(&dev);

  handle->meta.device_id = dev;
  handle->meta.solver_cache_key = config.solver_cache_key;
  handle->meta.eval_instance_key = config.eval_instance_key;
  handle->meta.sim_frame = sess.sim_frame;
  handle->meta.version = sess.version;
  handle->meta.particle_count = sess.particle_count;
  handle->meta.solid_particle_count = sess.solid_count;
  handle->meta.next_id = sess.next_id;
  handle->meta.dx = config.dx;
  handle->meta.particle_radius = 0.5f * config.particle_separation;
  handle->meta.bounds_min = {
      sess.h_ctrl->bounds_min[0], sess.h_ctrl->bounds_min[1], sess.h_ctrl->bounds_min[2]};
  handle->meta.bounds_max = {
      sess.h_ctrl->bounds_max[0], sess.h_ctrl->bounds_max[1], sess.h_ctrl->bounds_max[2]};
  handle->meta.has_velocity = true;
  handle->meta.has_material_id = true;
  handle->meta.has_volume_ratio = true;
  handle->meta.has_plastic_strain = true;

  if (active_bricks != nullptr) {
    handle->cached_active_bricks = *active_bricks;
  }

  if (sess.particle_count > 0 && slot) {
    ParticleSoABuffers &b = slot->bufs;
    handle->uid = SessionManager::get().next_handle_uid.fetch_add(1, std::memory_order_relaxed);
    handle->vram_bytes = SessionManager::estimate_slot_vram_bytes(b);
    handle->d_pos_mass = b.pos_mass.data();
    handle->d_vel_vol = b.vel_vol.data();
    handle->d_apic_r0 = b.apic_r0.data();
    handle->d_apic_r1 = b.apic_r1.data();
    handle->d_apic_r2 = b.apic_r2.data();
    handle->d_ids = b.ids.data();
    handle->d_mat_ids = b.mat_ids.data();
    handle->d_flags = b.flags.data();
    handle->d_sleep_counters = b.sleep_counters.data();
    if (sess.solid_count > 0) {
      for (int k = 0; k < 9; ++k) {
        handle->d_def_F[k] = b.def_F[k].data();
      }
      for (int k = 0; k < 6; ++k) {
        handle->d_stress[k] = b.stress[k].data();
      }
    }
    handle->backing = std::move(slot);
  }
  else if (slot) {
    SessionManager::get().release_snapshot_slot(std::move(slot));
  }
  return handle;
}

/* -------------------------------------------------------------------- */
/** \name Viewport Interop Helpers (VK / GL / CPU)
 * \{ */

struct SharedMpmVkColor {
  cudaExternalMemory_t memory = nullptr;
  cudaMipmappedArray_t mip = nullptr;
  cudaSurfaceObject_t surface = 0;
  cudaExternalSemaphore_t external_timeline = nullptr;
  int bits = 16;

  ~SharedMpmVkColor()
  {
    if (surface) cudaDestroySurfaceObject(surface);
    if (mip) cudaFreeMipmappedArray(mip);
    if (memory) cudaDestroyExternalMemory(memory);
    if (external_timeline) cudaDestroyExternalSemaphore(external_timeline);
  }
};

struct SharedMpmVkDepth {
  cudaExternalMemory_t memory = nullptr;
  cudaMipmappedArray_t mip = nullptr;
  cudaSurfaceObject_t surface = 0;

  ~SharedMpmVkDepth()
  {
    if (surface) cudaDestroySurfaceObject(surface);
    if (mip) cudaFreeMipmappedArray(mip);
    if (memory) cudaDestroyExternalMemory(memory);
  }
};

struct SharedMpmGlImage {
  cudaGraphicsResource_t res = nullptr;
  int bits = 16;
  int is_depth = 0;

  ~SharedMpmGlImage()
  {
    if (res) cudaGraphicsUnregisterResource(res);
  }
};

struct MpmViewportScratch {
  std::mutex lock;
  cudaStream_t stream = nullptr;
  GrowBuffer<uint32_t> d_depth_u32;
  GrowBuffer<float> d_depth_a;
  GrowBuffer<float> d_depth_b;
  GrowBuffer<float> d_thick_a;
  GrowBuffer<float> d_thick_b;
  GrowBuffer<float> d_vel;
  GrowBuffer<float> d_wsum;
  GrowBuffer<float> d_scene_eye_z;
  GrowBuffer<float4> d_cpu_rgba;

  bool ensure(int w, int h, bool need_cpu_rgba)
  {
    if (stream == nullptr) {
      if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return false;
      }
    }
    const size_t npix = size_t(w) * size_t(h);
    bool ok = d_depth_u32.ensure(npix) && d_depth_a.ensure(npix) && d_depth_b.ensure(npix) &&
              d_thick_a.ensure(npix) && d_thick_b.ensure(npix) && d_vel.ensure(npix) &&
              d_wsum.ensure(npix) && d_scene_eye_z.ensure(npix);
    if (need_cpu_rgba) {
      ok = ok && d_cpu_rgba.ensure(npix);
    }
    return ok;
  }

  void clear()
  {
    std::lock_guard<std::mutex> lk(lock);
    if (stream) {
      cudaStreamSynchronize(stream);
    }
    d_depth_u32.clear();
    d_depth_a.clear();
    d_depth_b.clear();
    d_thick_a.clear();
    d_thick_b.clear();
    d_vel.clear();
    d_wsum.clear();
    d_scene_eye_z.clear();
    d_cpu_rgba.clear();
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

static MpmViewportScratch &get_mpm_vp_scratch()
{
  static MpmViewportScratch *s = new MpmViewportScratch();
  return *s;
}

static DeviceMpmViewportCam to_device_vp_cam(const MpmCudaViewportCamera &c)
{
  DeviceMpmViewportCam d{};
  d.w = c.w;
  d.h = c.h;
  std::memcpy(d.view_mat, c.view_mat, sizeof(d.view_mat));
  std::memcpy(d.proj_mat, c.proj_mat, sizeof(d.proj_mat));
  std::memcpy(d.inv_proj_mat, c.inv_proj_mat, sizeof(d.inv_proj_mat));
  d.sun_dir_view = make_float3(c.sun_dir_view[0], c.sun_dir_view[1], c.sun_dir_view[2]);
  d.sun_color = make_float3(c.sun_color[0], c.sun_color[1], c.sun_color[2]);
  d.ambient_color = make_float3(c.ambient_color[0], c.ambient_color[1], c.ambient_color[2]);
  d.base_color = make_float3(c.base_color[0], c.base_color[1], c.base_color[2]);
  d.roughness = c.roughness;
  d.transmission = c.transmission;
  d.ior = c.ior;
  d.particle_radius = c.particle_radius;
  d.has_material_override = c.has_material_override;
  d.alpha_is_transmittance = c.alpha_is_transmittance;
  d.reversed_z = c.reversed_z;
  d.smooth_surface = c.smooth_surface;
  return d;
}

static bool launch_mpm_viewport_kernels(MpmViewportScratch &sc,
                                        const MpmCudaResidentHandle &handle,
                                        const MpmCudaViewportCamera &cam,
                                        cudaSurfaceObject_t color_surf,
                                        int color_bits,
                                        cudaSurfaceObject_t scene_depth_surf,
                                        float4 *d_cpu_rgba)
{
  const cudaStream_t stream = sc.stream;
  const DeviceMpmViewportCam dcam = to_device_vp_cam(cam);
  const dim3 block2d(16, 16);
  const dim3 grid2d((cam.w + 15) / 16, (cam.h + 15) / 16);
  const int npix = cam.w * cam.h;

  k_mpm_viewport_clear_and_depth<<<grid2d, block2d, 0, stream>>>(
      dcam,
      scene_depth_surf,
      scene_depth_surf != 0 ? 1 : 0,
      sc.d_depth_u32.data(),
      sc.d_thick_a.data(),
      sc.d_vel.data(),
      sc.d_wsum.data(),
      sc.d_scene_eye_z.data());

  std::lock_guard<std::mutex> hlk(handle.state_mutex);
  const int32_t count = handle.meta.particle_count;
  if (count > 0 && handle.d_pos_mass != nullptr) {
    k_mpm_viewport_splat_particles<<<grid_blocks(count, 256), 256, 0, stream>>>(
        dcam,
        handle.d_pos_mass,
        handle.d_vel_vol,
        handle.d_apic_r1,
        handle.d_apic_r2,
        handle.d_ids,
        handle.d_flags,
        count,
        sc.d_scene_eye_z.data(),
        sc.d_depth_u32.data(),
        sc.d_thick_a.data(),
        sc.d_vel.data(),
        sc.d_wsum.data());
  }

  k_mpm_viewport_unpack_depth<<<grid_blocks(npix, 256), 256, 0, stream>>>(
      dcam, sc.d_depth_u32.data(), sc.d_depth_a.data());

  if (dcam.smooth_surface > 0 && count > 0) {
    const int n_passes = (dcam.smooth_surface == 2) ? 1 : 2;
    for (int pass = 0; pass < n_passes; ++pass) {
      k_mpm_viewport_bilateral_1d<0><<<grid2d, block2d, 0, stream>>>(
          dcam, sc.d_depth_a.data(), sc.d_thick_a.data(), sc.d_depth_b.data(), sc.d_thick_b.data());
      k_mpm_viewport_bilateral_1d<1><<<grid2d, block2d, 0, stream>>>(
          dcam, sc.d_depth_b.data(), sc.d_thick_b.data(), sc.d_depth_a.data(), sc.d_thick_a.data());
    }
  }

  k_mpm_viewport_shade_composite<<<grid2d, block2d, 0, stream>>>(dcam,
                                                                 sc.d_depth_a.data(),
                                                                 sc.d_thick_a.data(),
                                                                 sc.d_vel.data(),
                                                                 sc.d_wsum.data(),
                                                                 sc.d_scene_eye_z.data(),
                                                                 color_surf,
                                                                 color_bits,
                                                                 d_cpu_rgba);
  return cudaGetLastError() == cudaSuccess;
}

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Public Contract Implementation (`mpm_cuda.hh`)
 * \{ */

bool mpm_solver_cuda_is_available(std::string *r_error)
{
  int device_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count <= 0) {
    if (r_error != nullptr) {
      *r_error = (err != cudaSuccess) ? cudaGetErrorString(err) : "No CUDA devices found";
    }
    cudaGetLastError();
    return false;
  }
  return true;
}

void mpm_solver_cuda_free_session_caches(bool shutting_down)
{
  SessionManager &mgr = SessionManager::get();
  if (shutting_down) {
    mgr.shutting_down.store(true);
  }
  {
    std::lock_guard<std::mutex> lk(mgr.mutex);
    mgr.sessions.clear();
  }
  {
    std::lock_guard<std::mutex> lk(mgr.pool_mutex);
    mgr.snapshot_pool.clear();
  }
  get_mpm_vp_scratch().clear();
}

bool mpm_solver_cuda_colliders_cached(uint64_t solver_cache_key,
                                      const std::vector<uint64_t> &collider_cache_keys,
                                      size_t expected_phi_size,
                                      size_t expected_vel_size)
{
  if (solver_cache_key == 0 || collider_cache_keys.empty()) {
    return false;
  }
  SessionManager &mgr = SessionManager::get();
  if (mgr.shutting_down.load()) {
    return false;
  }
  std::lock_guard<std::mutex> lk(mgr.mutex);
  auto it = mgr.sessions.find(solver_cache_key);
  if (it == mgr.sessions.end() || !it->second) {
    return false;
  }
  const MpmCudaSession &sess = *it->second;
  return (sess.cached_collider_keys == collider_cache_keys &&
          sess.cached_col_phi_size == expected_phi_size &&
          sess.cached_col_vel_size == expected_vel_size &&
          sess.cached_col_phi_size > 0);
}

void mpm_solver_cuda_reset_cache_key(uint64_t solver_cache_key,
                                     float sim_frame,
                                     bool evict_entry)
{
  SessionManager &mgr = SessionManager::get();
  std::lock_guard<std::mutex> lk(mgr.mutex);
  auto it = mgr.sessions.find(solver_cache_key);
  if (it == mgr.sessions.end()) {
    return;
  }
  if (evict_entry) {
    mgr.sessions.erase(it);
    return;
  }
  MpmCudaSession &sess = *it->second;
  if (sess.stream) {
    cudaStreamSynchronize(sess.stream);
  }
  sess.particle_count = 0;
  sess.solid_count = 0;
  sess.next_id = 0;
  sess.sim_frame = int32_t(std::lround(sim_frame));
  sess.version = mgr.next_version.fetch_add(1);
  sess.last_max_speed = 0.0f;
  sess.speed_known = false;
  if (sess.prev_active_blocks > 0u && sess.hash_keys.data() != nullptr) {
    k_reset_hash<<<grid_blocks(int(sess.prev_active_blocks), 256), 256, 0, sess.stream>>>(
        sess.prev_active_blocks, sess.active_slots.data(), sess.hash_keys.data());
    sess.prev_active_blocks = 0u;
  }
}

bool mpm_solver_cuda_step(const MpmCudaSolverConfig &config,
                          const std::vector<MpmCudaMaterialParams> &materials,
                          const std::vector<MpmCudaForce> &forces,
                          const MpmCudaCollidersIO &colliders,
                          const std::vector<MpmCudaDrainVolume> &drains,
                          const MpmCudaEmitBatch &emit_batch,
                          float frame_dt,
                          MpmCudaParticlesIO &io_particles,
                          std::vector<MpmCudaActiveBrickBounds> *r_active_bricks,
                          MpmCudaStepStats *r_stats,
                          std::string &r_error,
                          const MpmCudaCouplingInputs *coupling_in,
                          MpmCudaCouplingOutputs *coupling_out)
{
  const Clock::time_point t_total = Clock::now();
  MpmCudaStepStats stats{};

  SessionManager &mgr = SessionManager::get();
  if (mgr.shutting_down.load()) {
    r_error = "MPM CUDA backend is shutting down";
    return false;
  }

  std::unique_lock<std::mutex> mgr_lock(mgr.mutex);
  std::unique_ptr<MpmCudaSession> local_sess;
  MpmCudaSession *sess_ptr = nullptr;

  if (config.use_persistent_cache && config.solver_cache_key != 0) {
    auto &slot = mgr.sessions[config.solver_cache_key];
    if (!slot) {
      slot = std::make_unique<MpmCudaSession>();
    }
    sess_ptr = slot.get();
  }
  else {
    local_sess = std::make_unique<MpmCudaSession>();
    sess_ptr = local_sess.get();
  }

  MpmCudaSession &sess = *sess_ptr;
  if (!sess.init_stream_and_ctrl(r_error)) {
    return false;
  }

  /* 1. Upload materials & forces. */
  std::vector<MpmCudaMaterialParams> eff_materials = materials;
  if (eff_materials.empty()) {
    eff_materials.push_back(MpmCudaMaterialParams{});
  }
  if (!sess.d_materials.ensure(eff_materials.size())) {
    r_error = "MPM CUDA error: out of VRAM for materials";
    return false;
  }
  if (!check_cuda(cudaMemcpyAsync(sess.d_materials.data(),
                                  eff_materials.data(),
                                  eff_materials.size() * sizeof(MpmCudaMaterialParams),
                                  cudaMemcpyHostToDevice,
                                  sess.stream),
                  "UploadMaterials",
                  r_error))
  {
    return false;
  }

  int32_t has_tagged_forces = 0;
  for (const MpmCudaForce &f : forces) {
    if (f.enable && f.material_id_filter >= 0) {
      has_tagged_forces = 1;
      break;
    }
  }
  if (!forces.empty()) {
    if (!sess.d_forces.ensure(forces.size())) {
      r_error = "MPM CUDA error: out of VRAM for forces";
      return false;
    }
    if (!check_cuda(cudaMemcpyAsync(sess.d_forces.data(),
                                    forces.data(),
                                    forces.size() * sizeof(MpmCudaForce),
                                    cudaMemcpyHostToDevice,
                                    sess.stream),
                    "UploadForces",
                    r_error))
    {
      return false;
    }
  }

  /* 2. Check persistent resident cache hit vs D2D handle restore vs host particle upload. */
  const bool cache_hit = (io_particles.initialized && config.use_persistent_cache &&
                          config.input_pc_matches_resident &&
                          config.input_resident_handle != nullptr &&
                          config.input_resident_handle->meta.version == sess.version &&
                          sess.version != 0);
  bool restored_from_handle = false;
  stats.cache_hit = cache_hit;
  if (!cache_hit) {
    bool handle_has_vram = false;
    if (io_particles.initialized && config.input_resident_handle != nullptr) {
      std::lock_guard<std::mutex> hlk(config.input_resident_handle->state_mutex);
      handle_has_vram = (config.input_resident_handle->meta.particle_count > 0 &&
                         config.input_resident_handle->d_pos_mass != nullptr &&
                         config.input_resident_handle->d_apic_r0 != nullptr);
    }
    const bool can_restore_handle =
        (handle_has_vram && (config.input_pc_matches_resident || io_particles.positions.empty()));
    if (can_restore_handle) {
      if (!restore_session_from_handle(sess, *config.input_resident_handle, r_error)) {
        return false;
      }
      restored_from_handle = true;
      stats.cache_hit = true;
    }
    else if (!upload_particles_to_session(sess, io_particles, eff_materials, r_error)) {
      return false;
    }
  }

  /* 3. Append newly emitted particles on GPU (with continuous non-overlap filter). */
  if (!append_emit_batch_gpu(sess,
                             emit_batch,
                             eff_materials,
                             config.max_particles_cap,
                             config.particle_separation,
                             stats.particles_emitted,
                             r_error))
  {
    return false;
  }

  /* 4. Upload colliders & drains. */
  const Clock::time_point t_col = Clock::now();
  if (!upload_colliders_and_drains(sess, colliders, drains, r_error)) {
    return false;
  }
  stats.collider_ms = elapsed_ms(t_col);

  /* 5. Prepare sparse brick pool & simulation parameters. */
  const float dx = std::max(config.dx, 1e-4f);
  const float total_dt = std::max(frame_dt * config.time_scale, 0.0f);
  const int32_t min_subs = std::max(config.min_substeps, 1);
  const int32_t max_subs = (coupling_in != nullptr) ?
                               std::min(std::max(config.max_substeps, min_subs), 16) :
                               std::max(config.max_substeps, min_subs);
  const int32_t fixed_subs = std::max(config.fixed_substeps, 1);

  float max_sound_speed = 1.0f;
  float ref_density = 1000.0f;
  for (const MpmCudaMaterialParams &m : eff_materials) {
    max_sound_speed = std::max(max_sound_speed, m.sound_speed);
    ref_density = std::max(ref_density, m.density);
  }
  const float psep = std::max(config.particle_separation, 1e-4f);
  const float m_ref = std::max(ref_density * psep * psep * psep, 1e-9f);

  /* Center brick_origin near domain midpoint so 32-bit packed keys stay well inside range. */
  const float3 dom_mid = make_float3(0.5f * (config.domain_min.x + config.domain_max.x),
                                     0.5f * (config.domain_min.y + config.domain_max.y),
                                     0.5f * (config.domain_min.z + config.domain_max.z));
  const int3 brick_origin = make_int3(
      int32_t(std::floor((dom_mid.x - config.grid_origin.x) / dx)) >> 2,
      int32_t(std::floor((dom_mid.y - config.grid_origin.y) / dx)) >> 2,
      int32_t(std::floor((dom_mid.z - config.grid_origin.z) / dx)) >> 2);

  if (!sess.ensure_brick_pool(uint32_t(std::max(4096, sess.particle_count / 2)),
                              config.deterministic_mode,
                              r_error))
  {
    return false;
  }

  MpmDeviceSimParams sp{};
  sp.domain_min = to_f3(config.domain_min);
  sp.domain_max = to_f3(config.domain_max);
  sp.grid_origin = to_f3(config.grid_origin);
  sp.brick_origin = brick_origin;
  sp.dx = dx;
  sp.inv_dx = 1.0f / dx;
  sp.m_ref = m_ref;
  sp.inv_m_ref = 1.0f / m_ref;
  sp.apic_damping = std::min(std::max(config.apic_damping, 0.0f), 1.0f);
  sp.velocity_damping = std::max(config.velocity_damping, 0.0f);
  sp.boundary_friction = std::max(config.boundary_friction, 0.0f);
  sp.boundary_padding = std::max(config.boundary_padding, 0.0f);
  sp.max_velocity = std::max(config.max_velocity, 0.1f);
  sp.sim_time = config.sim_frame * std::max(frame_dt, 1.0f / 60.0f);
  sp.gravity = to_f3(config.gravity);
  sp.global_sleep_velocity = std::max(config.global_sleep_velocity, 0.0f);
  sp.global_sleep_frames = std::max(config.global_sleep_frames, 1);
  sp.bounds_mode = config.bounds_mode;
  sp.kill_outside = config.kill_outside ? 1 : 0;
  sp.enable_block_sleeping = config.enable_block_sleeping ? 1 : 0;
  sp.deterministic_mode = config.deterministic_mode ? 1 : 0;
  sp.num_materials = int32_t(eff_materials.size());
  sp.num_forces = int32_t(forces.size());
  sp.num_colliders = int32_t(colliders.colliders.size());
  sp.num_drains = int32_t(drains.size());
  sp.has_tagged_forces = has_tagged_forces;
  sp.closed_bounds_mask = config.closed_bounds_mask;

  const MpmDeviceSdfPool col_sdf{sess.d_col_hash_keys.data(),
                                 sess.d_col_hash_bids.data(),
                                 sess.d_col_phi_bricks.data(),
                                 sess.d_col_vel_bricks.data()};
  const MpmDeviceSdfPool drain_sdf{sess.d_drain_hash_keys.data(),
                                   sess.d_drain_hash_bids.data(),
                                   sess.d_drain_phi_bricks.data(),
                                   nullptr};

  /* 6. Zero-Sync Multi-Substep Sparse Pipeline (Tight Halo Amortization + Fused G2P2G). */
  float eff_init_speed = std::max(config.max_init_speed, 0.0f);
  for (const MpmCudaVec3 &ev : emit_batch.velocities) {
    const float es = std::sqrt(ev.x * ev.x + ev.y * ev.y + ev.z * ev.z);
    eff_init_speed = std::max(eff_init_speed, es);
  }
  float max_collider_speed = 0.0f;
  for (const MpmCudaColliderMeta &col : colliders.colliders) {
    if ((col.flags & MPM_CUDA_COL_ENABLED) == 0u) {
      continue;
    }
    const float vx = col.lin_vel_friction.x;
    const float vy = col.lin_vel_friction.y;
    const float vz = col.lin_vel_friction.z;
    float cspd = std::sqrt(vx * vx + vy * vy + vz * vz);
    const float wx = col.ang_vel_restitution.x;
    const float wy = col.ang_vel_restitution.y;
    const float wz = col.ang_vel_restitution.z;
    const float wspd = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (wspd > 1e-6f && col.aabb_max_inv_dx.x > col.aabb_min_margin.x) {
      const float ex = col.aabb_max_inv_dx.x - col.aabb_min_margin.x;
      const float ey = col.aabb_max_inv_dx.y - col.aabb_min_margin.y;
      const float ez = col.aabb_max_inv_dx.z - col.aabb_min_margin.z;
      cspd += wspd * 0.5f * std::sqrt(ex * ex + ey * ey + ez * ez);
    }
    max_collider_speed = std::max(max_collider_speed, cspd);
  }
  /* Measure exact GPU |v|_max over active vel_vol unconditionally every stepping frame
   * (after append_emit_batch_gpu, outside substep loop: ~30 us, eliminates stale speed=0 bugs!). */
  float gpu_max_spd = 0.0f;
  if (sess.particle_count > 0 && total_dt > 1e-9f) {
    ParticleSoABuffers &spd_pt = sess.pt_buf[sess.active_buf];
    if (sess.d_speed_scratch.ensure(1) &&
        check_cuda(cudaMemsetAsync(sess.d_speed_scratch.data(), 0, sizeof(uint32_t), sess.stream),
                   "SpeedScratchClear",
                   r_error))
    {
      k_reduce_max_speed<<<std::min(grid_blocks(sess.particle_count, 256), 1024),
                           256,
                           0,
                           sess.stream>>>(sess.particle_count,
                                          spd_pt.vel_vol.data(),
                                          spd_pt.flags.data(),
                                          sess.d_speed_scratch.data());
      uint32_t spd_bits = 0u;
      if (check_cuda(cudaMemcpyAsync(&spd_bits,
                                     sess.d_speed_scratch.data(),
                                     sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost,
                                     sess.stream),
                     "SpeedScratchRead",
                     r_error) &&
          check_cuda(cudaStreamSynchronize(sess.stream), "SpeedScratchSync", r_error))
      {
        std::memcpy(&gpu_max_spd, &spd_bits, sizeof(float));
        sess.last_max_speed = gpu_max_spd;
        sess.speed_known = true;
      }
      else {
        return false;
      }
    }
    else {
      return false;
    }
  }
  /* Decouple advective particle CFL (|v| * 1.05 / cfl) from base acoustic wave CFL (c_0 * 1.08),
   * since eval_constitutive_inline enforces local hardened wave stability per particle (synced with CPU). */
  const float peak_pt_speed = std::max(std::max(gpu_max_spd, eff_init_speed), max_collider_speed);
  const float adv_rate = (peak_pt_speed * 1.05f) / std::max(config.cfl_number, 0.05f);
  const float ac_rate = max_sound_speed * 1.08f;
  const float req_rate = std::max(adv_rate, ac_rate);

  int32_t num_substeps = 0;
  float dt_s = 0.0f;
  if (total_dt > 1e-9f && sess.particle_count > 0) {
    if (!config.adaptive_substeps) {
      num_substeps = fixed_subs;
    }
    else {
      const int32_t raw_subs = int32_t(std::ceil((total_dt * req_rate) / dx));
      if (raw_subs > max_subs) {
        stats.cfl_clamped = true;
      }
      num_substeps = std::min(max_subs, std::max(min_subs, raw_subs));
    }
    dt_s = total_dt / float(std::max(num_substeps, 1));
  }

  /* Guarantee particles stay inside their velocity-predicted tight halo over `topo_stride` substeps. */
  const float max_disp_dx = (peak_pt_speed * dt_s) / dx;
  /* Drift over (stride - 1) substeps must stay inside neighbor27 reach (~1.6 dx incl. 1.25x
   * margin for gravity / collision speed-up within the frame). */
  const float disp_safe = std::max(max_disp_dx * 1.25f, 1e-3f);
  const int32_t topo_stride = std::clamp(
      1 + int32_t(1.6f / disp_safe), 1, (num_substeps >= 32) ? 12 : 10);
  sp.topo_stride = topo_stride;
  sp.rpic_damp_fac = (sp.apic_damping <= 0.0f) ?
                         1.0f :
                         std::pow(std::max(1.0f - sp.apic_damping, 0.0f), dt_s * 240.0f);

  const int32_t start_particle_count = sess.particle_count;
  const int32_t start_solid_count = sess.solid_count;
  const int orig_buf = sess.active_buf;
  const float start_sim_time = sp.sim_time;
  const cudaStream_t st = sess.stream;
  sp.all_solids = (start_particle_count > 0 && start_solid_count == start_particle_count) ? 1 : 0;

  /* Prepare 2-way multi-physics coupling buffers (RBD wrenches & FLIP/Pyro field views). */
  const bool track_rbd_wrenches = (coupling_out != nullptr && coupling_in != nullptr &&
                                   coupling_in->want_rbd_wrenches && !colliders.colliders.empty() &&
                                   colliders.collider_rbd_ids.size() == colliders.colliders.size() &&
                                   colliders.collider_coms.size() == colliders.colliders.size() &&
                                   total_dt > 1e-9f && start_particle_count > 0);
  if (track_rbd_wrenches) {
    const size_t ncol = colliders.colliders.size();
    std::vector<float4> h_coms(ncol);
    for (size_t ci = 0; ci < ncol; ++ci) {
      const float has_rbd = (colliders.collider_rbd_ids[ci] >= 0) ? 1.0f : 0.0f;
      h_coms[ci] = make_float4(colliders.collider_coms[ci].x,
                               colliders.collider_coms[ci].y,
                               colliders.collider_coms[ci].z,
                               has_rbd);
    }
    if (!sess.d_col_coms.ensure(ncol) || !sess.d_col_wrench_accum.ensure(ncol * 2u) ||
        !check_cuda(cudaMemcpyAsync(
                        sess.d_col_coms.data(), h_coms.data(), ncol * sizeof(float4), cudaMemcpyHostToDevice, st),
                    "UploadColComs",
                    r_error))
    {
      return false;
    }
    sp.col_coms = sess.d_col_coms.data();
    sp.col_wrench_accum = sess.d_col_wrench_accum.data();
  }

  MpmDeviceFieldView dev_flip{};
  MpmDeviceFieldView dev_pyro{};
  auto setup_device_field = [&](const coupling::MultiCudaFieldView *view,
                                GrowBuffer<uint64_t> &hkeys,
                                GrowBuffer<int32_t> &htiles,
                                MpmDeviceFieldView &out_fv) -> bool {
    if (view == nullptr || !view->valid || !view->on_device || view->num_tiles <= 0 ||
        view->tile_coords == nullptr)
    {
      return true;
    }
    const uint32_t cap = next_pow2_u32(uint32_t(view->num_tiles) * 2u + 16u);
    if (!hkeys.ensure(cap) || !htiles.ensure(cap) ||
        !check_cuda(cudaMemsetAsync(hkeys.data(), 0xFF, cap * sizeof(uint64_t), st),
                    "ClearFieldHashKeys",
                    r_error) ||
        !check_cuda(cudaMemsetAsync(htiles.data(), 0xFF, cap * sizeof(int32_t), st),
                    "ClearFieldHashTiles",
                    r_error))
    {
      return false;
    }
    k_build_field_tile_hash<<<grid_blocks(view->num_tiles, 256), 256, 0, st>>>(
        view->num_tiles, view->tile_coords, cap - 1u, hkeys.data(), htiles.data());
    out_fv.valid = 1;
    out_fv.num_tiles = view->num_tiles;
    out_fv.hash_mask = cap - 1u;
    out_fv.dx = std::max(view->dx, 1e-4f);
    out_fv.inv_dx = 1.0f / out_fv.dx;
    out_fv.origin = make_float3(view->origin.x, view->origin.y, view->origin.z);
    out_fv.fluid_density = view->fluid_density;
    out_fv.vel_is_mac_staggered = view->vel_is_mac_staggered ? 1 : 0;
    out_fv.hash_keys = hkeys.data();
    out_fv.hash_tiles = htiles.data();
    out_fv.vel_x = view->vel_x;
    out_fv.vel_y = view->vel_y;
    out_fv.vel_z = view->vel_z;
    out_fv.phi_surface = view->phi_surface;
    out_fv.density = view->density;
    out_fv.temperature = view->temperature;
    return true;
  };

  const bool do_field_coupling = (coupling_in != nullptr && total_dt > 1e-9f &&
                                  start_particle_count > 0 &&
                                  (coupling_in->flip_field != nullptr ||
                                   coupling_in->pyro_field != nullptr));
  if (do_field_coupling) {
    if (!setup_device_field(
            coupling_in->flip_field, sess.d_flip_hash_keys, sess.d_flip_hash_tiles, dev_flip) ||
        !setup_device_field(
            coupling_in->pyro_field, sess.d_pyro_hash_keys, sess.d_pyro_hash_tiles, dev_pyro))
    {
      return false;
    }
    if (dev_flip.valid && coupling_out != nullptr && coupling_in->want_fluid_deposits) {
      if (!sess.d_flip_bucket_pos_w.ensure(MPM_DEPOSIT_BUCKETS) ||
          !sess.d_flip_bucket_imp_r.ensure(MPM_DEPOSIT_BUCKETS))
      {
        return false;
      }
    }
    if (dev_pyro.valid && coupling_out != nullptr && coupling_in->want_pyro_deposits) {
      if (!sess.d_pyro_bucket_pos_w.ensure(MPM_DEPOSIT_BUCKETS) ||
          !sess.d_pyro_bucket_imp_r.ensure(MPM_DEPOSIT_BUCKETS))
      {
        return false;
      }
    }
  }

  uint32_t scan_cap = std::min<uint32_t>(
      262144u,
      next_pow2_u32(std::max<uint32_t>(
          4096u,
          std::max<uint32_t>(sess.prev_active_blocks * 2u,
                             uint32_t(start_particle_count / 12) + 2048u))));

  std::unique_ptr<SnapshotSlotBuffers> snap_slot;
  uint32_t last_active_blocks = 0u;
  uint32_t last_awake = 0u;
  uint32_t last_cushion = 0u;
  uint32_t last_asleep = 0u;
  uint32_t total_killed = 0u;
  float frame_max_speed = 0.0f;

  for (int frame_retry = 0; frame_retry < 3; ++frame_retry) {
    if (track_rbd_wrenches) {
      if (!check_cuda(cudaMemsetAsync(sess.d_col_wrench_accum.data(),
                                      0,
                                      colliders.colliders.size() * 2u * sizeof(float4),
                                      st),
                      "ClearColWrenches",
                      r_error))
      {
        return false;
      }
    }
    if (dev_flip.valid || dev_pyro.valid) {
      float4 *f_pw = (dev_flip.valid && coupling_out != nullptr && coupling_in->want_fluid_deposits) ?
                         sess.d_flip_bucket_pos_w.data() :
                         nullptr;
      float4 *f_ir = (f_pw != nullptr) ? sess.d_flip_bucket_imp_r.data() : nullptr;
      float4 *p_pw = (dev_pyro.valid && coupling_out != nullptr && coupling_in->want_pyro_deposits) ?
                         sess.d_pyro_bucket_pos_w.data() :
                         nullptr;
      float4 *p_ir = (p_pw != nullptr) ? sess.d_pyro_bucket_imp_r.data() : nullptr;
      if (f_pw != nullptr) {
        cudaMemsetAsync(f_pw, 0, MPM_DEPOSIT_BUCKETS * sizeof(float4), st);
        cudaMemsetAsync(f_ir, 0, MPM_DEPOSIT_BUCKETS * sizeof(float4), st);
      }
      if (p_pw != nullptr) {
        cudaMemsetAsync(p_pw, 0, MPM_DEPOSIT_BUCKETS * sizeof(float4), st);
        cudaMemsetAsync(p_ir, 0, MPM_DEPOSIT_BUCKETS * sizeof(float4), st);
      }
      k_apply_fluid_pyro_coupling<<<grid_blocks(start_particle_count, 256), 256, 0, st>>>(
          start_particle_count,
          total_dt,
          sp.gravity,
          sp.max_velocity,
          sess.d_materials.data(),
          sp.num_materials,
          dev_flip,
          coupling_in->fluid_drag,
          coupling_in->buoyancy_scale,
          dev_pyro,
          coupling_in->aero_drag,
          sess.pt_buf[sess.active_buf].view(),
          f_pw,
          f_ir,
          p_pw,
          p_ir);
    }
    if (!sess.ensure_brick_pool(scan_cap, config.deterministic_mode, r_error)) {
      return false;
    }
    scan_cap = std::min<uint32_t>(scan_cap, sess.max_blocks);
    const uint32_t max_chunks_cap =
        uint32_t((start_particle_count + MPM_CHUNK_SIZE - 1) / MPM_CHUNK_SIZE) + scan_cap;

    if (start_particle_count > 0) {
      /* Pre-size chunk pool to the max_blocks bound (no mid-playback realloc stalls). */
      if (!sess.ensure_particle_scratch(size_t(start_particle_count)) ||
          !sess.chunks.ensure(std::max<size_t>(
              max_chunks_cap,
              size_t((start_particle_count + MPM_CHUNK_SIZE - 1) / MPM_CHUNK_SIZE) +
                  size_t(sess.max_blocks))))
      {
        r_error = "MPM CUDA error: out of VRAM for particle scratch / chunk pool";
        return false;
      }
      if (num_substeps > 0) {
        ParticleSoABuffers &dst_pt = sess.pt_buf[1 - orig_buf];
        if (!dst_pt.ensure(size_t(start_particle_count), size_t(start_solid_count))) {
          r_error = "MPM CUDA error: out of VRAM for Substep-0 SoA compaction";
          return false;
        }
      }
    }

    size_t cub_temp_bytes = 0;
    if (num_substeps > 0) {
      if (!prepare_cub_exclusive_sum(
              sess, sess.blk_p_count.data(), sess.blk_p_off.data(), scan_cap, cub_temp_bytes, r_error))
      {
        return false;
      }
    }

    /* Upload single per-frame initial control block (0 host syncs during all substeps!). */
    MpmDeviceControl init_ctrl{};
    init_ctrl.prev_active_blocks = sess.prev_active_blocks;
    init_ctrl.prev_particles_alive = uint32_t(start_particle_count);
    init_ctrl.num_particles_alive = uint32_t(start_particle_count);
    init_ctrl.num_solids_alive = uint32_t(start_solid_count);
    init_ctrl.bounds_min[0] = init_ctrl.bounds_min[1] = init_ctrl.bounds_min[2] = 1e30f;
    init_ctrl.bounds_max[0] = init_ctrl.bounds_max[1] = init_ctrl.bounds_max[2] = -1e30f;
    if (!check_cuda(cudaMemcpyAsync(
                        sess.d_ctrl, &init_ctrl, sizeof(MpmDeviceControl), cudaMemcpyHostToDevice, st),
                    "ResetCtrl",
                    r_error))
    {
      return false;
    }

    sp.max_blocks = scan_cap;
    sp.hash_mask = sess.hash_capacity - 1u;
    sp.sim_time = start_sim_time;
    sess.active_buf = orig_buf;

    const int pt_blocks = std::min(grid_blocks(std::max(start_particle_count, 1), 256), 2048);
    const int scan_blocks = std::min(grid_blocks(int(scan_cap), 256), 1024);
    const int brick_grid_launch = std::min<int>(
        int(scan_cap),
        std::max(256,
                 int(sess.prev_active_blocks > 0u ?
                         sess.prev_active_blocks * 2u :
                         uint32_t(start_particle_count / 24) + 512u)));
    const int chunk_grid_launch = std::min<int>(
        int(max_chunks_cap), std::max(160, grid_blocks(start_particle_count, 80)));

    auto emit_one_mpm_substep = [&](const int32_t sub) {
      sp.dt = dt_s;
      sp.inv_dt = 1.0f / std::max(dt_s, 1e-9f);
      sp.sim_time += dt_s;
      sp.is_final_substep = (sub == num_substeps - 1) ? 1 : 0;

      const bool do_rebuild = (sub % topo_stride == 0);
      const bool prev_fused = (!config.deterministic_mode && sub > 0 && !do_rebuild);
      const bool fuse_next_p2g =
          (!config.deterministic_mode && (sub + 1 < num_substeps) &&
           (((sub + 1) % topo_stride) != 0));

      if (do_rebuild) {
        if (sub == 0) {
          if (sess.prev_active_blocks > 0u) {
            k_reset_hash<<<std::min(grid_blocks(int(sess.prev_active_blocks), 256), 1024),
                           256,
                           0,
                           st>>>(
                sess.prev_active_blocks, sess.active_slots.data(), sess.hash_keys.data());
            sess.prev_active_blocks = 0u;
          }
        }
        else {
          k_reset_hash_dev<<<scan_blocks, 256, 0, st>>>(
              sess.d_ctrl, scan_cap, sess.active_slots.data(), sess.hash_keys.data());
        }

        ParticleSoABuffers &cur_pt = sess.pt_buf[sess.active_buf];
        k_activate_blocks<<<pt_blocks, 256, 0, st>>>(start_particle_count,
                                                     (sub > 0) ? 1 : 0,
                                                     sp,
                                                     cur_pt.view(),
                                                     sess.d_drains.data(),
                                                     drain_sdf,
                                                     sess.hash_keys.data(),
                                                     sess.hash_bids.data(),
                                                     sess.blk_keys.data(),
                                                     sess.active_slots.data(),
                                                     sess.d_ctrl);

        if (!config.deterministic_mode) {
          k_link_clear_bricks<false><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                                       sess.d_ctrl,
                                                                       sess.blk_keys.data(),
                                                                       sess.hash_keys.data(),
                                                                       sess.hash_bids.data(),
                                                                       sess.neighbor27_lut.data(),
                                                                       sess.grid_mass.data(),
                                                                       sess.grid_mom_x.data(),
                                                                       sess.grid_mom_y.data(),
                                                                       sess.grid_mom_z.data(),
                                                                       nullptr,
                                                                       sess.grid_vel.data(),
                                                                       sess.blk_p_count.data(),
                                                                       sess.blk_solid_count.data(),
                                                                       sess.blk_flags.data(),
                                                                       sess.blk_col_mask.data(),
                                                                       sess.d_colliders.data(),
                                                                       col_sdf);
        }
        else {
          k_link_clear_bricks<true><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                                      sess.d_ctrl,
                                                                      sess.blk_keys.data(),
                                                                      sess.hash_keys.data(),
                                                                      sess.hash_bids.data(),
                                                                      sess.neighbor27_lut.data(),
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr,
                                                                      sess.grid_q64.data(),
                                                                      sess.grid_vel.data(),
                                                                      sess.blk_p_count.data(),
                                                                      sess.blk_solid_count.data(),
                                                                      sess.blk_flags.data(),
                                                                      sess.blk_col_mask.data(),
                                                                      sess.d_colliders.data(),
                                                                      col_sdf);
        }

        k_bin_particles<<<pt_blocks, 256, 0, st>>>(start_particle_count,
                                                   (sub > 0) ? 1 : 0,
                                                   sp,
                                                   cur_pt.view(),
                                                   sess.d_materials.data(),
                                                   sess.hash_keys.data(),
                                                   sess.hash_bids.data(),
                                                   sess.d_ctrl,
                                                   sess.blk_p_count.data(),
                                                   sess.blk_solid_count.data(),
                                                   sess.blk_flags.data(),
                                                   sess.p_bin_bid.data(),
                                                   sess.p_bin_rank.data(),
                                                   sess.p_solid_rank.data());

        k_classify_bricks<<<scan_blocks, 256, 0, st>>>(scan_cap,
                                                       sp,
                                                       sess.blk_keys.data(),
                                                       sess.hash_keys.data(),
                                                       sess.hash_bids.data(),
                                                       sess.blk_p_count.data(),
                                                       sess.blk_solid_count.data(),
                                                       sess.blk_flags.data(),
                                                       sess.blk_state.data(),
                                                       sess.blk_chunk_count.data(),
                                                       sess.d_ctrl);

        cub::DeviceScan::ExclusiveSum(sess.cub_temp.data(),
                                      cub_temp_bytes,
                                      sess.blk_p_count.data(),
                                      sess.blk_p_off.data(),
                                      scan_cap,
                                      st);
        if (!sp.all_solids) {
          cub::DeviceScan::ExclusiveSum(sess.cub_temp.data(),
                                        cub_temp_bytes,
                                        sess.blk_solid_count.data(),
                                        sess.blk_solid_off.data(),
                                        scan_cap,
                                        st);
        }
        cub::DeviceScan::ExclusiveSum(sess.cub_temp.data(),
                                      cub_temp_bytes,
                                      sess.blk_chunk_count.data(),
                                      sess.blk_chunk_off.data(),
                                      scan_cap,
                                      st);

        k_finalize_scan_totals<<<1, 1, 0, st>>>(
            scan_cap,
            max_chunks_cap,
            sess.blk_p_count.data(),
            sess.blk_p_off.data(),
            sp.all_solids ? sess.blk_p_count.data() : sess.blk_solid_count.data(),
            sp.all_solids ? sess.blk_p_off.data() : sess.blk_solid_off.data(),
            sess.blk_chunk_count.data(),
            sess.blk_chunk_off.data(),
            sess.d_ctrl);

        k_emit_chunks<<<scan_blocks, 256, 0, st>>>(scan_cap,
                                                   max_chunks_cap,
                                                   sess.d_ctrl,
                                                   sess.blk_p_count.data(),
                                                   sess.blk_p_off.data(),
                                                   sess.blk_state.data(),
                                                   sess.blk_chunk_count.data(),
                                                   sess.blk_chunk_off.data(),
                                                   sess.chunks.data());

        /* Ping-pong SoA compaction on every rebuild (zero indirection; 100% coalesced). */
        const int dst_idx = 1 - sess.active_buf;
        ParticleSoABuffers &dst_pt = sess.pt_buf[dst_idx];
        k_compact_particles_soa<<<pt_blocks, 256, 0, st>>>(start_particle_count,
                                                           (sub > 0) ? 1 : 0,
                                                           sp.all_solids,
                                                           sess.d_ctrl,
                                                           sess.p_bin_bid.data(),
                                                           sess.p_bin_rank.data(),
                                                           sess.p_solid_rank.data(),
                                                           sess.blk_p_off.data(),
                                                           sess.blk_solid_off.data(),
                                                           cur_pt.view(),
                                                           dst_pt.view());
        sess.active_buf = dst_idx;
      }
      else if (!prev_fused) {
        /* Deterministic inner substep: clear active grid only, reuse bricks/chunks/bins. */
        if (!config.deterministic_mode) {
          k_clear_active_grid<false><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                                       sess.d_ctrl,
                                                                       sess.grid_mass.data(),
                                                                       sess.grid_mom_x.data(),
                                                                       sess.grid_mom_y.data(),
                                                                       sess.grid_mom_z.data(),
                                                                       nullptr);
        }
        else {
          k_clear_active_grid<true><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                                      sess.d_ctrl,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr,
                                                                      nullptr,
                                                                      sess.grid_q64.data());
        }
      }

      ParticleSoABuffers &active_pt = sess.pt_buf[sess.active_buf];

      /* Pass 7: Standalone P2G (skipped on inner substeps already fused into prev G2P2G!). */
      if (!prev_fused) {
        if (!config.deterministic_mode) {
          k_p2g<false><<<chunk_grid_launch, 128, 0, st>>>(sp,
                                                          sess.d_ctrl,
                                                          sess.blk_keys.data(),
                                                          sess.chunks.data(),
                                                          active_pt.view(),
                                                          sess.d_materials.data(),
                                                          sess.d_forces.data(),
                                                          sess.neighbor27_lut.data(),
                                                          sess.grid_mass.data(),
                                                          sess.grid_mom_x.data(),
                                                          sess.grid_mom_y.data(),
                                                          sess.grid_mom_z.data(),
                                                          nullptr);
        }
        else {
          k_p2g<true><<<chunk_grid_launch, 128, 0, st>>>(sp,
                                                         sess.d_ctrl,
                                                         sess.blk_keys.data(),
                                                         sess.chunks.data(),
                                                         active_pt.view(),
                                                         sess.d_materials.data(),
                                                         sess.d_forces.data(),
                                                         sess.neighbor27_lut.data(),
                                                         nullptr,
                                                         nullptr,
                                                         nullptr,
                                                         nullptr,
                                                         sess.grid_q64.data());
        }
      }

      /* Pass 8: GridUpdate (gravity, forces, domain walls, narrow-band SDF colliders + fused clear). */
      if (!config.deterministic_mode) {
        k_grid_update<false><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                               fuse_next_p2g ? 1 : 0,
                                                               sess.d_ctrl,
                                                               sess.blk_keys.data(),
                                                               sess.blk_col_mask.data(),
                                                               sess.grid_mass.data(),
                                                               sess.grid_mom_x.data(),
                                                               sess.grid_mom_y.data(),
                                                               sess.grid_mom_z.data(),
                                                               nullptr,
                                                               sess.grid_vel.data(),
                                                               sess.blk_has_mass.data(),
                                                               sess.d_forces.data(),
                                                               sess.d_colliders.data(),
                                                               col_sdf);
      }
      else {
        k_grid_update<true><<<brick_grid_launch, 64, 0, st>>>(sp,
                                                              0,
                                                              sess.d_ctrl,
                                                              sess.blk_keys.data(),
                                                              sess.blk_col_mask.data(),
                                                              nullptr,
                                                              nullptr,
                                                              nullptr,
                                                              nullptr,
                                                              sess.grid_q64.data(),
                                                              sess.grid_vel.data(),
                                                              sess.blk_has_mass.data(),
                                                              sess.d_forces.data(),
                                                              sess.d_colliders.data(),
                                                              col_sdf);
      }

      /* Pass 9: Fused G2P+Constitutive+NextP2G on inner substeps (grid already cleared in Pass 8!),
       * or G2P+Constitutive on rebuild/final boundaries so apic_r0..2 and stress materialize. */
      if (fuse_next_p2g) {
        k_g2p2g_fused<<<chunk_grid_launch, 128, 0, st>>>(sp,
                                                         sess.blk_keys.data(),
                                                         sess.blk_col_mask.data(),
                                                         sess.chunks.data(),
                                                         active_pt.view(),
                                                         sess.d_materials.data(),
                                                         sess.d_forces.data(),
                                                         sess.neighbor27_lut.data(),
                                                         sess.grid_vel.data(),
                                                         sess.blk_has_mass.data(),
                                                         sess.d_colliders.data(),
                                                         col_sdf,
                                                         sess.grid_mass.data(),
                                                         sess.grid_mom_x.data(),
                                                         sess.grid_mom_y.data(),
                                                         sess.grid_mom_z.data(),
                                                         sess.d_ctrl);
      }
      else {
        k_g2p_constitutive<<<chunk_grid_launch, 128, 0, st>>>(sp,
                                                              sess.blk_keys.data(),
                                                              sess.blk_col_mask.data(),
                                                              sess.chunks.data(),
                                                              active_pt.view(),
                                                              sess.d_materials.data(),
                                                              sess.neighbor27_lut.data(),
                                                              sess.grid_vel.data(),
                                                              sess.blk_has_mass.data(),
                                                              sess.d_colliders.data(),
                                                              col_sdf,
                                                              sess.d_ctrl);
      }
    };

    /* Asynchronous GPU substep stream with 2*topo_stride CUDA Graph cycle capture! */
    const int32_t cycle_len = 2 * topo_stride;
    const bool can_use_cycle_graph =
        (!config.deterministic_mode && !track_rbd_wrenches &&
         !do_field_coupling && start_particle_count > 0 &&
         num_substeps >= 1 + 3 * topo_stride);

    int32_t sub = 0;
    if (can_use_cycle_graph) {
      /* Run first topo_stride substeps normally so sub >= topo_stride starts cleanly at
       * active_buf = 1 - orig_buf with prev_fused = false. */
      for (; sub < topo_stride; ++sub) {
        emit_one_mpm_substep(sub);
      }

      const int32_t rem_mid = (num_substeps - 1) - sub;
      const int32_t num_cycles = rem_mid / cycle_len;
      if (num_cycles >= 1) {
        const bool cg_match =
            (sess.cycle_graph_exec != nullptr) && (sess.cg_scan_cap == scan_cap) &&
            (sess.cg_pt_count == start_particle_count) &&
            (sess.cg_solid_count == start_solid_count) &&
            (sess.cg_topo_stride == topo_stride) && (sess.cg_orig_buf == orig_buf) &&
            (sess.cg_all_solids == sp.all_solids) &&
            (sess.cg_num_cols == sp.num_colliders) && (sess.cg_num_drains == sp.num_drains) &&
            (sess.cg_num_mats == sp.num_materials) &&
            (std::fabs(sess.cg_dt - dt_s) < 1e-8f) &&
            (sess.cg_pt0_ptr == sess.pt_buf[0].pos_mass.data()) &&
            (sess.cg_pt1_ptr == sess.pt_buf[1].pos_mass.data()) &&
            (sess.cg_hash_ptr == sess.hash_keys.data()) &&
            (sess.cg_chunks_ptr == sess.chunks.data()) &&
            (sess.cg_cols_ptr == sess.d_colliders.data()) &&
            (sess.cg_forces_ptr == sess.d_forces.data());
        if (!cg_match) {
          sess.invalidate_cycle_graph();
          cudaGraph_t raw_cg = nullptr;
          const int saved_buf = sess.active_buf;
          const float saved_sim_time = sp.sim_time;
          if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            for (int32_t c = 0; c < cycle_len; ++c) {
              emit_one_mpm_substep(topo_stride + c);
            }
            if (cudaStreamEndCapture(st, &raw_cg) == cudaSuccess && raw_cg != nullptr) {
              if (cudaGraphInstantiate(&sess.cycle_graph_exec, raw_cg, nullptr, nullptr, 0) ==
                  cudaSuccess)
              {
                sess.cg_scan_cap = scan_cap;
                sess.cg_pt_count = start_particle_count;
                sess.cg_solid_count = start_solid_count;
                sess.cg_topo_stride = topo_stride;
                sess.cg_orig_buf = orig_buf;
                sess.cg_all_solids = sp.all_solids;
                sess.cg_num_cols = sp.num_colliders;
                sess.cg_num_drains = sp.num_drains;
                sess.cg_num_mats = sp.num_materials;
                sess.cg_dt = dt_s;
                sess.cg_pt0_ptr = sess.pt_buf[0].pos_mass.data();
                sess.cg_pt1_ptr = sess.pt_buf[1].pos_mass.data();
                sess.cg_hash_ptr = sess.hash_keys.data();
                sess.cg_chunks_ptr = sess.chunks.data();
                sess.cg_cols_ptr = sess.d_colliders.data();
                sess.cg_forces_ptr = sess.d_forces.data();
              }
              cudaGraphDestroy(raw_cg);
            }
          }
          sess.active_buf = saved_buf;
          sp.sim_time = saved_sim_time;
        }
        if (sess.cycle_graph_exec != nullptr) {
          for (int32_t cy = 0; cy < num_cycles; ++cy) {
            cudaGraphLaunch(sess.cycle_graph_exec, st);
          }
          sub += num_cycles * cycle_len;
          sp.sim_time += float(num_cycles * cycle_len) * dt_s;
        }
      }
    }

    for (; sub < num_substeps; ++sub) {
      emit_one_mpm_substep(sub);
    }

    /* 7. End-of-frame GPU bounds reduction + pooled D2D snapshot + SINGLE cudaStreamSynchronize. */
    ParticleSoABuffers &final_pt = sess.pt_buf[sess.active_buf];
    if (start_particle_count > 0) {
      k_reduce_bounds<<<pt_blocks, 256, 0, st>>>(
          final_pt.pos_mass.data(), final_pt.flags.data(), sess.d_ctrl);
      if (!config.export_cpu_pointcloud) {
        SessionManager::get().trim_resident_snapshots(0u, 2u);
      }
      if (!enqueue_pooled_snapshot_copies(
              sess, start_particle_count, start_solid_count, snap_slot, r_error))
      {
        if (snap_slot) {
          SessionManager::get().release_snapshot_slot(std::move(snap_slot));
        }
        return false;
      }
    }

    if (!check_cuda(cudaMemcpyAsync(
                        sess.h_ctrl, sess.d_ctrl, sizeof(MpmDeviceControl), cudaMemcpyDeviceToHost, st),
                    "ReadFinalCtrl",
                    r_error) ||
        !check_cuda(cudaStreamSynchronize(st), "SyncFinal", r_error))
    {
      if (snap_slot) {
        SessionManager::get().release_snapshot_slot(std::move(snap_slot));
      }
      return false;
    }

    if (sess.h_ctrl->overflow_flag == 0u || scan_cap >= 262144u || frame_retry == 2) {
      if (sess.h_ctrl->overflow_flag != 0u) {
        stats.brick_pool_overflow = true;
      }
      break;
    }

    /* Rare dynamic domain expansion overflow: double brick pool, clear hash, and replay cleanly. */
    stats.brick_pool_overflow = true;
    sess.active_buf = orig_buf;
    if (num_substeps > topo_stride) {
      /* Per-rebuild ping-pong overwrote pt_buf[orig_buf] on rebuild #2; restore exact start-of-frame state. */
      int32_t retry_emitted = 0;
      if (config.input_resident_handle != nullptr && (cache_hit || restored_from_handle)) {
        if (!restore_session_from_handle(sess, *config.input_resident_handle, r_error) ||
            !append_emit_batch_gpu(sess,
                                   emit_batch,
                                   eff_materials,
                                   config.max_particles_cap,
                                   config.particle_separation,
                                   retry_emitted,
                                   r_error))
        {
          if (snap_slot) {
            SessionManager::get().release_snapshot_slot(std::move(snap_slot));
          }
          return false;
        }
      }
      else if (!cache_hit && !restored_from_handle) {
        if (!upload_particles_to_session(sess, io_particles, eff_materials, r_error) ||
            !append_emit_batch_gpu(sess,
                                   emit_batch,
                                   eff_materials,
                                   config.max_particles_cap,
                                   config.particle_separation,
                                   retry_emitted,
                                   r_error))
        {
          if (snap_slot) {
            SessionManager::get().release_snapshot_slot(std::move(snap_slot));
          }
          return false;
        }
      }
      else {
        break;
      }
    }
    sess.particle_count = start_particle_count;
    sess.solid_count = start_solid_count;
    scan_cap = std::min<uint32_t>(scan_cap * 2u, 262144u);
    if (!sess.ensure_brick_pool(scan_cap, config.deterministic_mode, r_error) ||
        !check_cuda(cudaMemsetAsync(
                        sess.hash_keys.data(), 0xFF, sess.hash_capacity * sizeof(uint32_t), st),
                    "ClearOverflowHash",
                    r_error))
    {
      if (snap_slot) {
        SessionManager::get().release_snapshot_slot(std::move(snap_slot));
      }
      return false;
    }
    sess.prev_active_blocks = 0u;
  }

  stats.internal_substeps = num_substeps;
  if (num_substeps > 0) {
    last_active_blocks = std::min(sess.h_ctrl->num_active_blocks, scan_cap);
    sess.prev_active_blocks = last_active_blocks;
  }
  sess.particle_count = int32_t(sess.h_ctrl->num_particles_alive);
  sess.solid_count = int32_t(sess.h_ctrl->num_solids_alive);
  last_awake = sess.h_ctrl->awake_bricks;
  last_cushion = sess.h_ctrl->cushion_bricks;
  last_asleep = sess.h_ctrl->asleep_bricks;
  total_killed = sess.h_ctrl->particles_killed;

  std::memcpy(&frame_max_speed, &sess.h_ctrl->max_particle_speed_u32, sizeof(float));
  if (num_substeps > 0) {
    /* A 0-substep (start) frame measures nothing: keep the previous known speed. */
    sess.last_max_speed = frame_max_speed;
    sess.speed_known = true;
  }

  if (sess.h_ctrl->bounds_min[0] > sess.h_ctrl->bounds_max[0]) {
    sess.h_ctrl->bounds_min[0] = config.domain_min.x;
    sess.h_ctrl->bounds_min[1] = config.domain_min.y;
    sess.h_ctrl->bounds_min[2] = config.domain_min.z;
    sess.h_ctrl->bounds_max[0] = config.domain_max.x;
    sess.h_ctrl->bounds_max[1] = config.domain_max.y;
    sess.h_ctrl->bounds_max[2] = config.domain_max.z;
  }

  /* 8. Export 2-way multi-physics coupling outputs (RBD wrenches & FLIP/Pyro deposits). */
  if (coupling_out != nullptr) {
    coupling_out->rbd_wrenches.clear();
    coupling_out->fluid_deposits.clear();
    coupling_out->pyro_deposits.clear();

    if (track_rbd_wrenches) {
      const size_t ncol = colliders.colliders.size();
      std::vector<float4> h_accum(ncol * 2u);
      if (check_cuda(cudaMemcpyAsync(h_accum.data(),
                                     sess.d_col_wrench_accum.data(),
                                     ncol * 2u * sizeof(float4),
                                     cudaMemcpyDeviceToHost,
                                     st),
                     "ReadColWrenches",
                     r_error) &&
          check_cuda(cudaStreamSynchronize(st), "SyncColWrenches", r_error))
      {
        const float inv_frame_dt = 1.0f / std::max(total_dt, 1e-6f);
        for (size_t ci = 0; ci < ncol; ++ci) {
          const int32_t rbd_id = colliders.collider_rbd_ids[ci];
          if (rbd_id < 0) {
            continue;
          }
          const float4 jf = h_accum[ci * 2u + 0u];
          const float4 tf = h_accum[ci * 2u + 1u];
          const int32_t cnt = int32_t(jf.w + 0.5f);
          if (cnt <= 0 || !std::isfinite(jf.x) || !std::isfinite(jf.y) || !std::isfinite(jf.z) ||
              !std::isfinite(tf.x) || !std::isfinite(tf.y) || !std::isfinite(tf.z))
          {
            continue;
          }
          coupling::CouplingBodyWrench w{};
          w.collider_id = rbd_id;
          w.contact_count = cnt;
          w.com = colliders.collider_coms[ci];
          w.force = {jf.x * inv_frame_dt, jf.y * inv_frame_dt, jf.z * inv_frame_dt};
          w.torque = {tf.x * inv_frame_dt, tf.y * inv_frame_dt, tf.z * inv_frame_dt};
          coupling_out->rbd_wrenches.push_back(w);
        }
      }
    }

    auto read_deposit_buckets = [&](GrowBuffer<float4> &d_pw,
                                    GrowBuffer<float4> &d_ir,
                                    const float radius,
                                    std::vector<coupling::CouplingMomentumDeposit> &dst) {
      std::vector<float4> h_pw(MPM_DEPOSIT_BUCKETS);
      std::vector<float4> h_ir(MPM_DEPOSIT_BUCKETS);
      if (check_cuda(cudaMemcpyAsync(h_pw.data(),
                                     d_pw.data(),
                                     MPM_DEPOSIT_BUCKETS * sizeof(float4),
                                     cudaMemcpyDeviceToHost,
                                     st),
                     "ReadDepPos",
                     r_error) &&
          check_cuda(cudaMemcpyAsync(h_ir.data(),
                                     d_ir.data(),
                                     MPM_DEPOSIT_BUCKETS * sizeof(float4),
                                     cudaMemcpyDeviceToHost,
                                     st),
                     "ReadDepImp",
                     r_error) &&
          check_cuda(cudaStreamSynchronize(st), "SyncDeposits", r_error))
      {
        for (int b = 0; b < MPM_DEPOSIT_BUCKETS; ++b) {
          const float w = h_pw[b].w;
          if (w > 1e-12f && std::isfinite(w) && std::isfinite(h_ir[b].x) &&
              std::isfinite(h_ir[b].y) && std::isfinite(h_ir[b].z))
          {
            coupling::CouplingMomentumDeposit dep{};
            dep.pos = {h_pw[b].x / w, h_pw[b].y / w, h_pw[b].z / w};
            dep.impulse = {h_ir[b].x, h_ir[b].y, h_ir[b].z};
            dep.radius = radius;
            dst.push_back(dep);
          }
        }
      }
    };

    if (dev_flip.valid && coupling_in != nullptr && coupling_in->want_fluid_deposits) {
      read_deposit_buckets(sess.d_flip_bucket_pos_w,
                           sess.d_flip_bucket_imp_r,
                           std::max(dev_flip.dx, config.dx),
                           coupling_out->fluid_deposits);
    }
    if (dev_pyro.valid && coupling_in != nullptr && coupling_in->want_pyro_deposits) {
      read_deposit_buckets(sess.d_pyro_bucket_pos_w,
                           sess.d_pyro_bucket_imp_r,
                           std::max(dev_pyro.dx, config.dx),
                           coupling_out->pyro_deposits);
    }
  }

  /* 9. Optional active bricks export. */
  std::vector<MpmCudaActiveBrickBounds> local_bricks;
  if ((config.export_active_bricks || r_active_bricks != nullptr) && last_active_blocks > 0u) {
    if (sess.d_active_bricks.ensure(last_active_blocks)) {
      k_extract_active_bricks<<<grid_blocks(int(last_active_blocks), 256), 256, 0, st>>>(
          last_active_blocks,
          sp.grid_origin,
          sp.brick_origin,
          sp.dx,
          sess.blk_keys.data(),
          sess.blk_state.data(),
          sess.d_active_bricks.data());
      local_bricks.resize(last_active_blocks);
      cudaMemcpyAsync(local_bricks.data(),
                      sess.d_active_bricks.data(),
                      last_active_blocks * sizeof(MpmCudaActiveBrickBounds),
                      cudaMemcpyDeviceToHost,
                      st);
      cudaStreamSynchronize(st);
      if (r_active_bricks != nullptr) {
        *r_active_bricks = local_bricks;
      }
    }
  }

  sess.sim_frame = int32_t(std::lround(config.sim_frame));
  sess.version = mgr.next_version.fetch_add(1);

  /* 9. Finalize immutable resident handle backed by recycled snapshot slot (0 cudaMallocs!). */
  std::shared_ptr<MpmCudaResidentHandle> mutable_handle =
      std::const_pointer_cast<MpmCudaResidentHandle>(build_resident_handle_from_slot(
          sess, config, std::move(snap_slot), local_bricks.empty() ? nullptr : &local_bricks));
  if (!mutable_handle) {
    return false;
  }

  /* 10. Optional CPU PointCloud export (skipped for zero-readback GPU viewport mode). */
  if (config.export_cpu_pointcloud) {
    if (!mpm_cuda_resident_materialize_particles(*mutable_handle,
                                                 config.export_velocity,
                                                 config.export_material_id,
                                                 config.export_volume_ratio,
                                                 config.export_plastic_strain,
                                                 -1,
                                                 io_particles,
                                                 r_error,
                                                 config.export_internal_state))
    {
      return false;
    }
    /* Release the VRAM snapshot immediately once CPU PointCloud is materialized so Simulation
     * Zone frame caches do not accumulate hundreds of MB of VRAM per frame; handle->meta.version
     * remains valid for zero-upload next-frame cache_hit on the persistent GPU session. */
    std::unique_ptr<SnapshotSlotBuffers> detached;
    {
      std::lock_guard<std::mutex> hlk(mutable_handle->state_mutex);
      detached = mutable_handle->detach_backing_locked();
    }
    if (detached) {
      mgr.release_snapshot_slot(std::move(detached));
    }
  }
  else {
    io_particles.next_id = sess.next_id;
    io_particles.sim_frame = sess.sim_frame;
    io_particles.initialized = true;
    mgr.register_resident_handle(mutable_handle);
    mgr.trim_resident_snapshots(mutable_handle->uid, 3u);
  }
  stats.resident_handle = std::move(mutable_handle);

  stats.particle_count = sess.particle_count;
  stats.solid_particle_count = sess.solid_count;
  stats.active_bricks = int32_t(last_active_blocks);
  stats.awake_bricks = int32_t(last_awake);
  stats.cushion_bricks = int32_t(last_cushion);
  stats.asleep_bricks = int32_t(last_asleep);
  stats.particles_killed = int32_t(total_killed);
  stats.max_speed = frame_max_speed;
  stats.gpu_total_ms = elapsed_ms(t_total);

  if (std::getenv("MPM_PROFILE") != nullptr) {
    std::fprintf(stderr,
                 "[MPM_PROF] n=%d sub=%d topo=%d bricks=%d graph=%d | col=%.2fms "
                 "total=%.2fms\n",
                 stats.particle_count,
                 stats.internal_substeps,
                 sp.topo_stride,
                 stats.active_bricks,
                 (sess.cycle_graph_exec != nullptr) ? 1 : 0,
                 double(stats.collider_ms),
                 double(stats.gpu_total_ms));
  }

  if (r_stats != nullptr) {
    *r_stats = std::move(stats);
  }
  return true;
}

MpmCudaResidentHandleMeta mpm_cuda_resident_get_meta(const MpmCudaResidentHandle &handle)
{
  return handle.meta;
}

bool mpm_cuda_resident_materialize_particles(const MpmCudaResidentHandle &handle,
                                             bool want_velocity,
                                             bool want_material_id,
                                             bool want_volume_ratio,
                                             bool want_plastic_strain,
                                             int32_t material_id_filter,
                                             MpmCudaParticlesIO &r_particles,
                                             std::string &r_error,
                                             bool want_internal_state)
{
  std::lock_guard<std::mutex> hlk(handle.state_mutex);
  const int32_t n = handle.meta.particle_count;
  const int32_t n_solid = handle.meta.solid_particle_count;
  r_particles.positions.clear();
  r_particles.velocities.clear();
  r_particles.ids.clear();
  r_particles.material_ids.clear();
  r_particles.radii.clear();
  r_particles.masses.clear();
  r_particles.volume_ratios.clear();
  r_particles.plastic_strains.clear();
  r_particles.flags.clear();
  r_particles.sleep_counters.clear();
  r_particles.apic_c.clear();
  r_particles.def_F.clear();
  r_particles.stress_sym6.clear();
  r_particles.solid_slots.clear();
  r_particles.next_id = handle.meta.next_id;
  r_particles.sim_frame = handle.meta.sim_frame;
  r_particles.initialized = true;

  if (n <= 0 || handle.d_pos_mass == nullptr) {
    return true;
  }

  std::vector<float4> h_pm(n);
  std::vector<float4> h_r2(n);
  std::vector<int64_t> h_ids(n);
  std::vector<uint8_t> h_flags(n);
  std::vector<uint8_t> h_sleep(n);
  std::vector<int32_t> h_mat;
  std::vector<float4> h_vv;
  std::vector<float4> h_r0;
  std::vector<float4> h_r1;
  std::vector<float> h_def_F[9];
  std::vector<float> h_stress[6];

  if (!check_cuda(cudaMemcpy(h_pm.data(), handle.d_pos_mass, n * sizeof(float4), cudaMemcpyDeviceToHost), "MatPos", r_error) ||
      !check_cuda(cudaMemcpy(h_r2.data(), handle.d_apic_r2, n * sizeof(float4), cudaMemcpyDeviceToHost), "MatRad", r_error) ||
      !check_cuda(cudaMemcpy(h_ids.data(), handle.d_ids, n * sizeof(int64_t), cudaMemcpyDeviceToHost), "MatIds", r_error) ||
      !check_cuda(cudaMemcpy(h_flags.data(), handle.d_flags, n * sizeof(uint8_t), cudaMemcpyDeviceToHost), "MatFlags", r_error) ||
      !check_cuda(cudaMemcpy(h_sleep.data(), handle.d_sleep_counters, n * sizeof(uint8_t), cudaMemcpyDeviceToHost), "MatSleep", r_error))
  {
    return false;
  }

  const bool need_mat = want_material_id || (material_id_filter >= 0);
  if (need_mat && handle.d_mat_ids != nullptr) {
    h_mat.resize(n);
    if (!check_cuda(cudaMemcpy(h_mat.data(), handle.d_mat_ids, n * sizeof(int32_t), cudaMemcpyDeviceToHost), "MatMatId", r_error)) {
      return false;
    }
  }
  if ((want_velocity || want_volume_ratio) && handle.d_vel_vol != nullptr) {
    h_vv.resize(n);
    if (!check_cuda(cudaMemcpy(h_vv.data(), handle.d_vel_vol, n * sizeof(float4), cudaMemcpyDeviceToHost), "MatVelVol", r_error)) {
      return false;
    }
  }
  if ((want_plastic_strain || want_internal_state) && handle.d_apic_r1 != nullptr) {
    h_r1.resize(n);
    if (!check_cuda(cudaMemcpy(h_r1.data(), handle.d_apic_r1, n * sizeof(float4), cudaMemcpyDeviceToHost), "MatPStrain", r_error)) {
      return false;
    }
  }
  if (want_internal_state && handle.d_apic_r0 != nullptr) {
    h_r0.resize(n);
    if (!check_cuda(cudaMemcpy(h_r0.data(), handle.d_apic_r0, n * sizeof(float4), cudaMemcpyDeviceToHost), "MatApic0", r_error)) {
      return false;
    }
    if (n_solid > 0 && handle.d_def_F[0] != nullptr && handle.d_stress[0] != nullptr) {
      for (int k = 0; k < 9; ++k) {
        h_def_F[k].resize(size_t(n_solid));
        if (!check_cuda(cudaMemcpy(h_def_F[k].data(),
                                   handle.d_def_F[k],
                                   size_t(n_solid) * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "MatDefF",
                        r_error))
        {
          return false;
        }
      }
      for (int k = 0; k < 6; ++k) {
        h_stress[k].resize(size_t(n_solid));
        if (!check_cuda(cudaMemcpy(h_stress[k].data(),
                                   handle.d_stress[k],
                                   size_t(n_solid) * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "MatStress",
                        r_error))
        {
          return false;
        }
      }
    }
  }

  r_particles.positions.reserve(n);
  r_particles.ids.reserve(n);
  r_particles.radii.reserve(n);
  r_particles.masses.reserve(n);
  r_particles.flags.reserve(n);
  r_particles.sleep_counters.reserve(n);
  if (want_velocity) r_particles.velocities.reserve(n);
  if (want_material_id) r_particles.material_ids.reserve(n);
  if (want_volume_ratio) r_particles.volume_ratios.reserve(n);
  if (want_plastic_strain) r_particles.plastic_strains.reserve(n);
  if (want_internal_state) {
    r_particles.apic_c.reserve(n);
    r_particles.solid_slots.reserve(n);
    if (n_solid > 0) {
      r_particles.def_F.reserve(n_solid);
      r_particles.stress_sym6.reserve(n_solid);
    }
  }

  for (int32_t i = 0; i < n; ++i) {
    if (h_flags[i] & MPM_CUDA_PFLAG_DEAD) {
      continue;
    }
    if (material_id_filter >= 0 && !h_mat.empty() && h_mat[i] != material_id_filter) {
      continue;
    }
    r_particles.positions.push_back({h_pm[i].x, h_pm[i].y, h_pm[i].z});
    r_particles.masses.push_back(h_pm[i].w);
    r_particles.radii.push_back(h_r2[i].w);
    r_particles.ids.push_back(h_ids[i]);
    r_particles.flags.push_back(h_flags[i]);
    r_particles.sleep_counters.push_back(h_sleep[i]);
    if (want_velocity && !h_vv.empty()) {
      r_particles.velocities.push_back({h_vv[i].x, h_vv[i].y, h_vv[i].z});
    }
    if (want_material_id && !h_mat.empty()) {
      r_particles.material_ids.push_back(h_mat[i]);
    }
    if (want_volume_ratio && !h_vv.empty()) {
      r_particles.volume_ratios.push_back(h_vv[i].w);
    }
    if (want_plastic_strain && !h_r1.empty()) {
      r_particles.plastic_strains.push_back(h_r1[i].w);
    }
    if (want_internal_state && !h_r0.empty() && !h_r1.empty()) {
      MpmCudaMat3 C{};
      C.m[0] = h_r0[i].x; C.m[1] = h_r0[i].y; C.m[2] = h_r0[i].z;
      C.m[3] = h_r1[i].x; C.m[4] = h_r1[i].y; C.m[5] = h_r1[i].z;
      C.m[6] = h_r2[i].x; C.m[7] = h_r2[i].y; C.m[8] = h_r2[i].z;
      r_particles.apic_c.push_back(C);

      uint32_t old_slot = 0xFFFFFFFFu;
      std::memcpy(&old_slot, &h_r0[i].w, sizeof(uint32_t));
      if (old_slot != 0xFFFFFFFFu && int32_t(old_slot) < n_solid && !h_def_F[0].empty()) {
        const int32_t dst_slot = int32_t(r_particles.def_F.size());
        MpmCudaMat3 F{};
        for (int k = 0; k < 9; ++k) {
          F.m[k] = h_def_F[k][old_slot];
        }
        MpmCudaSymMat3 S{};
        S.xx = h_stress[0][old_slot];
        S.yy = h_stress[1][old_slot];
        S.zz = h_stress[2][old_slot];
        S.xy = h_stress[3][old_slot];
        S.xz = h_stress[4][old_slot];
        S.yz = h_stress[5][old_slot];
        r_particles.def_F.push_back(F);
        r_particles.stress_sym6.push_back(S);
        r_particles.solid_slots.push_back(dst_slot);
      }
      else {
        r_particles.solid_slots.push_back(-1);
      }
    }
  }
  return true;
}

bool mpm_cuda_resident_materialize_active_bricks(const MpmCudaResidentHandle &handle,
                                                 std::vector<MpmCudaActiveBrickBounds> &r_bricks,
                                                 std::string & /*r_error*/)
{
  r_bricks = handle.cached_active_bricks;
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Zero-Readback CUDA -> Vulkan / OpenGL / CPU Viewport Interop
 * \{ */

void *mpm_cuda_viewport_vk_map_color(uint64_t handle,
                                     uint64_t bytes,
                                     const unsigned char *uuid,
                                     int w,
                                     int h,
                                     int bits,
                                     uint64_t timeline_handle)
{
#ifdef _WIN32
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
      std::memcmp(uuid, prop.uuid.bytes, 16) != 0)
  {
    cudaGetLastError();
    return nullptr;
  }
  auto img = std::make_unique<SharedMpmVkColor>();
  img->bits = bits;

  cudaExternalSemaphoreHandleDesc sem{};
  sem.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
  sem.handle.win32.handle = reinterpret_cast<void *>(timeline_handle);
  if (cudaImportExternalSemaphore(&img->external_timeline, &sem) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }

  cudaExternalMemoryHandleDesc desc{};
  desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
  desc.handle.win32.handle = reinterpret_cast<void *>(handle);
  desc.size = bytes;
  desc.flags = cudaExternalMemoryDedicated;
  if (cudaImportExternalMemory(&img->memory, &desc) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }

  cudaExternalMemoryMipmappedArrayDesc layout{};
  layout.formatDesc = cudaCreateChannelDesc(bits, bits, bits, bits, cudaChannelFormatKindFloat);
  layout.extent = make_cudaExtent(w, h, 0);
  layout.numLevels = 1;
  layout.flags = cudaArraySurfaceLoadStore | cudaArrayColorAttachment;
  if (cudaExternalMemoryGetMappedMipmappedArray(&img->mip, img->memory, &layout) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }

  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  if (cudaGetMipmappedArrayLevel(&res.res.array.array, img->mip, 0) != cudaSuccess ||
      cudaCreateSurfaceObject(&img->surface, &res) != cudaSuccess)
  {
    cudaGetLastError();
    return nullptr;
  }
  return img.release();
#else
  (void)handle;
  (void)bytes;
  (void)uuid;
  (void)w;
  (void)h;
  (void)bits;
  (void)timeline_handle;
  return nullptr;
#endif
}

void mpm_cuda_viewport_vk_unmap_color(void *mapped)
{
  delete static_cast<SharedMpmVkColor *>(mapped);
}

void *mpm_cuda_viewport_vk_map_depth(
    uint64_t handle, uint64_t bytes, const unsigned char *uuid, int w, int h)
{
#ifdef _WIN32
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
      std::memcmp(uuid, prop.uuid.bytes, 16) != 0)
  {
    cudaGetLastError();
    return nullptr;
  }
  auto dep = std::make_unique<SharedMpmVkDepth>();
  cudaExternalMemoryHandleDesc desc{};
  desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
  desc.handle.win32.handle = reinterpret_cast<void *>(handle);
  desc.size = bytes;
  desc.flags = cudaExternalMemoryDedicated;
  if (cudaImportExternalMemory(&dep->memory, &desc) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  cudaExternalMemoryMipmappedArrayDesc layout{};
  layout.formatDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  layout.extent = make_cudaExtent(w, h, 0);
  layout.numLevels = 1;
  layout.flags = cudaArraySurfaceLoadStore | cudaArrayColorAttachment;
  if (cudaExternalMemoryGetMappedMipmappedArray(&dep->mip, dep->memory, &layout) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  if (cudaGetMipmappedArrayLevel(&res.res.array.array, dep->mip, 0) != cudaSuccess ||
      cudaCreateSurfaceObject(&dep->surface, &res) != cudaSuccess)
  {
    cudaGetLastError();
    return nullptr;
  }
  return dep.release();
#else
  (void)handle;
  (void)bytes;
  (void)uuid;
  (void)w;
  (void)h;
  return nullptr;
#endif
}

void mpm_cuda_viewport_vk_unmap_depth(void *mapped)
{
  delete static_cast<SharedMpmVkDepth *>(mapped);
}

void *mpm_cuda_viewport_gl_map_image(uint32_t gl_tex_id, int bits, int is_depth)
{
  if (gl_tex_id == 0) {
    return nullptr;
  }
  auto img = std::make_unique<SharedMpmGlImage>();
  img->bits = bits;
  img->is_depth = is_depth;
  if (cudaGraphicsGLRegisterImage(
          &img->res, gl_tex_id, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore) !=
      cudaSuccess)
  {
    cudaGetLastError();
    return nullptr;
  }
  return img.release();
}

void mpm_cuda_viewport_gl_unmap_image(void *mapped)
{
  delete static_cast<SharedMpmGlImage *>(mapped);
}

bool mpm_cuda_viewport_draw_vk(const MpmCudaResidentHandle &handle,
                               const MpmCudaViewportCamera &cam,
                               void *cuda_color,
                               uint64_t wait_value,
                               void *cuda_depth)
{
  auto *col = static_cast<SharedMpmVkColor *>(cuda_color);
  auto *dep = static_cast<SharedMpmVkDepth *>(cuda_depth);
  if (col == nullptr || col->surface == 0 || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  MpmViewportScratch &sc = get_mpm_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, false)) {
    return false;
  }
  if (col->external_timeline != nullptr && wait_value > 0) {
    cudaExternalSemaphoreWaitParams wp{};
    wp.params.fence.value = wait_value;
    if (cudaWaitExternalSemaphoresAsync(&col->external_timeline, &wp, 1, sc.stream) != cudaSuccess)
    {
      cudaGetLastError();
      return false;
    }
  }
  const bool ok = launch_mpm_viewport_kernels(
      sc, handle, cam, col->surface, col->bits, dep ? dep->surface : 0, nullptr);
  if (!ok) {
    cudaGetLastError();
    return false;
  }
  if (col->external_timeline != nullptr && wait_value > 0) {
    cudaExternalSemaphoreSignalParams sp{};
    sp.params.fence.value = wait_value + 1;
    if (cudaSignalExternalSemaphoresAsync(&col->external_timeline, &sp, 1, sc.stream) !=
        cudaSuccess)
    {
      cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool mpm_cuda_viewport_draw_gl(const MpmCudaResidentHandle &handle,
                               const MpmCudaViewportCamera &cam,
                               void *gl_color,
                               void *gl_depth)
{
  auto *col = static_cast<SharedMpmGlImage *>(gl_color);
  auto *dep = static_cast<SharedMpmGlImage *>(gl_depth);
  if (col == nullptr || col->res == nullptr || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  MpmViewportScratch &sc = get_mpm_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, false)) {
    return false;
  }

  cudaGraphicsResource_t res_arr[2] = {col->res, (dep && dep->res) ? dep->res : nullptr};
  const int res_cnt = (dep && dep->res) ? 2 : 1;
  if (cudaGraphicsMapResources(res_cnt, res_arr, sc.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }

  cudaSurfaceObject_t surf_col = 0;
  cudaSurfaceObject_t surf_dep = 0;
  bool ok = false;
  cudaArray_t col_arr = nullptr;
  if (cudaGraphicsSubResourceGetMappedArray(&col_arr, col->res, 0, 0) == cudaSuccess) {
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = col_arr;
    if (cudaCreateSurfaceObject(&surf_col, &rd) == cudaSuccess) {
      if (res_cnt == 2) {
        cudaArray_t dep_arr = nullptr;
        if (cudaGraphicsSubResourceGetMappedArray(&dep_arr, dep->res, 0, 0) == cudaSuccess) {
          cudaResourceDesc dd{};
          dd.resType = cudaResourceTypeArray;
          dd.res.array.array = dep_arr;
          cudaCreateSurfaceObject(&surf_dep, &dd);
        }
      }
      ok = launch_mpm_viewport_kernels(sc, handle, cam, surf_col, col->bits, surf_dep, nullptr);
    }
  }
  cudaStreamSynchronize(sc.stream);
  if (surf_dep != 0) cudaDestroySurfaceObject(surf_dep);
  if (surf_col != 0) cudaDestroySurfaceObject(surf_col);
  cudaGraphicsUnmapResources(res_cnt, res_arr, sc.stream);
  if (!ok) {
    cudaGetLastError();
  }
  return ok;
}

bool mpm_cuda_viewport_draw_cpu(const MpmCudaResidentHandle &handle,
                                const MpmCudaViewportCamera &cam,
                                float *out_rgba)
{
  if (out_rgba == nullptr || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  MpmViewportScratch &sc = get_mpm_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, true)) {
    return false;
  }
  if (!launch_mpm_viewport_kernels(sc, handle, cam, 0, 32, 0, sc.d_cpu_rgba.data())) {
    cudaGetLastError();
    return false;
  }
  const size_t bytes = size_t(cam.w) * size_t(cam.h) * sizeof(float4);
  if (cudaMemcpyAsync(out_rgba, sc.d_cpu_rgba.data(), bytes, cudaMemcpyDeviceToHost, sc.stream) !=
          cudaSuccess ||
      cudaStreamSynchronize(sc.stream) != cudaSuccess)
  {
    cudaGetLastError();
    return false;
  }
  return true;
}

/** \} */

}  // namespace blender::geometry::cuda
