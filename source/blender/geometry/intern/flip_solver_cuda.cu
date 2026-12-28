/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * 100% Feature-Parity Houdini-aligned CUDA FLIP/APIC Liquid Solver Backend.
 *
 * Implements VRAM-resident 8x8x8 sparse tile management, dynamic geometric
 * DevicePool growth (no fixed particle cap), spatial-hash separation,
 * Narrow-Band SDF + FIM Eikonal reinit, GPU BVH + VDB multi-collider
 * rasterization & swept contact, Quadratic B-Spline / Trilinear MAC APIC &
 * FLIP/PIC transfer, curvature surface tension, Stick/Slip, coupled full-tensor
 * variational viscosity PCG, Batty cut-cell GFM pressure projection with
 * 4-level Tile Galerkin MG-PCG, wavefront extrapolation, single-pass dynamic
 * reseeding/sourcing/sinks, droplets, dual-velocity RK3 streamline advection,
 * and MacCormack Narrow-Band Eulerian advection.
 *
 * Standalone `nvcc.exe` compatible: zero Blender (`BLI_*`/`BKE_*`/`DNA_*`)
 * headers.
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
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include "fluid_brick_pool.cuh"
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flip_cuda.hh"
#include "flip_solver_cuda_kernels.cuh"

namespace blender::geometry::cuda {

using namespace detail;

namespace {

/* -------------------------------------------------------------------- */
/** \name CUDA Error Checking, Timing & Dynamic Geometric DevicePool
 * \{ */

static bool check_cuda(const cudaError_t err, const char *ctx, std::string &r_error)
{
  if (err == cudaSuccess) {
    return true;
  }
  r_error = std::string("FLIP CUDA error in ") + ctx + ": " + cudaGetErrorString(err);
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

static int grid_blocks(const int count, const int block_size = 256)
{
  return (count + block_size - 1) / block_size;
}

using Clock = std::chrono::steady_clock;

static double elapsed_ms(const Clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static bool flip_profile_sync_enabled()
{
  static const bool enabled = (std::getenv("BLENDER_FLIP_PROFILE_SYNC") != nullptr);
  return enabled;
}

static bool flip_profile_detail_enabled()
{
  static const bool enabled = (std::getenv("BLENDER_FLIP_PROFILE_DETAIL") != nullptr);
  return enabled;
}

static bool flip_adaptive_p2g_enabled()
{
  static const bool enabled = (std::getenv("BLENDER_FLIP_DISABLE_ADAPTIVE_P2G") == nullptr);
  return enabled;
}

static bool flip_smem_p2g_enabled()
{
  static const bool enabled = (std::getenv("BLENDER_FLIP_DISABLE_SMEM_P2G") == nullptr);
  return enabled;
}

static bool flip_smem_g2p_enabled()
{
  static const bool enabled = (std::getenv("BLENDER_FLIP_DISABLE_SMEM_G2P") == nullptr);
  return enabled;
}

static double elapsed_ms_sync(const Clock::time_point t0, const cudaStream_t stream)
{
  if ((flip_profile_sync_enabled() || flip_profile_detail_enabled()) && stream != nullptr) {
    cudaStreamSynchronize(stream);
  }
  return elapsed_ms(t0);
}

static double elapsed_ms_detail(const Clock::time_point t0, const cudaStream_t stream)
{
  if (flip_profile_detail_enabled() && stream != nullptr) {
    cudaStreamSynchronize(stream);
    return elapsed_ms(t0);
  }
  return 0.0;
}

struct PinnedSolverScalars {
  DevicePcgControl pcg_ctrl{};
  DeviceFrameStatsAccum accum{};
  DeviceFrameControlBlock frame_ctrl{};
  int32_t int_slots[16] = {};
  float float_slots[8] = {};
  double double_slots[4] = {};
};

struct FlipCudaDetailStats {
  double bin_sort_ms = 0.0;
  double bin_chunks_ms = 0.0;
  double col_ms = 0.0;
  double p2g_scatter_ms = 0.0;
  double p2g_norm_ms = 0.0;
  double p2g_extrap_ms = 0.0;
  double cutcell_ms = 0.0;
  double stick_ms = 0.0;
  double pres_wall_ms = 0.0;
  double g2p_drop_ms = 0.0;
  double d2h_ms = 0.0;
  double out_sig_ms = 0.0;
  int pres_wpasses = 0;
  int pres_wall_triggers = 0;
  int p2g_scatter_launches = 0;
};

static void evict_resident_snapshots_for_oom();

/** Thread-safe GPU memory pool reusing size-bucketed allocations across substeps and frames. */
class DevicePool {
  struct Entry {
    void *ptr = nullptr;
    size_t bytes = 0;
  };
  std::mutex mutex_;
  std::vector<Entry> entries_;
  size_t cached_bytes_ = 0;
  size_t max_cached_bytes_ = size_t(256) << 20;
  std::once_flag cap_once_;

  void init_cap_once()
  {
    std::call_once(cap_once_, [&]() {
      size_t free_b = 0;
      size_t total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        if (total_b <= (size_t(8) << 30)) {
          max_cached_bytes_ = size_t(256) << 20;
        }
        else if (total_b <= (size_t(12) << 30)) {
          max_cached_bytes_ = size_t(512) << 20;
        }
        else {
          max_cached_bytes_ = size_t(1024) << 20;
        }
      }
      else {
        cudaGetLastError();
      }
    });
  }

  static size_t bucket_size(const size_t bytes)
  {
    if (bytes <= 256u) {
      return 256u;
    }
    if (bytes < (size_t(64) << 10)) {
      size_t p = 256u;
      while (p < bytes) {
        p <<= 1;
      }
      return p;
    }
    if (bytes < (size_t(1) << 20)) {
      constexpr size_t kStep = size_t(16) << 10;
      return (bytes + kStep - 1u) & ~(kStep - 1u);
    }
    if (bytes < (size_t(8) << 20)) {
      constexpr size_t kStep = size_t(256) << 10;
      return (bytes + kStep - 1u) & ~(kStep - 1u);
    }
    /* 2 MiB bucketing guarantees high snapshot/particle reuse across frames even when
     * reseeding changes particle counts by +/-100k, avoiding WDDM cudaMalloc churn. */
    constexpr size_t kStep = size_t(2) << 20;
    return (bytes + kStep - 1u) & ~(kStep - 1u);
  }

 public:
  static DevicePool &get()
  {
    /* Intentionally leaked so CUDA runtime teardown at process exit never races destructors. */
    static DevicePool *instance = new DevicePool();
    return *instance;
  }

  void *acquire(const size_t bytes)
  {
    init_cap_once();
    const size_t alloc_bytes = bucket_size(bytes);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].bytes == alloc_bytes) {
          void *ptr = entries_[i].ptr;
          cached_bytes_ -= alloc_bytes;
          entries_[i] = entries_.back();
          entries_.pop_back();
          return ptr;
        }
      }
    }
    void *ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
      cudaGetLastError();
      this->clear();
      fluid_pages::trim(0);
      evict_resident_snapshots_for_oom();
      this->clear();
      fluid_pages::trim(0);
      if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
        return nullptr;
      }
    }
    return ptr;
  }

  void release(void *ptr, const size_t bytes)
  {
    if (ptr == nullptr) {
      return;
    }
    init_cap_once();
    const size_t alloc_bytes = bucket_size(bytes);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cached_bytes_ + alloc_bytes <= max_cached_bytes_) {
        entries_.push_back({ptr, alloc_bytes});
        cached_bytes_ += alloc_bytes;
        return;
      }
    }
    cudaFree(ptr);
  }

  void trim_to(const size_t max_bytes)
  {
    std::vector<void *> to_free;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      while (cached_bytes_ > max_bytes && !entries_.empty()) {
        Entry e = entries_.back();
        entries_.pop_back();
        cached_bytes_ -= e.bytes;
        to_free.push_back(e.ptr);
      }
    }
    for (void *p : to_free) {
      cudaFree(p);
    }
  }

  void clear()
  {
    trim_to(0);
  }
};

static thread_local fluid_pages::Batch *grid_batch = nullptr;
struct GridScope {
  fluid_pages::Batch batch;
  fluid_pages::Batch *previous;
  GridScope(cudaStream_t stream,int n):batch(stream,"flip",n), previous(grid_batch) {
    grid_batch = &batch;
  }
  ~GridScope() { grid_batch=previous; }
};
template<typename T> class GrowBuffer {
  bool pooled_ = false;
  T *ptr_ = nullptr;
  size_t cap_ = 0;
  size_t bytes_ = 0;

 public:
  GrowBuffer() = default;
  GrowBuffer(const GrowBuffer &) = delete;
  GrowBuffer &operator=(const GrowBuffer &) = delete;
  GrowBuffer(GrowBuffer &&o) noexcept : pooled_(o.pooled_), ptr_(o.ptr_), cap_(o.cap_), bytes_(o.bytes_)
  {
    o.ptr_ = nullptr;
    o.cap_ = 0;
    o.bytes_ = 0;
  }
  GrowBuffer &operator=(GrowBuffer &&o) noexcept
  {
    if (this != &o) {
      this->reset();
      ptr_ = o.ptr_;
      cap_ = o.cap_;
      bytes_ = o.bytes_;
      pooled_ = o.pooled_;
      o.ptr_ = nullptr;
      o.cap_ = 0;
      o.bytes_ = 0;
    }
    return *this;
  }
  ~GrowBuffer()
  {
    this->reset();
  }

  void reset()
  {
    if (ptr_ != nullptr) {
      if (pooled_) {
        cudaFreeAsync(ptr_,grid_batch ? grid_batch->stream : nullptr);
        pooled_=false;
      }
      else DevicePool::get().release(ptr_, bytes_);
      ptr_ = nullptr;
      cap_ = 0;
      bytes_ = 0;
    }
  }

  bool ensure(const size_t count)
  {
    const size_t req = std::max<size_t>(count, 1);
    if (grid_batch && grid_batch->pool && req >= size_t(grid_batch->tiles)) {
      /* Reuse pooled grid buffer with 1.25x geometric headroom & 2x hysteresis shrink
       * to prevent per-frame WDDM page-table thrashing on 1-tile topology deltas. */
      if (ptr_ && pooled_ && req <= cap_ && cap_ <= req * 2 + 4096) {
        return true;
      }
      const size_t alloc_req = req + (req >> 2) + 4096;
      const size_t aligned_bytes = ((alloc_req * sizeof(T)) + 4095u) & ~size_t(4095u);
      this->reset();
      if (cudaMallocFromPoolAsync(
              (void **)&ptr_, aligned_bytes, grid_batch->pool, grid_batch->stream) != cudaSuccess)
      {
        ptr_ = nullptr;
        return false;
      }
      bytes_ = aligned_bytes;
      cap_ = aligned_bytes / sizeof(T);
      pooled_ = true;
      return true;
    }
    if (req <= cap_ && ptr_ != nullptr) {
      return true;
    }
    size_t next_cap = std::max<size_t>(cap_, 1024);
    while (next_cap < req) {
      next_cap = next_cap + (next_cap >> 1) + 512; /* 1.5x geometric growth. */
    }
    /* Round bytes to 4 KiB multiple for high DevicePool hit rate. */
    const size_t raw_bytes = next_cap * sizeof(T);
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~size_t(4095u);
    this->reset();
    ptr_ = static_cast<T *>(DevicePool::get().acquire(aligned_bytes));
    if (ptr_ == nullptr) {
      return false;
    }
    bytes_ = aligned_bytes;
    cap_ = aligned_bytes / sizeof(T);
    return true;
  }

  bool ensure_preserve(const size_t count, const size_t preserve_count, const cudaStream_t stream)
  {
    const size_t req = std::max<size_t>(count, 1);
    if (req <= cap_ && ptr_ != nullptr) {
      return true;
    }
    size_t next_cap = std::max<size_t>(cap_, 1024);
    while (next_cap < req) {
      next_cap = next_cap + (next_cap >> 1) + 512;
    }
    const size_t raw_bytes = next_cap * sizeof(T);
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~size_t(4095u);
    T *new_ptr = static_cast<T *>(DevicePool::get().acquire(aligned_bytes));
    if (new_ptr == nullptr) {
      return false;
    }
    if (ptr_ != nullptr && preserve_count > 0) {
      const size_t copy_n = std::min(preserve_count, cap_);
      if (copy_n > 0 &&
          cudaMemcpyAsync(new_ptr, ptr_, copy_n * sizeof(T), cudaMemcpyDeviceToDevice, stream) !=
              cudaSuccess)
      {
        DevicePool::get().release(new_ptr, aligned_bytes);
        return false;
      }
    }
    this->reset();
    ptr_ = new_ptr;
    bytes_ = aligned_bytes;
    cap_ = aligned_bytes / sizeof(T);
    return true;
  }

  bool ensure_zero(const size_t count)
  {
    const size_t req = std::max<size_t>(count, 1);
    if (req <= cap_ && ptr_ != nullptr && (!grid_batch || (pooled_ && cap_ <= req * 2 + 4096))) {
      return true;
    }
    if (!this->ensure(count)) {
      return false;
    }
    return cudaMemsetAsync(ptr_, 0, bytes_, grid_batch ? grid_batch->stream : nullptr) ==
           cudaSuccess;
  }

  bool zero(const size_t count, const cudaStream_t stream = nullptr)
  {
    if (!this->ensure(count)) {
      return false;
    }
    return cudaMemsetAsync(ptr_, 0, count * sizeof(T), stream) == cudaSuccess;
  }

  bool upload(const T *src, const size_t count, const cudaStream_t stream = nullptr)
  {
    if (!this->ensure(count)) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    return cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
  }

  bool upload_at(const T *src,
                 const size_t offset,
                 const size_t count,
                 const cudaStream_t stream = nullptr)
  {
    if (!this->ensure_preserve(offset + count, offset, stream)) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    return cudaMemcpyAsync(
               ptr_ + offset, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
  }

  bool download(T *dst, const size_t count, const cudaStream_t stream = nullptr) const
  {
    if (count == 0) {
      return true;
    }
    return cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream) ==
           cudaSuccess;
  }

  void swap(GrowBuffer<T> &other) noexcept
  {
    std::swap(ptr_, other.ptr_);
    std::swap(cap_, other.cap_);
    std::swap(bytes_, other.bytes_);
    std::swap(pooled_, other.pooled_);
  }

  T *data() const
  {
    return ptr_;
  }
  size_t capacity() const
  {
    return cap_;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Host BVH Builder & GPU Collider Upload / Substep Refit
 * \{ */

struct GpuMeshColliderState {
  bool enabled = false;
  bool animated = false;
  bool has_thin_tris = false;
  bool has_solid_tris = false;
  int num_verts = 0;
  int num_tris = 0;
  int num_nodes = 0;
  float default_thickness = 0.0f;
  float max_thin_thickness = 0.0f;
  float default_friction = 0.0f;
  float default_bounce = 0.0f;
  float default_stick = 0.0f;
  bool default_kill = false;
  float3 bounds_min = {0.0f, 0.0f, 0.0f};
  float3 bounds_max = {0.0f, 0.0f, 0.0f};
  float3 thin_bmin = {1.0e30f, 1.0e30f, 1.0e30f};
  float3 thin_bmax = {-1.0e30f, -1.0e30f, -1.0e30f};

  GrowBuffer<float3> prev_verts;
  GrowBuffer<float3> curr_verts;
  GrowBuffer<float3> interp_verts;
  GrowBuffer<float3> vert_vels;
  GrowBuffer<int3> tris;
  GrowBuffer<GpuBvhNode> nodes;
  GrowBuffer<int32_t> refit_flags;

  GrowBuffer<float> tri_friction;
  GrowBuffer<float> tri_bounce;
  GrowBuffer<float> tri_stick;
  GrowBuffer<float> tri_thickness;
  GrowBuffer<uint8_t> tri_kill;
  GrowBuffer<int32_t> tri_collider_id;

  bool has_tri_friction = false;
  bool has_tri_bounce = false;
  bool has_tri_stick = false;
  bool has_tri_thickness = false;
  bool has_tri_kill = false;
  bool has_tri_collider_id = false;
  uint64_t cached_topo_hash = 0ULL;

  void reset()
  {
    enabled = false;
    animated = false;
    has_thin_tris = false;
    has_solid_tris = false;
    max_thin_thickness = 0.0f;
    thin_bmin = {1.0e30f, 1.0e30f, 1.0e30f};
    thin_bmax = {-1.0e30f, -1.0e30f, -1.0e30f};
    num_verts = 0;
    num_tris = 0;
    num_nodes = 0;
    cached_topo_hash = 0ULL;
    prev_verts.reset();
    curr_verts.reset();
    interp_verts.reset();
    vert_vels.reset();
    tris.reset();
    nodes.reset();
    refit_flags.reset();
    tri_friction.reset();
    tri_bounce.reset();
    tri_stick.reset();
    tri_thickness.reset();
    tri_kill.reset();
    tri_collider_id.reset();
    has_tri_collider_id = false;
  }

  static uint64_t compute_tri_topo_hash(const int nv, const std::vector<FlipCudaInt3> &tris_in)
  {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(nv) << 32) ^ uint64_t(tris_in.size());
    const size_t nt = tris_in.size();
    const size_t step = (nt > 1024) ? (nt / 512) : 1;
    for (size_t i = 0; i < nt; i += step) {
      const FlipCudaInt3 &t = tris_in[i];
      uint64_t v = uint64_t(uint32_t(t.x)) ^ (uint64_t(uint32_t(t.y)) << 21) ^
                   (uint64_t(uint32_t(t.z)) << 42);
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    if (nt > 0) {
      const FlipCudaInt3 &t = tris_in.back();
      h ^= uint64_t(uint32_t(t.x)) ^ (uint64_t(uint32_t(t.y)) << 21) ^
           (uint64_t(uint32_t(t.z)) << 42);
    }
    return h ? h : 1ULL;
  }

  bool build_and_upload(const FlipCudaMeshColliderIO *io,
                        const cudaStream_t stream,
                        std::string &r_error)
  {
    const bool was_enabled = enabled;
    const int prev_num_verts = num_verts;
    const int prev_num_tris = num_tris;
    const int prev_num_nodes = num_nodes;
    const uint64_t prev_topo_hash = cached_topo_hash;

    enabled = false;
    if (io == nullptr || !io->enabled || io->triangles.empty() || io->current_positions.empty()) {
      cached_topo_hash = 0ULL;
      return true;
    }
    num_verts = int(io->current_positions.size());
    num_tris = int(io->triangles.size());
    animated = io->animated && (io->previous_positions.size() == io->current_positions.size());
    default_thickness = io->default_thickness;
    default_friction = io->default_friction;
    default_bounce = io->default_bounce;
    default_stick = io->default_stick;
    default_kill = io->default_kill;
    bounds_min = to_f3(io->bounds_min);
    bounds_max = to_f3(io->bounds_max);

    const uint64_t cur_topo_hash = compute_tri_topo_hash(num_verts, io->triangles);
    const bool can_gpu_refit_only =
        animated && was_enabled && (num_verts == prev_num_verts) && (num_tris == prev_num_tris) &&
        (prev_num_nodes > 0) && (cur_topo_hash == prev_topo_hash) && (nodes.data() != nullptr);

    if (can_gpu_refit_only) {
      num_nodes = prev_num_nodes;
      if (!curr_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                             num_verts,
                             stream) ||
          !interp_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                               num_verts,
                               stream) ||
          !prev_verts.upload(reinterpret_cast<const float3 *>(io->previous_positions.data()),
                             num_verts,
                             stream))
      {
        r_error = "FLIP CUDA: failed uploading animated collider vertices for GPU BVH refit";
        return false;
      }
    }
    else {
      /* Build balanced top-down median-split binary BVH on host once when topology changes. */
      std::vector<float3> ref_verts(num_verts);
      for (int i = 0; i < num_verts; ++i) {
        const float3 c = to_f3(io->current_positions[i]);
        if (animated) {
          const float3 p = to_f3(io->previous_positions[i]);
          ref_verts[i] = vmul(vadd(p, c), 0.5f);
        }
        else {
          ref_verts[i] = c;
        }
      }

      std::vector<float3> tri_bmin(num_tris), tri_bmax(num_tris), tri_cent(num_tris);
      for (int t = 0; t < num_tris; ++t) {
        const FlipCudaInt3 tri = io->triangles[t];
        const float3 a = ref_verts[tri.x];
        const float3 b = ref_verts[tri.y];
        const float3 c = ref_verts[tri.z];
        tri_bmin[t] = make_float3(fminf(fminf(a.x, b.x), c.x),
                                  fminf(fminf(a.y, b.y), c.y),
                                  fminf(fminf(a.z, b.z), c.z));
        tri_bmax[t] = make_float3(fmaxf(fmaxf(a.x, b.x), c.x),
                                  fmaxf(fmaxf(a.y, b.y), c.y),
                                  fmaxf(fmaxf(a.z, b.z), c.z));
        tri_cent[t] = vmul(vadd(tri_bmin[t], tri_bmax[t]), 0.5f);
      }

      std::vector<int> order(num_tris);
      std::iota(order.begin(), order.end(), 0);

      std::vector<GpuBvhNode> host_nodes;
      host_nodes.reserve(2 * num_tris);

      struct BuildFrame {
        int start;
        int end;
        int parent;
        int is_right;
      };
      std::vector<BuildFrame> stack;
      stack.push_back({0, num_tris, -1, 0});

      while (!stack.empty()) {
        const BuildFrame f = stack.back();
        stack.pop_back();

        const int node_idx = int(host_nodes.size());
        GpuBvhNode node;
        node.bmin = make_float3(1e30f, 1e30f, 1e30f);
        node.bmax = make_float3(-1e30f, -1e30f, -1e30f);
        node.left = -1;
        node.right = -1;
        node.parent = f.parent;
        node.tri_idx = -1;

        for (int i = f.start; i < f.end; ++i) {
          const int ti = order[i];
          node.bmin.x = fminf(node.bmin.x, tri_bmin[ti].x);
          node.bmin.y = fminf(node.bmin.y, tri_bmin[ti].y);
          node.bmin.z = fminf(node.bmin.z, tri_bmin[ti].z);
          node.bmax.x = fmaxf(node.bmax.x, tri_bmax[ti].x);
          node.bmax.y = fmaxf(node.bmax.y, tri_bmax[ti].y);
          node.bmax.z = fmaxf(node.bmax.z, tri_bmax[ti].z);
        }

        if (f.parent >= 0) {
          if (f.is_right) {
            host_nodes[f.parent].right = node_idx;
          }
          else {
            host_nodes[f.parent].left = node_idx;
          }
        }

        const int count = f.end - f.start;
        if (count == 1) {
          node.tri_idx = order[f.start];
          host_nodes.push_back(node);
          continue;
        }

        const float3 ext = vsub(node.bmax, node.bmin);
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) {
          axis = 1;
        }
        else if (ext.z > ext.x && ext.z > ext.y) {
          axis = 2;
        }
        const int mid = f.start + count / 2;
        std::nth_element(order.begin() + f.start,
                         order.begin() + mid,
                         order.begin() + f.end,
                         [&](const int a, const int b) {
                           return vcomp(tri_cent[a], axis) < vcomp(tri_cent[b], axis);
                         });

        host_nodes.push_back(node);
        stack.push_back({mid, f.end, node_idx, 1});
        stack.push_back({f.start, mid, node_idx, 0});
      }

      num_nodes = int(host_nodes.size());
      if (!nodes.upload(host_nodes.data(), host_nodes.size(), stream) ||
          !curr_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                             num_verts,
                             stream) ||
          !interp_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                               num_verts,
                               stream) ||
          !tris.upload(reinterpret_cast<const int3 *>(io->triangles.data()), num_tris, stream) ||
          !refit_flags.ensure(num_nodes))
      {
        r_error = "FLIP CUDA: failed allocating collider BVH buffers";
        return false;
      }

      if (animated) {
        if (!prev_verts.upload(reinterpret_cast<const float3 *>(io->previous_positions.data()),
                               num_verts,
                               stream))
        {
          r_error = "FLIP CUDA: failed uploading previous collider vertices";
          return false;
        }
      }
      cached_topo_hash = cur_topo_hash;
    }
    if (io->vertex_velocities.size() == io->current_positions.size()) {
      if (!vert_vels.upload(reinterpret_cast<const float3 *>(io->vertex_velocities.data()),
                            num_verts,
                            stream))
      {
        r_error = "FLIP CUDA: failed uploading collider vertex velocities";
        return false;
      }
    }
    else {
      if (!vert_vels.zero(num_verts, stream)) {
        r_error = "FLIP CUDA: failed zeroing collider vertex velocities";
        return false;
      }
    }

    has_tri_friction = (int(io->tri_friction.size()) == num_tris);
    has_tri_bounce = (int(io->tri_bounce.size()) == num_tris);
    has_tri_stick = (int(io->tri_stick.size()) == num_tris);
    has_tri_thickness = (int(io->tri_thickness.size()) == num_tris);
    has_tri_kill = (int(io->tri_kill.size()) == num_tris);
    has_tri_collider_id = (int(io->tri_collider_id.size()) == num_tris);

    has_thin_tris = false;
    has_solid_tris = false;
    max_thin_thickness = io->default_thickness;
    thin_bmin = make_float3(1.0e30f, 1.0e30f, 1.0e30f);
    thin_bmax = make_float3(-1.0e30f, -1.0e30f, -1.0e30f);
    if (io->default_thickness > 1.0e-6f) {
      has_thin_tris = true;
      thin_bmin = bounds_min;
      thin_bmax = bounds_max;
      if (has_tri_collider_id) {
        for (int t = 0; t < num_tris; ++t) {
          if (io->tri_collider_id[t] >= 0) {
            has_solid_tris = true;
            break;
          }
        }
      }
    }
    else if (has_tri_thickness) {
      for (int t = 0; t < num_tris; ++t) {
        const float th = io->tri_thickness[t];
        const int32_t cid = has_tri_collider_id ? io->tri_collider_id[t] : -1;
        if (cid >= 0 || th <= 1.0e-6f) {
          has_solid_tris = true;
        }
        if (th > 1.0e-6f) {
          has_thin_tris = true;
          max_thin_thickness = fmaxf(max_thin_thickness, th);
          const FlipCudaInt3 tri = io->triangles[t];
          const int vs[3] = {tri.x, tri.y, tri.z};
          for (int k = 0; k < 3; ++k) {
            const float3 cp = to_f3(io->current_positions[vs[k]]);
            thin_bmin.x = fminf(thin_bmin.x, cp.x);
            thin_bmin.y = fminf(thin_bmin.y, cp.y);
            thin_bmin.z = fminf(thin_bmin.z, cp.z);
            thin_bmax.x = fmaxf(thin_bmax.x, cp.x);
            thin_bmax.y = fmaxf(thin_bmax.y, cp.y);
            thin_bmax.z = fmaxf(thin_bmax.z, cp.z);
            if (animated) {
              const float3 pp = to_f3(io->previous_positions[vs[k]]);
              thin_bmin.x = fminf(thin_bmin.x, pp.x);
              thin_bmin.y = fminf(thin_bmin.y, pp.y);
              thin_bmin.z = fminf(thin_bmin.z, pp.z);
              thin_bmax.x = fmaxf(thin_bmax.x, pp.x);
              thin_bmax.y = fmaxf(thin_bmax.y, pp.y);
              thin_bmax.z = fmaxf(thin_bmax.z, pp.z);
            }
          }
        }
      }
    }
    else {
      has_solid_tris = (num_tris > 0);
    }

    if (has_tri_friction && !tri_friction.upload(io->tri_friction.data(), num_tris, stream))
      return false;
    if (has_tri_bounce && !tri_bounce.upload(io->tri_bounce.data(), num_tris, stream)) return false;
    if (has_tri_stick && !tri_stick.upload(io->tri_stick.data(), num_tris, stream)) return false;
    if (has_tri_thickness && !tri_thickness.upload(io->tri_thickness.data(), num_tris, stream))
      return false;
    if (has_tri_kill && !tri_kill.upload(io->tri_kill.data(), num_tris, stream)) return false;
    if (has_tri_collider_id &&
        !tri_collider_id.upload(io->tri_collider_id.data(), num_tris, stream))
    {
      return false;
    }

    /* Ensure tight root AABB matches initial vertices. */
    if (num_nodes > 0) {
      k_bvh_refit_leaves<<<grid_blocks(num_nodes), 256, 0, stream>>>(
          nodes.data(), interp_verts.data(), tris.data(), num_nodes, refit_flags.data());
      k_bvh_refit_bottom_up<<<grid_blocks(num_nodes), 256, 0, stream>>>(
          nodes.data(), num_nodes, refit_flags.data());
    }
    enabled = true;
    return check_cuda(cudaGetLastError(), "collider BVH upload", r_error);
  }

  bool update_substep(const float alpha,
                      const cudaStream_t stream,
                      std::string &r_error,
                      const float *d_alpha = nullptr)
  {
    if (!enabled || !animated) {
      return true;
    }
    const float a = fclamp(alpha, 0.0f, 1.0f);
    k_interp_collider_verts<<<grid_blocks(num_verts), 256, 0, stream>>>(
        prev_verts.data(), curr_verts.data(), interp_verts.data(), num_verts, a, d_alpha);
    k_bvh_refit_leaves<<<grid_blocks(num_nodes), 256, 0, stream>>>(
        nodes.data(), interp_verts.data(), tris.data(), num_nodes, refit_flags.data());
    k_bvh_refit_bottom_up<<<grid_blocks(num_nodes), 256, 0, stream>>>(
        nodes.data(), num_nodes, refit_flags.data());

    /* Device kernels read live root bounds directly from nodes[0] (zero host sync). */
    return check_cuda(cudaGetLastError(), "collider BVH refit", r_error);
  }

  GpuMeshColliderView view() const
  {
    GpuMeshColliderView v;
    v.enabled = enabled;
    v.has_thin_tris = has_thin_tris;
    v.has_solid_tris = has_solid_tris;
    v.num_nodes = num_nodes;
    v.num_tris = num_tris;
    v.num_verts = num_verts;
    v.default_thickness = default_thickness;
    v.max_thin_thickness = max_thin_thickness;
    v.default_friction = default_friction;
    v.default_bounce = default_bounce;
    v.default_stick = default_stick;
    v.default_kill = default_kill;
    v.bounds_min = bounds_min;
    v.bounds_max = bounds_max;
    v.thin_bmin = thin_bmin;
    v.thin_bmax = thin_bmax;
    v.nodes = nodes.data();
    v.verts = interp_verts.data();
    v.vert_vels = vert_vels.data();
    v.tris = tris.data();
    v.tri_friction = has_tri_friction ? tri_friction.data() : nullptr;
    v.tri_bounce = has_tri_bounce ? tri_bounce.data() : nullptr;
    v.tri_stick = has_tri_stick ? tri_stick.data() : nullptr;
    v.tri_thickness = has_tri_thickness ? tri_thickness.data() : nullptr;
    v.tri_kill = has_tri_kill ? tri_kill.data() : nullptr;
    v.tri_collider_id = has_tri_collider_id ? tri_collider_id.data() : nullptr;
    return v;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU Static Input VDB Grid, Dynamic Particle SoA & Sparse MAC Tile Grid
 * \{ */

struct GpuPairedFloatGrid {
  std::string name;
  GrowBuffer<float> data;
  GrowBuffer<float> temp;
  GrowBuffer<float> weight;
  GrowBuffer<float> prev_data;
};

struct GpuPairedVec3Grid {
  std::string name;
  GrowBuffer<float3> data;
  GrowBuffer<float3> temp;
  GrowBuffer<float> num_x, num_y, num_z, weight;
  GrowBuffer<float3> prev_data;
};

/** Immutable input VDB tile table uploaded once per frame for O(1) VRAM tile lookups. */
struct GpuInputVdbGrid {
  DeviceGridTopo topo;
  GrowBuffer<int3> tile_coords;
  GrowBuffer<uint64_t> hash_keys;
  GrowBuffer<int32_t> hash_ids;

  GrowBuffer<float> phi_surface;
  GrowBuffer<float> vel_u, vel_v, vel_w;
  GrowBuffer<float> pressure;

  GrowBuffer<float> phi_domain;
  GrowBuffer<float> phi_solid_vdb;
  GrowBuffer<float3> solid_vel_vdb;
  GrowBuffer<float> phi_source;
  GrowBuffer<float> phi_sink;
  GrowBuffer<float> phi_velsurface;
  GrowBuffer<float> phi_guidingsurface;
  GrowBuffer<float> phi_pressuresurface;
  GrowBuffer<float3> boundary_vel;
  GrowBuffer<float> boundary_pressure;
  GrowBuffer<float3> force_vec;

  std::vector<GrowBuffer<float>> paired_scalar_in;
  std::vector<GrowBuffer<float3>> paired_vec3_in;

  bool has_surface = false;
  bool has_vel = false;
  bool has_pressure = false;
  bool has_domain = false;
  bool has_solid_vdb = false;
  bool has_solid_vel_vdb = false;
  bool has_source = false;
  bool has_sink = false;
  bool has_velsurface = false;
  bool has_guidingsurface = false;
  bool has_pressuresurface = false;
  bool has_boundary_vel = false;
  bool has_boundary_pressure = false;
  bool has_force = false;

  bool upload(const FlipCudaSparseTilesIO *in,
              const FlipCudaSolverConfig &cfg,
              const float sdf_bg,
              const cudaStream_t stream,
              std::string &r_error)
  {
    topo.num_tiles = 0;
    topo.hash_mask = 0;
    topo.dx = cfg.dx;
    topo.inv_dx = 1.0f / cfg.dx;
    topo.origin = to_f3(cfg.origin);
    topo.sdf_background = sdf_bg;
    has_surface = false;
    has_vel = false;
    has_pressure = false;
    has_domain = false;
    has_solid_vdb = false;
    has_solid_vel_vdb = false;
    has_source = false;
    has_sink = false;
    has_velsurface = false;
    has_guidingsurface = false;
    has_pressuresurface = false;
    has_boundary_vel = false;
    has_boundary_pressure = false;
    has_force = false;
    paired_scalar_in.clear();
    paired_vec3_in.clear();
    if (in == nullptr || in->tile_coords.empty()) {
      return true;
    }

    const int nt = int(in->tile_coords.size());
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const uint32_t hcap = next_pow2_u32(std::max<uint32_t>(16u, uint32_t(nt) * 4u));

    std::vector<uint64_t> hkeys(hcap, EMPTY_TILE_KEY);
    std::vector<int32_t> hids(hcap, -1);
    for (int tid = 0; tid < nt; ++tid) {
      const FlipCudaInt3 tc = in->tile_coords[tid];
      const uint64_t key = pack_tile_key(tc.x, tc.y, tc.z);
      uint32_t slot = uint32_t(hash_tile_key(key)) & (hcap - 1u);
      while (hkeys[slot] != EMPTY_TILE_KEY && hkeys[slot] != key) {
        slot = (slot + 1u) & (hcap - 1u);
      }
      hkeys[slot] = key;
      hids[slot] = tid;
    }

    if (!tile_coords.upload(reinterpret_cast<const int3 *>(in->tile_coords.data()), nt, stream) ||
        !hash_keys.upload(hkeys.data(), hcap, stream) || !hash_ids.upload(hids.data(), hcap, stream))
    {
      r_error = "FLIP CUDA: failed uploading input VDB tile hash table";
      return false;
    }

    topo.num_tiles = nt;
    topo.hash_mask = hcap - 1u;
    topo.tile_coords = tile_coords.data();
    topo.hash_keys = hash_keys.data();
    topo.hash_tile_ids = hash_ids.data();

    auto up_f = [&](const std::vector<float> &src, GrowBuffer<float> &dst, bool &flag) -> bool {
      flag = (src.size() == nvox);
      return !flag || dst.upload(src.data(), nvox, stream);
    };
    auto up_v3 = [&](const std::vector<FlipCudaVec3> &src,
                     GrowBuffer<float3> &dst,
                     bool &flag) -> bool {
      flag = (src.size() == nvox);
      return !flag || dst.upload(reinterpret_cast<const float3 *>(src.data()), nvox, stream);
    };

    if (!up_f(in->phi_surface, phi_surface, has_surface) ||
        !up_f(in->vel_u, vel_u, has_vel) ||
        (has_vel && (!vel_v.upload(in->vel_v.data(), nvox, stream) ||
                     !vel_w.upload(in->vel_w.data(), nvox, stream))) ||
        !up_f(in->pressure, pressure, has_pressure) ||
        !up_f(in->phi_domain, phi_domain, has_domain) ||
        !up_f(in->phi_solid_vdb, phi_solid_vdb, has_solid_vdb) ||
        !up_v3(in->solid_vel_vdb, solid_vel_vdb, has_solid_vel_vdb) ||
        !up_f(in->phi_source, phi_source, has_source) ||
        !up_f(in->phi_sink, phi_sink, has_sink) ||
        !up_f(in->phi_velsurface, phi_velsurface, has_velsurface) ||
        !up_f(in->phi_guidingsurface, phi_guidingsurface, has_guidingsurface) ||
        !up_f(in->phi_pressuresurface, phi_pressuresurface, has_pressuresurface) ||
        !up_v3(in->boundary_vel, boundary_vel, has_boundary_vel) ||
        !up_f(in->boundary_pressure, boundary_pressure, has_boundary_pressure) ||
        !up_v3(in->force_vec, force_vec, has_force))
    {
      r_error = "FLIP CUDA: failed uploading input VDB tile payloads";
      return false;
    }

    paired_scalar_in.resize(in->paired_scalar_tiles.size());
    for (size_t i = 0; i < in->paired_scalar_tiles.size(); ++i) {
      if (in->paired_scalar_tiles[i].values.size() == nvox) {
        if (!paired_scalar_in[i].upload(in->paired_scalar_tiles[i].values.data(), nvox, stream)) {
          r_error = "FLIP CUDA: failed uploading paired scalar VDB tile";
          return false;
        }
      }
    }
    paired_vec3_in.resize(in->paired_vec3_tiles.size());
    for (size_t i = 0; i < in->paired_vec3_tiles.size(); ++i) {
      if (in->paired_vec3_tiles[i].values.size() == nvox) {
        if (!paired_vec3_in[i].upload(
                reinterpret_cast<const float3 *>(in->paired_vec3_tiles[i].values.data()),
                nvox,
                stream))
        {
          r_error = "FLIP CUDA: failed uploading paired vec3 VDB tile";
          return false;
        }
      }
    }
    return true;
  }
};

struct GpuParticleBuffers {
  int count = 0;
  const int32_t *d_count_ptr = nullptr;
  GrowBuffer<float3> pos;
  GrowBuffer<float3> vel;
  GrowBuffer<float3> vel_ballistic;
  GrowBuffer<int64_t> id;
  GrowBuffer<int32_t> source_index;

  GrowBuffer<Half3> apic_cx;
  GrowBuffer<Half3> apic_cy;
  GrowBuffer<Half3> apic_cz;

  GrowBuffer<float> radius;
  GrowBuffer<float> age;
  GrowBuffer<float> life;
  GrowBuffer<float> vorticity;
  GrowBuffer<float> viscosity;
  GrowBuffer<float> density;
  GrowBuffer<float> divergence;
  GrowBuffer<float> droplet;
  GrowBuffer<float> underresolved;
  GrowBuffer<float> ballistic;
  GrowBuffer<float3> rest;
  GrowBuffer<float3> rest2;

  GrowBuffer<uint8_t> sourced;
  GrowBuffer<uint8_t> alive;

  std::vector<GrowBuffer<float>> paired_floats;
  std::vector<GrowBuffer<float3>> paired_vec3s;

  bool use_apic = false;
  bool use_age = false;
  bool use_vorticity = false;
  bool use_viscosity = false;
  bool use_density = false;
  bool use_divergence = false;
  bool use_droplet = false;
  bool use_ballistic = false;
  bool use_rest = false;
  bool use_dual_rest = false;

  bool ensure_all(const size_t cap, const size_t num_pf, const size_t num_pv3)
  {
    bool ok = pos.ensure(cap) && vel.ensure(cap) && vel_ballistic.ensure(cap) && id.ensure(cap) &&
              source_index.ensure(cap) && radius.ensure(cap) && underresolved.ensure(cap) &&
              sourced.ensure(cap) && alive.ensure(cap);
    if (use_apic) ok = ok && apic_cx.ensure(cap) && apic_cy.ensure(cap) && apic_cz.ensure(cap);
    if (use_age) ok = ok && age.ensure(cap) && life.ensure(cap);
    if (use_vorticity) ok = ok && vorticity.ensure(cap);
    if (use_viscosity) ok = ok && viscosity.ensure(cap);
    if (use_density) ok = ok && density.ensure(cap);
    if (use_divergence) ok = ok && divergence.ensure(cap);
    if (use_droplet) ok = ok && droplet.ensure(cap);
    if (use_ballistic) ok = ok && ballistic.ensure(cap);
    if (use_rest) ok = ok && rest.ensure(cap);
    if (use_rest && use_dual_rest) ok = ok && rest2.ensure(cap);

    paired_floats.resize(num_pf);
    for (size_t i = 0; i < num_pf; ++i) {
      ok = ok && paired_floats[i].ensure(cap);
    }
    paired_vec3s.resize(num_pv3);
    for (size_t i = 0; i < num_pv3; ++i) {
      ok = ok && paired_vec3s[i].ensure(cap);
    }
    return ok;
  }

  bool ensure_preserve_all(const size_t cap,
                           const size_t preserve_count,
                           const size_t num_pf,
                           const size_t num_pv3,
                           const cudaStream_t stream)
  {
    bool ok = pos.ensure_preserve(cap, preserve_count, stream) &&
              vel.ensure_preserve(cap, preserve_count, stream) &&
              vel_ballistic.ensure_preserve(cap, preserve_count, stream) &&
              id.ensure_preserve(cap, preserve_count, stream) &&
              source_index.ensure_preserve(cap, preserve_count, stream) &&
              radius.ensure_preserve(cap, preserve_count, stream) &&
              underresolved.ensure_preserve(cap, preserve_count, stream) &&
              sourced.ensure_preserve(cap, preserve_count, stream) &&
              alive.ensure_preserve(cap, preserve_count, stream);
    if (use_apic) {
      ok = ok && apic_cx.ensure_preserve(cap, preserve_count, stream) &&
           apic_cy.ensure_preserve(cap, preserve_count, stream) &&
           apic_cz.ensure_preserve(cap, preserve_count, stream);
    }
    if (use_age) {
      ok = ok && age.ensure_preserve(cap, preserve_count, stream) &&
           life.ensure_preserve(cap, preserve_count, stream);
    }
    if (use_vorticity) ok = ok && vorticity.ensure_preserve(cap, preserve_count, stream);
    if (use_viscosity) ok = ok && viscosity.ensure_preserve(cap, preserve_count, stream);
    if (use_density) ok = ok && density.ensure_preserve(cap, preserve_count, stream);
    if (use_divergence) ok = ok && divergence.ensure_preserve(cap, preserve_count, stream);
    if (use_droplet) ok = ok && droplet.ensure_preserve(cap, preserve_count, stream);
    if (use_ballistic) ok = ok && ballistic.ensure_preserve(cap, preserve_count, stream);
    if (use_rest) ok = ok && rest.ensure_preserve(cap, preserve_count, stream);
    if (use_rest && use_dual_rest) ok = ok && rest2.ensure_preserve(cap, preserve_count, stream);
    paired_floats.resize(num_pf);
    for (size_t i = 0; i < num_pf; ++i) {
      ok = ok && paired_floats[i].ensure_preserve(cap, preserve_count, stream);
    }
    paired_vec3s.resize(num_pv3);
    for (size_t i = 0; i < num_pv3; ++i) {
      ok = ok && paired_vec3s[i].ensure_preserve(cap, preserve_count, stream);
    }
    return ok;
  }

  void swap_all(GpuParticleBuffers &o)
  {
    std::swap(count, o.count);
    pos.swap(o.pos);
    vel.swap(o.vel);
    vel_ballistic.swap(o.vel_ballistic);
    id.swap(o.id);
    source_index.swap(o.source_index);
    apic_cx.swap(o.apic_cx);
    apic_cy.swap(o.apic_cy);
    apic_cz.swap(o.apic_cz);
    radius.swap(o.radius);
    age.swap(o.age);
    life.swap(o.life);
    vorticity.swap(o.vorticity);
    viscosity.swap(o.viscosity);
    density.swap(o.density);
    divergence.swap(o.divergence);
    droplet.swap(o.droplet);
    underresolved.swap(o.underresolved);
    ballistic.swap(o.ballistic);
    rest.swap(o.rest);
    rest2.swap(o.rest2);
    sourced.swap(o.sourced);
    alive.swap(o.alive);
    paired_floats.swap(o.paired_floats);
    paired_vec3s.swap(o.paired_vec3s);
  }

  DeviceParticlesView view_with_limit(const int limit_count) const
  {
    DeviceParticlesView v;
    v.count = limit_count;
    v.d_count = d_count_ptr;
    v.pos = pos.data();
    v.vel = vel.data();
    v.vel_ballistic = vel_ballistic.data();
    v.id = id.data();
    v.source_index = source_index.data();
    v.apic_cx = use_apic ? apic_cx.data() : nullptr;
    v.apic_cy = use_apic ? apic_cy.data() : nullptr;
    v.apic_cz = use_apic ? apic_cz.data() : nullptr;
    v.radius = radius.data();
    v.age = use_age ? age.data() : nullptr;
    v.life = use_age ? life.data() : nullptr;
    v.vorticity = use_vorticity ? vorticity.data() : nullptr;
    v.viscosity = use_viscosity ? viscosity.data() : nullptr;
    v.density = use_density ? density.data() : nullptr;
    v.divergence = use_divergence ? divergence.data() : nullptr;
    v.droplet = use_droplet ? droplet.data() : nullptr;
    v.underresolved = underresolved.data();
    v.ballistic = use_ballistic ? ballistic.data() : nullptr;
    v.rest = use_rest ? rest.data() : nullptr;
    v.rest2 = (use_rest && use_dual_rest) ? rest2.data() : nullptr;
    v.sourced = sourced.data();
    v.alive = alive.data();
    return v;
  }

  DeviceParticlesView view() const
  {
    return view_with_limit(count);
  }
};

struct GpuMgLevel {
  GrowBuffer<float> diag;
  GrowBuffer<float> dir_excess;
  GrowBuffer<float> px, py, pz;
  GrowBuffer<float> inv_diag;
  GrowBuffer<float> rhs;
  GrowBuffer<float> x;

  bool ensure(const size_t n)
  {
    return diag.ensure(n) && dir_excess.ensure(n) && px.ensure(n) && py.ensure(n) &&
           pz.ensure(n) && inv_diag.ensure(n) && rhs.ensure(n) && x.ensure(n);
  }
};

struct GpuMgSuperLevel {
  int32_t count = 0;
  GrowBuffer<int3> coords;
  GrowBuffer<uint64_t> hash_keys;
  GrowBuffer<int32_t> hash_ids;
  GrowBuffer<int32_t> nbrs6;
  GrowBuffer<int32_t> children;
  GrowBuffer<int32_t> parent_of_fine;
  GrowBuffer<float> diag, dir_excess, px, py, pz, inv_diag, rhs, x;

  bool ensure_data(const size_t n, const size_t fine_n)
  {
    return coords.ensure(n) && nbrs6.ensure(n * 6) && children.ensure(n * 8) &&
           parent_of_fine.ensure(fine_n) && diag.ensure(n) && dir_excess.ensure(n) &&
           px.ensure(n) && py.ensure(n) && pz.ensure(n) && inv_diag.ensure(n) &&
           rhs.ensure(n) && x.ensure(n);
  }

  DeviceMgSuperLevelView view() const
  {
    DeviceMgSuperLevelView v;
    v.count = count;
    if (count > 0) {
      v.coords = coords.data();
      v.nbrs6 = nbrs6.data();
      v.children = children.data();
      v.parent_of_fine = parent_of_fine.data();
      v.diag = diag.data();
      v.dir_excess = dir_excess.data();
      v.px = px.data();
      v.py = py.data();
      v.pz = pz.data();
      v.inv_diag = inv_diag.data();
      v.rhs = rhs.data();
      v.x = x.data();
    }
    return v;
  }
};

struct GpuSparseGrid {
  DeviceGridTopo topo;
  DeviceGridTopo prev_topo;

  /* Active & previous topology buffers. */
  GrowBuffer<int3> tile_coords, prev_tile_coords;
  GrowBuffer<uint64_t> hash_keys, prev_hash_keys;
  GrowBuffer<int32_t> hash_ids, prev_hash_ids;
  GrowBuffer<int32_t> tile_neighbors;

  /* Tile-activation scratch. */
  GrowBuffer<unsigned> missed_pages;
  GrowBuffer<uint64_t> build_keys_a, build_keys_b, compact_keys, sorted_keys;
  GrowBuffer<uint8_t> valid_flags;
  GrowBuffer<int32_t> d_num_selected;
  GrowBuffer<uint8_t> cub_temp;

  /* MAC face fields (`num_tiles * 512`). */
  GrowBuffer<float> vel_u, vel_v, vel_w;
  GrowBuffer<float> prev_vel_u, prev_vel_v, prev_vel_w;
  GrowBuffer<float> old_u, old_v, old_w;
  GrowBuffer<float> temp_u, temp_v, temp_w;
  GrowBuffer<float> w_u, w_v, w_w;
  GrowBuffer<float> open_u, open_v, open_w;
  GrowBuffer<float> surf_u, surf_v, surf_w;
  GrowBuffer<float> solid_u, solid_v, solid_w;
  GrowBuffer<float> slip_u, slip_v, slip_w;
  GrowBuffer<uint8_t> valid_u, valid_v, valid_w;
  GrowBuffer<uint8_t> valid_alt_u, valid_alt_v, valid_alt_w;
  GrowBuffer<uint8_t> valid_init_u, valid_init_v, valid_init_w;
  GrowBuffer<float> dlt_u, dlt_v, dlt_w;
  GrowBuffer<float> dlt_alt_u, dlt_alt_v, dlt_alt_w;

  /* Cell-centered SDF, collider, boundary & physical fields. */
  GrowBuffer<float> phi_surface, prev_phi_surface, phi_particles, phi_scratch, phi_proj;
  GrowBuffer<uint8_t> fim_anchor;
  GrowBuffer<float> phi_solid, phi_domain;
  GrowBuffer<float3> solid_vel_cell;
  GrowBuffer<int32_t> solid_collider_id;
  GrowBuffer<float> phi_source, phi_sink, phi_velsurface, phi_guidingsurface, phi_pressuresurface;
  GrowBuffer<float3> boundary_vel;
  GrowBuffer<float> boundary_pressure;
  GrowBuffer<float3> force_cell;

  GrowBuffer<float> pressure, prev_pressure, visc_pressure, surface_pressure;
  GrowBuffer<float> density_cell, viscosity_cell, goal_div, scalar_weight;
  GrowBuffer<uint8_t> scalar_valid, scalar_valid_alt;
  GrowBuffer<float3> vec3_scratch;
  GrowBuffer<float3> d2h_apic_x, d2h_apic_y, d2h_apic_z;
  GrowBuffer<float> scalar_scratch_a, scalar_scratch_b;

  /* Particle cell & tile chunk CSR binning. */
  GrowBuffer<int32_t> cell_start, cell_end;
  GrowBuffer<int32_t> p_keys_in, p_keys_out, p_idx_in, p_idx_out;
  GrowBuffer<int32_t> tile_pt_start, tile_pt_end, tile_chunk_counts, tile_chunk_offsets;
  GrowBuffer<int32_t> chunk_tile_id, chunk_begin, chunk_end;
  int last_bin_chunk_cap = 0;

  /* Non-owning per-step pinned host scalars & optional detail profiler. */
  PinnedSolverScalars *pinned_scalars = nullptr;
  FlipCudaDetailStats *detail = nullptr;

  /* Separation spatial hash. */
  GrowBuffer<uint32_t> sep_keys_in, sep_keys_out;
  GrowBuffer<int32_t> sep_idx_in, sep_idx_out, sep_start, sep_end;
  GrowBuffer<float3> sep_pos_alt;
  GrowBuffer<float4> sep_sorted;

  /* Reseeding scratch. */
  GrowBuffer<int32_t> spawn_counts, spawn_offsets, alive_flags, alive_offsets;
  GrowBuffer<uint8_t> spawn_is_source;

  /* Pressure & 6-level MG-PCG buffers (L0..L3 inside 8^3 tile + L4/L5 sparse super-tile). */
  GpuMgLevel mg0, mg1, mg2, mg3;
  GpuMgSuperLevel mg4, mg5;
  GrowBuffer<float> pcg_r, pcg_z, pcg_p, pcg_ap;
  GrowBuffer<uint8_t> is_dof, touches_wall, wall_detached;
  GrowBuffer<int32_t> active_dof_tiles, active_dof_tiles_prev, active_tile_slot;

  /* Coupled Viscosity PCG + 4-level MG-PCG buffers. */
  GrowBuffer<float> visc_vol_c, visc_mu_c, visc_mv_xy, visc_mv_xz, visc_mv_yz;
  GrowBuffer<uint8_t> visc_act_u, visc_act_v, visc_act_w;
  GrowBuffer<float> visc_mass_u, visc_mass_v, visc_mass_w;
  GrowBuffer<float> visc_invd_u, visc_invd_v, visc_invd_w;
  GrowBuffer<float> visc_rhs_u, visc_rhs_v, visc_rhs_w;
  GrowBuffer<float> visc_bc_u, visc_bc_v, visc_bc_w;
  GrowBuffer<float> visc_x_u, visc_x_v, visc_x_w;
  GrowBuffer<float> visc_r_u, visc_r_v, visc_r_w;
  GrowBuffer<float> visc_z_u, visc_z_v, visc_z_w;
  GrowBuffer<float> visc_p_u, visc_p_v, visc_p_w;
  GrowBuffer<float> visc_ap_u, visc_ap_v, visc_ap_w;
  GpuMgLevel visc_mg1[3], visc_mg2[3], visc_mg3[3];
  GrowBuffer<int32_t> visc_active_tiles, visc_active_tile_slot;

  /* Paired NB attribute grids. */
  std::vector<GpuPairedFloatGrid> paired_scalars;
  std::vector<GpuPairedVec3Grid> paired_vec3s;

  /* Small scalar device reduction slots & persistent zero-sync PCG/stats state. */
  GrowBuffer<double> d_double_slots; /* [0..7] */
  GrowBuffer<float> d_float_slots;   /* [0..7] */
  GrowBuffer<int32_t> d_int_slots;   /* [0..15] */
  GrowBuffer<int32_t> d_pair_slots;  /* [0..1] */
  GrowBuffer<DevicePcgControl> d_pcg_ctrl;
  GrowBuffer<DeviceFrameStatsAccum> d_stats_accum;
  GrowBuffer<DeviceFrameControlBlock> d_frame_ctrl;

  /* Multi-physics coupling GPU scratch buffers (reused across frames). */
  GrowBuffer<DeviceWrenchAccum> d_wrench_accum;
  GrowBuffer<float3> d_collider_coms;
  GrowBuffer<coupling::CouplingBodyWrench> d_wrenches_out;
  GrowBuffer<coupling::CouplingMomentumDeposit> d_porous_in;
  GrowBuffer<coupling::CouplingMomentumDeposit> d_spray_out;
  GrowBuffer<int32_t> d_spray_count;
  GrowBuffer<uint64_t> d_foreign_hash_keys;
  GrowBuffer<int32_t> d_foreign_hash_ids;
  GrowBuffer<int32_t> d_foreign_tile_coords;
  GrowBuffer<float> d_foreign_vel_x, d_foreign_vel_y, d_foreign_vel_z;
  GrowBuffer<float> d_foreign_pressure, d_foreign_temperature, d_foreign_density;

  DeviceMgLevelView mg_view(GpuMgLevel &lvl) const
  {
    DeviceMgLevelView v;
    v.diag = lvl.diag.data();
    v.dir_excess = lvl.dir_excess.data();
    v.px = lvl.px.data();
    v.py = lvl.py.data();
    v.pz = lvl.pz.data();
    v.inv_diag = lvl.inv_diag.data();
    v.rhs = lvl.rhs.data();
    v.x = lvl.x.data();
    v.x_alt = nullptr;
    return v;
  }

  bool ensure_voxels(cudaStream_t grid_stream, const int num_tiles,
                     const bool alloc_boundaries,
                     const bool alloc_force,
                     const bool alloc_viscosity,
                     const bool alloc_mg,
                     const bool alloc_apic = true,
                     const bool alloc_domain = true,
                     const bool alloc_surface_tension = true,
                     const bool alloc_reseed = true)
  {
    const size_t nvox = size_t(std::max(num_tiles, 1)) * TILE_VOXELS;
    GridScope scope(grid_stream, num_tiles);
    bool ok = vel_u.ensure(nvox) && vel_v.ensure(nvox) && vel_w.ensure(nvox) &&
              old_u.ensure(nvox) && old_v.ensure(nvox) && old_w.ensure(nvox) &&
              temp_u.ensure(nvox) && temp_v.ensure(nvox) && temp_w.ensure(nvox) &&
              w_u.ensure(nvox) && w_v.ensure(nvox) && w_w.ensure(nvox) &&
              open_u.ensure(nvox) && open_v.ensure(nvox) && open_w.ensure(nvox) &&
              solid_u.ensure(nvox) && solid_v.ensure(nvox) && solid_w.ensure(nvox) &&
              valid_u.ensure(nvox) && valid_v.ensure(nvox) && valid_w.ensure(nvox) &&
              valid_alt_u.ensure(nvox) && valid_alt_v.ensure(nvox) && valid_alt_w.ensure(nvox) &&
              phi_surface.ensure(nvox) && phi_particles.ensure(nvox) && phi_scratch.ensure(nvox) &&
              phi_proj.ensure(nvox) && fim_anchor.ensure(nvox) && phi_solid.ensure(nvox) &&
              solid_vel_cell.ensure(nvox) && solid_collider_id.ensure(nvox) && pressure.ensure(nvox) &&
              density_cell.ensure(nvox) && viscosity_cell.ensure(nvox) && goal_div.ensure(nvox) &&
              scalar_weight.ensure(nvox) && scalar_valid.ensure(nvox) &&
              scalar_valid_alt.ensure(nvox) && vec3_scratch.ensure(nvox) &&
              scalar_scratch_a.ensure(nvox) && scalar_scratch_b.ensure(nvox) &&
              cell_start.ensure(nvox) && cell_end.ensure(nvox) &&
              mg0.x.ensure_zero(nvox) && mg0.ensure(nvox) && pcg_r.ensure_zero(nvox) &&
              pcg_z.ensure_zero(nvox) && pcg_p.ensure_zero(nvox) && pcg_ap.ensure(nvox) &&
              is_dof.ensure(nvox) && touches_wall.ensure(nvox) &&
              wall_detached.ensure(nvox) && active_dof_tiles.ensure(std::max(num_tiles, 1)) &&
              active_dof_tiles_prev.ensure(std::max(num_tiles, 1)) &&
              active_tile_slot.ensure(std::max(num_tiles, 1)) && d_double_slots.ensure(8) &&
              d_float_slots.ensure(8) &&
              d_int_slots.ensure(16) && d_pair_slots.ensure(2) && d_pcg_ctrl.ensure(1) &&
              d_stats_accum.ensure(1) && d_frame_ctrl.ensure(1);

    if (alloc_apic) {
      ok = ok && valid_init_u.ensure(nvox) && valid_init_v.ensure(nvox) &&
           valid_init_w.ensure(nvox) && dlt_u.ensure(nvox) && dlt_v.ensure(nvox) &&
           dlt_w.ensure(nvox) && dlt_alt_u.ensure(nvox) && dlt_alt_v.ensure(nvox) &&
           dlt_alt_w.ensure(nvox);
    }
    if (alloc_domain) {
      ok = ok && phi_domain.ensure(nvox);
    }
    if (alloc_surface_tension) {
      ok = ok && surface_pressure.ensure(nvox);
    }
    if (alloc_reseed) {
      ok = ok && spawn_counts.ensure(nvox) && spawn_offsets.ensure(nvox) &&
           spawn_is_source.ensure(nvox);
    }
    if (alloc_boundaries) {
      ok = ok && phi_source.ensure(nvox) && phi_sink.ensure(nvox) &&
           phi_velsurface.ensure(nvox) && phi_guidingsurface.ensure(nvox) &&
           phi_pressuresurface.ensure(nvox) && boundary_vel.ensure(nvox) &&
           boundary_pressure.ensure(nvox);
    }
    if (alloc_force) {
      ok = ok && force_cell.ensure(nvox);
    }
    if (alloc_mg) {
      ok = ok && mg1.ensure(size_t(std::max(num_tiles, 1)) * 64) &&
           mg2.ensure(size_t(std::max(num_tiles, 1)) * 8) &&
           mg3.ensure(size_t(std::max(num_tiles, 1)));
    }
    if (alloc_viscosity) {
      const size_t nt_safe = size_t(std::max(num_tiles, 1));
      ok = ok && surf_u.ensure(nvox) && surf_v.ensure(nvox) && surf_w.ensure(nvox) &&
           visc_pressure.ensure(nvox) &&
           slip_u.ensure(nvox) && slip_v.ensure(nvox) && slip_w.ensure(nvox) &&
           visc_vol_c.ensure(nvox) && visc_mu_c.ensure(nvox) && visc_mv_xy.ensure(nvox) &&
           visc_mv_xz.ensure(nvox) && visc_mv_yz.ensure(nvox) && visc_act_u.ensure(nvox) &&
           visc_act_v.ensure(nvox) && visc_act_w.ensure(nvox) && visc_mass_u.ensure(nvox) &&
           visc_mass_v.ensure(nvox) && visc_mass_w.ensure(nvox) && visc_invd_u.ensure(nvox) &&
           visc_invd_v.ensure(nvox) && visc_invd_w.ensure(nvox) && visc_rhs_u.ensure(nvox) &&
           visc_rhs_v.ensure(nvox) && visc_rhs_w.ensure(nvox) && visc_bc_u.ensure(nvox) &&
           visc_bc_v.ensure(nvox) && visc_bc_w.ensure(nvox) && visc_x_u.ensure(nvox) &&
           visc_x_v.ensure(nvox) && visc_x_w.ensure(nvox) && visc_r_u.ensure(nvox) &&
           visc_r_v.ensure(nvox) && visc_r_w.ensure(nvox) && visc_z_u.ensure(nvox) &&
           visc_z_v.ensure(nvox) && visc_z_w.ensure(nvox) && visc_p_u.ensure(nvox) &&
           visc_p_v.ensure(nvox) && visc_p_w.ensure(nvox) && visc_ap_u.ensure(nvox) &&
           visc_ap_v.ensure(nvox) && visc_ap_w.ensure(nvox) &&
           visc_active_tiles.ensure(nt_safe) && visc_active_tile_slot.ensure(nt_safe);
      for (int a = 0; a < 3; ++a) {
        ok = ok && visc_mg1[a].ensure(nt_safe * 64) && visc_mg2[a].ensure(nt_safe * 8) &&
             visc_mg3[a].ensure(nt_safe);
      }
    }
    for (auto &ps : paired_scalars) {
      ok = ok && ps.data.ensure(nvox) && ps.temp.ensure(nvox) && ps.weight.ensure(nvox);
    }
    for (auto &pv : paired_vec3s) {
      ok = ok && pv.data.ensure(nvox) && pv.temp.ensure(nvox) && pv.num_x.ensure(nvox) &&
           pv.num_y.ensure(nvox) && pv.num_z.ensure(nvox) && pv.weight.ensure(nvox);
    }
    return ok;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU Helper Drivers (Binning, FIM, Extrapolation, Pressure MG-PCG, Viscosity PCG)
 * \{ */

static bool ensure_cub_temp(GrowBuffer<uint8_t> &buf, const size_t bytes)
{
  return buf.ensure(std::max<size_t>(bytes, 256));
}

static bool gpu_bin_particles(GpuSparseGrid &g,
                              const GpuParticleBuffers &pt,
                              const int host_sort_n,
                              const int32_t *d_active_count,
                              const cudaStream_t stream,
                              std::string &r_error)
{
  constexpr int TILE_CHUNK_PARTICLES = 512;
  const int nt = g.topo.num_tiles;
  const int nvox = nt * TILE_VOXELS;
  g.last_bin_chunk_cap = 0;
  if (g.d_int_slots.data() != nullptr) {
    cudaMemsetAsync(&g.d_int_slots.data()[15], 0, sizeof(int32_t), stream);
  }
  if (nvox <= 0) {
    return true;
  }
  const auto t_sort0 = Clock::now();
  if (host_sort_n <= 0) {
    k_reset_bin_ranges<<<grid_blocks(nvox),256,0,stream>>>(
        nvox,g.cell_start.data(),g.cell_end.data(),0,nullptr,nullptr);
    return check_cuda(cudaGetLastError(), "bin_particles empty", r_error);
  }
  const int nbuckets = nt + 1;
  const bool compact_scan = nbuckets <= 4096 && !std::getenv("GN_FLIP_CUB_SCAN");
  const int chunk_cap = std::max(1, nbuckets + host_sort_n / TILE_CHUNK_PARTICLES + 4);
  if (!g.p_keys_in.ensure(host_sort_n) || !g.p_keys_out.ensure(host_sort_n) ||
      !g.p_idx_in.ensure(host_sort_n) || !g.p_idx_out.ensure(host_sort_n) ||
      !g.tile_pt_start.ensure(nbuckets) || !g.tile_pt_end.ensure(nbuckets) ||
      (!compact_scan && (!g.tile_chunk_counts.ensure(nbuckets) || !g.tile_chunk_offsets.ensure(nbuckets))) ||
      !g.chunk_tile_id.ensure(chunk_cap) || !g.chunk_begin.ensure(chunk_cap) ||
      !g.chunk_end.ensure(chunk_cap))
  {
    r_error = "FLIP CUDA: failed allocating particle binning buffers";
    return false;
  }
  k_reset_bin_ranges<<<grid_blocks(nvox),256,0,stream>>>(
      nvox,g.cell_start.data(),g.cell_end.data(),nbuckets,g.tile_pt_start.data(),g.tile_pt_end.data());

  k_compute_particle_cell_keys<<<grid_blocks(host_sort_n), 256, 0, stream>>>(
      g.topo,
      pt.pos.data(),
      pt.alive.data(),
      host_sort_n,
      g.p_keys_in.data(),
      g.p_idx_in.data(),
      nullptr,
      d_active_count);

  int sort_bits = 1;
  while ((int64_t(1) << sort_bits) <= int64_t(nvox) + 2 && sort_bits < 32) {
    ++sort_bits;
  }
  size_t temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                      nullptr, temp_bytes, g.p_keys_in.data(),
                      g.p_keys_out.data(), g.p_idx_in.data(),
                      g.p_idx_out.data(), host_sort_n, 0, sort_bits, stream),
                  "cub::DeviceRadixSort::SortPairs", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in particle binning";
    return false;
  }
  if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                      g.cub_temp.data(), temp_bytes, g.p_keys_in.data(),
                      g.p_keys_out.data(), g.p_idx_in.data(),
                      g.p_idx_out.data(), host_sort_n, 0, sort_bits, stream),
                  "cub::DeviceRadixSort::SortPairs", r_error)) {
    return false;
  }
  k_build_cell_and_tile_ranges<<<grid_blocks(host_sort_n), 256, 0, stream>>>(
      g.p_keys_out.data(),
      host_sort_n,
      nt,
      nvox,
      g.cell_start.data(),
      g.cell_end.data(),
      g.tile_pt_start.data(),
      g.tile_pt_end.data());

  if (g.detail != nullptr) {
    g.detail->bin_sort_ms += elapsed_ms_detail(t_sort0, stream);
  }
  const auto t_chunk0 = Clock::now();
  if (compact_scan) {
    k_compact_tile_chunks<<<1,256,0,stream>>>(nbuckets,g.tile_pt_start.data(),g.tile_pt_end.data(),
        TILE_CHUNK_PARTICLES,chunk_cap,g.chunk_tile_id.data(),g.chunk_begin.data(),
        g.chunk_end.data(),&g.d_int_slots.data()[15]);
  }
  else {
    k_count_tile_chunks<<<grid_blocks(nbuckets), 256, 0, stream>>>(g.tile_pt_start.data() ? nbuckets : 0,
                                                                   g.tile_pt_start.data(),
                                                                   g.tile_pt_end.data(),
                                                                   TILE_CHUNK_PARTICLES,
                                                                   g.tile_chunk_counts.data());
    size_t scan_bytes = 0;
    if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                        nullptr, scan_bytes, g.tile_chunk_counts.data(),
                        g.tile_chunk_offsets.data(), nbuckets, stream),
                    "cub::DeviceScan::ExclusiveSum", r_error)) {
      return false;
    }
    if (!ensure_cub_temp(g.cub_temp, scan_bytes)) {
      r_error = "FLIP CUDA: OOM cub temp in tile chunk scan";
      return false;
    }
    if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                        g.cub_temp.data(), scan_bytes, g.tile_chunk_counts.data(),
                        g.tile_chunk_offsets.data(), nbuckets, stream),
                    "cub::DeviceScan::ExclusiveSum", r_error)) {
      return false;
    }
    k_fill_tile_chunks<<<grid_blocks(nbuckets), 256, 0, stream>>>(nbuckets,
                                                                  g.tile_pt_start.data(),
                                                                  g.tile_pt_end.data(),
                                                                  g.tile_chunk_counts.data(),
                                                                  g.tile_chunk_offsets.data(),
                                                                  TILE_CHUNK_PARTICLES,
                                                                  chunk_cap,
                                                                  g.chunk_tile_id.data(),
                                                                  g.chunk_begin.data(),
                                                                  g.chunk_end.data(),
                                                                  &g.d_int_slots.data()[15]);
  }
  g.last_bin_chunk_cap = chunk_cap;
  if (g.detail != nullptr) {
    g.detail->bin_chunks_ms += elapsed_ms_detail(t_chunk0, stream);
  }
  return check_cuda(cudaGetLastError(), "bin_particles", r_error);
}

static bool gpu_fim_reinitialize_sdf(GpuSparseGrid &g,
                                     GrowBuffer<float> &phi,
                                     const float bandwidth_cells,
                                     const int sweeps,
                                     const cudaStream_t stream,
                                     std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0 || sweeps <= 0) {
    return true;
  }
  const float band_dist = fmaxf(bandwidth_cells, 2.0f) * g.topo.dx;
  k_fim_init_interface<<<nt, TILE_VOXELS, 0, stream>>>(
      g.topo, phi.data(), g.phi_scratch.data(), g.fim_anchor.data(), band_dist);
  phi.swap(g.phi_scratch);
  for (int s = 0; s < sweeps; ++s) {
    k_fim_eikonal_sweep<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, phi.data(), g.fim_anchor.data(), g.phi_scratch.data(), band_dist);
    phi.swap(g.phi_scratch);
  }
  return check_cuda(cudaGetLastError(), "fim_reinitialize", r_error);
}

struct CudaCoopCaps {
  bool supported = false;
  int sm_count = 0;
  int blocks_mg = 0;
  int blocks_jacobi = 0;
  int blocks_visc = 0;
  int blocks_visc_mg = 0;
  int blocks_extrap_plain = 0;
  int blocks_extrap_delta = 0;
};

static const CudaCoopCaps &get_coop_caps()
{
  static thread_local CudaCoopCaps caps;
  static thread_local int cached_device = -1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cached_device = -1;
    caps = {};
    return caps;
  }
  if (cached_device == dev) {
    return caps;
  }
  cached_device = dev;
  caps = {};
  int coop = 0;
  int sm = 0;
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
  cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
  caps.sm_count = sm;
  if (coop != 0 && sm > 0) {
    int b_mg = 0;
    int b_jac = 0;
    int b_visc = 0;
    int b_visc_mg = 0;
    int b_ex0 = 0;
    int b_ex1 = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_mg, k_pressure_pcg_persistent<true>, 256, 0) == cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_jac, k_pressure_pcg_persistent<false>, 256, 0) == cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_visc, k_viscosity_pcg_persistent<false>, 256, 0) == cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_visc_mg, k_viscosity_pcg_persistent<true>, 256, 0) == cudaSuccess)
    {
      caps.blocks_mg = b_mg * sm;
      caps.blocks_jacobi = b_jac * sm;
      caps.blocks_visc = b_visc * sm;
      caps.blocks_visc_mg = b_visc_mg * sm;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &b_ex0, k_extrapolate_mac_coop<false>, 256, 0) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &b_ex1, k_extrapolate_mac_coop<true>, 256, 0) == cudaSuccess)
      {
        caps.blocks_extrap_plain = b_ex0 * sm;
        caps.blocks_extrap_delta = b_ex1 * sm;
      }
      caps.supported = (caps.blocks_mg > 0 && caps.blocks_jacobi > 0 && caps.blocks_visc > 0);
    }
  }
  return caps;
}

static bool gpu_extrapolate_mac(GpuSparseGrid &g,
                                const int layers,
                                const bool into_solids_first,
                                const bool preserve_apic_p2g_gradient,
                                const bool has_boundaries,
                                const cudaStream_t stream,
                                std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0) {
    return true;
  }
  const int solid_passes = into_solids_first ? 2 : 0;
  const CudaCoopCaps &caps = get_coop_caps();
  const int coop_blocks = preserve_apic_p2g_gradient ? caps.blocks_extrap_delta :
                                                       caps.blocks_extrap_plain;
  if (caps.supported && coop_blocks > 0 && (solid_passes + layers) > 0) {
    DeviceGridTopo topo_arg = g.topo;
    const float *phi_sol_arg = into_solids_first ? g.phi_solid.data() : nullptr;
    const float *old_u_arg = g.old_u.data();
    const float *old_v_arg = g.old_v.data();
    const float *old_w_arg = g.old_w.data();
    const float *wu_arg = g.w_u.data();
    const float *wv_arg = g.w_v.data();
    const float *ww_arg = g.w_w.data();
    const float *ou_arg = g.open_u.data();
    const float *ov_arg = g.open_v.data();
    const float *ow_arg = g.open_w.data();
    const float *pps_arg = has_boundaries ? g.phi_pressuresurface.data() : nullptr;
    float *vu_arg = g.vel_u.data();
    float *vv_arg = g.vel_v.data();
    float *vw_arg = g.vel_w.data();
    float *tu_arg = g.temp_u.data();
    float *tv_arg = g.temp_v.data();
    float *tw_arg = g.temp_w.data();
    float *du_arg = preserve_apic_p2g_gradient ? g.dlt_u.data() : nullptr;
    float *dv_arg = preserve_apic_p2g_gradient ? g.dlt_v.data() : nullptr;
    float *dw_arg = preserve_apic_p2g_gradient ? g.dlt_w.data() : nullptr;
    float *dau_arg = preserve_apic_p2g_gradient ? g.dlt_alt_u.data() : nullptr;
    float *dav_arg = preserve_apic_p2g_gradient ? g.dlt_alt_v.data() : nullptr;
    float *daw_arg = preserve_apic_p2g_gradient ? g.dlt_alt_w.data() : nullptr;
    uint8_t *valu_arg = g.valid_u.data();
    uint8_t *valv_arg = g.valid_v.data();
    uint8_t *valw_arg = g.valid_w.data();
    uint8_t *cm_arg = g.valid_alt_u.data();
    uint8_t *td_arg = g.valid_alt_v.data();
    uint8_t *viu_arg = preserve_apic_p2g_gradient ? g.valid_init_u.data() : nullptr;
    uint8_t *viv_arg = preserve_apic_p2g_gradient ? g.valid_init_v.data() : nullptr;
    uint8_t *viw_arg = preserve_apic_p2g_gradient ? g.valid_init_w.data() : nullptr;
    int sp_arg = solid_passes;
    int fl_arg = layers;
    auto cptr = [](const auto &v) -> void * {
      return const_cast<void *>(static_cast<const void *>(&v));
    };
    void *args[] = {
        &topo_arg,
        cptr(phi_sol_arg),
        cptr(old_u_arg),
        cptr(old_v_arg),
        cptr(old_w_arg),
        cptr(wu_arg),
        cptr(wv_arg),
        cptr(ww_arg),
        cptr(ou_arg),
        cptr(ov_arg),
        cptr(ow_arg),
        cptr(pps_arg),
        &vu_arg,
        &vv_arg,
        &vw_arg,
        &tu_arg,
        &tv_arg,
        &tw_arg,
        &du_arg,
        &dv_arg,
        &dw_arg,
        &dau_arg,
        &dav_arg,
        &daw_arg,
        &valu_arg,
        &valv_arg,
        &valw_arg,
        &cm_arg,
        &td_arg,
        &viu_arg,
        &viv_arg,
        &viw_arg,
        &sp_arg,
        &fl_arg,
    };
    const int launch_blocks = std::min(coop_blocks, std::max(1, nt));
    const void *fn = preserve_apic_p2g_gradient ?
                         reinterpret_cast<const void *>(k_extrapolate_mac_coop<true>) :
                         reinterpret_cast<const void *>(k_extrapolate_mac_coop<false>);
    return check_cuda(
        cudaLaunchCooperativeKernel(fn, dim3(launch_blocks), dim3(256), args, 0, stream),
        "extrapolate_mac_coop",
        r_error);
  }

  const int nvox = nt * TILE_VOXELS;
  if (preserve_apic_p2g_gradient) {
    k_init_apic_delta<<<grid_blocks(nvox), 256, 0, stream>>>(nvox,
                                                             g.vel_u.data(),
                                                             g.vel_v.data(),
                                                             g.vel_w.data(),
                                                             g.old_u.data(),
                                                             g.old_v.data(),
                                                             g.old_w.data(),
                                                             g.valid_u.data(),
                                                             g.valid_v.data(),
                                                             g.valid_w.data(),
                                                             g.dlt_u.data(),
                                                             g.dlt_v.data(),
                                                             g.dlt_w.data(),
                                                             g.valid_init_u.data(),
                                                             g.valid_init_v.data(),
                                                             g.valid_init_w.data());
  }
  auto run_layer = [&](const bool solids_only) {
    k_extrapolate_mac_layer<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        solids_only ? g.phi_solid.data() : nullptr,
        g.vel_u.data(),
        g.vel_v.data(),
        g.vel_w.data(),
        preserve_apic_p2g_gradient ? g.dlt_u.data() : nullptr,
        preserve_apic_p2g_gradient ? g.dlt_v.data() : nullptr,
        preserve_apic_p2g_gradient ? g.dlt_w.data() : nullptr,
        g.valid_u.data(),
        g.valid_v.data(),
        g.valid_w.data(),
        g.temp_u.data(),
        g.temp_v.data(),
        g.temp_w.data(),
        preserve_apic_p2g_gradient ? g.dlt_alt_u.data() : nullptr,
        preserve_apic_p2g_gradient ? g.dlt_alt_v.data() : nullptr,
        preserve_apic_p2g_gradient ? g.dlt_alt_w.data() : nullptr,
        g.valid_alt_u.data(),
        g.valid_alt_v.data(),
        g.valid_alt_w.data(),
        solids_only);
    g.vel_u.swap(g.temp_u);
    g.vel_v.swap(g.temp_v);
    g.vel_w.swap(g.temp_w);
    if (preserve_apic_p2g_gradient) {
      g.dlt_u.swap(g.dlt_alt_u);
      g.dlt_v.swap(g.dlt_alt_v);
      g.dlt_w.swap(g.dlt_alt_w);
    }
    g.valid_u.swap(g.valid_alt_u);
    g.valid_v.swap(g.valid_alt_v);
    g.valid_w.swap(g.valid_alt_w);
  };
  if (into_solids_first) {
    for (int l = 0; l < 2; ++l) {
      run_layer(true);
    }
  }
  for (int l = 0; l < layers; ++l) {
    run_layer(false);
  }
  if (preserve_apic_p2g_gradient) {
    k_apply_apic_delta_extrap<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        g.valid_init_u.data(),
        g.valid_init_v.data(),
        g.valid_init_w.data(),
        g.valid_u.data(),
        g.valid_v.data(),
        g.valid_w.data(),
        g.w_u.data(),
        g.w_v.data(),
        g.w_w.data(),
        g.open_u.data(),
        g.open_v.data(),
        g.open_w.data(),
        has_boundaries ? g.phi_pressuresurface.data() : nullptr,
        g.old_u.data(),
        g.old_v.data(),
        g.old_w.data(),
        g.dlt_u.data(),
        g.dlt_v.data(),
        g.dlt_w.data(),
        g.vel_u.data(),
        g.vel_v.data(),
        g.vel_w.data());
  }
  return check_cuda(cudaGetLastError(), "extrapolate_mac", r_error);
}

static double gpu_dot_pair(
    GpuSparseGrid &g, const int n, const float *a, const float *b, const cudaStream_t stream)
{
  cudaMemsetAsync(g.d_double_slots.data(), 0, sizeof(double), stream);
  const int blocks = std::min(grid_blocks(n), 1024);
  if (blocks > 0) {
    k_pcg_dot_pair<<<blocks, 256, 0, stream>>>(n, a, b, g.d_double_slots.data());
  }
  double val_local = 0.0;
  double *val_dst = (g.pinned_scalars != nullptr) ? &g.pinned_scalars->double_slots[0] : &val_local;
  *val_dst = 0.0;
  cudaMemcpyAsync(val_dst, g.d_double_slots.data(), sizeof(double), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  return *val_dst;
}

static double gpu_dot_triple(GpuSparseGrid &g,
                             const int n,
                             const float *a0,
                             const float *b0,
                             const float *a1,
                             const float *b1,
                             const float *a2,
                             const float *b2,
                             const cudaStream_t stream)
{
  cudaMemsetAsync(g.d_double_slots.data(), 0, sizeof(double), stream);
  const int blocks = std::min(grid_blocks(n), 1024);
  if (blocks > 0) {
    k_pcg_dot_triple<<<blocks, 256, 0, stream>>>(
        n, a0, b0, a1, b1, a2, b2, g.d_double_slots.data());
  }
  double val_local = 0.0;
  double *val_dst = (g.pinned_scalars != nullptr) ? &g.pinned_scalars->double_slots[0] : &val_local;
  *val_dst = 0.0;
  cudaMemcpyAsync(val_dst, g.d_double_slots.data(), sizeof(double), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  return *val_dst;
}

/** 4-level Tile-Aligned Galerkin Multigrid V-Cycle (`z = M^-1 r`), symmetric RB-SOR (fallback). */
static void gpu_mg_vcycle(GpuSparseGrid &g,
                          const float *r_in,
                          float *z_out,
                          const cudaStream_t stream)
{
  const int nt = g.topo.num_tiles;
  const int n0 = nt * 512;
  const int n1 = nt * 64;
  const int n2 = nt * 8;
  const int n3 = nt;
  constexpr float omega_l0 = 1.18f;
  constexpr float omega_l1 = 1.18f;
  constexpr float omega_l2 = 1.20f;
  constexpr float omega_l3 = 1.35f;

  k_mg_smooth_rbgs<3, true><<<grid_blocks(n0), 256, 0, stream>>>(
      g.topo, g.mg0.inv_diag.data(), g.mg0.px.data(), g.mg0.py.data(), g.mg0.pz.data(), r_in, z_out, 0, omega_l0);
  k_mg_smooth_rbgs<3, false><<<grid_blocks(n0), 256, 0, stream>>>(
      g.topo, g.mg0.inv_diag.data(), g.mg0.px.data(), g.mg0.py.data(), g.mg0.pz.data(), r_in, z_out, 1, omega_l0);

  k_mg_restrict_residual<3><<<grid_blocks(n1), 256, 0, stream>>>(g.topo,
                                                                 g.mg0.diag.data(),
                                                                 g.mg0.px.data(),
                                                                 g.mg0.py.data(),
                                                                 g.mg0.pz.data(),
                                                                 r_in,
                                                                 z_out,
                                                                 g.mg1.rhs.data());

  k_mg_smooth_rbgs<2, true><<<grid_blocks(n1), 256, 0, stream>>>(
      g.topo, g.mg1.inv_diag.data(), g.mg1.px.data(), g.mg1.py.data(), g.mg1.pz.data(), g.mg1.rhs.data(), g.mg1.x.data(), 0, omega_l1);
  k_mg_smooth_rbgs<2, false><<<grid_blocks(n1), 256, 0, stream>>>(
      g.topo, g.mg1.inv_diag.data(), g.mg1.px.data(), g.mg1.py.data(), g.mg1.pz.data(), g.mg1.rhs.data(), g.mg1.x.data(), 1, omega_l1);

  k_mg_restrict_residual<2><<<grid_blocks(n2), 256, 0, stream>>>(g.topo,
                                                                 g.mg1.diag.data(),
                                                                 g.mg1.px.data(),
                                                                 g.mg1.py.data(),
                                                                 g.mg1.pz.data(),
                                                                 g.mg1.rhs.data(),
                                                                 g.mg1.x.data(),
                                                                 g.mg2.rhs.data());

  k_mg_smooth_rbgs<1, true><<<grid_blocks(n2), 256, 0, stream>>>(
      g.topo, g.mg2.inv_diag.data(), g.mg2.px.data(), g.mg2.py.data(), g.mg2.pz.data(), g.mg2.rhs.data(), g.mg2.x.data(), 0, omega_l2);
  k_mg_smooth_rbgs<1, false><<<grid_blocks(n2), 256, 0, stream>>>(
      g.topo, g.mg2.inv_diag.data(), g.mg2.px.data(), g.mg2.py.data(), g.mg2.pz.data(), g.mg2.rhs.data(), g.mg2.x.data(), 1, omega_l2);

  k_mg_restrict_residual<1><<<grid_blocks(n3), 256, 0, stream>>>(g.topo,
                                                                 g.mg2.diag.data(),
                                                                 g.mg2.px.data(),
                                                                 g.mg2.py.data(),
                                                                 g.mg2.pz.data(),
                                                                 g.mg2.rhs.data(),
                                                                 g.mg2.x.data(),
                                                                 g.mg3.rhs.data());

  constexpr int coarse_sweeps = 48;
  if (n3 <= 512) {
    const int threads = std::min(256, std::max(32, n3));
    const size_t smem_bytes = size_t(n3) * 2 * sizeof(float);
    k_mg_solve_level3_shared<<<1, threads, smem_bytes, stream>>>(g.topo,
                                                                 g.mg3.diag.data(),
                                                                 g.mg3.inv_diag.data(),
                                                                 g.mg3.px.data(),
                                                                 g.mg3.py.data(),
                                                                 g.mg3.pz.data(),
                                                                 g.mg3.rhs.data(),
                                                                 g.mg3.x.data(),
                                                                 coarse_sweeps,
                                                                 omega_l3);
  }
  else {
    k_mg_smooth_rbgs<0, true><<<grid_blocks(n3), 256, 0, stream>>>(
        g.topo, g.mg3.inv_diag.data(), g.mg3.px.data(), g.mg3.py.data(), g.mg3.pz.data(), g.mg3.rhs.data(), g.mg3.x.data(), 0, omega_l3);
    for (int s = 1; s < 49; ++s) {
      k_mg_smooth_rbgs<0, false><<<grid_blocks(n3), 256, 0, stream>>>(
          g.topo, g.mg3.inv_diag.data(), g.mg3.px.data(), g.mg3.py.data(), g.mg3.pz.data(), g.mg3.rhs.data(), g.mg3.x.data(), s & 1, omega_l3);
    }
  }

  k_mg_prolongate_add<0><<<grid_blocks(n2), 256, 0, stream>>>(
      g.topo, g.mg2.diag.data(), g.mg3.x.data(), g.mg2.x.data());
  k_mg_smooth_rbgs<1, false><<<grid_blocks(n2), 256, 0, stream>>>(
      g.topo, g.mg2.inv_diag.data(), g.mg2.px.data(), g.mg2.py.data(), g.mg2.pz.data(), g.mg2.rhs.data(), g.mg2.x.data(), 1, omega_l2);
  k_mg_smooth_rbgs<1, false><<<grid_blocks(n2), 256, 0, stream>>>(
      g.topo, g.mg2.inv_diag.data(), g.mg2.px.data(), g.mg2.py.data(), g.mg2.pz.data(), g.mg2.rhs.data(), g.mg2.x.data(), 0, omega_l2);

  k_mg_prolongate_add<1><<<grid_blocks(n1), 256, 0, stream>>>(
      g.topo, g.mg1.diag.data(), g.mg2.x.data(), g.mg1.x.data());
  k_mg_smooth_rbgs<2, false><<<grid_blocks(n1), 256, 0, stream>>>(
      g.topo, g.mg1.inv_diag.data(), g.mg1.px.data(), g.mg1.py.data(), g.mg1.pz.data(), g.mg1.rhs.data(), g.mg1.x.data(), 1, omega_l1);
  k_mg_smooth_rbgs<2, false><<<grid_blocks(n1), 256, 0, stream>>>(
      g.topo, g.mg1.inv_diag.data(), g.mg1.px.data(), g.mg1.py.data(), g.mg1.pz.data(), g.mg1.rhs.data(), g.mg1.x.data(), 0, omega_l1);

  k_mg_prolongate_add<2><<<grid_blocks(n0), 256, 0, stream>>>(
      g.topo, g.mg0.diag.data(), g.mg1.x.data(), z_out);
  k_mg_smooth_rbgs<3, false><<<grid_blocks(n0), 256, 0, stream>>>(
      g.topo, g.mg0.inv_diag.data(), g.mg0.px.data(), g.mg0.py.data(), g.mg0.pz.data(), r_in, z_out, 1, omega_l0);
  k_mg_smooth_rbgs<3, false><<<grid_blocks(n0), 256, 0, stream>>>(
      g.topo, g.mg0.inv_diag.data(), g.mg0.px.data(), g.mg0.py.data(), g.mg0.pz.data(), r_in, z_out, 0, omega_l0);
}

static bool gpu_solve_variational_pressure(GpuSparseGrid &g,
                                           const FlipCudaSolverConfig &cfg,
                                           const bool has_boundaries,
                                           const float dt_sub,
                                           const bool write_to_visc,
                                           const bool allow_warm_start,
                                           const cudaStream_t stream,
                                           FlipCudaStepStats *stats,
                                           std::string &r_error,
                                           const float *d_dt_sub = nullptr,
                                           const int pt_count_hint = 0)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0 || dt_sub <= 1.0e-12f) {
    return true;
  }
  const int nvox = nt * TILE_VOXELS;
  const float rho0 = fmaxf(cfg.density, 1.0e-3f);
  const float p_scale = dt_sub / (rho0 * cfg.dx);
  const float inv_p_scale = (rho0 * cfg.dx) / dt_sub;
  const float p_scale_coef = 1.0f / (rho0 * cfg.dx);
  const float inv_p_scale_coef = rho0 * cfg.dx;

  cudaMemsetAsync(g.wall_detached.data(), 0, nvox * sizeof(uint8_t), stream);

  const int max_wall_passes = (!write_to_visc && cfg.wall_separation) ? 2 : 1;
  bool warm = allow_warm_start && cfg.warm_start_pressure && !write_to_visc;
  const CudaCoopCaps &caps = get_coop_caps();
  const bool use_coop = caps.supported;

  int total_iters = 0;
  double final_rel_res = 0.0;
  bool converged = true;
  bool breakdown = false;
  int fluid_cells = 0;
  double mean_div_before = 0.0;
  double max_div_before = 0.0;

  int32_t prev_n_act = 0;
  const bool zero_sync_wall_pass1 = (max_wall_passes > 1) && use_coop && (g.detail == nullptr);

  for (int wpass = 0; wpass < max_wall_passes; ++wpass) {
    const auto t_build0 = Clock::now();
    const bool gated_wpass1 = (wpass > 0 && zero_sync_wall_pass1);
    const int32_t *run_gate_ptr = gated_wpass1 ? &g.d_int_slots.data()[7] : nullptr;
    const int32_t *list_len_ptr = gated_wpass1 ? &g.d_int_slots.data()[6] : nullptr;
    const int32_t *build_tile_list =
        (wpass > 0 && use_coop && (gated_wpass1 || prev_n_act > 0)) ?
            g.active_dof_tiles_prev.data() :
            nullptr;
    const int build_tiles = gated_wpass1 ? nt : ((build_tile_list != nullptr) ? prev_n_act : nt);
    const bool want_assemble_stats = (!use_coop) || (!write_to_visc && stats != nullptr && wpass == 0);

    k_pressure_build_proj_sdf<<<build_tiles, TILE_VOXELS, 0, stream>>>(
        g.topo,
        build_tile_list,
        build_tiles,
        g.phi_surface.data(),
        g.phi_solid.data(),
        cfg.implicit_box_domain ? nullptr : g.phi_domain.data(),
        has_boundaries ? g.phi_pressuresurface.data() : nullptr,
        (wpass > 0) ? g.wall_detached.data() : nullptr,
        cfg.surface_extrapolation,
        g.phi_proj.data(),
        list_len_ptr,
        run_gate_ptr);

    k_pressure_init_slots<<<1, 1, 0, stream>>>(g.d_int_slots.data(),
                                               g.d_double_slots.data(),
                                               g.d_float_slots.data(),
                                               want_assemble_stats,
                                               use_coop,
                                               run_gate_ptr);

    const bool high_visc_post_proj =
        (!write_to_visc && ((cfg.viscosity * dt_sub) / (rho0 * cfg.dx * cfg.dx) > 0.05f));
    const float eff_dp = (cfg.particle_spacing > 1.0e-7f) ?
                             cfg.particle_spacing :
                             (cfg.dx / std::max(cfg.grid_scale, 1.0f));
    const float ratio = cfg.dx / std::max(eff_dp, 1.0e-7f);
    const float geom_ppc = std::max(1.0f, ratio * ratio * ratio);
    const float drift_rest_ppc =
        cfg.reseeding ?
            std::max(1.0f, std::min(float(std::max(cfg.target_particles_per_cell, 1)), geom_ppc)) :
            geom_ppc;
    const int64_t dom_nx = std::max<int64_t>(1, int64_t(cfg.domain_max_cell.x) - cfg.domain_min_cell.x);
    const int64_t dom_ny = std::max<int64_t>(1, int64_t(cfg.domain_max_cell.y) - cfg.domain_min_cell.y);
    const int64_t dom_nz = std::max<int64_t>(1, int64_t(cfg.domain_max_cell.z) - cfg.domain_min_cell.z);
    const bool closed_full_box =
        cfg.implicit_box_domain && (cfg.closed_bounds_mask == 0x3Fu) && (pt_count_hint > 0) &&
        (double(pt_count_hint) >= 0.80 * double(dom_nx * dom_ny * dom_nz) * double(drift_rest_ppc));
    const bool use_drift_comp = !cfg.enable_narrow_band && !high_visc_post_proj &&
                                !cfg.enable_particle_separation && !closed_full_box &&
                                !std::getenv("GN_FLIP_NO_DRIFT_COMP");
    k_pressure_assemble_variational<<<build_tiles, TILE_VOXELS, 0, stream>>>(
        g.topo,
        build_tile_list,
        build_tiles,
        g.phi_proj.data(),
        has_boundaries ? g.phi_pressuresurface.data() : nullptr,
        has_boundaries ? g.boundary_pressure.data() : nullptr,
        (cfg.surface_tension > 0.0f) ? g.surface_pressure.data() : nullptr,
        g.open_u.data(),
        g.open_v.data(),
        g.open_w.data(),
        g.vel_u.data(),
        g.vel_v.data(),
        g.vel_w.data(),
        g.solid_u.data(),
        g.solid_v.data(),
        g.solid_w.data(),
        g.density_cell.data(),
        g.goal_div.data(),
        rho0,
        cfg.varying_density,
        p_scale,
        g.mg0.diag.data(),
        g.mg0.dir_excess.data(),
        g.mg0.px.data(),
        g.mg0.py.data(),
        g.mg0.pz.data(),
        g.mg0.inv_diag.data(),
        g.mg0.rhs.data(),
        g.is_dof.data(),
        g.touches_wall.data(),
        want_assemble_stats ? &g.d_int_slots.data()[0] : nullptr,
        want_assemble_stats ? &g.d_double_slots.data()[0] : nullptr,
        want_assemble_stats ? &g.d_float_slots.data()[0] : nullptr,
        use_coop ? g.active_dof_tiles.data() : nullptr,
        use_coop ? g.active_tile_slot.data() : nullptr,
        use_coop ? &g.d_int_slots.data()[4] : nullptr,
        &g.d_int_slots.data()[1],
        &g.d_int_slots.data()[2],
        list_len_ptr,
        run_gate_ptr,
        d_dt_sub,
        p_scale_coef,
        use_drift_comp ? g.cell_start.data() : nullptr,
        use_drift_comp ? g.cell_end.data() : nullptr,
        drift_rest_ppc,
        dt_sub,
        g.phi_solid.data(),
        (wpass > 0) ? g.wall_detached.data() : nullptr);

    if (use_coop) {
      if (wpass == 0 && !write_to_visc && stats != nullptr) {
        k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                         g.d_int_slots.data(),
                                                         g.d_double_slots.data(),
                                                         g.d_float_slots.data(),
                                                         0,
                                                         g.d_stats_accum.data());
      }
    }
    else {
      int32_t fc_local = 0;
      double div_sum_local = 0.0;
      float div_max_local = 0.0f;
      int32_t *fc_dst = (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[0] : &fc_local;
      double *div_sum_dst =
          (g.pinned_scalars != nullptr) ? &g.pinned_scalars->double_slots[1] : &div_sum_local;
      float *div_max_dst =
          (g.pinned_scalars != nullptr) ? &g.pinned_scalars->float_slots[0] : &div_max_local;
      cudaMemcpyAsync(
          fc_dst, &g.d_int_slots.data()[0], sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      if (wpass == 0) {
        cudaMemcpyAsync(
            div_sum_dst, &g.d_double_slots.data()[0], sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(
            div_max_dst, &g.d_float_slots.data()[0], sizeof(float), cudaMemcpyDeviceToHost, stream);
      }
      cudaStreamSynchronize(stream);
      const int32_t fc_host = *fc_dst;
      if (wpass == 0) {
        fluid_cells = fc_host;
        mean_div_before = (fc_host > 0) ? (*div_sum_dst / double(fc_host)) : 0.0;
        max_div_before = double(*div_max_dst);
      }
      if (fc_host <= 0) {
        cudaMemsetAsync(g.mg0.x.data(), 0, nvox * sizeof(float), stream);
        break;
      }
    }

    /* Gauge fixing for completely sealed fluid domains (async on stream). */
    k_pressure_apply_pin<<<1, 1, 0, stream>>>(&g.d_int_slots.data()[1],
                                              &g.d_int_slots.data()[2],
                                              g.mg0.diag.data(),
                                              g.mg0.dir_excess.data(),
                                              g.mg0.inv_diag.data(),
                                              run_gate_ptr);

    /* Build 4..6-level Galerkin MG hierarchy (L0..L3 tile + L4/L5 sparse super-tile). */
    if (cfg.use_multigrid_preconditioner) {
      DeviceMgLevelView mg1_b = g.mg_view(g.mg1);
      DeviceMgLevelView mg2_b = g.mg_view(g.mg2);
      DeviceMgLevelView mg3_b = g.mg_view(g.mg3);
      k_mg_build_coarse_hierarchy<<<build_tiles, 64, 0, stream>>>(g.topo,
                                                                    build_tile_list,
                                                                    build_tiles,
                                                                    use_coop ? g.active_tile_slot.data() : nullptr,
                                                                    g.mg0.dir_excess.data(),
                                                                    g.mg0.px.data(),
                                                                    g.mg0.py.data(),
                                                                    g.mg0.pz.data(),
                                                                    mg1_b,
                                                                    mg2_b,
                                                                    mg3_b,
                                                                    list_len_ptr,
                                                                    run_gate_ptr);
      k_mg_finalize_all_coarse_diags<<<build_tiles, 64, 0, stream>>>(
          g.topo,
          build_tile_list,
          build_tiles,
          use_coop ? g.active_tile_slot.data() : nullptr,
          mg1_b,
          mg2_b,
          mg3_b,
          list_len_ptr,
          run_gate_ptr);
      if (g.mg4.count > 0) {
        DeviceMgSuperLevelView mg4_b = g.mg4.view();
        k_mg_build_super_matrix<<<grid_blocks(g.mg4.count), 256, 0, stream>>>(
            g.mg3.diag.data(),
            g.mg3.dir_excess.data(),
            g.mg3.px.data(),
            g.mg3.py.data(),
            g.mg3.pz.data(),
            mg4_b,
            use_coop ? g.active_tile_slot.data() : nullptr,
            run_gate_ptr);
        k_mg_finalize_super_diag<<<grid_blocks(g.mg4.count), 256, 0, stream>>>(
            mg4_b, run_gate_ptr);
        if (g.mg5.count > 0) {
          DeviceMgSuperLevelView mg5_b = g.mg5.view();
          k_mg_build_super_matrix<<<grid_blocks(g.mg5.count), 256, 0, stream>>>(
              g.mg4.diag.data(),
              g.mg4.dir_excess.data(),
              g.mg4.px.data(),
              g.mg4.py.data(),
              g.mg4.pz.data(),
              mg5_b,
              nullptr,
              run_gate_ptr);
          k_mg_finalize_super_diag<<<grid_blocks(g.mg5.count), 256, 0, stream>>>(
              mg5_b, run_gate_ptr);
        }
      }
    }
    if (!write_to_visc && stats != nullptr) {
      stats->pressure_build_ms += elapsed_ms_sync(t_build0, stream);
    }

    const auto t_solve0 = Clock::now();
    if (use_coop) {
      DeviceMgLevelView mg0_v = g.mg_view(g.mg0);
      DeviceMgLevelView mg1_v = g.mg_view(g.mg1);
      DeviceMgLevelView mg2_v = g.mg_view(g.mg2);
      DeviceMgLevelView mg3_v = g.mg_view(g.mg3);
      DeviceMgSuperLevelView mg4_v = g.mg4.view();
      DeviceMgSuperLevelView mg5_v = g.mg5.view();
      const float *prev_p_arg = g.pressure.data();
      float p_scale_arg = p_scale;
      bool init_from_warm_arg = (warm && wpass == 0);
      bool keep_prev_x_arg = (wpass > 0);
      double tol_arg = std::max(double(cfg.pressure_tolerance), 1.0e-9);
      int max_it_arg = std::max(1, cfg.pressure_max_iterations);
      float *r_arg = g.pcg_r.data();
      float *z_arg = g.pcg_z.data();
      float *p_arg = g.pcg_p.data();
      float *ap_arg = g.pcg_ap.data();
      const int32_t *active_tiles_arg = g.active_dof_tiles.data();
      const int32_t *active_tile_slot_arg = g.active_tile_slot.data();
      const int32_t *active_tile_count_arg = &g.d_int_slots.data()[4];
      DevicePcgControl *ctrl_arg = g.d_pcg_ctrl.data();
      DeviceGridTopo topo_arg = g.topo;
      const int32_t *run_gate_arg = run_gate_ptr;
      const float *d_dt_sub_arg = d_dt_sub;
      float p_scale_coef_arg = p_scale_coef;

      void *args[] = {
          &topo_arg,
          &mg0_v,
          &mg1_v,
          &mg2_v,
          &mg3_v,
          &mg4_v,
          &mg5_v,
          &prev_p_arg,
          &p_scale_arg,
          &init_from_warm_arg,
          &keep_prev_x_arg,
          &tol_arg,
          &max_it_arg,
          &r_arg,
          &z_arg,
          &p_arg,
          &ap_arg,
          &active_tiles_arg,
          &active_tile_slot_arg,
          &active_tile_count_arg,
          &ctrl_arg,
          &run_gate_arg,
          &d_dt_sub_arg,
          &p_scale_coef_arg,
      };
      const int max_blocks = cfg.use_multigrid_preconditioner ? caps.blocks_mg : caps.blocks_jacobi;
      const int launch_blocks = std::min(max_blocks, std::max(1, grid_blocks(nvox, 256)));
      const void *kernel_fn = cfg.use_multigrid_preconditioner ?
                                  reinterpret_cast<const void *>(k_pressure_pcg_persistent<true>) :
                                  reinterpret_cast<const void *>(k_pressure_pcg_persistent<false>);
      if (!check_cuda(cudaLaunchCooperativeKernel(
                          kernel_fn, dim3(launch_blocks), dim3(256), args, 0, stream),
                      "pressure_pcg_persistent",
                      r_error))
      {
        return false;
      }
      if (!write_to_visc && stats != nullptr) {
        k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                         g.d_int_slots.data(),
                                                         g.d_double_slots.data(),
                                                         g.d_float_slots.data(),
                                                         1,
                                                         g.d_stats_accum.data(),
                                                         run_gate_ptr);
      }
      if (!write_to_visc && stats != nullptr) {
        stats->pressure_solve_ms += elapsed_ms_sync(t_solve0, stream);
      }
      if (!write_to_visc && g.detail != nullptr) {
        g.detail->pres_wpasses++;
      }

      if (wpass + 1 < max_wall_passes) {
        const auto t_wall0 = Clock::now();
        cudaMemsetAsync(&g.d_int_slots.data()[3], 0, sizeof(int32_t), stream);
        const float neg_thresh = 1.0e-2f * rho0 * cfg.dx * p_scale;
        k_pressure_wall_separation<<<nt, TILE_VOXELS, 0, stream>>>(
            nt,
            g.active_dof_tiles.data(),
            &g.d_int_slots.data()[4],
            g.is_dof.data(),
            g.touches_wall.data(),
            g.mg0.x.data(),
            neg_thresh,
            g.wall_detached.data(),
            &g.d_int_slots.data()[3],
            d_dt_sub,
            0.01f);
        if (zero_sync_wall_pass1) {
          k_pressure_prepare_wall_pass1<<<std::max(1, grid_blocks(nt, 256)), 256, 0, stream>>>(
              nt,
              g.d_pcg_ctrl.data(),
              &g.d_int_slots.data()[3],
              &g.d_int_slots.data()[4],
              g.active_dof_tiles.data(),
              &g.d_int_slots.data()[6],
              g.active_dof_tiles_prev.data(),
              &g.d_int_slots.data()[7]);
          warm = true;
        }
        else {
          int32_t detached_local = 0;
          int32_t n_act_local = 0;
          DevicePcgControl ctrl_local{};
          int32_t *detached_dst =
              (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[3] : &detached_local;
          int32_t *n_act_dst =
              (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[4] : &n_act_local;
          DevicePcgControl *ctrl_dst =
              (g.pinned_scalars != nullptr) ? &g.pinned_scalars->pcg_ctrl : &ctrl_local;
          cudaMemcpyAsync(
              detached_dst, &g.d_int_slots.data()[3], sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
          cudaMemcpyAsync(
              n_act_dst, &g.d_int_slots.data()[4], sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
          cudaMemcpyAsync(
              ctrl_dst, g.d_pcg_ctrl.data(), sizeof(DevicePcgControl), cudaMemcpyDeviceToHost, stream);
          cudaStreamSynchronize(stream);
          if (!write_to_visc && g.detail != nullptr) {
            g.detail->pres_wall_ms += elapsed_ms(t_wall0);
          }
          if (ctrl_dst->converged == 0 || *detached_dst <= 0) {
            break;
          }
          if (!write_to_visc && g.detail != nullptr) {
            g.detail->pres_wall_triggers++;
          }
          prev_n_act = *n_act_dst;
          g.active_dof_tiles.swap(g.active_dof_tiles_prev);
          warm = true;
        }
      }
      else {
        break;
      }
    }
    else {
      if (wpass == 0) {
        if (warm) {
          k_scale_float<<<grid_blocks(nvox), 256, 0, stream>>>(
              g.pressure.data(), g.mg0.x.data(), nvox, (d_dt_sub != nullptr) ? p_scale_coef : p_scale, d_dt_sub);
        }
        else {
          cudaMemsetAsync(g.mg0.x.data(), 0, nvox * sizeof(float), stream);
        }
      }

      const double rhs_norm = std::sqrt(
          gpu_dot_pair(g, nvox, g.mg0.rhs.data(), g.mg0.rhs.data(), stream));
      if (rhs_norm <= 1.0e-15) {
        cudaMemsetAsync(g.mg0.x.data(), 0, nvox * sizeof(float), stream);
        final_rel_res = 0.0;
        converged = true;
        break;
      }

      if (warm || wpass > 0) {
        k_spmv_level<3><<<grid_blocks(nvox), 256, 0, stream>>>(g.topo,
                                                               g.mg0.diag.data(),
                                                               g.mg0.px.data(),
                                                               g.mg0.py.data(),
                                                               g.mg0.pz.data(),
                                                               g.mg0.x.data(),
                                                               g.pcg_ap.data());
        k_pcg_init_residual<<<grid_blocks(nvox), 256, 0, stream>>>(
            nvox, g.mg0.rhs.data(), g.pcg_ap.data(), g.pcg_r.data());
        const double warm_res = std::sqrt(
            gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data(), stream));
        if (!std::isfinite(warm_res) || warm_res > rhs_norm * 1.5) {
          cudaMemsetAsync(g.mg0.x.data(), 0, nvox * sizeof(float), stream);
          cudaMemcpyAsync(g.pcg_r.data(),
                          g.mg0.rhs.data(),
                          nvox * sizeof(float),
                          cudaMemcpyDeviceToDevice,
                          stream);
        }
      }
      else {
        cudaMemcpyAsync(
            g.pcg_r.data(), g.mg0.rhs.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }

      const double tol = std::max(double(cfg.pressure_tolerance), 1.0e-9);
      const double abs_tol = std::max(tol * rhs_norm, 1.0e-12);
      double r_norm = std::sqrt(gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data(), stream));
      final_rel_res = r_norm / rhs_norm;
      converged = (r_norm <= abs_tol);

      if (!converged) {
        if (cfg.use_multigrid_preconditioner) {
          gpu_mg_vcycle(g, g.pcg_r.data(), g.pcg_z.data(), stream);
        }
        else {
          k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, g.mg0.inv_diag.data(), g.pcg_r.data(), g.pcg_z.data());
        }
        cudaMemcpyAsync(
            g.pcg_p.data(), g.pcg_z.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        double rz = gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_z.data(), stream);

        const int max_it = std::max(1, cfg.pressure_max_iterations);
        for (int it = 0; it < max_it; ++it) {
          if (!std::isfinite(rz) || rz <= 1.0e-30) {
            if (r_norm > abs_tol) {
              breakdown = true;
            }
            break;
          }
          k_spmv_level<3><<<grid_blocks(nvox), 256, 0, stream>>>(g.topo,
                                                                 g.mg0.diag.data(),
                                                                 g.mg0.px.data(),
                                                                 g.mg0.py.data(),
                                                                 g.mg0.pz.data(),
                                                                 g.pcg_p.data(),
                                                                 g.pcg_ap.data());
          const double pAp = gpu_dot_pair(g, nvox, g.pcg_p.data(), g.pcg_ap.data(), stream);
          if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
            breakdown = true;
            break;
          }
          const float alpha = float(rz / pAp);
          k_pcg_update_xr<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, alpha, g.pcg_p.data(), g.pcg_ap.data(), g.mg0.x.data(), g.pcg_r.data());
          total_iters++;

          r_norm = std::sqrt(gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data(), stream));
          final_rel_res = r_norm / rhs_norm;
          if (r_norm <= abs_tol) {
            converged = true;
            break;
          }

          if (cfg.use_multigrid_preconditioner) {
            gpu_mg_vcycle(g, g.pcg_r.data(), g.pcg_z.data(), stream);
          }
          else {
            k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
                nvox, g.mg0.inv_diag.data(), g.pcg_r.data(), g.pcg_z.data());
          }
          const double rz_new = gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_z.data(), stream);
          if (!std::isfinite(rz_new) || rz_new <= 0.0) {
            breakdown = true;
            break;
          }
          const float beta = float(rz_new / rz);
          k_pcg_update_p<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, beta, g.pcg_z.data(), g.pcg_p.data());
          rz = rz_new;
        }
      }
      if (!write_to_visc && stats != nullptr) {
        stats->pressure_solve_ms += elapsed_ms_sync(t_solve0, stream);
      }

      if (wpass + 1 < max_wall_passes && converged) {
        cudaMemsetAsync(&g.d_int_slots.data()[3], 0, sizeof(int32_t), stream);
        const float neg_thresh = 1.0e-2f * rho0 * cfg.dx * p_scale;
        k_pressure_wall_separation<<<nt, TILE_VOXELS, 0, stream>>>(
            nt,
            nullptr,
            nullptr,
            g.is_dof.data(),
            g.touches_wall.data(),
            g.mg0.x.data(),
            neg_thresh,
            g.wall_detached.data(),
            &g.d_int_slots.data()[3],
            d_dt_sub,
            0.01f);
        int32_t detached_local = 0;
        int32_t *detached_dst =
            (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[3] : &detached_local;
        cudaMemcpyAsync(
            detached_dst, &g.d_int_slots.data()[3], sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (*detached_dst <= 0) {
          break;
        }
        warm = true;
      }
      else {
        break;
      }
    }
  }

  /* Project MAC velocity and measure post-projection divergence. */
  const auto t_proj0 = Clock::now();
  k_pressure_project_velocity<<<nt, TILE_VOXELS, 0, stream>>>(
      g.topo,
      g.phi_proj.data(),
      g.is_dof.data(),
      has_boundaries ? g.phi_pressuresurface.data() : nullptr,
      has_boundaries ? g.boundary_pressure.data() : nullptr,
      (cfg.surface_tension > 0.0f) ? g.surface_pressure.data() : nullptr,
      g.open_u.data(),
      g.open_v.data(),
      g.open_w.data(),
      g.solid_u.data(),
      g.solid_v.data(),
      g.solid_w.data(),
      g.density_cell.data(),
      rho0,
      cfg.varying_density,
      p_scale,
      inv_p_scale,
      g.mg0.x.data(),
      write_to_visc,
      g.pressure.data(),
      g.visc_pressure.data(),
      g.vel_u.data(),
      g.vel_v.data(),
      g.vel_w.data(),
      g.valid_u.data(),
      g.valid_v.data(),
      g.valid_w.data(),
      d_dt_sub,
      p_scale_coef,
      inv_p_scale_coef,
      g.phi_solid.data(),
      (max_wall_passes > 1) ? g.wall_detached.data() : nullptr);

  if (!write_to_visc && stats != nullptr) {
    cudaMemsetAsync(g.d_double_slots.data(), 0, sizeof(double), stream);
    cudaMemsetAsync(g.d_float_slots.data(), 0, sizeof(float), stream);
    k_pressure_measure_post_div<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                g.is_dof.data(),
                                                                g.open_u.data(),
                                                                g.open_v.data(),
                                                                g.open_w.data(),
                                                                g.vel_u.data(),
                                                                g.vel_v.data(),
                                                                g.vel_w.data(),
                                                                g.solid_u.data(),
                                                                g.solid_v.data(),
                                                                g.solid_w.data(),
                                                                &g.d_double_slots.data()[0],
                                                                &g.d_float_slots.data()[0]);
    if (use_coop) {
      k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                       g.d_int_slots.data(),
                                                       g.d_double_slots.data(),
                                                       g.d_float_slots.data(),
                                                       2,
                                                       g.d_stats_accum.data());
      stats->pressure_project_ms += elapsed_ms(t_proj0);
    }
    else {
      double div_after_local = 0.0;
      float div_max_local = 0.0f;
      double *div_after_dst =
          (g.pinned_scalars != nullptr) ? &g.pinned_scalars->double_slots[1] : &div_after_local;
      float *div_max_dst =
          (g.pinned_scalars != nullptr) ? &g.pinned_scalars->float_slots[0] : &div_max_local;
      cudaMemcpyAsync(
          div_after_dst, &g.d_double_slots.data()[0], sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(
          div_max_dst, &g.d_float_slots.data()[0], sizeof(float), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      stats->pressure_project_ms += elapsed_ms(t_proj0);
      stats->fluid_cells = fluid_cells;
      stats->pressure_iterations += total_iters;
      stats->pressure_relative_residual = final_rel_res;
      stats->mean_div_before = mean_div_before;
      stats->max_div_before = max_div_before;
      stats->mean_div_after = (fluid_cells > 0) ? (*div_after_dst / double(fluid_cells)) : 0.0;
      stats->max_div_after = double(*div_max_dst);
      stats->pressure_converged = stats->pressure_converged && converged;
      stats->pressure_breakdown = stats->pressure_breakdown || breakdown;
    }
  }

  return check_cuda(cudaGetLastError(), "solve_variational_pressure", r_error);
}

static bool gpu_solve_variational_viscosity(GpuSparseGrid &g,
                                            const FlipCudaSolverConfig &cfg,
                                            const bool has_boundaries,
                                            const float dt_sub,
                                            const cudaStream_t stream,
                                            FlipCudaStepStats *stats,
                                            std::string &r_error,
                                            const float *d_dt_sub = nullptr)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0 || dt_sub <= 1.0e-12f) {
    return true;
  }
  const int nvox = nt * TILE_VOXELS;
  const float rho0 = fmaxf(cfg.density, 1.0e-3f);
  float max_mu = cfg.viscosity;
  if (cfg.varying_viscosity) {
    cudaMemsetAsync(g.d_float_slots.data(), 0, sizeof(float), stream);
    k_reduce_max_float<<<std::min(grid_blocks(nvox), 1024), 256, 0, stream>>>(
        nvox, g.viscosity_cell.data(), g.d_float_slots.data());
    float *mu_dst = (g.pinned_scalars != nullptr) ? &g.pinned_scalars->float_slots[1] : &max_mu;
    cudaMemcpyAsync(mu_dst, g.d_float_slots.data(), sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    max_mu = *mu_dst;
  }
  const float visc_cfl = (max_mu * dt_sub) / (rho0 * cfg.dx * cfg.dx);
  if (max_mu <= 1.0e-6f || visc_cfl < 1.0e-7f) {
    cudaMemsetAsync(g.visc_pressure.data(), 0, nvox * sizeof(float), stream);
    return true;
  }

  const auto t0 = Clock::now();
  /* Pre-viscosity divergence projection (Batty & Bridson 2008): essential for moderate/high
   * viscosity (honey, cream, lava) so impact velocities become divergence-free BEFORE viscosity
   * brakes them into cohesive coiling ribbons, rather than post-viscosity pressure blasting
   * inviscid splashes off colliders and floors. */
  if (cfg.pre_project_viscosity || visc_cfl > 0.05f) {
    if (!gpu_solve_variational_pressure(
            g, cfg, has_boundaries, dt_sub, true, false, stream, nullptr, r_error, d_dt_sub))
    {
      return false;
    }
    if (!gpu_extrapolate_mac(
            g, 2, false, (cfg.velocity_transfer == 1), has_boundaries, stream, r_error))
    {
      return false;
    }
  }
  else {
    cudaMemsetAsync(g.visc_pressure.data(), 0, nvox * sizeof(float), stream);
  }

  /* Wall slip is applied symmetrically via edge weights `(1 - wall_slip)` in
   * `k_viscosity_prepare_stencils` for both colliders and closed domain walls, preserving exact
   * SPD stiffness while coupling moving colliders cleanly through `g.solid_u/v/w`. */
  const float *s_u = g.solid_u.data();
  const float *s_v = g.solid_v.data();
  const float *s_w = g.solid_w.data();
  const float eff_wall_slip = cfg.enable_slip ? fclamp(cfg.slip_scale, 0.0f, 1.0f) : 0.0f;

  const float dt_inv_dx2 = dt_sub / (cfg.dx * cfg.dx);
  const float inv_dx2 = 1.0f / (cfg.dx * cfg.dx);
  k_viscosity_prepare_stencils<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                               g.phi_surface.data(),
                                                               g.phi_solid.data(),
                                                               g.viscosity_cell.data(),
                                                               cfg.viscosity,
                                                               cfg.varying_viscosity,
                                                               eff_wall_slip,
                                                               g.visc_vol_c.data(),
                                                               g.visc_mu_c.data(),
                                                               g.visc_mv_xy.data(),
                                                               g.visc_mv_xz.data(),
                                                               g.visc_mv_yz.data());
  k_viscosity_fill_dirichlet_bc<<<grid_blocks(nvox), 256, 0, stream>>>(nvox,
                                                                       g.open_u.data(),
                                                                       g.open_v.data(),
                                                                       g.open_w.data(),
                                                                       s_u,
                                                                       s_v,
                                                                       s_w,
                                                                       g.visc_bc_u.data(),
                                                                       g.visc_bc_v.data(),
                                                                       g.visc_bc_w.data());
  k_viscosity_build_system<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                           g.open_u.data(),
                                                           g.open_v.data(),
                                                           g.open_w.data(),
                                                           g.surf_u.data(),
                                                           g.surf_v.data(),
                                                           g.surf_w.data(),
                                                           g.phi_solid.data(),
                                                           s_u,
                                                           s_v,
                                                           s_w,
                                                           eff_wall_slip,
                                                           g.density_cell.data(),
                                                           cfg.density,
                                                           cfg.varying_density,
                                                           g.visc_vol_c.data(),
                                                           g.visc_mu_c.data(),
                                                           g.visc_mv_xy.data(),
                                                           g.visc_mv_xz.data(),
                                                           g.visc_mv_yz.data(),
                                                           g.vel_u.data(),
                                                           g.vel_v.data(),
                                                           g.vel_w.data(),
                                                           g.visc_bc_u.data(),
                                                           g.visc_bc_v.data(),
                                                           g.visc_bc_w.data(),
                                                           dt_inv_dx2,
                                                           g.visc_act_u.data(),
                                                           g.visc_act_v.data(),
                                                           g.visc_act_w.data(),
                                                           g.visc_mass_u.data(),
                                                           g.visc_mass_v.data(),
                                                           g.visc_mass_w.data(),
                                                           g.visc_invd_u.data(),
                                                           g.visc_invd_v.data(),
                                                           g.visc_invd_w.data(),
                                                           g.visc_rhs_u.data(),
                                                           g.visc_rhs_v.data(),
                                                           g.visc_rhs_w.data(),
                                                           g.visc_x_u.data(),
                                                           g.visc_x_v.data(),
                                                           g.visc_x_w.data(),
                                                           d_dt_sub,
                                                           inv_dx2);

  const CudaCoopCaps &caps = get_coop_caps();
  if (caps.supported) {
    /* Compact active viscosity tiles (skips 60-80% empty air tiles) & zero inactive search dirs. */
    int32_t *d_visc_act_cnt = g.d_int_slots.data() + 10;
    cudaMemsetAsync(d_visc_act_cnt, 0, sizeof(int32_t), stream);
    k_viscosity_compact_active_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        g.visc_act_u.data(),
        g.visc_act_v.data(),
        g.visc_act_w.data(),
        g.visc_p_u.data(),
        g.visc_p_v.data(),
        g.visc_p_w.data(),
        g.visc_active_tiles.data(),
        g.visc_active_tile_slot.data(),
        d_visc_act_cnt);

    const bool use_visc_mg = (visc_cfl > 0.25f) && (caps.blocks_visc_mg > 0) &&
                             (g.visc_mg1[0].diag.data() != nullptr) &&
                             (std::getenv("BLENDER_FLIP_DISABLE_VISC_MG") == nullptr);
    if (use_visc_mg) {
      const uint8_t *act_arr[3] = {
          g.visc_act_u.data(), g.visc_act_v.data(), g.visc_act_w.data()};
      const float *mass_arr[3] = {
          g.visc_mass_u.data(), g.visc_mass_v.data(), g.visc_mass_w.data()};
      for (int axis = 0; axis < 3; ++axis) {
        k_viscosity_extract_mg0_axis<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                     axis,
                                                                     g.visc_active_tile_slot.data(),
                                                                     act_arr[axis],
                                                                     mass_arr[axis],
                                                                     g.visc_vol_c.data(),
                                                                     g.visc_mu_c.data(),
                                                                     g.visc_mv_xy.data(),
                                                                     g.visc_mv_xz.data(),
                                                                     g.visc_mv_yz.data(),
                                                                     dt_inv_dx2,
                                                                     g.mg0.dir_excess.data(),
                                                                     g.mg0.px.data(),
                                                                     g.mg0.py.data(),
                                                                     g.mg0.pz.data(),
                                                                     d_dt_sub,
                                                                     inv_dx2);
        k_mg_build_coarse_hierarchy<<<nt, 64, 0, stream>>>(g.topo,
                                                           nullptr,
                                                           nt,
                                                           g.visc_active_tile_slot.data(),
                                                           g.mg0.dir_excess.data(),
                                                           g.mg0.px.data(),
                                                           g.mg0.py.data(),
                                                           g.mg0.pz.data(),
                                                           g.mg_view(g.visc_mg1[axis]),
                                                           g.mg_view(g.visc_mg2[axis]),
                                                           g.mg_view(g.visc_mg3[axis]));
        k_mg_finalize_all_coarse_diags<<<nt, 64, 0, stream>>>(g.topo,
                                                              nullptr,
                                                              nt,
                                                              g.visc_active_tile_slot.data(),
                                                              g.mg_view(g.visc_mg1[axis]),
                                                              g.mg_view(g.visc_mg2[axis]),
                                                              g.mg_view(g.visc_mg3[axis]));
      }
    }

    DeviceGridTopo topo_arg = g.topo;
    const uint8_t *au = g.visc_act_u.data();
    const uint8_t *av = g.visc_act_v.data();
    const uint8_t *aw = g.visc_act_w.data();
    const float *mu = g.visc_mass_u.data();
    const float *mv = g.visc_mass_v.data();
    const float *mw = g.visc_mass_w.data();
    const float *iu = g.visc_invd_u.data();
    const float *iv = g.visc_invd_v.data();
    const float *iw = g.visc_invd_w.data();
    const float *vc = g.visc_vol_c.data();
    const float *mc = g.visc_mu_c.data();
    const float *mxy = g.visc_mv_xy.data();
    const float *mxz = g.visc_mv_xz.data();
    const float *myz = g.visc_mv_yz.data();
    const float *ru_rhs = g.visc_rhs_u.data();
    const float *rv_rhs = g.visc_rhs_v.data();
    const float *rw_rhs = g.visc_rhs_w.data();
    float dt_inv_arg = dt_inv_dx2;
    double tol_arg = std::max(double(cfg.viscosity_tolerance),
                              (visc_cfl > 1.0f) ? 2.0e-4 : 1.0e-9);
    int max_it_arg = std::max(
        1, std::min(cfg.viscosity_max_iterations, (visc_cfl > 1.0f) ? 800 : cfg.viscosity_max_iterations));
    float *xu = g.visc_x_u.data();
    float *xv = g.visc_x_v.data();
    float *xw = g.visc_x_w.data();
    float *ru = g.visc_r_u.data();
    float *rv = g.visc_r_v.data();
    float *rw = g.visc_r_w.data();
    float *zu = g.visc_z_u.data();
    float *zv = g.visc_z_v.data();
    float *zw = g.visc_z_w.data();
    float *pu = g.visc_p_u.data();
    float *pv = g.visc_p_v.data();
    float *pw = g.visc_p_w.data();
    float *apu = g.visc_ap_u.data();
    float *apv = g.visc_ap_v.data();
    float *apw = g.visc_ap_w.data();
    DeviceMgLevelView mg1_u = g.mg_view(g.visc_mg1[0]);
    DeviceMgLevelView mg1_v = g.mg_view(g.visc_mg1[1]);
    DeviceMgLevelView mg1_w = g.mg_view(g.visc_mg1[2]);
    DeviceMgLevelView mg2_u = g.mg_view(g.visc_mg2[0]);
    DeviceMgLevelView mg2_v = g.mg_view(g.visc_mg2[1]);
    DeviceMgLevelView mg2_w = g.mg_view(g.visc_mg2[2]);
    DeviceMgLevelView mg3_u = g.mg_view(g.visc_mg3[0]);
    DeviceMgLevelView mg3_v = g.mg_view(g.visc_mg3[1]);
    DeviceMgLevelView mg3_w = g.mg_view(g.visc_mg3[2]);
    const int32_t *act_tiles_arg = g.visc_active_tiles.data();
    const int32_t *act_slot_arg = g.visc_active_tile_slot.data();
    const int32_t *act_cnt_arg = d_visc_act_cnt;
    DevicePcgControl *ctrl_arg = g.d_pcg_ctrl.data();
    const float *d_dt_sub_arg = d_dt_sub;
    float inv_dx2_arg = inv_dx2;

    void *args[] = {
        &topo_arg,
        &au, &av, &aw,
        &mu, &mv, &mw,
        &iu, &iv, &iw,
        &vc, &mc, &mxy, &mxz, &myz,
        &ru_rhs, &rv_rhs, &rw_rhs,
        &dt_inv_arg,
        &tol_arg,
        &max_it_arg,
        &xu, &xv, &xw,
        &ru, &rv, &rw,
        &zu, &zv, &zw,
        &pu, &pv, &pw,
        &apu, &apv, &apw,
        &mg1_u, &mg1_v, &mg1_w,
        &mg2_u, &mg2_v, &mg2_w,
        &mg3_u, &mg3_v, &mg3_w,
        &act_tiles_arg,
        &act_slot_arg,
        &act_cnt_arg,
        &ctrl_arg,
        &d_dt_sub_arg,
        &inv_dx2_arg,
    };
    const int max_blocks = use_visc_mg ? caps.blocks_visc_mg : caps.blocks_visc;
    const int launch_blocks = std::min(max_blocks, std::max(1, grid_blocks(nvox, 256)));
    const void *kernel_fn = use_visc_mg ?
                                reinterpret_cast<const void *>(k_viscosity_pcg_persistent<true>) :
                                reinterpret_cast<const void *>(k_viscosity_pcg_persistent<false>);
    if (!check_cuda(cudaLaunchCooperativeKernel(
                        kernel_fn,
                        dim3(launch_blocks),
                        dim3(256),
                        args,
                        0,
                        stream),
                    "viscosity_pcg_persistent",
                    r_error))
    {
      return false;
    }
    if (stats != nullptr) {
      k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                       g.d_int_slots.data(),
                                                       g.d_double_slots.data(),
                                                       g.d_float_slots.data(),
                                                       3,
                                                       g.d_stats_accum.data());
    }
    k_viscosity_commit<<<grid_blocks(nvox), 256, 0, stream>>>(nvox,
                                                              g.visc_act_u.data(),
                                                              g.visc_act_v.data(),
                                                              g.visc_act_w.data(),
                                                              g.visc_x_u.data(),
                                                              g.visc_x_v.data(),
                                                              g.visc_x_w.data(),
                                                              g.vel_u.data(),
                                                              g.vel_v.data(),
                                                              g.vel_w.data());
    if (stats != nullptr) {
      stats->viscosity_ms += elapsed_ms(t0);
    }
  }
  else {
    const double rhs_norm = std::sqrt(gpu_dot_triple(g,
                                                     nvox,
                                                     g.visc_rhs_u.data(),
                                                     g.visc_rhs_u.data(),
                                                     g.visc_rhs_v.data(),
                                                     g.visc_rhs_v.data(),
                                                     g.visc_rhs_w.data(),
                                                     g.visc_rhs_w.data(),
                                                     stream));
    int iters = 0;
    double rel_res = 0.0;
    bool converged = true;
    bool breakdown = false;

    if (rhs_norm > 1.0e-15) {
      k_viscosity_spmv<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                       g.visc_act_u.data(),
                                                       g.visc_act_v.data(),
                                                       g.visc_act_w.data(),
                                                       g.visc_mass_u.data(),
                                                       g.visc_mass_v.data(),
                                                       g.visc_mass_w.data(),
                                                       g.visc_vol_c.data(),
                                                       g.visc_mu_c.data(),
                                                       g.visc_mv_xy.data(),
                                                       g.visc_mv_xz.data(),
                                                       g.visc_mv_yz.data(),
                                                       g.visc_x_u.data(),
                                                       g.visc_x_v.data(),
                                                       g.visc_x_w.data(),
                                                       dt_inv_dx2,
                                                       g.visc_ap_u.data(),
                                                       g.visc_ap_v.data(),
                                                       g.visc_ap_w.data(),
                                                       d_dt_sub,
                                                       inv_dx2);
      k_pcg_init_residual<<<grid_blocks(nvox), 256, 0, stream>>>(
          nvox, g.visc_rhs_u.data(), g.visc_ap_u.data(), g.visc_r_u.data());
      k_pcg_init_residual<<<grid_blocks(nvox), 256, 0, stream>>>(
          nvox, g.visc_rhs_v.data(), g.visc_ap_v.data(), g.visc_r_v.data());
      k_pcg_init_residual<<<grid_blocks(nvox), 256, 0, stream>>>(
          nvox, g.visc_rhs_w.data(), g.visc_ap_w.data(), g.visc_r_w.data());

      const double tol = std::max(double(cfg.viscosity_tolerance), 1.0e-9);
      const double abs_tol = std::max(tol * rhs_norm, 1.0e-12);
      double r_norm = std::sqrt(gpu_dot_triple(g,
                                               nvox,
                                               g.visc_r_u.data(),
                                               g.visc_r_u.data(),
                                               g.visc_r_v.data(),
                                               g.visc_r_v.data(),
                                               g.visc_r_w.data(),
                                               g.visc_r_w.data(),
                                               stream));
      rel_res = r_norm / rhs_norm;
      converged = (r_norm <= abs_tol);

      if (!converged) {
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
            nvox, g.visc_invd_u.data(), g.visc_r_u.data(), g.visc_z_u.data());
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
            nvox, g.visc_invd_v.data(), g.visc_r_v.data(), g.visc_z_v.data());
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
            nvox, g.visc_invd_w.data(), g.visc_r_w.data(), g.visc_z_w.data());
        cudaMemcpyAsync(g.visc_p_u.data(),
                        g.visc_z_u.data(),
                        nvox * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream);
        cudaMemcpyAsync(g.visc_p_v.data(),
                        g.visc_z_v.data(),
                        nvox * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream);
        cudaMemcpyAsync(g.visc_p_w.data(),
                        g.visc_z_w.data(),
                        nvox * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream);

        double rz = gpu_dot_triple(g,
                                   nvox,
                                   g.visc_r_u.data(),
                                   g.visc_z_u.data(),
                                   g.visc_r_v.data(),
                                   g.visc_z_v.data(),
                                   g.visc_r_w.data(),
                                   g.visc_z_w.data(),
                                   stream);
        const int max_it = std::max(1, cfg.viscosity_max_iterations);
        for (int it = 0; it < max_it; ++it) {
          if (!std::isfinite(rz) || rz <= 1.0e-30) {
            if (r_norm > abs_tol) {
              breakdown = true;
            }
            break;
          }
          k_viscosity_spmv<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                           g.visc_act_u.data(),
                                                           g.visc_act_v.data(),
                                                           g.visc_act_w.data(),
                                                           g.visc_mass_u.data(),
                                                           g.visc_mass_v.data(),
                                                           g.visc_mass_w.data(),
                                                           g.visc_vol_c.data(),
                                                           g.visc_mu_c.data(),
                                                           g.visc_mv_xy.data(),
                                                           g.visc_mv_xz.data(),
                                                           g.visc_mv_yz.data(),
                                                           g.visc_p_u.data(),
                                                           g.visc_p_v.data(),
                                                           g.visc_p_w.data(),
                                                           dt_inv_dx2,
                                                           g.visc_ap_u.data(),
                                                           g.visc_ap_v.data(),
                                                           g.visc_ap_w.data(),
                                                           d_dt_sub,
                                                           inv_dx2);
          const double pAp = gpu_dot_triple(g,
                                            nvox,
                                            g.visc_p_u.data(),
                                            g.visc_ap_u.data(),
                                            g.visc_p_v.data(),
                                            g.visc_ap_v.data(),
                                            g.visc_p_w.data(),
                                            g.visc_ap_w.data(),
                                            stream);
          if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
            breakdown = true;
            break;
          }
          const float alpha = float(rz / pAp);
          k_pcg_update_xr<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, alpha, g.visc_p_u.data(), g.visc_ap_u.data(), g.visc_x_u.data(), g.visc_r_u.data());
          k_pcg_update_xr<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, alpha, g.visc_p_v.data(), g.visc_ap_v.data(), g.visc_x_v.data(), g.visc_r_v.data());
          k_pcg_update_xr<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, alpha, g.visc_p_w.data(), g.visc_ap_w.data(), g.visc_x_w.data(), g.visc_r_w.data());
          iters++;

          r_norm = std::sqrt(gpu_dot_triple(g,
                                            nvox,
                                            g.visc_r_u.data(),
                                            g.visc_r_u.data(),
                                            g.visc_r_v.data(),
                                            g.visc_r_v.data(),
                                            g.visc_r_w.data(),
                                            g.visc_r_w.data(),
                                            stream));
          rel_res = r_norm / rhs_norm;
          if (r_norm <= abs_tol) {
            converged = true;
            break;
          }
          k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, g.visc_invd_u.data(), g.visc_r_u.data(), g.visc_z_u.data());
          k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, g.visc_invd_v.data(), g.visc_r_v.data(), g.visc_z_v.data());
          k_pcg_jacobi_apply<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, g.visc_invd_w.data(), g.visc_r_w.data(), g.visc_z_w.data());
          const double rz_new = gpu_dot_triple(g,
                                               nvox,
                                               g.visc_r_u.data(),
                                               g.visc_z_u.data(),
                                               g.visc_r_v.data(),
                                               g.visc_z_v.data(),
                                               g.visc_r_w.data(),
                                               g.visc_z_w.data(),
                                               stream);
          if (!std::isfinite(rz_new) || rz_new <= 0.0) {
            breakdown = true;
            break;
          }
          const float beta = float(rz_new / rz);
          k_pcg_update_p<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, beta, g.visc_z_u.data(), g.visc_p_u.data());
          k_pcg_update_p<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, beta, g.visc_z_v.data(), g.visc_p_v.data());
          k_pcg_update_p<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox, beta, g.visc_z_w.data(), g.visc_p_w.data());
          rz = rz_new;
        }
      }

      k_viscosity_commit<<<grid_blocks(nvox), 256, 0, stream>>>(nvox,
                                                                g.visc_act_u.data(),
                                                                g.visc_act_v.data(),
                                                                g.visc_act_w.data(),
                                                                g.visc_x_u.data(),
                                                                g.visc_x_v.data(),
                                                                g.visc_x_w.data(),
                                                                g.vel_u.data(),
                                                                g.vel_v.data(),
                                                                g.vel_w.data());
    }
    if (stats != nullptr) {
      stats->viscosity_ms += elapsed_ms(t0);
      stats->viscosity_iterations += iters;
      stats->viscosity_relative_residual = rel_res;
      stats->viscosity_converged = stats->viscosity_converged && converged;
      stats->viscosity_breakdown = stats->viscosity_breakdown || breakdown;
    }
  }
  return check_cuda(cudaGetLastError(), "solve_variational_viscosity", r_error);
}

/** Rebuild sparse 8x8x8 active tile topology in VRAM, preserving dynamic state & input VDBs. */
static inline int compute_particle_halo_cells(const FlipCudaSolverConfig &cfg,
                                              const float phys_cfl_number)
{
  if (!cfg.enable_narrow_band && !cfg.export_surface_tiles && !cfg.export_velocity_tiles) {
    return std::clamp(cfg.extrapolation_layers, 2, 3);
  }
  const int extrap_cells = std::max(cfg.extrapolation_layers,
                                    cfg.auto_extrapolate_cfl ?
                                        int(std::ceil(1.25f * phys_cfl_number)) + 2 :
                                        0);
  return std::clamp(
      std::max(extrap_cells, cfg.enable_narrow_band ? int(std::ceil(cfg.narrow_band_width)) + 2 : 3) +
          1,
      4,
      9);
}

static bool gpu_build_single_mg_super_level(GpuSparseGrid &g,
                                            const int3 *fine_coords,
                                            const int fine_n,
                                            GpuMgSuperLevel &dst,
                                            const cudaStream_t stream,
                                            std::string &r_error)
{
  dst.count = 0;
  if (fine_n <= 512) {
    return true;
  }
  const uint32_t build_cap = next_pow2_u32(std::max<uint32_t>(64u, uint32_t(fine_n) * 2u));
  const uint32_t build_mask = build_cap - 1u;
  if (!g.build_keys_b.ensure(build_cap) || !g.valid_flags.ensure(build_cap) ||
      !g.compact_keys.ensure(build_cap) || !g.sorted_keys.ensure(build_cap) ||
      !g.d_num_selected.ensure(1))
  {
    r_error = "FLIP CUDA: OOM building MG super-tile level hash";
    return false;
  }
  if (!check_cuda(cudaMemsetAsync(g.build_keys_b.data(), 0xFF, build_cap * sizeof(uint64_t), stream),
                  "mg super memset",
                  r_error))
  {
    return false;
  }
  k_mg_insert_super_keys<<<grid_blocks(fine_n), 256, 0, stream>>>(
      fine_coords, fine_n, g.build_keys_b.data(), build_mask);
  k_mark_valid_hash_slots<<<grid_blocks(int(build_cap)), 256, 0, stream>>>(
      g.build_keys_b.data(), g.valid_flags.data(), build_cap);

  size_t temp_bytes = 0;
  if (!check_cuda(cub::DeviceSelect::Flagged(nullptr,
                                             temp_bytes,
                                             g.build_keys_b.data(),
                                             g.valid_flags.data(),
                                             g.compact_keys.data(),
                                             g.d_num_selected.data(),
                                             int(build_cap),
                                             stream),
                  "mg super select query",
                  r_error) ||
      !ensure_cub_temp(g.cub_temp, temp_bytes) ||
      !check_cuda(cub::DeviceSelect::Flagged(g.cub_temp.data(),
                                             temp_bytes,
                                             g.build_keys_b.data(),
                                             g.valid_flags.data(),
                                             g.compact_keys.data(),
                                             g.d_num_selected.data(),
                                             int(build_cap),
                                             stream),
                  "mg super select",
                  r_error))
  {
    return false;
  }
  int32_t nc_local = 0;
  int32_t *nc_dst = (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[6] : &nc_local;
  if (!check_cuda(cudaMemcpyAsync(
                      nc_dst, g.d_num_selected.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                  "mg super count readback",
                  r_error) ||
      !check_cuda(cudaStreamSynchronize(stream), "mg super count sync", r_error))
  {
    return false;
  }
  const int nc = *nc_dst;
  if (nc <= 0) {
    return true;
  }

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(nullptr,
                                                 temp_bytes,
                                                 g.compact_keys.data(),
                                                 g.sorted_keys.data(),
                                                 nc,
                                                 0,
                                                 sizeof(uint64_t) * 8,
                                                 stream),
                  "mg super sort query",
                  r_error) ||
      !ensure_cub_temp(g.cub_temp, temp_bytes) ||
      !check_cuda(cub::DeviceRadixSort::SortKeys(g.cub_temp.data(),
                                                 temp_bytes,
                                                 g.compact_keys.data(),
                                                 g.sorted_keys.data(),
                                                 nc,
                                                 0,
                                                 sizeof(uint64_t) * 8,
                                                 stream),
                  "mg super sort",
                  r_error))
  {
    return false;
  }

  const uint32_t hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(nc) * 4u));
  if (!dst.ensure_data(nc, fine_n) || !dst.hash_keys.ensure(hcap) || !dst.hash_ids.ensure(hcap)) {
    r_error = "FLIP CUDA: OOM allocating MG super-tile buffers";
    return false;
  }
  k_fill_empty_hash<<<grid_blocks(int(hcap)), 256, 0, stream>>>(
      dst.hash_keys.data(), dst.hash_ids.data(), hcap);
  k_populate_tile_table<<<grid_blocks(nc), 256, 0, stream>>>(
      g.sorted_keys.data(), nc, dst.coords.data(), dst.hash_keys.data(), dst.hash_ids.data(), hcap - 1u);
  k_fill_int32<<<grid_blocks(nc * 8), 256, 0, stream>>>(dst.children.data(), nc * 8, -1);
  k_mg_link_super_topology<<<grid_blocks(std::max(fine_n, nc)), 256, 0, stream>>>(
      fine_coords,
      fine_n,
      dst.coords.data(),
      nc,
      dst.hash_keys.data(),
      dst.hash_ids.data(),
      hcap - 1u,
      dst.parent_of_fine.data(),
      dst.children.data(),
      dst.nbrs6.data());
  dst.count = nc;
  return check_cuda(cudaGetLastError(), "mg super topology", r_error);
}

static bool gpu_rebuild_mg_super_levels(GpuSparseGrid &g,
                                        const bool want_mg,
                                        const cudaStream_t stream,
                                        std::string &r_error)
{
  g.mg4.count = 0;
  g.mg5.count = 0;
  if (!want_mg || g.topo.num_tiles <= 512) {
    return true;
  }
  if (!gpu_build_single_mg_super_level(
          g, g.tile_coords.data(), g.topo.num_tiles, g.mg4, stream, r_error))
  {
    return false;
  }
  if (g.mg4.count > 512) {
    if (!gpu_build_single_mg_super_level(
            g, g.mg4.coords.data(), g.mg4.count, g.mg5, stream, r_error))
    {
      return false;
    }
  }
  return true;
}

static bool gpu_activate_sparse_tiles(GpuSparseGrid &g,
                                      const GpuInputVdbGrid &in_vdb,
                                      const GpuParticleBuffers &pt,
                                      const FlipCudaSolverConfig &cfg,
                                      const float phys_cfl_number,
                                      const bool has_boundaries,
                                      const bool has_force,
                                      const bool has_viscosity,
                                      const bool has_reseed_or_source,
                                      const float dt_sub,
                                      const float sdf_bg,
                                      const bool is_first_substep,
                                      const bool grid_cache_hit,
                                      const int replay_words,
                                      const cudaStream_t stream,
                                      std::string &r_error)
{
  const int3 min_tile = make_int3(floor_div8(cfg.domain_min_cell.x - 1),
                                  floor_div8(cfg.domain_min_cell.y - 1),
                                  floor_div8(cfg.domain_min_cell.z - 1));
  const int3 max_tile = make_int3(floor_div8(cfg.domain_max_cell.x + 1),
                                  floor_div8(cfg.domain_max_cell.y + 1),
                                  floor_div8(cfg.domain_max_cell.z + 1));
  const int box_tiles_x = std::max(1, max_tile.x - min_tile.x + 1);
  const int box_tiles_y = std::max(1, max_tile.y - min_tile.y + 1);
  const int box_tiles_z = std::max(1, max_tile.z - min_tile.z + 1);
  const int64_t box_total_tiles = int64_t(box_tiles_x) * box_tiles_y * box_tiles_z;

  const int halo_cells = compute_particle_halo_cells(cfg, phys_cfl_number);

  const bool fill_full_box = (cfg.enable_waterline && cfg.implicit_box_domain &&
                              box_total_tiles <= 262144);
  const int64_t sparse_est = std::max<int64_t>(
      4096,
      std::max<int64_t>(int64_t(g.topo.num_tiles) * 4,
                        std::max<int64_t>(int64_t(in_vdb.topo.num_tiles) * 4,
                                          int64_t(pt.count) / 16)));
  const int est_tiles = fill_full_box ?
                            int(std::min<int64_t>(box_total_tiles, 262144)) :
                            int(std::min<int64_t>(
                                std::min<int64_t>(box_total_tiles, 262144), sparse_est));
  uint32_t build_cap = next_pow2_u32(
      std::min<uint32_t>(uint32_t(est_tiles) * (fill_full_box ? 8u : 4u), 1u << 22));
  int32_t new_num_tiles = 0;
  size_t temp_bytes = 0;

  for (int cap_try = 0; cap_try < 4; ++cap_try) {
    const uint32_t build_mask = build_cap - 1u;

    if (!g.build_keys_a.ensure(build_cap) || !g.build_keys_b.ensure(build_cap) ||
        !g.valid_flags.ensure(build_cap) || !g.compact_keys.ensure(build_cap) ||
        !g.sorted_keys.ensure(build_cap) || !g.d_num_selected.ensure(2))
    {
      r_error = "FLIP CUDA: failed allocating tile activation hash buffers";
      return false;
    }
    int32_t *d_overflow_flag = g.d_num_selected.data() + 1;
    if (!check_cuda(cudaMemsetAsync(d_overflow_flag, 0, sizeof(int32_t), stream),
                    "cudaMemsetAsync", r_error)) {
      return false;
    }

    /* Tight tile seeding directly into build_keys_b; only external VDB / NB tiles dilate via build_keys_a.
     * Only waterline mode pre-allocates the full domain box; fixed implicit domains still stay sparse
     * around active particles + halo so empty air above/around the fluid costs 0 compute/bandwidth. */
    const bool need_dilate_a = fill_full_box ?
                                   false :
                                   (in_vdb.topo.num_tiles > 0 ||
                                    (g.topo.num_tiles > 0 && cfg.enable_narrow_band));
    if (need_dilate_a) {
      if (!check_cuda(cudaMemsetAsync(g.build_keys_a.data(), 0xFF,
                                      build_cap * sizeof(uint64_t), stream),
                      "cudaMemsetAsync", r_error)) {
        return false;
      }
    }
    if (!check_cuda(cudaMemsetAsync(g.build_keys_b.data(), 0xFF,
                                    build_cap * sizeof(uint64_t), stream),
                    "cudaMemsetAsync", r_error)) {
      return false;
    }

    if (replay_words) {
      k_replay_missed_pages<<<grid_blocks(replay_words), 256, 0, stream>>>(
          g.missed_pages.data(),
          replay_words,
          min_tile,
          max_tile,
          g.build_keys_b.data(),
          build_mask,
          d_overflow_flag);
    }
    const bool clamp_box = cfg.implicit_box_domain;
    if (fill_full_box) {
      k_insert_box_tiles<<<grid_blocks(int(box_total_tiles)), 256, 0, stream>>>(
          min_tile, max_tile, g.build_keys_b.data(), build_mask, d_overflow_flag);
    }
    else {
      if (pt.count > 0) {
        k_insert_particle_tiles<<<grid_blocks(pt.count), 256, 0, stream>>>(pt.pos.data(),
                                                                            pt.vel.data(),
                                                                            pt.alive.data(),
                                                                            pt.count,
                                                                            to_f3(cfg.origin),
                                                                            1.0f / cfg.dx,
                                                                            dt_sub,
                                                                            halo_cells,
                                                                            clamp_box,
                                                                            min_tile,
                                                                            max_tile,
                                                                            g.build_keys_b.data(),
                                                                            build_mask,
                                                                            to_f3(cfg.gravity),
                                                                            d_overflow_flag);
      }
      if (in_vdb.topo.num_tiles > 0) {
        k_insert_tile_coords<<<grid_blocks(in_vdb.topo.num_tiles), 256, 0, stream>>>(
            in_vdb.tile_coords.data(),
            in_vdb.topo.num_tiles,
            clamp_box,
            min_tile,
            max_tile,
            g.build_keys_a.data(),
            build_mask,
            d_overflow_flag);
      }
      if (g.topo.num_tiles > 0 && cfg.enable_narrow_band) {
        const float keep_thresh = (cfg.narrow_band_width + 2.0f) * cfg.dx;
        k_insert_active_fluid_tiles<<<g.topo.num_tiles, TILE_VOXELS, 0, stream>>>(
            g.tile_coords.data(),
            g.phi_surface.data(),
            g.topo.num_tiles,
            keep_thresh,
            cfg.implicit_box_domain,
            to_i3(cfg.domain_min_cell),
            to_i3(cfg.domain_max_cell),
            g.build_keys_a.data(),
            build_mask,
            d_overflow_flag);
      }
      if (cfg.enable_waterline && cfg.implicit_box_domain && box_total_tiles <= 262144) {
        k_insert_box_tiles<<<grid_blocks(int(box_total_tiles)), 256, 0, stream>>>(
            min_tile, max_tile, g.build_keys_b.data(), build_mask, d_overflow_flag);
      }
      if (need_dilate_a) {
        const int dilation_tiles = std::min(2, std::max(1, (halo_cells + 7) / 8));
        k_dilate_hash_tiles<<<grid_blocks(build_cap), 256, 0, stream>>>(g.build_keys_a.data(),
                                                                        build_cap,
                                                                        dilation_tiles,
                                                                        clamp_box,
                                                                        min_tile,
                                                                        max_tile,
                                                                        g.build_keys_b.data(),
                                                                        build_mask,
                                                                        d_overflow_flag);
      }
    }

    k_mark_valid_hash_slots<<<grid_blocks(build_cap), 256, 0, stream>>>(
        g.build_keys_b.data(), g.valid_flags.data(), build_cap);
    if (!check_cuda(cudaGetLastError(), "tile activation kernels", r_error)) {
      return false;
    }

    temp_bytes = 0;
    if (!check_cuda(cub::DeviceSelect::Flagged(
                        nullptr, temp_bytes, g.build_keys_b.data(),
                        g.valid_flags.data(), g.compact_keys.data(),
                        g.d_num_selected.data(), int(build_cap), stream),
                    "cub::DeviceSelect::Flagged", r_error)) {
      return false;
    }
    if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
      r_error = "FLIP CUDA: OOM cub temp in tile compaction";
      return false;
    }
    if (!check_cuda(cub::DeviceSelect::Flagged(
                        g.cub_temp.data(), temp_bytes, g.build_keys_b.data(),
                        g.valid_flags.data(), g.compact_keys.data(),
                        g.d_num_selected.data(), int(build_cap), stream),
                    "cub::DeviceSelect::Flagged", r_error)) {
      return false;
    }

    int32_t nt_ovf_local[2] = {0, 0};
    int32_t *nt_ovf_dst =
        (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[5] : nt_ovf_local;
    if (!check_cuda(cudaMemcpyAsync(nt_ovf_dst, g.d_num_selected.data(),
                                    2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    stream),
                    "cudaMemcpyAsync", r_error)) {
      return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                    r_error)) {
      return false;
    }
    new_num_tiles = nt_ovf_dst[0];
    const int32_t hash_overflow = nt_ovf_dst[1];
    if (hash_overflow != 0 && build_cap < (1u << 22) && cap_try < 3) {
      build_cap = std::min<uint32_t>(build_cap * 2u, 1u << 22);
      continue;
    }
    break;
  }

  if (new_num_tiles < 0 || uint32_t(new_num_tiles) > build_cap) {
    r_error = "FLIP CUDA: invalid compacted tile count";
    return false;
  }
  if (new_num_tiles == 0) {
    g.topo.num_tiles = 0;
    g.mg4.count = 0;
    g.mg5.count = 0;
    return true;
  }

  /* Sort tile keys deterministically. */
  temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(
                      nullptr, temp_bytes, g.compact_keys.data(),
                      g.sorted_keys.data(), new_num_tiles, 0,
                      sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in tile sort";
    return false;
  }
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(
                      g.cub_temp.data(), temp_bytes, g.compact_keys.data(),
                      g.sorted_keys.data(), new_num_tiles, 0,
                      sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }

  /* Preserve previous topology & state buffers before replacing g.topo. */
  const bool had_prev = (g.topo.num_tiles > 0);
  if (had_prev) {
    g.prev_topo = g.topo;
    g.prev_tile_coords.swap(g.tile_coords);
    g.prev_hash_keys.swap(g.hash_keys);
    g.prev_hash_ids.swap(g.hash_ids);
    g.prev_topo.tile_coords = g.prev_tile_coords.data();
    g.prev_topo.hash_keys = g.prev_hash_keys.data();
    g.prev_topo.hash_tile_ids = g.prev_hash_ids.data();

    g.prev_phi_surface.swap(g.phi_surface);
    g.prev_vel_u.swap(g.vel_u);
    g.prev_vel_v.swap(g.vel_v);
    g.prev_vel_w.swap(g.vel_w);
    g.prev_pressure.swap(g.pressure);
    for (auto &ps : g.paired_scalars) {
      ps.prev_data.swap(ps.data);
    }
    for (auto &pv : g.paired_vec3s) {
      pv.prev_data.swap(pv.data);
    }
  }

  const uint32_t new_hcap = next_pow2_u32(std::max<uint32_t>(16u, uint32_t(new_num_tiles) * 4u));
  if (!g.tile_coords.ensure(new_num_tiles) || !g.hash_keys.ensure(new_hcap) ||
      !g.hash_ids.ensure(new_hcap) || !g.tile_neighbors.ensure(size_t(new_num_tiles) * NBR_COUNT))
  {
    r_error = "FLIP CUDA: failed allocating new tile topology buffers";
    return false;
  }
  k_fill_empty_hash<<<grid_blocks(new_hcap), 256, 0, stream>>>(
      g.hash_keys.data(), g.hash_ids.data(), new_hcap);
  k_populate_tile_table<<<grid_blocks(new_num_tiles), 256, 0, stream>>>(g.sorted_keys.data(),
                                                                        new_num_tiles,
                                                                        g.tile_coords.data(),
                                                                        g.hash_keys.data(),
                                                                        g.hash_ids.data(),
                                                                        new_hcap - 1u);

  g.topo.dx = cfg.dx;
  g.topo.inv_dx = 1.0f / cfg.dx;
  g.topo.origin = to_f3(cfg.origin);
  g.topo.domain_min = to_f3(cfg.domain_min);
  g.topo.domain_max = to_f3(cfg.domain_max);
  g.topo.domain_min_cell = to_i3(cfg.domain_min_cell);
  g.topo.domain_max_cell = to_i3(cfg.domain_max_cell);
  g.topo.closed_bounds_mask = cfg.closed_bounds_mask;
  g.topo.implicit_box_domain = cfg.implicit_box_domain;
  g.topo.sdf_background = sdf_bg;
  g.topo.num_tiles = new_num_tiles;
  g.topo.hash_mask = new_hcap - 1u;
  g.topo.tile_coords = g.tile_coords.data();
  g.topo.hash_keys = g.hash_keys.data();
  g.topo.hash_tile_ids = g.hash_ids.data();
  g.topo.tile_neighbors = g.tile_neighbors.data();

  k_build_tile_neighbors27<<<grid_blocks(new_num_tiles), 256, 0, stream>>>(
      g.topo, g.tile_neighbors.data());

  if (!gpu_rebuild_mg_super_levels(g, cfg.use_multigrid_preconditioner, stream, r_error)) {
    return false;
  }

  if (!g.ensure_voxels(stream,
                       new_num_tiles,
                       has_boundaries,
                       has_force,
                       has_viscosity,
                       cfg.use_multigrid_preconditioner,
                       cfg.velocity_transfer == 1,
                       !cfg.implicit_box_domain,
                       cfg.surface_tension > 0.0f,
                       has_reseed_or_source))
  {
    r_error = "FLIP CUDA: failed allocating sparse voxel buffers";
    return false;
  }

  const int nt = new_num_tiles;
  const int nvox = nt * TILE_VOXELS;

  /* Transfer state fields from previous substep/frame (or input VDB overrides on cache miss). */
  if (had_prev) {
    const bool allow_state_in = !grid_cache_hit;
    const bool use_in_surf = allow_state_in && in_vdb.has_surface;
    const bool use_in_vel = allow_state_in && in_vdb.has_vel;
    const bool use_in_press = allow_state_in && in_vdb.has_pressure;
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        use_in_surf ? in_vdb.topo : g.prev_topo,
        use_in_surf ? in_vdb.phi_surface.data() : g.prev_phi_surface.data(),
        g.phi_surface.data(),
        sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        use_in_vel ? in_vdb.topo : g.prev_topo,
        use_in_vel ? in_vdb.vel_u.data() : g.prev_vel_u.data(),
        g.vel_u.data(),
        0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        use_in_vel ? in_vdb.topo : g.prev_topo,
        use_in_vel ? in_vdb.vel_v.data() : g.prev_vel_v.data(),
        g.vel_v.data(),
        0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        use_in_vel ? in_vdb.topo : g.prev_topo,
        use_in_vel ? in_vdb.vel_w.data() : g.prev_vel_w.data(),
        g.vel_w.data(),
        0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo,
        use_in_press ? in_vdb.topo : g.prev_topo,
        use_in_press ? in_vdb.pressure.data() : g.prev_pressure.data(),
        g.pressure.data(),
        0.0f);
    for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
      const bool use_in = allow_state_in && is_first_substep &&
                          (i < in_vdb.paired_scalar_in.size()) &&
                          (in_vdb.paired_scalar_in[i].data() != nullptr);
      k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          use_in ? in_vdb.topo : g.prev_topo,
          use_in ? in_vdb.paired_scalar_in[i].data() : g.paired_scalars[i].prev_data.data(),
          g.paired_scalars[i].data.data(),
          0.0f);
    }
    for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
      const bool use_in = allow_state_in && is_first_substep &&
                          (i < in_vdb.paired_vec3_in.size()) &&
                          (in_vdb.paired_vec3_in[i].data() != nullptr);
      k_transfer_vec3_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          use_in ? in_vdb.topo : g.prev_topo,
          use_in ? in_vdb.paired_vec3_in[i].data() : g.paired_vec3s[i].prev_data.data(),
          g.paired_vec3s[i].data.data(),
          make_float3(0, 0, 0));
    }
  }
  else {
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_surface ? in_vdb.phi_surface.data() : nullptr, g.phi_surface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_u.data() : nullptr, g.vel_u.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_v.data() : nullptr, g.vel_v.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_w.data() : nullptr, g.vel_w.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_pressure ? in_vdb.pressure.data() : nullptr, g.pressure.data(), 0.0f);
    for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
      const float *src = (i < in_vdb.paired_scalar_in.size()) ? in_vdb.paired_scalar_in[i].data() :
                                                                nullptr;
      k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo, in_vdb.topo, src, g.paired_scalars[i].data.data(), 0.0f);
    }
    for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
      const float3 *src = (i < in_vdb.paired_vec3_in.size()) ? in_vdb.paired_vec3_in[i].data() :
                                                               nullptr;
      k_transfer_vec3_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo, in_vdb.topo, src, g.paired_vec3s[i].data.data(), make_float3(0, 0, 0));
    }
  }

  /* Populate static domain / boundary / force channels from input VDB hash table. */
  if (!cfg.implicit_box_domain) {
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_domain ? in_vdb.phi_domain.data() : nullptr, g.phi_domain.data(), sdf_bg);
  }
  if (has_boundaries) {
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_source ? in_vdb.phi_source.data() : nullptr, g.phi_source.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_sink ? in_vdb.phi_sink.data() : nullptr, g.phi_sink.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_velsurface ? in_vdb.phi_velsurface.data() : nullptr, g.phi_velsurface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_guidingsurface ? in_vdb.phi_guidingsurface.data() : nullptr, g.phi_guidingsurface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_pressuresurface ? in_vdb.phi_pressuresurface.data() : nullptr, g.phi_pressuresurface.data(), sdf_bg);
    k_transfer_vec3_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_boundary_vel ? in_vdb.boundary_vel.data() : nullptr, g.boundary_vel.data(), make_float3(0, 0, 0));
    k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_boundary_pressure ? in_vdb.boundary_pressure.data() : nullptr, g.boundary_pressure.data(), 0.0f);

    if (cfg.enable_waterline) {
      k_init_waterline_boundary<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          cfg.implicit_box_domain ? nullptr : g.phi_domain.data(),
          to_f3(cfg.gravity),
          cfg.density,
          cfg.waterline_height,
          to_f3(cfg.waterline_origin),
          cfg.waterline_mode,
          cfg.waterline_band,
          g.phi_source.data(),
          g.phi_velsurface.data(),
          g.phi_guidingsurface.data(),
          g.phi_pressuresurface.data(),
          g.boundary_pressure.data());
    }
  }
  if (has_force) {
    k_transfer_vec3_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
        g.topo, in_vdb.topo, in_vdb.has_force ? in_vdb.force_vec.data() : nullptr, g.force_cell.data(), make_float3(0, 0, 0));
  }

  /* Initialize default density / viscosity / divergence fields. */
  k_fill_float<<<grid_blocks(nvox), 256, 0, stream>>>(g.density_cell.data(), nvox, cfg.density);
  k_fill_float<<<grid_blocks(nvox), 256, 0, stream>>>(g.viscosity_cell.data(), nvox, cfg.viscosity);
  if (!check_cuda(
          cudaMemsetAsync(g.goal_div.data(), 0, nvox * sizeof(float), stream),
          "cudaMemsetAsync", r_error)) {
    return false;
  }

  return check_cuda(cudaGetLastError(), "activate_sparse_tiles", r_error);
}

static bool gpu_compact_alive_particles(GpuSparseGrid &g,
                                        GpuParticleBuffers &pt,
                                        GpuParticleBuffers &pt_alt,
                                        const cudaStream_t stream,
                                        std::string &r_error)
{
  if (pt.count <= 0) {
    return true;
  }
  const int n = pt.count;
  if (!g.alive_flags.ensure(n) || !g.alive_offsets.ensure(n)) {
    r_error = "FLIP CUDA: OOM in particle compaction";
    return false;
  }
  k_extract_alive_flags<<<grid_blocks(n), 256, 0, stream>>>(
      pt.alive.data(), g.alive_flags.data(), n);

  size_t temp_bytes = 0;
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      nullptr, temp_bytes, g.alive_flags.data(),
                      g.alive_offsets.data(), n, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in compaction scan";
    return false;
  }
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      g.cub_temp.data(), temp_bytes, g.alive_flags.data(),
                      g.alive_offsets.data(), n, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }

  k_pack_scan_totals<<<1, 1, 0, stream>>>(nullptr,
                                          nullptr,
                                          0,
                                          g.alive_offsets.data(),
                                          g.alive_flags.data(),
                                          n,
                                          g.d_pair_slots.data());
  int32_t pair_local[2] = {};
  int32_t *pair_dst = (g.pinned_scalars != nullptr) ? g.pinned_scalars->int_slots : pair_local;
  if (!check_cuda(cudaMemcpyAsync(pair_dst, g.d_pair_slots.data(),
                                  2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }
  const int surviving = pair_dst[1];
  if (surviving == n) {
    return true;
  }
  if (surviving <= 0) {
    pt.count = 0;
    return true;
  }

  if (!pt_alt.ensure_all(surviving, pt.paired_floats.size(), pt.paired_vec3s.size())) {
    r_error = "FLIP CUDA: OOM allocating compacted particle buffers";
    return false;
  }
  pt_alt.count = surviving;
  k_compact_particles<<<grid_blocks(n), 256, 0, stream>>>(
      pt.view(), pt_alt.view(), g.alive_offsets.data());
  for (size_t i = 0; i < pt.paired_floats.size(); ++i) {
    k_compact_float_array<<<grid_blocks(n), 256, 0, stream>>>(pt.paired_floats[i].data(),
                                                              pt.alive.data(),
                                                              g.alive_offsets.data(),
                                                              n,
                                                              pt_alt.paired_floats[i].data());
  }
  for (size_t i = 0; i < pt.paired_vec3s.size(); ++i) {
    k_compact_vec3_array<<<grid_blocks(n), 256, 0, stream>>>(pt.paired_vec3s[i].data(),
                                                             pt.alive.data(),
                                                             g.alive_offsets.data(),
                                                             n,
                                                             pt_alt.paired_vec3s[i].data());
  }
  pt.swap_all(pt_alt);
  return check_cuda(cudaGetLastError(), "compact_alive_particles", r_error);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent Cross-Frame VRAM Session Cache & Hashing Helpers
 * \{ */

static inline uint64_t mix_u64(uint64_t h, uint64_t k)
{
  k ^= k >> 30;
  k *= 0xbf58476d1ce4e5b9ULL;
  k ^= k >> 27;
  k *= 0x94d049bb133111ebULL;
  k ^= k >> 31;
  h ^= k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

static inline uint32_t float_bits(const float f)
{
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

class PersistentHostWorkers {
 public:
  static constexpr int kWorkers = 7;

  static PersistentHostWorkers &get()
  {
    /* Intentionally leaked so Windows CRT exit never hangs joining worker threads. */
    static PersistentHostWorkers *inst = new PersistentHostWorkers();
    return *inst;
  }

  void run_parallel(const int num_tasks, const std::function<void(int)> &fn)
  {
    if (num_tasks <= 1) {
      for (int i = 0; i < num_tasks; ++i) {
        fn(i);
      }
      return;
    }
    std::unique_lock<std::mutex> call_lk(call_mutex_, std::try_to_lock);
    if (!call_lk.owns_lock()) {
      for (int i = 0; i < num_tasks; ++i) {
        fn(i);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      task_fn_ = &fn;
      num_tasks_ = num_tasks;
      pending_.store(std::min(kWorkers, num_tasks - 1), std::memory_order_release);
      gen_ += 1;
    }
    cv_work_.notify_all();
    for (int t = std::min(kWorkers, num_tasks - 1); t < num_tasks; ++t) {
      fn(t);
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return pending_.load(std::memory_order_acquire) == 0; });
    task_fn_ = nullptr;
  }

 private:
  PersistentHostWorkers()
  {
    for (int w = 0; w < kWorkers; ++w) {
      std::thread([this, w]() {
        uint64_t seen_gen = 0;
        while (true) {
          const std::function<void(int)> *fn_local = nullptr;
          int n_local = 0;
          {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() { return gen_ != seen_gen; });
            seen_gen = gen_;
            fn_local = task_fn_;
            n_local = num_tasks_;
          }
          if (w < n_local - 1 && fn_local != nullptr) {
            (*fn_local)(w);
          }
          if (w < n_local - 1 && pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_done_.notify_one();
          }
        }
      }).detach();
    }
  }

  std::mutex call_mutex_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  uint64_t gen_ = 0;
  std::atomic<int> pending_{0};
  const std::function<void(int)> *task_fn_ = nullptr;
  int num_tasks_ = 0;
};

static uint64_t compute_particle_signature_range(const int start,
                                                 const int end,
                                                 const int32_t *pos_i,
                                                 const int32_t *vel_i,
                                                 const int64_t *ids)
{
  uint64_t h0 = 0x123456789abcdef0ULL ^ uint64_t(start);
  uint64_t h1 = 0x0fedcba987654321ULL ^ (uint64_t(end - start) * 0x9e3779b97f4a7c15ULL);
  uint64_t h2 = 0x517cc1b727220a95ULL ^ uint64_t(start * 3);
  uint64_t h3 = 0x94d049bb133111ebULL ^ uint64_t(end);
  int i = start;
  for (; i + 3 < end; i += 4) {
    const uint64_t p0 = uint64_t(uint32_t(pos_i[i * 3 + 0])) |
                        (uint64_t(uint32_t(pos_i[i * 3 + 1])) << 32);
    const uint64_t p1 = uint64_t(uint32_t(pos_i[i * 3 + 3])) |
                        (uint64_t(uint32_t(pos_i[i * 3 + 4])) << 32);
    const uint64_t p2 = uint64_t(uint32_t(pos_i[i * 3 + 6])) |
                        (uint64_t(uint32_t(pos_i[i * 3 + 7])) << 32);
    const uint64_t p3 = uint64_t(uint32_t(pos_i[i * 3 + 9])) |
                        (uint64_t(uint32_t(pos_i[i * 3 + 10])) << 32);
    h0 = (h0 ^ p0 ^ (uint64_t(uint32_t(pos_i[i * 3 + 2])) * 0x517cc1b727220a95ULL)) *
         0xbf58476d1ce4e5b9ULL;
    h1 = (h1 ^ p1 ^ (uint64_t(uint32_t(pos_i[i * 3 + 5])) * 0x517cc1b727220a95ULL)) *
         0x94d049bb133111ebULL;
    h2 = (h2 ^ p2 ^ (uint64_t(uint32_t(pos_i[i * 3 + 8])) * 0x517cc1b727220a95ULL)) *
         0xbf58476d1ce4e5b9ULL;
    h3 = (h3 ^ p3 ^ (uint64_t(uint32_t(pos_i[i * 3 + 11])) * 0x517cc1b727220a95ULL)) *
         0x94d049bb133111ebULL;
    if (vel_i != nullptr) {
      const uint64_t v0 = uint64_t(uint32_t(vel_i[i * 3 + 0])) |
                          (uint64_t(uint32_t(vel_i[i * 3 + 1])) << 32);
      const uint64_t v1 = uint64_t(uint32_t(vel_i[i * 3 + 3])) |
                          (uint64_t(uint32_t(vel_i[i * 3 + 4])) << 32);
      const uint64_t v2 = uint64_t(uint32_t(vel_i[i * 3 + 6])) |
                          (uint64_t(uint32_t(vel_i[i * 3 + 7])) << 32);
      const uint64_t v3 = uint64_t(uint32_t(vel_i[i * 3 + 9])) |
                          (uint64_t(uint32_t(vel_i[i * 3 + 10])) << 32);
      h0 ^= v0 ^ (uint64_t(uint32_t(vel_i[i * 3 + 2])) * 0x9e3779b97f4a7c15ULL);
      h1 ^= v1 ^ (uint64_t(uint32_t(vel_i[i * 3 + 5])) * 0x9e3779b97f4a7c15ULL);
      h2 ^= v2 ^ (uint64_t(uint32_t(vel_i[i * 3 + 8])) * 0x9e3779b97f4a7c15ULL);
      h3 ^= v3 ^ (uint64_t(uint32_t(vel_i[i * 3 + 11])) * 0x9e3779b97f4a7c15ULL);
    }
    if (ids != nullptr) {
      h0 ^= uint64_t(ids[i + 0]) * 0xbf58476d1ce4e5b9ULL;
      h1 ^= uint64_t(ids[i + 1]) * 0xbf58476d1ce4e5b9ULL;
      h2 ^= uint64_t(ids[i + 2]) * 0xbf58476d1ce4e5b9ULL;
      h3 ^= uint64_t(ids[i + 3]) * 0xbf58476d1ce4e5b9ULL;
    }
  }
  for (; i < end; ++i) {
    const uint64_t px = uint64_t(uint32_t(pos_i[i * 3 + 0])) |
                        (uint64_t(uint32_t(pos_i[i * 3 + 1])) << 32);
    const uint64_t pz = uint64_t(uint32_t(pos_i[i * 3 + 2]));
    h0 = mix_u64(h0, px ^ (pz * 0x517cc1b727220a95ULL));
    if (vel_i != nullptr) {
      const uint64_t vx = uint64_t(uint32_t(vel_i[i * 3 + 0])) |
                          (uint64_t(uint32_t(vel_i[i * 3 + 1])) << 32);
      const uint64_t vz = uint64_t(uint32_t(vel_i[i * 3 + 2]));
      h1 = mix_u64(h1, vx ^ (vz * 0x94d049bb133111ebULL));
    }
    if (ids != nullptr) {
      h2 ^= uint64_t(ids[i]) * 0xbf58476d1ce4e5b9ULL;
    }
  }
  return mix_u64(mix_u64(h0, h1), mix_u64(h2, h3));
}

static uint64_t compute_particle_signature(const int count,
                                           const FlipCudaVec3 *pos,
                                           const FlipCudaVec3 *vel,
                                           const int64_t *ids)
{
  if (count <= 0 || pos == nullptr) {
    return 0ULL;
  }
  const int32_t *pos_i = reinterpret_cast<const int32_t *>(pos);
  const int32_t *vel_i = reinterpret_cast<const int32_t *>(vel);
  constexpr int kChunks = 8;
  if (count < 16384) {
    return mix_u64(uint64_t(count), compute_particle_signature_range(0, count, pos_i, vel_i, ids));
  }
  uint64_t chunk_hashes[kChunks]{};
  PersistentHostWorkers::get().run_parallel(kChunks, [&](const int c) {
    const int s = int((int64_t(count) * c) / kChunks);
    const int e = int((int64_t(count) * (c + 1)) / kChunks);
    chunk_hashes[c] = compute_particle_signature_range(s, e, pos_i, vel_i, ids);
  });
  uint64_t acc = uint64_t(count) * 0x9e3779b97f4a7c15ULL;
  for (int c = 0; c < kChunks; ++c) {
    acc = mix_u64(acc, chunk_hashes[c]);
  }
  return acc;
}

static uint64_t compute_float_signature_range(const int s,
                                                const int e,
                                                const uint32_t *vals,
                                                float *r_max)
{
  uint64_t h0 = 0x517cc1b727220a95ULL;
  uint64_t h1 = 0x9e3779b97f4a7c15ULL;
  float mx = 0.0f;
  const float *fvals = reinterpret_cast<const float *>(vals);
  for (int i = s; i < e; ++i) {
    h0 = mix_u64(h0 ^ uint64_t(vals[i]), uint64_t(vals[i]) * 0xbf58476d1ce4e5b9ULL);
    h1 ^= uint64_t(vals[i]);
    mx = std::max(mx, fvals[i]);
  }
  if (r_max != nullptr) {
    *r_max = mx;
  }
  return mix_u64(h0, h1);
}

static uint64_t compute_float_signature_and_max(const int count,
                                                  const float *vals,
                                                  float *r_max = nullptr)
{
  if (count <= 0 || vals == nullptr) {
    if (r_max != nullptr) {
      *r_max = 0.0f;
    }
    return 0ULL;
  }
  const uint32_t *uvals = reinterpret_cast<const uint32_t *>(vals);
  constexpr int kChunks = 8;
  if (count < 16384) {
    float mx = 0.0f;
    const uint64_t h = mix_u64(uint64_t(count), compute_float_signature_range(0, count, uvals, &mx));
    if (r_max != nullptr) {
      *r_max = mx;
    }
    return h ? h : 1ULL;
  }
  uint64_t chunk_hashes[kChunks]{};
  float chunk_max[kChunks]{};
  PersistentHostWorkers::get().run_parallel(kChunks, [&](const int c) {
    const int s = int((int64_t(count) * c) / kChunks);
    const int e = int((int64_t(count) * (c + 1)) / kChunks);
    chunk_hashes[c] = compute_float_signature_range(s, e, uvals, &chunk_max[c]);
  });
  uint64_t acc = uint64_t(count) * 0x9e3779b97f4a7c15ULL;
  float mx = 0.0f;
  for (int c = 0; c < kChunks; ++c) {
    acc = mix_u64(acc, chunk_hashes[c]);
    mx = std::max(mx, chunk_max[c]);
  }
  if (r_max != nullptr) {
    *r_max = mx;
  }
  return acc ? acc : 1ULL;
}

static uint64_t compute_collider_hash(const FlipCudaMeshColliderIO *io)
{
  if (io == nullptr || !io->enabled) {
    return 0ULL;
  }
  uint64_t h = 0x5a5a5a5a5a5a5a5aULL;
  h = mix_u64(h, io->static_cache_key);
  h = mix_u64(h, uint64_t(io->animated ? 1 : 0));
  h = mix_u64(h, uint64_t(io->current_positions.size()));
  h = mix_u64(h, uint64_t(io->triangles.size()));
  h = mix_u64(h, float_bits(io->default_thickness));
  h = mix_u64(h, float_bits(io->default_friction));
  h = mix_u64(h, float_bits(io->default_bounce));
  h = mix_u64(h, float_bits(io->default_stick));
  h = mix_u64(h, uint64_t(io->default_kill ? 1 : 0));
  h = mix_u64(h, float_bits(io->bounds_min.x) | (uint64_t(float_bits(io->bounds_min.y)) << 32));
  h = mix_u64(h, float_bits(io->bounds_min.z) | (uint64_t(float_bits(io->bounds_max.x)) << 32));
  h = mix_u64(h, float_bits(io->bounds_max.y) | (uint64_t(float_bits(io->bounds_max.z)) << 32));
  for (size_t i = 0; i < io->current_positions.size(); ++i) {
    const FlipCudaVec3 &p = io->current_positions[i];
    h = mix_u64(h, float_bits(p.x) | (uint64_t(float_bits(p.y)) << 32));
    h ^= uint64_t(float_bits(p.z)) * 0x9e3779b97f4a7c15ULL;
  }
  for (size_t i = 0; i < io->triangles.size(); ++i) {
    const FlipCudaInt3 &t = io->triangles[i];
    h = mix_u64(h, (uint64_t(uint32_t(t.x)) | (uint64_t(uint32_t(t.y)) << 32)) ^ uint64_t(t.z));
  }
  auto hash_floats = [&](const std::vector<float> &vec) {
    h = mix_u64(h, uint64_t(vec.size()));
    for (const float v : vec) {
      h = mix_u64(h, uint64_t(float_bits(v)));
    }
  };
  hash_floats(io->tri_friction);
  hash_floats(io->tri_bounce);
  hash_floats(io->tri_stick);
  hash_floats(io->tri_thickness);
  h = mix_u64(h, uint64_t(io->tri_kill.size()));
  for (const uint8_t k : io->tri_kill) {
    h = mix_u64(h, uint64_t(k));
  }
  return h ? h : 1ULL;
}

static uint64_t compute_grid_config_hash(const FlipCudaSolverConfig &c)
{
  uint64_t h = 0x3141592653589793ULL;
  h = mix_u64(h, float_bits(c.origin.x) | (uint64_t(float_bits(c.origin.y)) << 32));
  h = mix_u64(h, float_bits(c.origin.z) | (uint64_t(float_bits(c.dx)) << 32));
  h = mix_u64(h, uint64_t(uint32_t(c.domain_min_cell.x)) |
                     (uint64_t(uint32_t(c.domain_min_cell.y)) << 32));
  h = mix_u64(h, uint64_t(uint32_t(c.domain_min_cell.z)) |
                     (uint64_t(uint32_t(c.domain_max_cell.x)) << 32));
  h = mix_u64(h, uint64_t(uint32_t(c.domain_max_cell.y)) |
                     (uint64_t(uint32_t(c.domain_max_cell.z)) << 32));
  h = mix_u64(h,
              uint64_t(c.closed_bounds_mask) |
                  (uint64_t(c.implicit_box_domain ? 1 : 0) << 8) |
                  (uint64_t(c.dynamic_resize ? 1 : 0) << 9) |
                  (uint64_t(c.enable_narrow_band ? 1 : 0) << 10) |
                  (uint64_t(c.use_multigrid_preconditioner ? 1 : 0) << 11) |
                  (uint64_t(c.warm_start_pressure ? 1 : 0) << 12) |
                  (uint64_t(c.enable_waterline ? 1 : 0) << 13));
  h = mix_u64(h, float_bits(c.narrow_band_width));
  return h;
}

static uint64_t compute_pt_config_hash(const FlipCudaSolverConfig &c,
                                       const size_t num_pf,
                                       const size_t num_pv3)
{
  uint64_t h = 0x2718281828459045ULL;
  h = mix_u64(h,
              uint64_t(c.velocity_transfer) | (uint64_t(c.enable_age ? 1 : 0) << 8) |
                  (uint64_t(c.reap_expired_particles ? 1 : 0) << 9) |
                  (uint64_t(c.enable_vorticity ? 1 : 0) << 10) |
                  (uint64_t(c.varying_viscosity ? 1 : 0) << 11) |
                  (uint64_t(c.varying_density ? 1 : 0) << 12) |
                  (uint64_t(c.detect_droplets ? 1 : 0) << 13) |
                  (uint64_t(c.enable_rest ? 1 : 0) << 14) |
                  (uint64_t(c.dual_rest ? 1 : 0) << 15));
  h = mix_u64(h, uint64_t(num_pf) | (uint64_t(num_pv3) << 32));
  return h;
}

static void *resident_pool_acquire_vram(const size_t bytes)
{
  return DevicePool::get().acquire(bytes);
}

static void resident_pool_release_vram(void *ptr, const size_t bytes)
{
  DevicePool::get().release(ptr, bytes);
}

}  // namespace

/* Double-buffered 2x16 MiB pinned staging buffers owned by the background spill worker thread
 * overlap PCIe D2H DMA with CPU memcpy while keeping solver main-thread latency near 0 ms. */
static constexpr size_t kSpillChunkBytes = size_t(16) << 20;

template<typename T> class HostSpillBuf {
  T *data_ = nullptr;
  size_t count_ = 0;

 public:
  HostSpillBuf() = default;
  HostSpillBuf(const HostSpillBuf &) = delete;
  HostSpillBuf &operator=(const HostSpillBuf &) = delete;
  HostSpillBuf(HostSpillBuf &&o) noexcept : data_(o.data_), count_(o.count_)
  {
    o.data_ = nullptr;
    o.count_ = 0;
  }
  HostSpillBuf &operator=(HostSpillBuf &&o) noexcept
  {
    if (this != &o) {
      clear();
      data_ = o.data_;
      count_ = o.count_;
      o.data_ = nullptr;
      o.count_ = 0;
    }
    return *this;
  }
  ~HostSpillBuf()
  {
    clear();
  }

  bool alloc_uninitialized(const size_t n)
  {
    if (n == 0) {
      clear();
      return true;
    }
    if (data_ != nullptr && count_ == n) {
      return true;
    }
    clear();
    void *p = std::malloc(n * sizeof(T));
    if (p == nullptr) {
      return false;
    }
    data_ = static_cast<T *>(p);
    count_ = n;
    return true;
  }

  void clear()
  {
    if (data_ != nullptr) {
      std::free(data_);
      data_ = nullptr;
    }
    count_ = 0;
  }

  T *data()
  {
    return data_;
  }
  const T *data() const
  {
    return data_;
  }
  size_t size() const
  {
    return count_;
  }
};

template<typename T> struct ResidentVramBuffer {
  T *ptr = nullptr;
  size_t count = 0;
  size_t alloc_bytes = 0;
  HostSpillBuf<T> host_spill;

  bool alloc_vram(const size_t n)
  {
    count = n;
    if (n == 0) {
      free_vram_only(true);
      return true;
    }
    const size_t req_bytes = (n * sizeof(T) + 4095u) & ~size_t(4095u);
    if (ptr != nullptr && alloc_bytes == req_bytes) {
      return true;
    }
    free_vram_only(true);
    ptr = static_cast<T *>(resident_pool_acquire_vram(req_bytes));
    if (ptr == nullptr) {
      return false;
    }
    alloc_bytes = req_bytes;
    return true;
  }

  size_t free_vram_only(const bool driver_alive)
  {
    const size_t freed = alloc_bytes;
    if (ptr != nullptr) {
      if (driver_alive) {
        resident_pool_release_vram(ptr, alloc_bytes);
      }
      ptr = nullptr;
      alloc_bytes = 0;
    }
    return freed;
  }

  bool copy_from_device(const T *src, const size_t n, const cudaStream_t stream)
  {
    if (!alloc_vram(n)) {
      return false;
    }
    if (n == 0 || src == nullptr) {
      return true;
    }
    return cudaMemcpyAsync(ptr, src, n * sizeof(T), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
  }

  bool spill_on_worker(const cudaStream_t spill_stream,
                       void *stage0,
                       void *stage1,
                       const std::atomic<bool> &abort_flag)
  {
    if (count == 0 || ptr == nullptr) {
      host_spill.clear();
      return true;
    }
    if (host_spill.size() == count) {
      return true;
    }
    if (!host_spill.alloc_uninitialized(count)) {
      return false;
    }
    const size_t bytes = count * sizeof(T);
    if (stage0 == nullptr) {
      if (cudaMemcpyAsync(host_spill.data(), ptr, bytes, cudaMemcpyDeviceToHost, spill_stream) ==
              cudaSuccess &&
          cudaStreamSynchronize(spill_stream) == cudaSuccess)
      {
        return true;
      }
      cudaGetLastError();
      host_spill.clear();
      return false;
    }
    void *stages[2] = {stage0, (stage1 != nullptr) ? stage1 : stage0};
    const bool double_buf = (stage1 != nullptr);
    char *dst_base = reinterpret_cast<char *>(host_spill.data());
    const char *src_base = reinterpret_cast<const char *>(ptr);

    if (!double_buf) {
      for (size_t offset = 0; offset < bytes; offset += kSpillChunkBytes) {
        if (abort_flag.load(std::memory_order_acquire)) {
          host_spill.clear();
          return false;
        }
        const size_t nbytes = std::min(kSpillChunkBytes, bytes - offset);
        if (cudaMemcpyAsync(stage0, src_base + offset, nbytes, cudaMemcpyDeviceToHost, spill_stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(spill_stream) != cudaSuccess)
        {
          cudaGetLastError();
          host_spill.clear();
          return false;
        }
        std::memcpy(dst_base + offset, stage0, nbytes);
      }
      return true;
    }

    size_t prev_off = 0;
    size_t prev_bytes = 0;
    int prev_slot = 0;
    int slot = 0;
    for (size_t offset = 0; offset < bytes; offset += kSpillChunkBytes) {
      if (abort_flag.load(std::memory_order_acquire)) {
        cudaStreamSynchronize(spill_stream);
        host_spill.clear();
        return false;
      }
      const size_t nbytes = std::min(kSpillChunkBytes, bytes - offset);
      if (cudaMemcpyAsync(
              stages[slot], src_base + offset, nbytes, cudaMemcpyDeviceToHost, spill_stream) !=
          cudaSuccess)
      {
        cudaGetLastError();
        cudaStreamSynchronize(spill_stream);
        host_spill.clear();
        return false;
      }
      if (prev_bytes > 0) {
        /* Previous chunk is already completed in stages[prev_slot] while current chunk is in DMA. */
        std::memcpy(dst_base + prev_off, stages[prev_slot], prev_bytes);
      }
      if (cudaStreamSynchronize(spill_stream) != cudaSuccess) {
        cudaGetLastError();
        host_spill.clear();
        return false;
      }
      prev_off = offset;
      prev_bytes = nbytes;
      prev_slot = slot;
      slot ^= 1;
    }
    if (prev_bytes > 0) {
      std::memcpy(dst_base + prev_off, stages[prev_slot], prev_bytes);
    }
    return true;
  }

  bool upload_from_spill(const cudaStream_t stream)
  {
    if (count == 0) {
      return true;
    }
    if (host_spill.size() != count) {
      return false;
    }
    if (!alloc_vram(count)) {
      return false;
    }
    return cudaMemcpyAsync(
               ptr, host_spill.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
  }

  bool copy_to_device(T *dst, const cudaStream_t stream) const
  {
    if (count == 0 || ptr == nullptr || dst == nullptr) {
      return true;
    }
    return cudaMemcpyAsync(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToDevice, stream) ==
           cudaSuccess;
  }

  bool copy_to_host(std::vector<T> &dst, const cudaStream_t stream, bool &r_need_sync) const
  {
    if (count == 0) {
      dst.clear();
      return true;
    }
    if (host_spill.size() == count) {
      dst.resize(count);
      std::memcpy(dst.data(), host_spill.data(), count * sizeof(T));
      return true;
    }
    if (ptr == nullptr) {
      return false;
    }
    dst.resize(count);
    r_need_sync = true;
    return cudaMemcpyAsync(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream) ==
           cudaSuccess;
  }

  size_t recompute_vram_bytes() const
  {
    return (ptr != nullptr) ? alloc_bytes : 0;
  }
};

struct ResidentNamedFloatBuffer {
  std::string name;
  ResidentVramBuffer<float> buf;
};

struct ResidentNamedVec3Buffer {
  std::string name;
  ResidentVramBuffer<float3> buf;
};

struct FlipCudaResidentFluidHandle {
  uint64_t uid = 0ULL;
  mutable std::mutex state_mutex;
  mutable std::mutex token_mutex;
  cudaEvent_t ready_event = nullptr;
  cudaEvent_t spill_done_event = nullptr;
  bool vram_resident = false;
  bool host_spilled = false;
  bool spilling = false;
  bool spill_in_progress = false;
  bool torn_down = false;
  int pin_count = 0;
  size_t vram_bytes = 0;
  size_t queued_spill_bytes = 0;

  mutable FlipCudaResidentFluidHandleMeta meta{};
  uint64_t grid_hash = 0ULL;
  uint64_t pt_cfg_hash = 0ULL;
  bool has_custom_in_rad = false;
  uint64_t last_in_visc_sig = 0ULL;
  uint64_t last_in_rad_sig = 0ULL;
  bool has_prev_end_max_speed = false;
  float prev_end_max_speed = 0.0f;
  float prev_pos_speed_delta = 0.0f;
  size_t prev_frame_spawn_margin = 65536;
  float default_radius = 0.025f;
  float config_viscosity = 0.0f;
  float config_density = 1000.0f;

  int count = 0;
  ResidentVramBuffer<float3> pos, vel, rest, rest2;
  ResidentVramBuffer<Half3> apic_cx, apic_cy, apic_cz;
  ResidentVramBuffer<int64_t> id;
  ResidentVramBuffer<int32_t> source_index;
  ResidentVramBuffer<float> radius, age, life, vorticity, viscosity, density, divergence, droplet,
      underresolved, ballistic;
  std::vector<ResidentNamedFloatBuffer> paired_floats;
  std::vector<ResidentNamedVec3Buffer> paired_vec3s;

  bool has_grid_state = false;
  detail::DeviceGridTopo grid_topo{};
  uint32_t grid_hash_cap = 0u;
  bool has_pressure_tiles = false;
  ResidentVramBuffer<int3> tile_coords;
  ResidentVramBuffer<uint64_t> hash_keys;
  ResidentVramBuffer<int32_t> hash_ids, tile_neighbors;
  ResidentVramBuffer<float> phi_surface, vel_u, vel_v, vel_w, pressure;
  std::vector<ResidentNamedFloatBuffer> paired_grid_floats;
  std::vector<ResidentNamedVec3Buffer> paired_grid_vec3s;

  ~FlipCudaResidentFluidHandle();

  template<typename Fn> void for_each_buffer(Fn &&fn)
  {
    fn(pos);
    fn(vel);
    fn(apic_cx);
    fn(apic_cy);
    fn(apic_cz);
    fn(rest);
    fn(rest2);
    fn(id);
    fn(source_index);
    fn(radius);
    fn(age);
    fn(life);
    fn(vorticity);
    fn(viscosity);
    fn(density);
    fn(divergence);
    fn(droplet);
    fn(underresolved);
    fn(ballistic);
    for (auto &c : paired_floats) {
      fn(c.buf);
    }
    for (auto &c : paired_vec3s) {
      fn(c.buf);
    }
    fn(tile_coords);
    fn(hash_keys);
    fn(hash_ids);
    fn(tile_neighbors);
    fn(phi_surface);
    fn(vel_u);
    fn(vel_v);
    fn(vel_w);
    fn(pressure);
    for (auto &c : paired_grid_floats) {
      fn(c.buf);
    }
    for (auto &c : paired_grid_vec3s) {
      fn(c.buf);
    }
  }

  size_t release_vram_locked(const bool driver_alive)
  {
    size_t freed = 0;
    for_each_buffer([&](auto &b) { freed += b.free_vram_only(driver_alive); });
    vram_bytes = 0;
    vram_resident = false;
    spilling = false;
    return freed;
  }

  void destroy_events_locked(const bool driver_alive)
  {
    if (ready_event != nullptr) {
      if (driver_alive) {
        cudaEventDestroy(ready_event);
      }
      ready_event = nullptr;
    }
    if (spill_done_event != nullptr) {
      if (driver_alive) {
        cudaEventDestroy(spill_done_event);
      }
      spill_done_event = nullptr;
    }
  }

  bool spill_on_worker_buffers(const cudaStream_t spill_stream,
                               void *stage0,
                               void *stage1,
                               const std::atomic<bool> &abort_flag)
  {
    bool ok = true;
    for_each_buffer([&](auto &b) {
      ok = ok && b.spill_on_worker(spill_stream, stage0, stage1, abort_flag);
    });
    return ok;
  }

  size_t upload_from_spill_locked(const cudaStream_t stream, bool &r_ok)
  {
    bool ok = true;
    size_t bytes = 0;
    for_each_buffer([&](auto &b) {
      ok = ok && b.upload_from_spill(stream);
      bytes += b.recompute_vram_bytes();
    });
    r_ok = ok;
    vram_bytes = bytes;
    if (ok) {
      vram_resident = true;
      if (ready_event != nullptr) {
        cudaEventRecord(ready_event, stream);
      }
    }
    return bytes;
  }
};

class ResidentSnapshotPool {
  size_t soft_budget_bytes_ = size_t(2048) << 20;
  size_t hard_budget_bytes_ = size_t(3072) << 20;
  bool low_vram_gpu_ = false;
  std::once_flag budget_once_;

  void init_budgets_once()
  {
    std::call_once(budget_once_, [&]() {
      size_t free_b = 0;
      size_t total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        low_vram_gpu_ = (total_b <= (size_t(8) << 30));
      }
      else {
        cudaGetLastError();
      }
      if (const char *env_mb = std::getenv("BLENDER_FLIP_SNAPSHOT_BUDGET_MB")) {
        const long long mb = std::atoll(env_mb);
        if (mb >= 128) {
          soft_budget_bytes_ = size_t(mb) << 20;
          hard_budget_bytes_ = soft_budget_bytes_ + (soft_budget_bytes_ >> 1);
          return;
        }
      }
      if (total_b > 0) {
        if (total_b <= (size_t(8) << 30)) {
          /* Keep 3-4 Ultra frames (~512 MiB) hot in VRAM while letting the background thread
           * asynchronously spill older frames with a 1280 MiB hard ceiling (zero main-thread stall). */
          soft_budget_bytes_ = size_t(512) << 20;
          hard_budget_bytes_ = size_t(1280) << 20;
        }
        else {
          const size_t min_soft = size_t(1024) << 20;
          const size_t max_soft = size_t(4096) << 20;
          const size_t min_hard = size_t(2048) << 20;
          const size_t max_hard = size_t(6144) << 20;
          soft_budget_bytes_ = std::clamp(total_b / 4, min_soft, max_soft);
          hard_budget_bytes_ = std::clamp((total_b * 2) / 5, min_hard, max_hard);
        }
      }
    });
  }

  std::mutex pool_mutex_;
  std::mutex spill_stream_mutex_;
  cudaStream_t spill_stream_ = nullptr;
  void *spill_stage0_ = nullptr;
  void *spill_stage1_ = nullptr;
  int spill_device_id_ = 0;
  std::thread spill_worker_;
  bool worker_started_ = false;
  bool stop_worker_ = false;
  bool worker_busy_ = false;
  std::list<std::weak_ptr<FlipCudaResidentFluidHandle>> spill_queue_;
  std::condition_variable spill_cv_;
  std::condition_variable spill_done_cv_;
  std::atomic<bool> tearing_down_{false};
  std::atomic<size_t> total_vram_bytes_{0};
  std::atomic<size_t> pending_spill_bytes_{0};
  uint64_t next_uid_ = 1ULL;
  std::list<uint64_t> lru_;
  std::unordered_map<uint64_t,
                     std::pair<std::weak_ptr<FlipCudaResidentFluidHandle>,
                               std::list<uint64_t>::iterator>>
      entries_;

  void ensure_spill_resources_locked()
  {
    if (spill_stream_ == nullptr) {
      if (cudaStreamCreateWithFlags(&spill_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        spill_stream_ = nullptr;
      }
      else if (std::getenv("BLENDER_FLIP_DISABLE_SPILL_STAGE") == nullptr) {
        if (cudaHostAlloc(&spill_stage0_, kSpillChunkBytes, cudaHostAllocDefault) != cudaSuccess) {
          cudaGetLastError();
          spill_stage0_ = nullptr;
        }
        if (spill_stage0_ != nullptr &&
            cudaHostAlloc(&spill_stage1_, kSpillChunkBytes, cudaHostAllocDefault) != cudaSuccess)
        {
          cudaGetLastError();
          spill_stage1_ = nullptr;
        }
      }
    }
  }

  void ensure_worker_started_locked()
  {
    if (worker_started_) {
      return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0) {
      spill_device_id_ = dev;
    }
    else {
      cudaGetLastError();
    }
    stop_worker_ = false;
    worker_started_ = true;
    spill_worker_ = std::thread([this]() { spill_worker_loop(); });
  }

  void spill_worker_loop()
  {
    bool dev_set = false;
    while (true) {
      std::weak_ptr<FlipCudaResidentFluidHandle> wk;
      {
        std::unique_lock<std::mutex> lk(pool_mutex_);
        spill_cv_.wait(lk, [&]() { return stop_worker_ || !spill_queue_.empty(); });
        if (stop_worker_) {
          return;
        }
        wk = std::move(spill_queue_.front());
        spill_queue_.pop_front();
        worker_busy_ = true;
      }

      if (!dev_set) {
        if (cudaSetDevice(spill_device_id_) == cudaSuccess) {
          dev_set = true;
        }
        else {
          cudaGetLastError();
        }
      }

      auto cand = wk.lock();
      if (cand && !tearing_down_.load(std::memory_order_acquire)) {
        cudaEvent_t ready_ev = nullptr;
        bool should_spill = false;
        size_t q_bytes = 0;
        {
          std::lock_guard<std::mutex> hlk(cand->state_mutex);
          if (!cand->torn_down && cand->vram_resident && cand->pin_count == 0 && cand->spilling &&
              !cand->host_spilled)
          {
            cand->spill_in_progress = true;
            ready_ev = cand->ready_event;
            should_spill = true;
          }
          else {
            cand->spilling = false;
            q_bytes = cand->queued_spill_bytes;
            cand->queued_spill_bytes = 0;
          }
        }
        if (q_bytes > 0) {
          notify_pending_spill_cancelled(q_bytes);
        }

        if (should_spill) {
          bool spill_ok = false;
          {
            std::lock_guard<std::mutex> slk(spill_stream_mutex_);
            ensure_spill_resources_locked();
            if (spill_stream_ != nullptr) {
              if (ready_ev != nullptr) {
                cudaStreamWaitEvent(spill_stream_, ready_ev, 0);
              }
              spill_ok = cand->spill_on_worker_buffers(
                  spill_stream_, spill_stage0_, spill_stage1_, tearing_down_);
            }
          }
          size_t freed = 0;
          size_t done_q_bytes = 0;
          {
            std::lock_guard<std::mutex> hlk(cand->state_mutex);
            if (spill_ok && !cand->torn_down) {
              freed = cand->release_vram_locked(true);
              cand->host_spilled = true;
            }
            cand->spill_in_progress = false;
            cand->spilling = false;
            done_q_bytes = cand->queued_spill_bytes;
            cand->queued_spill_bytes = 0;
          }
          if (freed > 0) {
            notify_vram_freed(freed);
          }
          if (done_q_bytes > 0) {
            notify_pending_spill_cancelled(done_q_bytes);
          }
          if (spill_ok && low_vram_gpu_ && !tearing_down_.load(std::memory_order_acquire)) {
            size_t free_b = 0;
            size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < (size_t(768) << 20)) {
              fluid_pages::trim(0);
            }
            else {
              cudaGetLastError();
            }
          }
        }
      }

      {
        std::lock_guard<std::mutex> lk(pool_mutex_);
        worker_busy_ = false;
      }
      spill_done_cv_.notify_all();
    }
  }

 public:
  static ResidentSnapshotPool &get()
  {
    static ResidentSnapshotPool *pool = new ResidentSnapshotPool();
    return *pool;
  }

  bool is_tearing_down() const
  {
    return tearing_down_.load(std::memory_order_acquire);
  }

  void notify_vram_added(const size_t bytes)
  {
    total_vram_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }

  void notify_vram_freed(const size_t bytes)
  {
    size_t cur = total_vram_bytes_.load(std::memory_order_relaxed);
    while (true) {
      const size_t next = (cur > bytes) ? (cur - bytes) : 0;
      if (total_vram_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
        break;
      }
    }
  }

  void notify_pending_spill_cancelled(const size_t bytes)
  {
    if (bytes == 0) {
      return;
    }
    size_t cur = pending_spill_bytes_.load(std::memory_order_relaxed);
    while (true) {
      const size_t next = (cur > bytes) ? (cur - bytes) : 0;
      if (pending_spill_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
        break;
      }
    }
  }

  void wait_for_handle_spill_done(FlipCudaResidentFluidHandle &h)
  {
    std::unique_lock<std::mutex> lk(pool_mutex_);
    spill_done_cv_.wait(lk, [&]() {
      std::lock_guard<std::mutex> hlk(h.state_mutex);
      return !h.spill_in_progress || tearing_down_.load(std::memory_order_acquire);
    });
  }

  void register_and_trim(const std::shared_ptr<FlipCudaResidentFluidHandle> &h)
  {
    if (!h || tearing_down_.load(std::memory_order_acquire)) {
      return;
    }
    {
      std::lock_guard<std::mutex> lk(pool_mutex_);
      if (tearing_down_.load(std::memory_order_acquire)) {
        return;
      }
      if (h->uid == 0ULL) {
        h->uid = next_uid_++;
      }
      lru_.push_back(h->uid);
      auto it = std::prev(lru_.end());
      entries_[h->uid] = {h, it};
      total_vram_bytes_.fetch_add(h->vram_bytes, std::memory_order_relaxed);
    }
    init_budgets_once();
    trim_budget(h->uid, soft_budget_bytes_, hard_budget_bytes_);
  }

  void touch_lru(const uint64_t uid)
  {
    if (uid == 0ULL || tearing_down_.load(std::memory_order_acquire)) {
      return;
    }
    std::lock_guard<std::mutex> lk(pool_mutex_);
    auto it = entries_.find(uid);
    if (it != entries_.end()) {
      lru_.splice(lru_.end(), lru_, it->second.second);
    }
  }

  void unregister(const uint64_t uid)
  {
    if (uid == 0ULL) {
      return;
    }
    std::lock_guard<std::mutex> lk(pool_mutex_);
    auto it = entries_.find(uid);
    if (it != entries_.end()) {
      lru_.erase(it->second.second);
      entries_.erase(it);
    }
  }

  void trim_budget(const uint64_t keep_uid, const size_t soft_limit, const size_t hard_limit)
  {
    if (tearing_down_.load(std::memory_order_acquire)) {
      return;
    }
    if (total_vram_bytes_.load(std::memory_order_relaxed) <= soft_limit) {
      return;
    }
    std::vector<std::pair<uint64_t, std::weak_ptr<FlipCudaResidentFluidHandle>>> candidates;
    {
      std::lock_guard<std::mutex> lk(pool_mutex_);
      candidates.reserve(lru_.size());
      for (const uint64_t cid : lru_) {
        if (cid == keep_uid) {
          continue;
        }
        auto it = entries_.find(cid);
        if (it != entries_.end()) {
          candidates.push_back({cid, it->second.first});
        }
      }
    }

    bool enqueued_any = false;
    for (const auto &cw : candidates) {
      const size_t resident = total_vram_bytes_.load(std::memory_order_relaxed);
      const size_t pending = pending_spill_bytes_.load(std::memory_order_relaxed);
      if (resident <= soft_limit ||
          (resident <= hard_limit && pending >= resident - soft_limit))
      {
        break;
      }
      std::shared_ptr<FlipCudaResidentFluidHandle> cand = cw.second.lock();
      if (!cand) {
        unregister(cw.first);
        continue;
      }
      bool queue_this = false;
      size_t freed_now = 0;
      {
        std::lock_guard<std::mutex> hlk(cand->state_mutex);
        if (cand->torn_down || !cand->vram_resident || cand->pin_count > 0 || cand->spilling) {
          continue;
        }
        if (cand->host_spilled) {
          freed_now = cand->release_vram_locked(true);
        }
        else {
          cand->spilling = true;
          cand->queued_spill_bytes = cand->vram_bytes;
          pending_spill_bytes_.fetch_add(cand->vram_bytes, std::memory_order_relaxed);
          queue_this = true;
        }
      }
      if (freed_now > 0) {
        notify_vram_freed(freed_now);
      }
      if (queue_this) {
        std::lock_guard<std::mutex> lk(pool_mutex_);
        if (!tearing_down_.load(std::memory_order_acquire)) {
          ensure_worker_started_locked();
          spill_queue_.push_back(cand);
          enqueued_any = true;
        }
      }
    }
    if (enqueued_any) {
      spill_cv_.notify_one();
    }

    /* Only wait on the solver thread if resident VRAM has crossed the hard ceiling. */
    if (total_vram_bytes_.load(std::memory_order_relaxed) > hard_limit) {
      std::unique_lock<std::mutex> lk(pool_mutex_);
      spill_done_cv_.wait(lk, [&]() {
        return tearing_down_.load(std::memory_order_acquire) ||
               total_vram_bytes_.load(std::memory_order_relaxed) <= hard_limit ||
               (!worker_busy_ && spill_queue_.empty());
      });
    }
  }

  void evict_all_unpinned()
  {
    trim_budget(0ULL, 0u, 0u);
  }

  void teardown_all(const bool shutting_down)
  {
    tearing_down_.store(true, std::memory_order_release);
    std::vector<std::shared_ptr<FlipCudaResidentFluidHandle>> live;
    {
      std::lock_guard<std::mutex> lk(pool_mutex_);
      for (auto &kv : entries_) {
        if (auto sp = kv.second.first.lock()) {
          live.push_back(std::move(sp));
        }
      }
      entries_.clear();
      lru_.clear();
      spill_queue_.clear();
      pending_spill_bytes_.store(0, std::memory_order_relaxed);
      if (shutting_down) {
        stop_worker_ = true;
      }
    }
    spill_cv_.notify_all();
    {
      std::unique_lock<std::mutex> lk(pool_mutex_);
      spill_done_cv_.wait(lk, [&]() { return !worker_busy_; });
    }
    if (shutting_down && spill_worker_.joinable()) {
      spill_worker_.join();
      worker_started_ = false;
    }
    {
      std::lock_guard<std::mutex> slk(spill_stream_mutex_);
      if (spill_stream_ != nullptr) {
        cudaStreamSynchronize(spill_stream_);
        if (spill_stage0_ != nullptr) {
          cudaFreeHost(spill_stage0_);
          spill_stage0_ = nullptr;
        }
        if (spill_stage1_ != nullptr) {
          cudaFreeHost(spill_stage1_);
          spill_stage1_ = nullptr;
        }
        cudaStreamDestroy(spill_stream_);
        spill_stream_ = nullptr;
      }
    }
    for (const auto &h : live) {
      std::lock_guard<std::mutex> hlk(h->state_mutex);
      if (h->ready_event != nullptr) {
        cudaEventSynchronize(h->ready_event);
      }
      if (h->spill_done_event != nullptr) {
        cudaEventSynchronize(h->spill_done_event);
      }
      const size_t freed = h->release_vram_locked(true);
      notify_vram_freed(freed);
      h->queued_spill_bytes = 0;
      h->destroy_events_locked(true);
      h->torn_down = true;
    }
    total_vram_bytes_.store(0, std::memory_order_relaxed);
    fluid_pages::trim(0);
    /* Undo and file reload invalidate the old handles, but the next evaluation
     * must be able to register and pin fresh snapshots. Keep the guard latched
     * only when the CUDA driver is about to be shut down. */
    if (!shutting_down) {
      tearing_down_.store(false, std::memory_order_release);
    }
  }
};

FlipCudaResidentFluidHandle::~FlipCudaResidentFluidHandle()
{
  const bool driver_alive = !ResidentSnapshotPool::get().is_tearing_down();
  ResidentSnapshotPool::get().unregister(uid);
  size_t freed = 0;
  size_t cancelled_q = 0;
  {
    std::lock_guard<std::mutex> hlk(state_mutex);
    if (!torn_down) {
      cancelled_q = queued_spill_bytes;
      queued_spill_bytes = 0;
      spilling = false;
      freed = release_vram_locked(driver_alive);
      destroy_events_locked(driver_alive);
      torn_down = true;
    }
  }
  if (cancelled_q > 0) {
    ResidentSnapshotPool::get().notify_pending_spill_cancelled(cancelled_q);
  }
  ResidentSnapshotPool::get().notify_vram_freed(freed);
}

namespace {

static void evict_resident_snapshots_for_oom()
{
  ResidentSnapshotPool::get().evict_all_unpinned();
}

struct ResidentPinGuard {
  const FlipCudaResidentFluidHandle *handle = nullptr;
  bool pinned = false;

  ResidentPinGuard() = default;
  ResidentPinGuard(const ResidentPinGuard &) = delete;
  ResidentPinGuard &operator=(const ResidentPinGuard &) = delete;

  bool pin(const FlipCudaResidentFluidHandle *h, const cudaStream_t stream, std::string &r_error)
  {
    if (h == nullptr) {
      return false;
    }
    FlipCudaResidentFluidHandle *mh = const_cast<FlipCudaResidentFluidHandle *>(h);
    while (true) {
      bool must_wait = false;
      size_t cancelled_q = 0;
      {
        std::lock_guard<std::mutex> lk(mh->state_mutex);
        if (mh->torn_down || ResidentSnapshotPool::get().is_tearing_down()) {
          r_error = "FLIP CUDA: resident fluid snapshot was already torn down";
          return false;
        }
        if (mh->spill_in_progress) {
          must_wait = true;
        }
        else {
          if (mh->spilling && mh->vram_resident) {
            /* Cancel queued-but-not-started spill in O(1) so VRAM is reused immediately. */
            mh->spilling = false;
            cancelled_q = mh->queued_spill_bytes;
            mh->queued_spill_bytes = 0;
          }
          if (!mh->vram_resident) {
            if (!mh->host_spilled) {
              r_error = "FLIP CUDA: resident fluid snapshot has neither VRAM nor host spill";
              return false;
            }
            bool up_ok = false;
            const size_t added = mh->upload_from_spill_locked(stream, up_ok);
            if (!up_ok) {
              mh->release_vram_locked(true);
              r_error = "FLIP CUDA: failed uploading spilled fluid snapshot to VRAM";
              return false;
            }
            ResidentSnapshotPool::get().notify_vram_added(added);
          }
          if (mh->ready_event != nullptr) {
            cudaStreamWaitEvent(stream, mh->ready_event, 0);
          }
          mh->pin_count++;
          handle = h;
          pinned = true;
        }
      }
      if (cancelled_q > 0) {
        ResidentSnapshotPool::get().notify_pending_spill_cancelled(cancelled_q);
      }
      if (!must_wait) {
        break;
      }
      ResidentSnapshotPool::get().wait_for_handle_spill_done(*mh);
    }
    ResidentSnapshotPool::get().touch_lru(mh->uid);
    return true;
  }

  ~ResidentPinGuard()
  {
    if (pinned && handle != nullptr) {
      FlipCudaResidentFluidHandle *mh = const_cast<FlipCudaResidentFluidHandle *>(handle);
      std::lock_guard<std::mutex> lk(mh->state_mutex);
      if (mh->pin_count > 0) {
        mh->pin_count--;
      }
    }
  }
};

struct PersistentGpuSolverState {
  std::mutex op_mutex;
  cudaStream_t stream = nullptr;

  void *pinned_stage = nullptr;
  size_t pinned_stage_bytes = 0;
  PinnedSolverScalars *pinned_scalars = nullptr;
  uint64_t last_in_visc_sig = 0ULL;
  uint64_t last_in_rad_sig = 0ULL;
  float max_particle_radius = 0.0f;
  bool has_custom_in_rad = false;
  GrowBuffer<float3> d_custom_force;

  GpuParticleBuffers pt;
  GpuParticleBuffers pt_alt;
  GpuSparseGrid g;
  GpuMeshColliderState mesh_col;
  GpuInputVdbGrid in_vdb;
  bool mesh_col_valid = false;
  bool solid_field_valid = false;
  uint64_t cached_static_col_hash = 0;

  uint64_t cache_key = 0;
  float last_sim_frame = -1.0e30f;
  uint64_t last_grid_hash = 0;
  uint64_t last_pt_cfg_hash = 0;
  int64_t last_out_particle_count = -1;
  uint64_t last_out_particle_sig = 0;
  int64_t last_out_next_id = 0;
  bool has_prev_grid_state = false;
  bool last_had_nb_surface = false;
  bool last_had_nb_vel = false;
  bool has_prev_end_max_speed = false;
  float prev_end_max_speed = 0.0f;
  float prev_pos_speed_delta = 0.0f;
  size_t prev_frame_spawn_margin = 65536;
  uint64_t last_used_seq = 0;
  std::shared_ptr<const FlipCudaResidentFluidHandle> last_emitted_handle;

  struct FrameCheckpoint {
    GpuParticleBuffers pt;
    GrowBuffer<int3> tile_coords;
    GrowBuffer<uint64_t> hash_keys;
    GrowBuffer<int32_t> hash_ids;
    GrowBuffer<int32_t> tile_neighbors;
    GrowBuffer<float> phi_surface, vel_u, vel_v, vel_w, pressure;
    std::vector<GrowBuffer<float>> paired_f;
    std::vector<GrowBuffer<float3>> paired_v3;
    DeviceGridTopo topo{};
    int init_pt_count = 0;
    int64_t next_id = 0;
    bool has_prev_nb_surface = false;
    bool has_prev_nb_vel = false;
    bool valid = false;
  } checkpoint;

  PersistentGpuSolverState()
  {
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      stream = nullptr;
    }
  }

  ~PersistentGpuSolverState()
  {
    destroy_resources();
  }

  void destroy_resources()
  {
    std::lock_guard<std::mutex> lk(op_mutex);
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (pinned_stage != nullptr) {
      cudaFreeHost(pinned_stage);
      pinned_stage = nullptr;
      pinned_stage_bytes = 0;
    }
    if (pinned_scalars != nullptr) {
      cudaFreeHost(pinned_scalars);
      pinned_scalars = nullptr;
    }
    pt = GpuParticleBuffers();
    pt_alt = GpuParticleBuffers();
    g = GpuSparseGrid();
    mesh_col = GpuMeshColliderState();
    in_vdb = GpuInputVdbGrid();
    has_prev_grid_state = false;
    mesh_col_valid = false;
    solid_field_valid = false;
    last_in_visc_sig = 0ULL;
    has_prev_end_max_speed = false;
    prev_end_max_speed = 0.0f;
    prev_pos_speed_delta = 0.0f;
    prev_frame_spawn_margin = 65536;
    last_emitted_handle.reset();
    checkpoint = FrameCheckpoint();
    d_custom_force.reset();
  }

  uint8_t *ensure_pinned(const size_t bytes)
  {
    if (bytes <= pinned_stage_bytes && pinned_stage != nullptr) {
      return static_cast<uint8_t *>(pinned_stage);
    }
    if (pinned_stage != nullptr) {
      cudaFreeHost(pinned_stage);
      pinned_stage = nullptr;
      pinned_stage_bytes = 0;
    }
    const size_t alloc_bytes = std::max<size_t>(
        bytes * 2, std::max<size_t>(pinned_stage_bytes * 2, size_t(16) << 20));
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, alloc_bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    pinned_stage = ptr;
    pinned_stage_bytes = alloc_bytes;
    return static_cast<uint8_t *>(pinned_stage);
  }

  PinnedSolverScalars *ensure_pinned_scalars()
  {
    if (pinned_scalars != nullptr) {
      return pinned_scalars;
    }
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, sizeof(PinnedSolverScalars), cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    pinned_scalars = static_cast<PinnedSolverScalars *>(ptr);
    *pinned_scalars = PinnedSolverScalars{};
    return pinned_scalars;
  }
};

static bool copy_pt_buffers_d2d(GpuParticleBuffers &dst,
                                const GpuParticleBuffers &src,
                                const int n,
                                const cudaStream_t stream)
{
  dst.use_apic = src.use_apic;
  dst.use_age = src.use_age;
  dst.use_vorticity = src.use_vorticity;
  dst.use_viscosity = src.use_viscosity;
  dst.use_density = src.use_density;
  dst.use_divergence = src.use_divergence;
  dst.use_droplet = src.use_droplet;
  dst.use_ballistic = src.use_ballistic;
  dst.use_rest = src.use_rest;
  dst.use_dual_rest = src.use_dual_rest;
  const size_t num_pf = src.paired_floats.size();
  const size_t num_pv3 = src.paired_vec3s.size();
  if (!dst.ensure_all(std::max(1, n), num_pf, num_pv3)) {
    return false;
  }
  dst.count = n;
  if (n <= 0) {
    return true;
  }
  auto cp = [&](auto &d, const auto &s) -> bool {
    using T = std::remove_reference_t<decltype(*d.data())>;
    return cudaMemcpyAsync(
               d.data(), s.data(), size_t(n) * sizeof(T), cudaMemcpyDeviceToDevice, stream) ==
           cudaSuccess;
  };
  bool ok = cp(dst.pos, src.pos) && cp(dst.vel, src.vel) &&
            cp(dst.vel_ballistic, src.vel_ballistic) && cp(dst.id, src.id) &&
            cp(dst.source_index, src.source_index) && cp(dst.radius, src.radius) &&
            cp(dst.underresolved, src.underresolved) && cp(dst.sourced, src.sourced) &&
            cp(dst.alive, src.alive);
  if (src.use_apic) {
    ok = ok && cp(dst.apic_cx, src.apic_cx) && cp(dst.apic_cy, src.apic_cy) &&
         cp(dst.apic_cz, src.apic_cz);
  }
  if (src.use_age) ok = ok && cp(dst.age, src.age) && cp(dst.life, src.life);
  if (src.use_vorticity) ok = ok && cp(dst.vorticity, src.vorticity);
  if (src.use_viscosity) ok = ok && cp(dst.viscosity, src.viscosity);
  if (src.use_density) ok = ok && cp(dst.density, src.density);
  if (src.use_divergence) ok = ok && cp(dst.divergence, src.divergence);
  if (src.use_droplet) ok = ok && cp(dst.droplet, src.droplet);
  if (src.use_ballistic) ok = ok && cp(dst.ballistic, src.ballistic);
  if (src.use_rest) ok = ok && cp(dst.rest, src.rest);
  if (src.use_rest && src.use_dual_rest) ok = ok && cp(dst.rest2, src.rest2);
  for (size_t i = 0; i < num_pf; ++i) ok = ok && cp(dst.paired_floats[i], src.paired_floats[i]);
  for (size_t i = 0; i < num_pv3; ++i) ok = ok && cp(dst.paired_vec3s[i], src.paired_vec3s[i]);
  return ok;
}

static bool save_frame_checkpoint(PersistentGpuSolverState &state,
                                  const FlipCudaParticlesIO &io_particles,
                                  const bool has_prev_nb_surface,
                                  const bool has_prev_nb_vel,
                                  const cudaStream_t stream)
{
  auto &chk = state.checkpoint;
  chk.valid = false;
  chk.init_pt_count = state.pt.count;
  chk.next_id = io_particles.next_id;
  chk.has_prev_nb_surface = has_prev_nb_surface;
  chk.has_prev_nb_vel = has_prev_nb_vel;
  if (!copy_pt_buffers_d2d(chk.pt, state.pt, state.pt.count, stream)) {
    return false;
  }
  const GpuSparseGrid &g = state.g;
  const int nt = g.topo.num_tiles;
  chk.topo = g.topo;
  if (nt > 0) {
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const size_t hcap = size_t(g.topo.hash_mask) + 1u;
    if (!chk.tile_coords.ensure(nt) || !chk.hash_keys.ensure(hcap) ||
        !chk.hash_ids.ensure(hcap) || !chk.tile_neighbors.ensure(size_t(nt) * NBR_COUNT) ||
        !chk.phi_surface.ensure(nvox) || !chk.vel_u.ensure(nvox) || !chk.vel_v.ensure(nvox) ||
        !chk.vel_w.ensure(nvox) || !chk.pressure.ensure(nvox))
    {
      return false;
    }
    auto cpn = [&](auto &d, const auto &s, size_t cnt) -> bool {
      using T = std::remove_reference_t<decltype(*d.data())>;
      return cudaMemcpyAsync(d.data(), s.data(), cnt * sizeof(T), cudaMemcpyDeviceToDevice, stream) ==
             cudaSuccess;
    };
    bool ok = cpn(chk.tile_coords, g.tile_coords, nt) && cpn(chk.hash_keys, g.hash_keys, hcap) &&
              cpn(chk.hash_ids, g.hash_ids, hcap) &&
              cpn(chk.tile_neighbors, g.tile_neighbors, size_t(nt) * NBR_COUNT) &&
              cpn(chk.phi_surface, g.phi_surface, nvox) && cpn(chk.vel_u, g.vel_u, nvox) &&
              cpn(chk.vel_v, g.vel_v, nvox) && cpn(chk.vel_w, g.vel_w, nvox) &&
              cpn(chk.pressure, g.pressure, nvox);
    chk.paired_f.resize(g.paired_scalars.size());
    for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
      ok = ok && chk.paired_f[i].ensure(nvox) &&
           cpn(chk.paired_f[i], g.paired_scalars[i].data, nvox);
    }
    chk.paired_v3.resize(g.paired_vec3s.size());
    for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
      ok = ok && chk.paired_v3[i].ensure(nvox) &&
           cpn(chk.paired_v3[i], g.paired_vec3s[i].data, nvox);
    }
    if (!ok) {
      return false;
    }
  }
  chk.valid = true;
  return true;
}

static bool restore_frame_checkpoint(PersistentGpuSolverState &state,
                                     const FlipCudaSolverConfig &config,
                                     const bool has_boundaries,
                                     const bool has_force,
                                     const bool has_viscosity,
                                     const bool has_reseed_or_source,
                                     FlipCudaParticlesIO &io_particles,
                                     bool &has_prev_nb_surface,
                                     bool &has_prev_nb_vel,
                                     const cudaStream_t stream,
                                     std::string &r_error)
{
  const auto &chk = state.checkpoint;
  if (!chk.valid) {
    return false;
  }
  state.solid_field_valid = false;
  io_particles.next_id = chk.next_id;
  has_prev_nb_surface = chk.has_prev_nb_surface;
  has_prev_nb_vel = chk.has_prev_nb_vel;
  if (!copy_pt_buffers_d2d(state.pt, chk.pt, chk.init_pt_count, stream)) {
    return false;
  }
  GpuSparseGrid &g = state.g;
  const int nt = chk.topo.num_tiles;
  g.topo = chk.topo;
  if (nt > 0) {
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const size_t hcap = size_t(chk.topo.hash_mask) + 1u;
    if (!g.tile_coords.ensure(nt) || !g.hash_keys.ensure(hcap) || !g.hash_ids.ensure(hcap) ||
        !g.tile_neighbors.ensure(size_t(nt) * NBR_COUNT) ||
        !g.ensure_voxels(stream,
                         nt,
                         has_boundaries,
                         has_force,
                         has_viscosity,
                         config.use_multigrid_preconditioner,
                         config.velocity_transfer == 1,
                         !config.implicit_box_domain,
                         config.surface_tension > 0.0f,
                         has_reseed_or_source))
    {
      return false;
    }
    g.topo.tile_coords = g.tile_coords.data();
    g.topo.hash_keys = g.hash_keys.data();
    g.topo.hash_tile_ids = g.hash_ids.data();
    g.topo.tile_neighbors = g.tile_neighbors.data();
    auto cpn = [&](auto &d, const auto &s, size_t cnt) -> bool {
      using T = std::remove_reference_t<decltype(*d.data())>;
      return cudaMemcpyAsync(d.data(), s.data(), cnt * sizeof(T), cudaMemcpyDeviceToDevice, stream) ==
             cudaSuccess;
    };
    bool ok = cpn(g.tile_coords, chk.tile_coords, nt) && cpn(g.hash_keys, chk.hash_keys, hcap) &&
              cpn(g.hash_ids, chk.hash_ids, hcap) &&
              cpn(g.tile_neighbors, chk.tile_neighbors, size_t(nt) * NBR_COUNT) &&
              cpn(g.phi_surface, chk.phi_surface, nvox) && cpn(g.vel_u, chk.vel_u, nvox) &&
              cpn(g.vel_v, chk.vel_v, nvox) && cpn(g.vel_w, chk.vel_w, nvox) &&
              cpn(g.pressure, chk.pressure, nvox);
    for (size_t i = 0; i < g.paired_scalars.size() && i < chk.paired_f.size(); ++i) {
      ok = ok && cpn(g.paired_scalars[i].data, chk.paired_f[i], nvox);
    }
    for (size_t i = 0; i < g.paired_vec3s.size() && i < chk.paired_v3.size(); ++i) {
      ok = ok && cpn(g.paired_vec3s[i].data, chk.paired_v3[i], nvox);
    }
    if (!ok || !gpu_rebuild_mg_super_levels(g, config.use_multigrid_preconditioner, stream, r_error))
    {
      return false;
    }
  }
  else {
    g.topo.num_tiles = 0;
    g.mg4.count = 0;
    g.mg5.count = 0;
  }
  return true;
}

struct SessionCacheRegistry {
  static size_t max_resident_states()
  {
    static size_t s_max = []() -> size_t {
      size_t free_b = 0;
      size_t total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        if (total_b <= (size_t(8) << 30)) {
          return 2;
        }
        if (total_b <= (size_t(12) << 30)) {
          return 4;
        }
      }
      else {
        cudaGetLastError();
      }
      return 6;
    }();
    return s_max;
  }
  std::mutex mutex;
  std::unordered_map<uint64_t, std::shared_ptr<PersistentGpuSolverState>> entries;
  uint64_t access_seq = 0;
};

static SessionCacheRegistry &get_session_registry()
{
  static SessionCacheRegistry *reg = new SessionCacheRegistry();
  return *reg;
}

static std::shared_ptr<PersistentGpuSolverState> acquire_solver_state(const uint64_t key,
                                                                      const bool persistent)
{
  if (!persistent) {
    std::shared_ptr<PersistentGpuSolverState> evicted;
    if (key != 0ULL) {
      SessionCacheRegistry &reg = get_session_registry();
      std::lock_guard<std::mutex> lock(reg.mutex);
      auto it = reg.entries.find(key);
      if (it != reg.entries.end()) {
        evicted = std::move(it->second);
        reg.entries.erase(it);
      }
    }
    if (evicted) {
      evicted->destroy_resources();
    }
    return std::make_shared<PersistentGpuSolverState>();
  }
  if (key == 0ULL) {
    return std::make_shared<PersistentGpuSolverState>();
  }
  std::shared_ptr<PersistentGpuSolverState> evicted;
  std::shared_ptr<PersistentGpuSolverState> result;
  {
    SessionCacheRegistry &reg = get_session_registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(key);
    if (it != reg.entries.end()) {
      it->second->last_used_seq = ++reg.access_seq;
      return it->second;
    }
    if (reg.entries.size() >= SessionCacheRegistry::max_resident_states()) {
      auto victim = reg.entries.begin();
      for (auto cur = reg.entries.begin(); cur != reg.entries.end(); ++cur) {
        if (cur->second->last_used_seq < victim->second->last_used_seq) {
          victim = cur;
        }
      }
      if (victim != reg.entries.end()) {
        evicted = std::move(victim->second);
        reg.entries.erase(victim);
      }
    }
    result = std::make_shared<PersistentGpuSolverState>();
    result->cache_key = key;
    result->last_used_seq = ++reg.access_seq;
    reg.entries.emplace(key, result);
  }
  if (evicted) {
    evicted->destroy_resources();
    DevicePool::get().clear();
    fluid_pages::trim(0);
  }
  return result;
}

struct PinnedSurfaceScalars {
  float max_r = 0.0f;
  int32_t num_bins = 0;
  int32_t num_tiles = 0;
  int32_t pair_out[4] = {};
};

struct PersistentSurfaceCache {
  std::mutex mutex;
  cudaStream_t stream = nullptr;
  GrowBuffer<float3> d_pos, d_sorted_pos;
  GrowBuffer<float> d_rad, d_sorted_rad, d_max_r;
  GrowBuffer<uint64_t> d_keys_in, d_keys_out, d_unique_bins, d_bin_hash_keys;
  GrowBuffer<int32_t> d_idx_in, d_idx_out, d_bin_counts, d_bin_starts, d_bin_hash_ids, d_num_bins;
  GrowBuffer<uint64_t> d_tile_hash_a, d_tile_hash_b, d_compact_keys, d_sorted_keys;
  GrowBuffer<uint8_t> d_valid_flags, d_tile_class, d_cub_temp;
  GrowBuffer<int32_t> d_num_tiles, d_active_flags, d_active_off, d_int_flags, d_int_off, d_pair_out;
  GrowBuffer<int3> d_tile_coords, d_out_active_coords, d_out_interior_coords;
  GrowBuffer<float> d_phi_tiles, d_out_active_phi;
  GrowBuffer<uint64_t> d_active_masks, d_out_active_masks;

  /* Surface Nets GPU mesh extraction + collider cache buffers. */
  GrowBuffer<float4> d_sorted_pos_rad;
  GrowBuffer<int32_t> d_band_tiles, d_band_count;
  GrowBuffer<int32_t> d_tile_nbrs, d_cell_vert_id;
  GrowBuffer<int32_t> d_edge_quad_off;
  GrowBuffer<int32_t> d_tile_vert_cnt, d_tile_quad_cnt, d_tile_vert_off, d_tile_quad_off;
  GrowBuffer<float3> d_cell_vert_pos, d_sn_verts, d_sorted_vel, d_sn_out_vel;
  GrowBuffer<float> d_extra_in, d_extra_sorted;
  std::vector<GrowBuffer<float>> d_extra_out;
  GrowBuffer<int4> d_sn_quads;
  GrowBuffer<uint64_t> d_half_keys_in, d_half_keys_out;
  GrowBuffer<int32_t> d_half_corners_in, d_half_corners_out, d_edge_flags, d_edge_ids, d_corner_edges;
  GrowBuffer<int2> d_sn_edges;
  GrowBuffer<float> d_smooth_xyz, d_smooth_cnt;
  GrowBuffer<int3> d_nb_leaf_coords;
  GrowBuffer<float> d_nb_leaf_phi;
  GrowBuffer<DeviceNbBox> d_nb_neg_boxes;
  GrowBuffer<uint64_t> d_nb_hash_keys;
  GrowBuffer<int32_t> d_nb_hash_ids;
  uint64_t col_hash = 0ULL;
  GpuMeshColliderState col_state;
  void *pinned_stage = nullptr;
  size_t pinned_stage_bytes = 0;
  void *pinned_in = nullptr;
  size_t pinned_in_bytes = 0;
  PinnedSurfaceScalars *pinned_scalars = nullptr;

  ~PersistentSurfaceCache()
  {
    clear();
  }

  uint8_t *ensure_pinned_in(const size_t bytes)
  {
    if (bytes == 0) {
      return nullptr;
    }
    if (bytes <= pinned_in_bytes && pinned_in != nullptr) {
      return static_cast<uint8_t *>(pinned_in);
    }
    if (pinned_in != nullptr) {
      cudaFreeHost(pinned_in);
      pinned_in = nullptr;
      pinned_in_bytes = 0;
    }
    const size_t alloc_bytes = std::max<size_t>(
        bytes * 2, std::max<size_t>(pinned_in_bytes * 2, size_t(16) << 20));
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, alloc_bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    pinned_in = ptr;
    pinned_in_bytes = alloc_bytes;
    return static_cast<uint8_t *>(pinned_in);
  }

  PinnedSurfaceScalars *ensure_pinned_scalars()
  {
    if (pinned_scalars != nullptr) {
      return pinned_scalars;
    }
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, sizeof(PinnedSurfaceScalars), cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    pinned_scalars = static_cast<PinnedSurfaceScalars *>(ptr);
    *pinned_scalars = PinnedSurfaceScalars{};
    return pinned_scalars;
  }

  uint8_t *ensure_pinned(const size_t bytes)
  {
    if (bytes == 0) {
      return nullptr;
    }
    if (bytes <= pinned_stage_bytes && pinned_stage != nullptr) {
      return static_cast<uint8_t *>(pinned_stage);
    }
    if (pinned_stage != nullptr) {
      cudaFreeHost(pinned_stage);
      pinned_stage = nullptr;
      pinned_stage_bytes = 0;
    }
    const size_t alloc_bytes = std::max<size_t>(
        bytes * 2, std::max<size_t>(pinned_stage_bytes * 2, size_t(32) << 20));
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, alloc_bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    pinned_stage = ptr;
    pinned_stage_bytes = alloc_bytes;
    return static_cast<uint8_t *>(pinned_stage);
  }

  void ensure_stream()
  {
    if (stream == nullptr) {
      if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        stream = nullptr;
      }
    }
  }

  void clear()
  {
    std::lock_guard<std::mutex> lk(mutex);
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    d_pos.reset();
    d_sorted_pos.reset();
    d_rad.reset();
    d_sorted_rad.reset();
    d_max_r.reset();
    d_keys_in.reset();
    d_keys_out.reset();
    d_unique_bins.reset();
    d_bin_hash_keys.reset();
    d_idx_in.reset();
    d_idx_out.reset();
    d_bin_counts.reset();
    d_bin_starts.reset();
    d_bin_hash_ids.reset();
    d_num_bins.reset();
    d_tile_hash_a.reset();
    d_tile_hash_b.reset();
    d_compact_keys.reset();
    d_sorted_keys.reset();
    d_valid_flags.reset();
    d_tile_class.reset();
    d_cub_temp.reset();
    d_num_tiles.reset();
    d_active_flags.reset();
    d_active_off.reset();
    d_int_flags.reset();
    d_int_off.reset();
    d_pair_out.reset();
    d_tile_coords.reset();
    d_out_active_coords.reset();
    d_out_interior_coords.reset();
    d_phi_tiles.reset();
    d_out_active_phi.reset();
    d_active_masks.reset();
    d_out_active_masks.reset();
    d_tile_nbrs.reset();
    d_cell_vert_id.reset();
    d_edge_quad_off.reset();
    d_tile_vert_cnt.reset();
    d_tile_quad_cnt.reset();
    d_tile_vert_off.reset();
    d_tile_quad_off.reset();
    d_cell_vert_pos.reset();
    d_sorted_pos_rad.reset();
    d_band_tiles.reset();
    d_band_count.reset();
    d_sn_verts.reset();
    d_sorted_vel.reset();
    d_sn_out_vel.reset();
    d_extra_in.reset();
    d_extra_sorted.reset();
    d_extra_out.clear();
    d_sn_quads.reset();
    d_half_keys_in.reset();
    d_half_keys_out.reset();
    d_half_corners_in.reset();
    d_half_corners_out.reset();
    d_edge_flags.reset();
    d_edge_ids.reset();
    d_corner_edges.reset();
    d_sn_edges.reset();
    d_smooth_xyz.reset();
    d_smooth_cnt.reset();
    d_nb_leaf_coords.reset();
    d_nb_leaf_phi.reset();
    d_nb_neg_boxes.reset();
    d_nb_hash_keys.reset();
    d_nb_hash_ids.reset();
    col_hash = 0ULL;
    col_state.reset();
    if (pinned_stage != nullptr) {
      cudaFreeHost(pinned_stage);
      pinned_stage = nullptr;
      pinned_stage_bytes = 0;
    }
    if (pinned_in != nullptr) {
      cudaFreeHost(pinned_in);
      pinned_in = nullptr;
      pinned_in_bytes = 0;
    }
    if (pinned_scalars != nullptr) {
      cudaFreeHost(pinned_scalars);
      pinned_scalars = nullptr;
    }
  }
};

static PersistentSurfaceCache &get_surface_cache()
{
  static PersistentSurfaceCache *sc = new PersistentSurfaceCache();
  return *sc;
}

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Public Entry Points (`flip_solver_cuda_is_available`, `free_session_caches`, `step`, `surface`)
 * \{ */

bool flip_solver_cuda_is_available(std::string *r_error) {
  /* CUDA's current device belongs to the calling thread. An unrelated device's
   * capability does not tell us whether this module can launch here. */
  int device = -1;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    cudaFuncAttributes attributes{};
    err = cudaFuncGetAttributes(&attributes, k_mark_valid_hash_slots);
  }
  if (err == cudaSuccess) {
    return true;
  }
  if (r_error) {
    *r_error = (device < 0 ? std::string("CUDA device unavailable")
                           : "CUDA kernel unavailable on device " +
                                 std::to_string(device)) +
               ": " + cudaGetErrorString(err);
  }
  cudaGetLastError();
  return false;
}

void flip_solver_cuda_free_session_caches(const bool shutting_down)
{
  if (!flip_solver_cuda_is_available()) {
    return;
  }
  {
    SessionCacheRegistry &reg = get_session_registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    for (auto &kv : reg.entries) {
      if (kv.second) {
        kv.second->destroy_resources();
      }
    }
    reg.entries.clear();
  }
  ResidentSnapshotPool::get().teardown_all(shutting_down);
  get_surface_cache().clear();
  DevicePool::get().clear();
  fluid_pages::trim(0);
}

void flip_solver_cuda_reset_cache_key(const uint64_t solver_cache_key,
                                      const float sim_frame,
                                      const bool evict_entry)
{
  if (!flip_solver_cuda_is_available() || solver_cache_key == 0ULL) {
    return;
  }
  std::shared_ptr<PersistentGpuSolverState> entry;
  {
    SessionCacheRegistry &reg = get_session_registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(solver_cache_key);
    if (it == reg.entries.end()) {
      return;
    }
    entry = it->second;
    if (evict_entry) {
      reg.entries.erase(it);
    }
  }
  if (!entry) {
    return;
  }
  if (evict_entry) {
    entry->destroy_resources();
    return;
  }
  std::lock_guard<std::mutex> st_lock(entry->op_mutex);
  if (entry->stream != nullptr) {
    cudaStreamSynchronize(entry->stream);
  }
  entry->last_sim_frame = sim_frame;
  entry->last_grid_hash = 0;
  entry->last_pt_cfg_hash = 0;
  entry->last_out_particle_count = -1;
  entry->last_out_particle_sig = 0;
  entry->last_in_visc_sig = 0;
  entry->last_out_next_id = 0;
  entry->has_prev_grid_state = false;
  entry->solid_field_valid = false;
  entry->last_had_nb_surface = false;
  entry->last_had_nb_vel = false;
  entry->last_emitted_handle.reset();
  entry->pt.count = 0;
  entry->pt_alt.count = 0;
  entry->g.topo.num_tiles = 0;
  entry->g.mg4.count = 0;
  entry->g.mg5.count = 0;
}

static std::shared_ptr<PersistentGpuSolverState> find_existing_solver_state(const uint64_t key)
{
  if (key == 0ULL) {
    return {};
  }
  SessionCacheRegistry &reg = get_session_registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto it = reg.entries.find(key);
  if (it != reg.entries.end()) {
    return it->second;
  }
  return {};
}

struct GpuCacheMatchInfo {
  uint64_t cur_grid_hash = 0ULL;
  uint64_t cur_pt_cfg_hash = 0ULL;
  uint64_t in_particle_sig = 0ULL;
  bool exact_cache_hit = false;
  bool append_prefix_hit = false;
  bool append_suffix_hit = false;
  bool particle_cache_hit = false;
  bool grid_cache_hit = false;
};

static GpuCacheMatchInfo evaluate_gpu_cache_match(const PersistentGpuSolverState &state,
                                                  const FlipCudaSolverConfig &config,
                                                  const FlipCudaParticlesIO &io_particles,
                                                  const int init_n,
                                                  const FlipCudaVec3 *in_pos,
                                                  const FlipCudaVec3 *in_vel,
                                                  const int64_t *in_id)
{
  GpuCacheMatchInfo info;
  const size_t num_pf = io_particles.paired_floats.size();
  const size_t num_pv3 = io_particles.paired_vec3s.size();
  info.cur_grid_hash = compute_grid_config_hash(config);
  info.cur_pt_cfg_hash = compute_pt_config_hash(config, num_pf, num_pv3);
  info.in_particle_sig = compute_particle_signature(init_n, in_pos, in_vel, in_id);

  const bool frame_advances = (config.sim_frame > state.last_sim_frame + 1.0e-4f);
  const int prev_n = state.last_out_particle_count;
  const bool can_incremental = config.use_persistent_cache && (config.solver_cache_key != 0ULL) &&
                                 frame_advances && (prev_n > 0) && (state.pt.count == prev_n) &&
                                 (info.cur_pt_cfg_hash == state.last_pt_cfg_hash) &&
                                 (num_pf == 0 && num_pv3 == 0);
  info.exact_cache_hit = can_incremental && (init_n == prev_n) &&
                         (info.in_particle_sig == state.last_out_particle_sig);
  if (!info.exact_cache_hit && can_incremental && (init_n > prev_n) && (in_pos != nullptr)) {
    const uint64_t pref_sig = compute_particle_signature(prev_n, in_pos, in_vel, in_id);
    if (pref_sig == state.last_out_particle_sig) {
      info.append_prefix_hit = true;
    }
    else {
      const int add_n = init_n - prev_n;
      const uint64_t suff_sig = compute_particle_signature(
          prev_n,
          in_pos + add_n,
          (in_vel != nullptr) ? (in_vel + add_n) : nullptr,
          (in_id != nullptr) ? (in_id + add_n) : nullptr);
      if (suff_sig == state.last_out_particle_sig) {
        info.append_suffix_hit = true;
      }
    }
  }
  info.particle_cache_hit = info.exact_cache_hit || info.append_prefix_hit || info.append_suffix_hit;
  info.grid_cache_hit = info.particle_cache_hit && state.has_prev_grid_state &&
                        (state.g.topo.num_tiles > 0) &&
                        (info.cur_grid_hash == state.last_grid_hash);
  return info;
}

bool flip_solver_cuda_can_reuse_resident_grid(const FlipCudaSolverConfig &config,
                                              const FlipCudaParticlesIO &io_particles)
{
  if (!flip_solver_cuda_is_available() || !config.use_persistent_cache ||
      config.solver_cache_key == 0ULL)
  {
    return false;
  }
  std::shared_ptr<PersistentGpuSolverState> state = find_existing_solver_state(
      config.solver_cache_key);
  if (!state) {
    return false;
  }
  const FlipCudaParticlesHostView &hv = io_particles.host_view;
  const bool use_hv = !hv.in_positions.empty() ||
                      (hv.in_positions.data == nullptr && hv.alloc_out_vec3 != nullptr &&
                       io_particles.positions.empty());
  const FlipCudaVec3 *in_pos = use_hv ? hv.in_positions.data : io_particles.positions.data();
  const int init_n = int(use_hv ? hv.in_positions.size() : io_particles.positions.size());
  const FlipCudaVec3 *in_vel =
      (hv.in_velocities.size() == size_t(init_n)) ? hv.in_velocities.data :
      (io_particles.velocities.size() == size_t(init_n)) ? io_particles.velocities.data() :
                                                           nullptr;
  const int64_t *in_id = (hv.in_ids.size() == size_t(init_n)) ? hv.in_ids.data :
                         (io_particles.ids.size() == size_t(init_n)) ? io_particles.ids.data() :
                                                                     nullptr;
  std::lock_guard<std::mutex> state_lock(state->op_mutex);
  const FlipCudaResidentFluidHandle *rh = config.input_resident_handle;
  if (rh != nullptr && (in_pos == nullptr || config.input_pc_matches_resident)) {
    const uint64_t cur_grid_hash = compute_grid_config_hash(config);
    if (state->last_emitted_handle.get() == rh && state->has_prev_grid_state &&
        state->g.topo.num_tiles > 0 && cur_grid_hash == state->last_grid_hash)
    {
      return true;
    }
    if (rh->has_grid_state && rh->grid_topo.num_tiles > 0 && cur_grid_hash == rh->grid_hash) {
      return true;
    }
  }
  const GpuCacheMatchInfo match = evaluate_gpu_cache_match(
      *state, config, io_particles, init_n, in_pos, in_vel, in_id);
  return match.grid_cache_hit;
}

static std::shared_ptr<FlipCudaResidentFluidHandle> create_resident_fluid_handle(
    PersistentGpuSolverState &state,
    const FlipCudaSolverConfig &config,
    const FlipCudaParticlesIO &io_particles,
    const bool has_prev_nb_surface,
    const bool has_prev_nb_vel,
    const float default_radius,
    const uint64_t cur_grid_hash,
    const uint64_t cur_pt_cfg_hash,
    const cudaStream_t stream,
    std::string &r_error,
    const bool prev_handle_pinned = true)
{
  auto h = std::make_shared<FlipCudaResidentFluidHandle>();
  const GpuParticleBuffers &pt = state.pt;
  const GpuSparseGrid &g = state.g;
  const int n = pt.count;
  const int nt = (state.has_prev_grid_state && g.topo.num_tiles > 0) ? g.topo.num_tiles : 0;

  int dev_id = 0;
  cudaGetDevice(&dev_id);

  const bool store_rad = state.has_custom_in_rad || pt.use_droplet;
  const bool store_nb_surf = (nt > 0) && (has_prev_nb_surface || config.export_surface_tiles) &&
                             (g.phi_surface.data() != nullptr);
  const bool store_nb_vel = (nt > 0) && (has_prev_nb_vel || config.export_velocity_tiles) &&
                            (g.vel_u.data() != nullptr);
  const bool store_coupling_surf = (nt > 0) && config.store_coupling_grid &&
                                   (g.phi_surface.data() != nullptr);
  const bool store_coupling_vel = (nt > 0) && config.store_coupling_grid &&
                                  (g.vel_u.data() != nullptr);
  const bool store_grid = (nt > 0) && (store_nb_surf || store_nb_vel ||
                                       config.export_pressure_tiles || config.store_coupling_grid);
  const bool store_press = store_grid &&
                           (config.warm_start_pressure || config.export_pressure_tiles ||
                            config.store_coupling_grid) &&
                           (g.pressure.data() != nullptr);

  h->meta.device_id = int32_t(dev_id);
  h->meta.solver_cache_key = config.solver_cache_key;
  h->meta.eval_instance_key = config.eval_instance_key;
  h->meta.sim_frame = io_particles.sim_frame + 1;
  static std::atomic<uint64_t> s_res_version{1ULL};
  h->meta.version = s_res_version.fetch_add(1ULL, std::memory_order_relaxed);
  h->meta.particle_count = n;
  h->meta.next_id = io_particles.next_id;
  h->meta.max_particle_radius = store_rad ? std::max(default_radius, state.max_particle_radius) :
                                            default_radius;
  h->meta.rest_ratio = io_particles.rest_ratio;
  h->meta.rest2_ratio = io_particles.rest2_ratio;
  h->meta.has_custom_radius = store_rad;
  h->meta.has_velocity = true;
  h->meta.has_apic = pt.use_apic;
  h->meta.has_vorticity = pt.use_vorticity;
  h->meta.has_viscosity = pt.use_viscosity;
  h->meta.has_density = pt.use_density;
  h->meta.has_divergence = pt.use_divergence;
  h->meta.has_droplet = pt.use_droplet;
  h->meta.has_underresolved = config.export_internal_attributes;
  h->meta.has_ballistic = pt.use_ballistic;
  h->meta.has_age_life = pt.use_age;
  h->meta.has_rest = pt.use_rest;
  h->meta.has_rest2 = pt.use_rest && pt.use_dual_rest;
  h->meta.has_nb_surface = store_nb_surf;
  h->meta.has_nb_velocity = store_nb_vel;
  h->meta.dx = config.dx;
  h->meta.origin = {config.origin.x, config.origin.y, config.origin.z};
  h->meta.domain_min = {config.domain_min.x, config.domain_min.y, config.domain_min.z};
  h->meta.domain_max = {config.domain_max.x, config.domain_max.y, config.domain_max.z};
  h->meta.nb_bg = (config.enable_narrow_band ? (config.narrow_band_width + 4.0f) : 4.0f) * config.dx;
  h->meta.nb_num_tiles = store_grid ? nt : 0;

  h->grid_hash = cur_grid_hash;
  h->pt_cfg_hash = cur_pt_cfg_hash;
  h->has_custom_in_rad = state.has_custom_in_rad;
  h->last_in_visc_sig = state.last_in_visc_sig;
  h->last_in_rad_sig = state.last_in_rad_sig;
  h->has_prev_end_max_speed = state.has_prev_end_max_speed;
  h->prev_end_max_speed = state.prev_end_max_speed;
  h->prev_pos_speed_delta = state.prev_pos_speed_delta;
  h->prev_frame_spawn_margin = state.prev_frame_spawn_margin;
  h->default_radius = default_radius;
  h->config_viscosity = config.viscosity;
  h->config_density = config.density;
  h->count = n;

  const bool minimal_display_snapshot = !config.export_cpu_pointcloud &&
                                        !config.store_coupling_grid &&
                                        (!config.use_persistent_cache || !prev_handle_pinned);
  bool ok = true;
  if (n > 0) {
    ok = ok && h->pos.copy_from_device(pt.pos.data(), n, stream) &&
         h->vel.copy_from_device(pt.vel.data(), n, stream);
    if (config.enable_id && !minimal_display_snapshot) {
      ok = ok && h->id.copy_from_device(pt.id.data(), n, stream);
    }
    if ((config.export_source_indices || config.export_internal_attributes) &&
        !minimal_display_snapshot)
    {
      ok = ok && h->source_index.copy_from_device(pt.source_index.data(), n, stream);
    }
    if (store_rad) {
      ok = ok && h->radius.copy_from_device(pt.radius.data(), n, stream);
    }
    if (pt.use_apic && !minimal_display_snapshot) {
      ok = ok && h->apic_cx.copy_from_device(pt.apic_cx.data(), n, stream) &&
           h->apic_cy.copy_from_device(pt.apic_cy.data(), n, stream) &&
           h->apic_cz.copy_from_device(pt.apic_cz.data(), n, stream);
    }
    if (pt.use_age) {
      ok = ok && h->age.copy_from_device(pt.age.data(), n, stream) &&
           h->life.copy_from_device(pt.life.data(), n, stream);
    }
    if (pt.use_vorticity) {
      ok = ok && h->vorticity.copy_from_device(pt.vorticity.data(), n, stream);
    }
    if (pt.use_viscosity) {
      ok = ok && h->viscosity.copy_from_device(pt.viscosity.data(), n, stream);
    }
    if (pt.use_density) {
      ok = ok && h->density.copy_from_device(pt.density.data(), n, stream);
    }
    if (pt.use_divergence) {
      ok = ok && h->divergence.copy_from_device(pt.divergence.data(), n, stream);
    }
    if (pt.use_droplet) {
      ok = ok && h->droplet.copy_from_device(pt.droplet.data(), n, stream);
    }
    if (config.export_internal_attributes && pt.underresolved.data() != nullptr) {
      ok = ok && h->underresolved.copy_from_device(pt.underresolved.data(), n, stream);
    }
    if (pt.use_ballistic) {
      ok = ok && h->ballistic.copy_from_device(pt.ballistic.data(), n, stream);
    }
    if (pt.use_rest) {
      ok = ok && h->rest.copy_from_device(pt.rest.data(), n, stream);
      if (pt.use_dual_rest) {
        ok = ok && h->rest2.copy_from_device(pt.rest2.data(), n, stream);
      }
    }
    h->paired_floats.resize(io_particles.paired_floats.size());
    for (size_t i = 0; i < io_particles.paired_floats.size() && i < pt.paired_floats.size(); ++i) {
      h->paired_floats[i].name = io_particles.paired_floats[i].name;
      ok = ok && h->paired_floats[i].buf.copy_from_device(pt.paired_floats[i].data(), n, stream);
    }
    h->paired_vec3s.resize(io_particles.paired_vec3s.size());
    for (size_t i = 0; i < io_particles.paired_vec3s.size() && i < pt.paired_vec3s.size(); ++i) {
      h->paired_vec3s[i].name = io_particles.paired_vec3s[i].name;
      ok = ok && h->paired_vec3s[i].buf.copy_from_device(pt.paired_vec3s[i].data(), n, stream);
    }
  }

  if (ok && store_grid) {
    h->has_grid_state = true;
    h->grid_topo = g.topo;
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const size_t hcap = size_t(g.topo.hash_mask) + 1u;
    h->grid_hash_cap = uint32_t(hcap);
    h->has_pressure_tiles = store_press;
    ok = ok && h->tile_coords.copy_from_device(g.tile_coords.data(), nt, stream) &&
         h->hash_keys.copy_from_device(g.hash_keys.data(), hcap, stream) &&
         h->hash_ids.copy_from_device(g.hash_ids.data(), hcap, stream) &&
         h->tile_neighbors.copy_from_device(
             g.tile_neighbors.data(), size_t(nt) * NBR_COUNT, stream);
    if (store_nb_surf || store_coupling_surf) {
      ok = ok && h->phi_surface.copy_from_device(g.phi_surface.data(), nvox, stream);
    }
    if (store_nb_vel || store_coupling_vel) {
      ok = ok && h->vel_u.copy_from_device(g.vel_u.data(), nvox, stream) &&
           h->vel_v.copy_from_device(g.vel_v.data(), nvox, stream) &&
           h->vel_w.copy_from_device(g.vel_w.data(), nvox, stream);
    }
    if (store_press) {
      ok = ok && h->pressure.copy_from_device(g.pressure.data(), nvox, stream);
    }
    if (config.enable_narrow_band) {
      h->paired_grid_floats.resize(g.paired_scalars.size());
      for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
        h->paired_grid_floats[i].name = g.paired_scalars[i].name;
        ok = ok && h->paired_grid_floats[i].buf.copy_from_device(
                       g.paired_scalars[i].data.data(), nvox, stream);
      }
      h->paired_grid_vec3s.resize(g.paired_vec3s.size());
      for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
        h->paired_grid_vec3s[i].name = g.paired_vec3s[i].name;
        ok = ok && h->paired_grid_vec3s[i].buf.copy_from_device(
                       g.paired_vec3s[i].data.data(), nvox, stream);
      }
    }
  }

  if (!ok) {
    h->release_vram_locked(true);
    h->destroy_events_locked(true);
    h->torn_down = true;
    r_error = "FLIP CUDA: failed creating immutable resident snapshot in VRAM";
    return nullptr;
  }

  size_t total_b = 0;
  h->for_each_buffer([&](const auto &b) { total_b += b.recompute_vram_bytes(); });
  h->vram_bytes = total_b;
  if (!check_cuda(cudaEventCreateWithFlags(&h->ready_event, cudaEventDisableTiming),
                  "resident ready_event create",
                  r_error) ||
      !check_cuda(cudaEventRecord(h->ready_event, stream), "resident ready_event record", r_error))
  {
    h->release_vram_locked(true);
    h->destroy_events_locked(true);
    h->torn_down = true;
    return nullptr;
  }
  h->vram_resident = true;
  ResidentSnapshotPool::get().register_and_trim(h);
  return h;
}

static bool restore_state_from_resident_handle(PersistentGpuSolverState &state,
                                               const FlipCudaResidentFluidHandle &rh,
                                               const FlipCudaSolverConfig &config,
                                               const float default_radius,
                                               const size_t num_pf,
                                               const size_t num_pv3,
                                               const bool has_boundaries,
                                               const bool has_force,
                                               const bool has_viscosity,
                                               const bool has_reseed_or_source,
                                               FlipCudaParticlesIO &io_particles,
                                               bool &r_grid_restored,
                                               const cudaStream_t stream,
                                               std::string &r_error)
{
  r_grid_restored = false;
  state.solid_field_valid = false;
  ResidentPinGuard pin;
  if (!pin.pin(&rh, stream, r_error)) {
    return false;
  }
  std::lock_guard<std::mutex> hlk(rh.state_mutex);

  GpuParticleBuffers &pt = state.pt;
  GpuParticleBuffers &pt_alt = state.pt_alt;
  const int n = rh.count;
  const size_t init_cap = std::max<size_t>(size_t(n) + 1024u, 1024u);
  if (!pt.ensure_all(init_cap, num_pf, num_pv3) || !pt_alt.ensure_all(init_cap, num_pf, num_pv3)) {
    r_error = "FLIP CUDA: OOM restoring particle buffers from resident snapshot";
    return false;
  }
  pt.count = n;

  bool ok = true;
  if (n > 0) {
    ok = ok && rh.pos.copy_to_device(pt.pos.data(), stream) &&
         rh.vel.copy_to_device(pt.vel.data(), stream);
    if (rh.id.ptr != nullptr && rh.id.count == size_t(n)) {
      ok = ok && rh.id.copy_to_device(pt.id.data(), stream);
    }
    if (rh.source_index.ptr != nullptr && rh.source_index.count == size_t(n)) {
      ok = ok && rh.source_index.copy_to_device(pt.source_index.data(), stream);
    }
    if (rh.meta.has_custom_radius && rh.radius.ptr != nullptr && rh.radius.count == size_t(n)) {
      ok = ok && rh.radius.copy_to_device(pt.radius.data(), stream);
    }
    const bool need_id_init = (rh.id.ptr == nullptr || rh.id.count != size_t(n));
    const bool need_src_init = (rh.source_index.ptr == nullptr || rh.source_index.count != size_t(n));
    const bool need_rad_init = !(rh.meta.has_custom_radius && rh.radius.ptr != nullptr &&
                                 rh.radius.count == size_t(n));

    const bool copy_apic = pt.use_apic && rh.meta.has_apic && rh.apic_cx.ptr != nullptr;
    if (copy_apic) {
      ok = ok && rh.apic_cx.copy_to_device(pt.apic_cx.data(), stream) &&
           rh.apic_cy.copy_to_device(pt.apic_cy.data(), stream) &&
           rh.apic_cz.copy_to_device(pt.apic_cz.data(), stream);
    }
    const bool copy_age = pt.use_age && rh.meta.has_age_life && rh.age.ptr != nullptr;
    if (copy_age) {
      ok = ok && rh.age.copy_to_device(pt.age.data(), stream) &&
           rh.life.copy_to_device(pt.life.data(), stream);
    }
    const bool copy_vort = pt.use_vorticity && rh.meta.has_vorticity && rh.vorticity.ptr != nullptr;
    if (copy_vort) {
      ok = ok && rh.vorticity.copy_to_device(pt.vorticity.data(), stream);
    }
    const bool copy_visc = pt.use_viscosity && rh.meta.has_viscosity && rh.viscosity.ptr != nullptr;
    if (copy_visc) {
      ok = ok && rh.viscosity.copy_to_device(pt.viscosity.data(), stream);
    }
    const bool copy_dens = pt.use_density && rh.meta.has_density && rh.density.ptr != nullptr;
    if (copy_dens) {
      ok = ok && rh.density.copy_to_device(pt.density.data(), stream);
    }
    const bool copy_div = pt.use_divergence && rh.meta.has_divergence && rh.divergence.ptr != nullptr;
    if (copy_div) {
      ok = ok && rh.divergence.copy_to_device(pt.divergence.data(), stream);
    }
    const bool copy_drop = pt.use_droplet && rh.meta.has_droplet && rh.droplet.ptr != nullptr;
    if (copy_drop) {
      ok = ok && rh.droplet.copy_to_device(pt.droplet.data(), stream);
    }
    const bool copy_bal = pt.use_ballistic && rh.meta.has_ballistic && rh.ballistic.ptr != nullptr;
    if (copy_bal) {
      ok = ok && rh.ballistic.copy_to_device(pt.ballistic.data(), stream);
    }
    const bool copy_rest = pt.use_rest && rh.meta.has_rest && rh.rest.ptr != nullptr;
    if (copy_rest) {
      ok = ok && rh.rest.copy_to_device(pt.rest.data(), stream);
    }
    const bool copy_rest2 =
        pt.use_rest && pt.use_dual_rest && rh.meta.has_rest2 && rh.rest2.ptr != nullptr;
    if (copy_rest2) {
      ok = ok && rh.rest2.copy_to_device(pt.rest2.data(), stream);
    }
    for (size_t i = 0; i < num_pf; ++i) {
      bool matched = false;
      for (const auto &rf : rh.paired_floats) {
        if (rf.name == io_particles.paired_floats[i].name && rf.buf.count == size_t(n)) {
          ok = ok && rf.buf.copy_to_device(pt.paired_floats[i].data(), stream);
          matched = true;
          break;
        }
      }
      if (!matched) {
        ok = ok && pt.paired_floats[i].zero(n, stream);
      }
    }
    for (size_t i = 0; i < num_pv3; ++i) {
      bool matched = false;
      for (const auto &rv : rh.paired_vec3s) {
        if (rv.name == io_particles.paired_vec3s[i].name && rv.buf.count == size_t(n)) {
          ok = ok && rv.buf.copy_to_device(pt.paired_vec3s[i].data(), stream);
          matched = true;
          break;
        }
      }
      if (!matched) {
        ok = ok && pt.paired_vec3s[i].zero(n, stream);
      }
    }
    if (!ok) {
      r_error = "FLIP CUDA: D2D particle copy failed restoring resident snapshot";
      return false;
    }

    k_init_particle_defaults<<<grid_blocks(n), 256, 0, stream>>>(pt.view(),
                                                                 0,
                                                                 n,
                                                                 0,
                                                                 default_radius,
                                                                 config.viscosity,
                                                                 config.density,
                                                                 need_id_init,
                                                                 need_src_init,
                                                                 need_rad_init,
                                                                 false,
                                                                 pt.use_apic && !copy_apic,
                                                                 pt.use_age && !copy_age,
                                                                 pt.use_vorticity && !copy_vort,
                                                                 pt.use_viscosity && !copy_visc,
                                                                 pt.use_density && !copy_dens,
                                                                 pt.use_divergence && !copy_div,
                                                                 pt.use_droplet && !copy_drop,
                                                                 pt.use_ballistic && !copy_bal,
                                                                 pt.use_rest && !copy_rest,
                                                                 pt.use_rest && pt.use_dual_rest &&
                                                                     !copy_rest2);
  }

  io_particles.next_id = std::max(io_particles.next_id, rh.meta.next_id);
  io_particles.rest_ratio = rh.meta.rest_ratio;
  io_particles.rest2_ratio = rh.meta.rest2_ratio;

  state.max_particle_radius = std::max(default_radius, rh.meta.max_particle_radius);
  state.has_custom_in_rad = rh.has_custom_in_rad;
  state.last_in_visc_sig = rh.last_in_visc_sig;
  state.last_in_rad_sig = rh.last_in_rad_sig;
  state.has_prev_end_max_speed = rh.has_prev_end_max_speed;
  state.prev_end_max_speed = rh.prev_end_max_speed;
  state.prev_pos_speed_delta = rh.prev_pos_speed_delta;
  state.prev_frame_spawn_margin = rh.prev_frame_spawn_margin;

  GpuSparseGrid &g = state.g;
  if (rh.has_grid_state && rh.grid_topo.num_tiles > 0) {
    const int nt = rh.grid_topo.num_tiles;
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const size_t hcap = size_t(rh.grid_hash_cap);
    if (g.tile_coords.ensure(nt) && g.hash_keys.ensure(hcap) && g.hash_ids.ensure(hcap) &&
        g.tile_neighbors.ensure(size_t(nt) * NBR_COUNT) &&
        g.ensure_voxels(stream,
                        nt,
                        has_boundaries,
                        has_force,
                        has_viscosity,
                        config.use_multigrid_preconditioner,
                        config.velocity_transfer == 1,
                        !config.implicit_box_domain,
                        config.surface_tension > 0.0f,
                        has_reseed_or_source))
    {
      g.topo = rh.grid_topo;
      g.topo.tile_coords = g.tile_coords.data();
      g.topo.hash_keys = g.hash_keys.data();
      g.topo.hash_tile_ids = g.hash_ids.data();
      g.topo.tile_neighbors = g.tile_neighbors.data();

      bool gok = rh.tile_coords.copy_to_device(g.tile_coords.data(), stream) &&
                 rh.hash_keys.copy_to_device(g.hash_keys.data(), stream) &&
                 rh.hash_ids.copy_to_device(g.hash_ids.data(), stream) &&
                 rh.tile_neighbors.copy_to_device(g.tile_neighbors.data(), stream);
      if (gok) {
        gok = gpu_rebuild_mg_super_levels(g, config.use_multigrid_preconditioner, stream, r_error);
      }
      if (rh.meta.has_nb_surface && rh.phi_surface.ptr != nullptr) {
        gok = gok && rh.phi_surface.copy_to_device(g.phi_surface.data(), stream);
      }
      if (rh.meta.has_nb_velocity && rh.vel_u.ptr != nullptr) {
        gok = gok && rh.vel_u.copy_to_device(g.vel_u.data(), stream) &&
              rh.vel_v.copy_to_device(g.vel_v.data(), stream) &&
              rh.vel_w.copy_to_device(g.vel_w.data(), stream);
      }
      if (rh.has_pressure_tiles && rh.pressure.ptr != nullptr) {
        gok = gok && rh.pressure.copy_to_device(g.pressure.data(), stream);
      }
      else {
        cudaMemsetAsync(g.pressure.data(), 0, nvox * sizeof(float), stream);
      }
      for (size_t i = 0; i < num_pf; ++i) {
        bool matched = false;
        for (const auto &rg : rh.paired_grid_floats) {
          if (rg.name == g.paired_scalars[i].name && rg.buf.count == nvox) {
            gok = gok && g.paired_scalars[i].data.ensure(nvox) &&
                  rg.buf.copy_to_device(g.paired_scalars[i].data.data(), stream);
            matched = true;
            break;
          }
        }
        if (!matched) {
          g.paired_scalars[i].data.zero(nvox, stream);
        }
      }
      for (size_t i = 0; i < num_pv3; ++i) {
        bool matched = false;
        for (const auto &rg : rh.paired_grid_vec3s) {
          if (rg.name == g.paired_vec3s[i].name && rg.buf.count == nvox) {
            gok = gok && g.paired_vec3s[i].data.ensure(nvox) &&
                  rg.buf.copy_to_device(g.paired_vec3s[i].data.data(), stream);
            matched = true;
            break;
          }
        }
        if (!matched) {
          g.paired_vec3s[i].data.zero(nvox, stream);
        }
      }
      if (gok) {
        r_grid_restored = true;
        state.has_prev_grid_state = true;
        state.last_had_nb_surface = rh.meta.has_nb_surface;
        state.last_had_nb_vel = rh.meta.has_nb_velocity;
        state.last_grid_hash = rh.grid_hash;
      }
    }
  }
  else {
    g.mg4.count = 0;
    g.mg5.count = 0;
  }
  state.last_pt_cfg_hash = rh.pt_cfg_hash;
  state.last_out_particle_count = n;
  state.last_out_next_id = io_particles.next_id;
  return true;
}

FlipCudaResidentFluidHandleMeta flip_cuda_resident_get_meta(
    const FlipCudaResidentFluidHandle &handle)
{
  std::lock_guard<std::mutex> lk(handle.token_mutex);
  return handle.meta;
}

void flip_cuda_resident_record_pc_tokens(const FlipCudaResidentFluidHandle &handle,
                                         const void *pc_ptr,
                                         const void *pos_sharing,
                                         const uint64_t pos_version,
                                         const void *vel_sharing,
                                         const uint64_t vel_version,
                                         const void *rad_sharing,
                                         const uint64_t rad_version,
                                         const void *id_sharing,
                                         const uint64_t id_version,
                                         const size_t custom_float_count,
                                         const size_t custom_vec3_count)
{
  std::lock_guard<std::mutex> lk(handle.token_mutex);
  handle.meta.pc_ptr = pc_ptr;
  handle.meta.pos_sharing = pos_sharing;
  handle.meta.pos_version = pos_version;
  handle.meta.vel_sharing = vel_sharing;
  handle.meta.vel_version = vel_version;
  handle.meta.rad_sharing = rad_sharing;
  handle.meta.rad_version = rad_version;
  handle.meta.id_sharing = id_sharing;
  handle.meta.id_version = id_version;
  handle.meta.custom_float_count = custom_float_count;
  handle.meta.custom_vec3_count = custom_vec3_count;
}

bool flip_cuda_resident_materialize_particles(const FlipCudaResidentFluidHandle &handle,
                                              const bool include_internal_attrs,
                                              FlipCudaParticlesIO &r_particles,
                                              std::string &r_error)
{
  if (!flip_solver_cuda_is_available()) {
    r_error = "FLIP CUDA: device unavailable for materializing particles";
    return false;
  }
  cudaStream_t stream = nullptr;
  if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "materialize stream create",
                  r_error))
  {
    return false;
  }
  struct StreamCleanup {
    cudaStream_t s = nullptr;
    ~StreamCleanup()
    {
      if (s != nullptr) {
        cudaStreamDestroy(s);
      }
    }
  } stream_guard{stream};

  ResidentPinGuard pin;
  if (!pin.pin(&handle, stream, r_error)) {
    return false;
  }
  std::lock_guard<std::mutex> hlk(handle.state_mutex);

  const int n = handle.count;
  r_particles.next_id = handle.meta.next_id;
  r_particles.sim_frame = handle.meta.sim_frame - 1;
  r_particles.rest_ratio = handle.meta.rest_ratio;
  r_particles.rest2_ratio = handle.meta.rest2_ratio;
  r_particles.initialized = true;
  if (n <= 0) {
    r_particles.positions.clear();
    r_particles.velocities.clear();
    r_particles.ids.clear();
    r_particles.source_indices.clear();
    r_particles.radii.clear();
    return true;
  }

  bool need_sync = false;
  bool ok = true;
  auto dl_vec3 = [&](const ResidentVramBuffer<float3> &src, std::vector<FlipCudaVec3> &dst) {
    if (src.count == size_t(n) && (src.ptr != nullptr || src.host_spill.size() == size_t(n))) {
      if (src.host_spill.size() == size_t(n)) {
        dst.resize(n);
        std::memcpy(dst.data(), src.host_spill.data(), size_t(n) * sizeof(FlipCudaVec3));
      }
      else {
        dst.resize(n);
        need_sync = true;
        ok = ok && (cudaMemcpyAsync(dst.data(),
                                    src.ptr,
                                    size_t(n) * sizeof(FlipCudaVec3),
                                    cudaMemcpyDeviceToHost,
                                    stream) == cudaSuccess);
      }
    }
    else {
      dst.clear();
    }
  };
  auto dl_float = [&](const ResidentVramBuffer<float> &src, std::vector<float> &dst) {
    if (src.count == size_t(n) && (src.ptr != nullptr || src.host_spill.size() == size_t(n))) {
      ok = ok && src.copy_to_host(dst, stream, need_sync);
    }
    else {
      dst.clear();
    }
  };

  dl_vec3(handle.pos, r_particles.positions);
  dl_vec3(handle.vel, r_particles.velocities);
  if (handle.id.count == size_t(n)) {
    ok = ok && handle.id.copy_to_host(r_particles.ids, stream, need_sync);
  }
  else {
    r_particles.ids.clear();
  }
  if (include_internal_attrs && handle.source_index.count == size_t(n)) {
    ok = ok && handle.source_index.copy_to_host(r_particles.source_indices, stream, need_sync);
  }
  else {
    r_particles.source_indices.clear();
  }
  if (handle.meta.has_custom_radius) {
    dl_float(handle.radius, r_particles.radii);
  }
  else {
    r_particles.radii.clear();
  }
  auto dl_half3 = [&](const ResidentVramBuffer<Half3> &src, std::vector<FlipCudaVec3> &dst) {
    if (src.count == size_t(n) && (src.ptr != nullptr || src.host_spill.size() == size_t(n))) {
      std::vector<Half3> tmp_h;
      ok = ok && src.copy_to_host(tmp_h, stream, need_sync);
      if (ok) {
        if (need_sync) {
          cudaStreamSynchronize(stream);
        }
        dst.resize(n);
        for (int i = 0; i < n; ++i) {
          const uint16_t *u = reinterpret_cast<const uint16_t *>(&tmp_h[i]);
          auto h2f = [](uint16_t h) -> float {
            const uint32_t s = uint32_t(h & 0x8000u) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x03FFu;
            uint32_t f;
            if (e == 0) {
              if (m == 0) f = s;
              else {
                uint32_t mm = m, ee = 127 - 14;
                while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
                f = s | (ee << 23) | ((mm & 0x03FFu) << 13);
              }
            }
            else if (e == 31) {
              f = s | 0x7F800000u | (m << 13);
            }
            else {
              f = s | ((e + (127 - 15)) << 23) | (m << 13);
            }
            float out;
            std::memcpy(&out, &f, sizeof(float));
            return out;
          };
          dst[i] = {h2f(u[0]), h2f(u[1]), h2f(u[2])};
        }
      }
    }
    else {
      dst.clear();
    }
  };
  if (include_internal_attrs) {
    dl_half3(handle.apic_cx, r_particles.apic_cx);
    dl_half3(handle.apic_cy, r_particles.apic_cy);
    dl_half3(handle.apic_cz, r_particles.apic_cz);
    dl_float(handle.underresolved, r_particles.underresolved);
    dl_float(handle.divergence, r_particles.divergences);
    dl_float(handle.ballistic, r_particles.ballistics);
  }
  else {
    r_particles.apic_cx.clear();
    r_particles.apic_cy.clear();
    r_particles.apic_cz.clear();
    r_particles.underresolved.clear();
    r_particles.divergences.clear();
    r_particles.ballistics.clear();
  }
  dl_float(handle.age, r_particles.ages);
  dl_float(handle.life, r_particles.lives);
  dl_float(handle.vorticity, r_particles.vorticities);
  dl_float(handle.viscosity, r_particles.viscosities);
  dl_float(handle.density, r_particles.densities);
  dl_float(handle.droplet, r_particles.droplets);
  dl_vec3(handle.rest, r_particles.rest);
  dl_vec3(handle.rest2, r_particles.rest2);

  r_particles.paired_floats.resize(handle.paired_floats.size());
  for (size_t i = 0; i < handle.paired_floats.size(); ++i) {
    r_particles.paired_floats[i].name = handle.paired_floats[i].name;
    dl_float(handle.paired_floats[i].buf, r_particles.paired_floats[i].values);
  }
  r_particles.paired_vec3s.resize(handle.paired_vec3s.size());
  for (size_t i = 0; i < handle.paired_vec3s.size(); ++i) {
    r_particles.paired_vec3s[i].name = handle.paired_vec3s[i].name;
    dl_vec3(handle.paired_vec3s[i].buf, r_particles.paired_vec3s[i].values);
  }
  if (ok && need_sync) {
    if (!check_cuda(cudaStreamSynchronize(stream), "materialize particles sync", r_error)) {
      return false;
    }
  }
  if (!ok) {
    r_error = "FLIP CUDA: failed copying resident particle channels to host";
  }
  return ok;
}

bool flip_cuda_resident_materialize_point_attr_float(const FlipCudaResidentFluidHandle &handle,
                                                     const char *attr_name,
                                                     std::vector<float> &r_out,
                                                     std::string &r_error)
{
  r_out.clear();
  if (attr_name == nullptr || handle.count <= 0) {
    return true;
  }
  const std::string name(attr_name);
  if (name == "radius" || name == "pscale") {
    if (!handle.meta.has_custom_radius) {
      r_out.assign(size_t(handle.count), handle.default_radius);
      return true;
    }
  }
  cudaStream_t stream = nullptr;
  if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "materialize float attr stream",
                  r_error))
  {
    return false;
  }
  struct StreamCleanup {
    cudaStream_t s = nullptr;
    ~StreamCleanup()
    {
      if (s != nullptr) {
        cudaStreamDestroy(s);
      }
    }
  } stream_guard{stream};
  ResidentPinGuard pin;
  if (!pin.pin(&handle, stream, r_error)) {
    return false;
  }
  std::lock_guard<std::mutex> hlk(handle.state_mutex);

  const ResidentVramBuffer<float> *src = nullptr;
  if (name == "radius" || name == "pscale") src = &handle.radius;
  else if (name == "vorticity") src = &handle.vorticity;
  else if (name == "viscosity") src = &handle.viscosity;
  else if (name == "density" || name == "massdensity") src = &handle.density;
  else if (name == "age") src = &handle.age;
  else if (name == "life") src = &handle.life;
  else if (name == "divergence") src = &handle.divergence;
  else if (name == "droplet") src = &handle.droplet;
  else if (name == "underresolved") src = &handle.underresolved;
  else if (name == "ballistic") src = &handle.ballistic;
  else {
    for (const auto &c : handle.paired_floats) {
      if (c.name == name) {
        src = &c.buf;
        break;
      }
    }
  }
  if (src == nullptr || src->count != size_t(handle.count)) {
    return true;
  }
  bool need_sync = false;
  if (!src->copy_to_host(r_out, stream, need_sync)) {
    r_error = "FLIP CUDA: failed copying point float attribute to host";
    return false;
  }
  if (need_sync && !check_cuda(cudaStreamSynchronize(stream), "materialize float attr sync", r_error))
  {
    return false;
  }
  return true;
}

bool flip_cuda_resident_materialize_point_attr_vec3(const FlipCudaResidentFluidHandle &handle,
                                                    const char *attr_name,
                                                    std::vector<FlipCudaVec3> &r_out,
                                                    std::string &r_error)
{
  r_out.clear();
  if (attr_name == nullptr || handle.count <= 0) {
    return true;
  }
  const std::string name(attr_name);
  cudaStream_t stream = nullptr;
  if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "materialize vec3 attr stream",
                  r_error))
  {
    return false;
  }
  struct StreamCleanup {
    cudaStream_t s = nullptr;
    ~StreamCleanup()
    {
      if (s != nullptr) {
        cudaStreamDestroy(s);
      }
    }
  } stream_guard{stream};
  ResidentPinGuard pin;
  if (!pin.pin(&handle, stream, r_error)) {
    return false;
  }
  std::lock_guard<std::mutex> hlk(handle.state_mutex);

  if (name == "apic_cx" || name == "apic_cy" || name == "apic_cz") {
    const ResidentVramBuffer<Half3> *hsrc =
        (name == "apic_cx") ? &handle.apic_cx :
        ((name == "apic_cy") ? &handle.apic_cy : &handle.apic_cz);
    if (hsrc->count != size_t(handle.count)) {
      return true;
    }
    const int n = handle.count;
    std::vector<Half3> tmp_h;
    bool need_sync = false;
    if (!hsrc->copy_to_host(tmp_h, stream, need_sync)) {
      r_error = "FLIP CUDA: failed reading FP16 APIC attribute";
      return false;
    }
    if (need_sync) {
      cudaStreamSynchronize(stream);
    }
    r_out.resize(n);
    for (int i = 0; i < n; ++i) {
      const uint16_t *u = reinterpret_cast<const uint16_t *>(&tmp_h[i]);
      auto h2f = [](uint16_t h) -> float {
        const uint32_t s = uint32_t(h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x03FFu;
        uint32_t f;
        if (e == 0) {
          if (m == 0) f = s;
          else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            f = s | (ee << 23) | ((mm & 0x03FFu) << 13);
          }
        }
        else if (e == 31) {
          f = s | 0x7F800000u | (m << 13);
        }
        else {
          f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, sizeof(float));
        return out;
      };
      r_out[i] = {h2f(u[0]), h2f(u[1]), h2f(u[2])};
    }
    return true;
  }

  const ResidentVramBuffer<float3> *src = nullptr;
  if (name == "position" || name == "P") src = &handle.pos;
  else if (name == "velocity" || name == "v") src = &handle.vel;
  else if (name == "rest") src = &handle.rest;
  else if (name == "rest2") src = &handle.rest2;
  else {
    for (const auto &c : handle.paired_vec3s) {
      if (c.name == name) {
        src = &c.buf;
        break;
      }
    }
  }
  if (src == nullptr || src->count != size_t(handle.count)) {
    return true;
  }
  const int n = handle.count;
  if (src->host_spill.size() == size_t(n)) {
    r_out.resize(n);
    std::memcpy(r_out.data(), src->host_spill.data(), size_t(n) * sizeof(FlipCudaVec3));
    return true;
  }
  if (src->ptr == nullptr) {
    return true;
  }
  r_out.resize(n);
  if (!check_cuda(cudaMemcpyAsync(
                      r_out.data(), src->ptr, size_t(n) * sizeof(FlipCudaVec3), cudaMemcpyDeviceToHost, stream),
                  "materialize vec3 attr",
                  r_error) ||
      !check_cuda(cudaStreamSynchronize(stream), "materialize vec3 attr sync", r_error))
  {
    return false;
  }
  return true;
}

bool flip_cuda_resident_materialize_tiles(const FlipCudaResidentFluidHandle &handle,
                                          FlipCudaSparseTilesIO &r_tiles,
                                          const bool want_surface,
                                          const bool want_vel,
                                          const bool want_pressure,
                                          std::string &r_error)
{
  r_tiles.tile_coords.clear();
  r_tiles.phi_surface.clear();
  r_tiles.vel_u.clear();
  r_tiles.vel_v.clear();
  r_tiles.vel_w.clear();
  r_tiles.pressure.clear();
  r_tiles.paired_scalar_tiles.clear();
  r_tiles.paired_vec3_tiles.clear();

  if (!handle.has_grid_state || handle.grid_topo.num_tiles <= 0) {
    return true;
  }
  cudaStream_t stream = nullptr;
  if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "materialize tiles stream",
                  r_error))
  {
    return false;
  }
  struct StreamCleanup {
    cudaStream_t s = nullptr;
    ~StreamCleanup()
    {
      if (s != nullptr) {
        cudaStreamDestroy(s);
      }
    }
  } stream_guard{stream};
  ResidentPinGuard pin;
  if (!pin.pin(&handle, stream, r_error)) {
    return false;
  }
  std::lock_guard<std::mutex> hlk(handle.state_mutex);

  const int nt = handle.grid_topo.num_tiles;
  const size_t nvox = size_t(nt) * TILE_VOXELS;
  bool need_sync = false;
  bool ok = true;
  if (handle.tile_coords.host_spill.size() == size_t(nt)) {
    r_tiles.tile_coords.resize(nt);
    std::memcpy(
        r_tiles.tile_coords.data(), handle.tile_coords.host_spill.data(), size_t(nt) * sizeof(FlipCudaInt3));
  }
  else if (handle.tile_coords.ptr != nullptr) {
    r_tiles.tile_coords.resize(nt);
    need_sync = true;
    ok = ok && (cudaMemcpyAsync(r_tiles.tile_coords.data(),
                                handle.tile_coords.ptr,
                                size_t(nt) * sizeof(FlipCudaInt3),
                                cudaMemcpyDeviceToHost,
                                stream) == cudaSuccess);
  }
  if (want_surface && handle.meta.has_nb_surface) {
    ok = ok && handle.phi_surface.copy_to_host(r_tiles.phi_surface, stream, need_sync);
  }
  if (want_vel && handle.meta.has_nb_velocity) {
    ok = ok && handle.vel_u.copy_to_host(r_tiles.vel_u, stream, need_sync) &&
         handle.vel_v.copy_to_host(r_tiles.vel_v, stream, need_sync) &&
         handle.vel_w.copy_to_host(r_tiles.vel_w, stream, need_sync);
  }
  if (want_pressure && handle.has_pressure_tiles) {
    ok = ok && handle.pressure.copy_to_host(r_tiles.pressure, stream, need_sync);
  }
  if ((want_surface || want_vel) &&
      (!handle.paired_grid_floats.empty() || !handle.paired_grid_vec3s.empty()))
  {
    r_tiles.paired_scalar_tiles.resize(handle.paired_grid_floats.size());
    for (size_t i = 0; i < handle.paired_grid_floats.size(); ++i) {
      r_tiles.paired_scalar_tiles[i].name = handle.paired_grid_floats[i].name;
      ok = ok && handle.paired_grid_floats[i].buf.copy_to_host(
                     r_tiles.paired_scalar_tiles[i].values, stream, need_sync);
    }
    r_tiles.paired_vec3_tiles.resize(handle.paired_grid_vec3s.size());
    for (size_t i = 0; i < handle.paired_grid_vec3s.size(); ++i) {
      r_tiles.paired_vec3_tiles[i].name = handle.paired_grid_vec3s[i].name;
      const auto &src = handle.paired_grid_vec3s[i].buf;
      if (src.host_spill.size() == nvox) {
        r_tiles.paired_vec3_tiles[i].values.resize(nvox);
        std::memcpy(r_tiles.paired_vec3_tiles[i].values.data(),
                    src.host_spill.data(),
                    nvox * sizeof(FlipCudaVec3));
      }
      else if (src.ptr != nullptr) {
        r_tiles.paired_vec3_tiles[i].values.resize(nvox);
        need_sync = true;
        ok = ok && (cudaMemcpyAsync(r_tiles.paired_vec3_tiles[i].values.data(),
                                    src.ptr,
                                    nvox * sizeof(FlipCudaVec3),
                                    cudaMemcpyDeviceToHost,
                                    stream) == cudaSuccess);
      }
    }
  }
  if (ok && need_sync &&
      !check_cuda(cudaStreamSynchronize(stream), "materialize tiles sync", r_error))
  {
    return false;
  }
  if (!ok) {
    r_error = "FLIP CUDA: failed copying resident sparse VDB tiles to host";
  }
  return ok;
}

bool flip_cuda_resident_acquire_field_view(const FlipCudaResidentFluidHandle &handle,
                                           coupling::MultiCudaFieldView &r_view)
{
  r_view = coupling::MultiCudaFieldView{};
  std::lock_guard<std::mutex> lock(handle.state_mutex);
  if (!handle.vram_resident || !handle.has_grid_state || handle.grid_topo.num_tiles <= 0 ||
      handle.tile_coords.ptr == nullptr)
  {
    return false;
  }
  if (handle.ready_event != nullptr) {
    cudaEventSynchronize(handle.ready_event);
  }
  r_view.valid = true;
  r_view.on_device = true;
  r_view.device_id = handle.meta.device_id;
  r_view.num_tiles = handle.grid_topo.num_tiles;
  r_view.dx = handle.meta.dx;
  r_view.origin = {handle.meta.origin.x, handle.meta.origin.y, handle.meta.origin.z};
  r_view.bounds[0] = handle.grid_topo.domain_min_cell.x;
  r_view.bounds[1] = handle.grid_topo.domain_min_cell.y;
  r_view.bounds[2] = handle.grid_topo.domain_min_cell.z;
  r_view.bounds[3] = handle.grid_topo.domain_max_cell.x;
  r_view.bounds[4] = handle.grid_topo.domain_max_cell.y;
  r_view.bounds[5] = handle.grid_topo.domain_max_cell.z;
  r_view.fluid_density = handle.config_density;
  r_view.vel_is_mac_staggered = true;
  r_view.tile_coords = reinterpret_cast<const int32_t *>(handle.tile_coords.ptr);
  r_view.vel_x = handle.vel_u.ptr;
  r_view.vel_y = handle.vel_v.ptr;
  r_view.vel_z = handle.vel_w.ptr;
  r_view.pressure = handle.pressure.ptr;
  r_view.phi_surface = handle.phi_surface.ptr;
  r_view.cuda_stream = nullptr;
  return true;
}

bool flip_solver_cuda_step(const FlipCudaSolverConfig &config_in,
                           const float frame_dt,
                           FlipCudaParticlesIO &io_particles,
                           const FlipCudaSparseTilesIO *input_tiles,
                           const FlipCudaMeshColliderIO *mesh_collider,
                           FlipCudaSparseTilesIO *r_output_tiles,
                           FlipCudaStepStats *r_stats,
                           std::string &r_error,
                           const FlipCouplingInputs *coupling_in,
                           FlipCouplingOutputs *coupling_out)
{
  FlipCudaSolverConfig config = config_in;
  if (!config.use_multigrid_preconditioner && !std::getenv("GN_FLIP_FORCE_JACOBI")) {
    const int dom_span = std::max({config.domain_max_cell.x - config.domain_min_cell.x,
                                   config.domain_max_cell.y - config.domain_min_cell.y,
                                   config.domain_max_cell.z - config.domain_min_cell.z});
    if (dom_span >= 64) {
      config.use_multigrid_preconditioner = true;
    }
  }
  /* Preserve physical CFL number for halo & velocity extrapolation sizing.
   * Respect the user's configured Min/Max Substeps and CFL Number by default so fast fluid,
   * gravity, and colliders remain temporally coherent without outrunning sparse tile halos.
   * (Opt-in `GN_FLIP_FORCE_SINGLE_SUBSTEP=1` can still be used for single-substep benchmarking.) */
  const float phys_cfl_number = config.cfl_number;
  if (std::getenv("GN_FLIP_FORCE_SINGLE_SUBSTEP") != nullptr) {
    const int min_s = std::max(config.min_substeps, 1);
    config.max_substeps = std::min(config.max_substeps, min_s);
    config.cfl_number = std::max(config.cfl_number, 16.0f);
  }
  if (!flip_solver_cuda_is_available(&r_error)) {
    return false;
  }
  if (r_stats != nullptr) {
    *r_stats = FlipCudaStepStats();
  }
  const auto t_total0 = Clock::now();

  const float total_dt = frame_dt * config.time_scale;
  if (total_dt <= 0.0f || config.dx <= 1.0e-7f) {
    return true;
  }

  std::shared_ptr<PersistentGpuSolverState> state = acquire_solver_state(
      config.solver_cache_key, config.use_persistent_cache);
  std::lock_guard<std::mutex> state_lock(state->op_mutex);
  const cudaStream_t stream = state->stream;

  const float dp = (config.particle_spacing > 1.0e-7f) ?
                       config.particle_spacing :
                       (config.dx / fmaxf(config.grid_scale, 1.0f));
  const float default_radius = 0.5f * dp * fmaxf(config.particle_radius_scale, 0.25f);
  const float min_sdf_radius = 0.5f * 1.7320508f * config.dx *
                               fmaxf(config.classification_radius_scale, 0.25f);
  const float sdf_bg = (config.enable_narrow_band ? (config.narrow_band_width + 4.0f) : 4.0f) *
                       config.dx;

  const bool use_apic = (config.velocity_transfer == 1);
  const bool base_use_bspline = (config.transfer_kernel == 0);
  const bool has_viscosity = (config.viscosity > 1.0e-5f) || config.varying_viscosity;

  /* 1. Upload immutable input VDBs (only if present) and cache static collider BVH. */
  GpuInputVdbGrid &in_vdb = state->in_vdb;
  if (!in_vdb.upload(input_tiles, config, sdf_bg, stream, r_error)) {
    return false;
  }
  const bool has_boundaries = in_vdb.has_source || in_vdb.has_sink || in_vdb.has_velsurface ||
                              in_vdb.has_guidingsurface || in_vdb.has_pressuresurface ||
                              in_vdb.has_boundary_vel || in_vdb.has_boundary_pressure ||
                              config.enable_waterline;
  const bool has_force = in_vdb.has_force;
  const bool need_mark_cull = config.enable_narrow_band || (has_boundaries && in_vdb.has_sink);
  const bool has_reseed_or_source =
      need_mark_cull || config.reseeding ||
      (has_boundaries && (in_vdb.has_source || config.enable_waterline));

  /* Resolve input particle spans cleanly (zero-copy host_view or GPU-resident handle). */
  const FlipCudaParticlesHostView &hv = io_particles.host_view;
  const bool use_hv = !hv.in_positions.empty() ||
                      (hv.in_positions.data == nullptr && hv.alloc_out_vec3 != nullptr &&
                       io_particles.positions.empty());
  const FlipCudaVec3 *in_pos = use_hv ? hv.in_positions.data : io_particles.positions.data();
  const int init_n = int(use_hv ? hv.in_positions.size() : io_particles.positions.size());
  const FlipCudaResidentFluidHandle *rh = config.input_resident_handle;
  const int est_pt_count = (rh != nullptr && rh->meta.particle_count > 0) ? rh->meta.particle_count : init_n;
  const bool use_bspline =
      base_use_bspline && ((est_pt_count < 250000) || (std::getenv("BLENDER_FLIP_BSPLINE") != nullptr));
  const bool use_resident_in =
      (rh != nullptr) && (in_pos == nullptr || config.input_pc_matches_resident);
  const bool resident_delta_append =
      use_resident_in && config.input_pc_matches_resident && (in_pos != nullptr) && (init_n > 0);
  const int effective_init_n =
      use_resident_in ? (rh->count + (resident_delta_append ? init_n : 0)) : init_n;
  const size_t in_attr_sz = size_t(
      resident_delta_append ? init_n : ((init_n > 0) ? init_n : effective_init_n));
  const FlipCudaVec3 *in_vel =
      (hv.in_velocities.size() == in_attr_sz) ? hv.in_velocities.data :
      (io_particles.velocities.size() == in_attr_sz) ? io_particles.velocities.data() :
                                                       nullptr;
  const int64_t *in_id = (hv.in_ids.size() == in_attr_sz) ? hv.in_ids.data :
                         (io_particles.ids.size() == in_attr_sz) ? io_particles.ids.data() :
                                                                  nullptr;
  const int32_t *in_src =
      (hv.in_source_indices.size() == in_attr_sz) ? hv.in_source_indices.data :
      (io_particles.source_indices.size() == in_attr_sz) ?
      io_particles.source_indices.data() :
      nullptr;
  const float *in_rad = (hv.in_radii.size() == in_attr_sz) ? hv.in_radii.data :
                        (io_particles.radii.size() == in_attr_sz) ? io_particles.radii.data() :
                                                                    nullptr;
  const FlipCudaVec3 *in_ax =
      (hv.in_apic_cx.size() == in_attr_sz) ? hv.in_apic_cx.data :
      (io_particles.apic_cx.size() == in_attr_sz) ? io_particles.apic_cx.data() :
                                                    nullptr;
  const FlipCudaVec3 *in_ay =
      (hv.in_apic_cy.size() == in_attr_sz) ? hv.in_apic_cy.data :
      (io_particles.apic_cy.size() == in_attr_sz) ? io_particles.apic_cy.data() :
                                                    nullptr;
  const FlipCudaVec3 *in_az =
      (hv.in_apic_cz.size() == in_attr_sz) ? hv.in_apic_cz.data :
      (io_particles.apic_cz.size() == in_attr_sz) ? io_particles.apic_cz.data() :
                                                    nullptr;
  const float *in_age = (hv.in_ages.size() == in_attr_sz) ? hv.in_ages.data :
                        (io_particles.ages.size() == in_attr_sz) ? io_particles.ages.data() :
                                                                   nullptr;
  const float *in_life = (hv.in_lives.size() == in_attr_sz) ? hv.in_lives.data :
                         (io_particles.lives.size() == in_attr_sz) ? io_particles.lives.data() :
                                                                     nullptr;
  const float *in_vort =
      (hv.in_vorticities.size() == in_attr_sz) ? hv.in_vorticities.data :
      (io_particles.vorticities.size() == in_attr_sz) ? io_particles.vorticities.data() :
                                                        nullptr;
  const float *in_visc =
      (hv.in_viscosities.size() == in_attr_sz) ? hv.in_viscosities.data :
      (io_particles.viscosities.size() == in_attr_sz) ? io_particles.viscosities.data() :
                                                        nullptr;
  const float *in_dens =
      (hv.in_densities.size() == in_attr_sz) ? hv.in_densities.data :
      (io_particles.densities.size() == in_attr_sz) ? io_particles.densities.data() :
                                                      nullptr;
  const float *in_div =
      (hv.in_divergences.size() == in_attr_sz) ? hv.in_divergences.data :
      (io_particles.divergences.size() == in_attr_sz) ? io_particles.divergences.data() :
                                                        nullptr;
  const float *in_drop =
      (hv.in_droplets.size() == in_attr_sz) ? hv.in_droplets.data :
      (io_particles.droplets.size() == in_attr_sz) ? io_particles.droplets.data() :
                                                     nullptr;
  const float *in_bal =
      (hv.in_ballistics.size() == in_attr_sz) ? hv.in_ballistics.data :
      (io_particles.ballistics.size() == in_attr_sz) ? io_particles.ballistics.data() :
                                                       nullptr;
  const FlipCudaVec3 *in_rest =
      (hv.in_rest.size() == in_attr_sz) ? hv.in_rest.data :
      (io_particles.rest.size() == in_attr_sz) ? io_particles.rest.data() :
                                                 nullptr;
  const FlipCudaVec3 *in_rest2 =
      (hv.in_rest2.size() == in_attr_sz) ? hv.in_rest2.data :
      (io_particles.rest2.size() == in_attr_sz) ? io_particles.rest2.data() :
                                                  nullptr;

  if (effective_init_n == 0 && !in_vdb.has_source && !in_vdb.has_surface && !config.enable_waterline) {
    state->has_prev_grid_state = false;
    state->last_out_particle_count = 0;
    state->g.topo.num_tiles = 0;
    state->last_emitted_handle.reset();
    return true;
  }

  GpuMeshColliderState &mesh_col = state->mesh_col;
  const bool col_present = (mesh_collider != nullptr && mesh_collider->enabled &&
                            !mesh_collider->triangles.empty() &&
                            !mesh_collider->current_positions.empty());
  const bool col_static = col_present && !mesh_collider->animated;
  const uint64_t col_hash = col_static ? compute_collider_hash(mesh_collider) : 0ULL;
  bool collider_hit = false;
  if (col_static && config.use_persistent_cache && (config.solver_cache_key != 0ULL) &&
      state->mesh_col_valid && state->cached_static_col_hash == col_hash)
  {
    collider_hit = true;
  }
  else {
    if (!mesh_col.build_and_upload(mesh_collider, stream, r_error)) {
      state->mesh_col_valid = false;
      return false;
    }
    state->mesh_col_valid = col_static && mesh_col.enabled;
    state->cached_static_col_hash = col_static ? col_hash : 0ULL;
  }
  if (r_stats != nullptr) {
    r_stats->cache_hit_collider = collider_hit;
  }
  const bool mesh_col_has_kill = mesh_col.enabled && (mesh_col.default_kill || mesh_col.has_tri_kill);

  /* 2. Check cross-frame VRAM persistence & upload particle SoA channels only on miss. */
  GpuParticleBuffers &pt = state->pt;
  GpuParticleBuffers &pt_alt = state->pt_alt;
  auto configure_pt_flags = [&](GpuParticleBuffers &b) {
    b.use_apic = use_apic;
    b.use_age = config.enable_age || config.reap_expired_particles || (in_age != nullptr) ||
                (use_resident_in && rh->meta.has_age_life);
    b.use_vorticity = config.enable_vorticity || (in_vort != nullptr) ||
                      (use_resident_in && rh->meta.has_vorticity);
    b.use_viscosity = config.varying_viscosity || (in_visc != nullptr) ||
                      (use_resident_in && rh->meta.has_viscosity);
    b.use_density = config.varying_density || (in_dens != nullptr) ||
                    (use_resident_in && rh->meta.has_density);
    b.use_divergence = (in_div != nullptr) || (use_resident_in && rh->meta.has_divergence);
    b.use_droplet = config.detect_droplets || (in_drop != nullptr) ||
                    (use_resident_in && rh->meta.has_droplet);
    b.use_ballistic = (in_bal != nullptr) || (use_resident_in && rh->meta.has_ballistic);
    b.use_rest = config.enable_rest || (in_rest != nullptr) ||
                 (use_resident_in && rh->meta.has_rest);
    b.use_dual_rest = config.dual_rest;
  };
  configure_pt_flags(pt);
  configure_pt_flags(pt_alt);

  const size_t num_pf = io_particles.paired_floats.size();
  const size_t num_pv3 = io_particles.paired_vec3s.size();
  const float *in_custom_f_ptr = reinterpret_cast<const float *>(hv.in_custom_forces.data);
  const int in_custom_f_n =
      (hv.in_custom_forces.size() == in_attr_sz) ? int(in_attr_sz) : 0;
  const uint64_t in_visc_sig =
      (in_visc != nullptr && in_attr_sz > 0) ?
          compute_float_signature_and_max(int(in_attr_sz), in_visc) :
          0ULL;
  float in_rad_max = default_radius;
  const uint64_t in_rad_sig =
      (in_rad != nullptr && in_attr_sz > 0) ?
          compute_float_signature_and_max(int(in_attr_sz), in_rad, &in_rad_max) :
          0ULL;

  uint64_t cur_grid_hash = 0ULL;
  uint64_t cur_pt_cfg_hash = 0ULL;
  bool exact_cache_hit = false;
  bool append_prefix_hit = false;
  bool append_suffix_hit = false;
  bool particle_cache_hit = false;
  bool grid_cache_hit = false;
  bool restored_from_snapshot = false;

  if (use_resident_in) {
    cur_grid_hash = compute_grid_config_hash(config);
    cur_pt_cfg_hash = compute_pt_config_hash(config, num_pf, num_pv3);
    const bool seq_resident_hit =
        config.use_persistent_cache && (config.solver_cache_key != 0ULL) &&
        (state->last_emitted_handle.get() == rh) && (state->pt.count == rh->count) &&
        (cur_pt_cfg_hash == state->last_pt_cfg_hash) &&
        (num_pf == rh->paired_floats.size()) && (num_pv3 == rh->paired_vec3s.size());
    if (seq_resident_hit) {
      exact_cache_hit = true;
      particle_cache_hit = true;
      grid_cache_hit = state->has_prev_grid_state && (state->g.topo.num_tiles > 0) &&
                       (cur_grid_hash == state->last_grid_hash);
      io_particles.next_id = std::max(io_particles.next_id, state->last_out_next_id);
      io_particles.rest_ratio = rh->meta.rest_ratio;
      io_particles.rest2_ratio = rh->meta.rest2_ratio;
    }
    else {
      state->g.paired_scalars.resize(num_pf);
      for (size_t i = 0; i < num_pf; ++i) {
        state->g.paired_scalars[i].name = io_particles.paired_floats[i].name;
      }
      state->g.paired_vec3s.resize(num_pv3);
      for (size_t i = 0; i < num_pv3; ++i) {
        state->g.paired_vec3s[i].name = io_particles.paired_vec3s[i].name;
      }
      bool restored_grid_ok = false;
      if (!restore_state_from_resident_handle(*state,
                                              *rh,
                                              config,
                                              default_radius,
                                              num_pf,
                                              num_pv3,
                                              has_boundaries,
                                              has_force,
                                              has_viscosity,
                                              has_reseed_or_source,
                                              io_particles,
                                              restored_grid_ok,
                                              stream,
                                              r_error))
      {
        state->has_prev_grid_state = false;
        return false;
      }
      restored_from_snapshot = true;
      exact_cache_hit = true;
      particle_cache_hit = true;
      grid_cache_hit = restored_grid_ok && (cur_grid_hash == rh->grid_hash);
    }

    /* Zero-D2H continuous emitter delta append: keep existing VRAM fluid untouched and upload
     * only the newly emitted particles at offset base_n. */
    if (resident_delta_append) {
      const int base_n = pt.count;
      const int add_n = init_n;
      const int total_n = base_n + add_n;
      const size_t init_cap = std::max<size_t>(size_t(total_n) + 1024u, 1024u);
      if (!pt.ensure_preserve_all(init_cap, base_n, num_pf, num_pv3, stream) ||
          !pt_alt.ensure_all(init_cap, num_pf, num_pv3))
      {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed growing particle SoA buffers for resident delta append";
        return false;
      }
      pt.count = total_n;
      if (in_id != nullptr) {
        for (int i = 0; i < add_n; ++i) {
          if (in_id[i] >= io_particles.next_id) {
            io_particles.next_id = in_id[i] + 1;
          }
        }
      }
      const int64_t base_next_id = io_particles.next_id;
      if (in_id == nullptr) {
        io_particles.next_id += int64_t(add_n);
      }
      bool ok = pt.pos.upload_at(reinterpret_cast<const float3 *>(in_pos), base_n, add_n, stream);
      if (in_vel != nullptr) {
        ok = ok && pt.vel.upload_at(
                       reinterpret_cast<const float3 *>(in_vel), base_n, add_n, stream);
      }
      if (in_id != nullptr) {
        ok = ok && pt.id.upload_at(in_id, base_n, add_n, stream);
      }
      if (in_src != nullptr) {
        ok = ok && pt.source_index.upload_at(in_src, base_n, add_n, stream);
      }
      if (in_rad != nullptr) {
        ok = ok && pt.radius.upload_at(in_rad, base_n, add_n, stream);
        state->has_custom_in_rad = true;
        state->max_particle_radius = std::max(state->max_particle_radius, in_rad_max);
      }
      if (pt.use_age && in_age != nullptr) {
        ok = ok && pt.age.upload_at(in_age, base_n, add_n, stream);
        if (in_life != nullptr) {
          ok = ok && pt.life.upload_at(in_life, base_n, add_n, stream);
        }
      }
      if (pt.use_vorticity && in_vort != nullptr) {
        ok = ok && pt.vorticity.upload_at(in_vort, base_n, add_n, stream);
      }
      if (pt.use_viscosity && in_visc != nullptr) {
        ok = ok && pt.viscosity.upload_at(in_visc, base_n, add_n, stream);
      }
      if (pt.use_density && in_dens != nullptr) {
        ok = ok && pt.density.upload_at(in_dens, base_n, add_n, stream);
      }
      if (pt.use_divergence && in_div != nullptr) {
        ok = ok && pt.divergence.upload_at(in_div, base_n, add_n, stream);
      }
      if (pt.use_droplet && in_drop != nullptr) {
        ok = ok && pt.droplet.upload_at(in_drop, base_n, add_n, stream);
      }
      if (pt.use_ballistic && in_bal != nullptr) {
        ok = ok && pt.ballistic.upload_at(in_bal, base_n, add_n, stream);
      }
      if (pt.use_rest) {
        if (in_rest != nullptr) {
          ok = ok && pt.rest.upload_at(
                         reinterpret_cast<const float3 *>(in_rest), base_n, add_n, stream);
        }
        if (pt.use_dual_rest && in_rest2 != nullptr) {
          ok = ok && pt.rest2.upload_at(
                         reinterpret_cast<const float3 *>(in_rest2), base_n, add_n, stream);
        }
      }
      for (size_t i = 0; i < num_pf; ++i) {
        if (int(io_particles.paired_floats[i].values.size()) == add_n) {
          ok = ok && pt.paired_floats[i].upload_at(
                         io_particles.paired_floats[i].values.data(), base_n, add_n, stream);
        }
        else {
          ok = ok && (cudaMemsetAsync(pt.paired_floats[i].data() + base_n,
                                      0,
                                      size_t(add_n) * sizeof(float),
                                      stream) == cudaSuccess);
        }
      }
      for (size_t i = 0; i < num_pv3; ++i) {
        if (int(io_particles.paired_vec3s[i].values.size()) == add_n) {
          ok = ok && pt.paired_vec3s[i].upload_at(
                         reinterpret_cast<const float3 *>(io_particles.paired_vec3s[i].values.data()),
                         base_n,
                         add_n,
                         stream);
        }
        else {
          ok = ok && (cudaMemsetAsync(pt.paired_vec3s[i].data() + base_n,
                                      0,
                                      size_t(add_n) * sizeof(float3),
                                      stream) == cudaSuccess);
        }
      }
      if (!ok) {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed uploading continuous emitter delta particles";
        return false;
      }
      k_init_particle_defaults<<<grid_blocks(add_n), 256, 0, stream>>>(
          pt.view(),
          base_n,
          total_n,
          base_next_id,
          default_radius,
          config.viscosity,
          config.density,
          in_id == nullptr,
          in_src == nullptr,
          in_rad == nullptr,
          in_vel == nullptr,
          pt.use_apic,
          pt.use_age && (in_age == nullptr),
          pt.use_vorticity && (in_vort == nullptr),
          pt.use_viscosity && (in_visc == nullptr),
          pt.use_density && (in_dens == nullptr),
          pt.use_divergence && (in_div == nullptr),
          pt.use_droplet && (in_drop == nullptr),
          pt.use_ballistic && (in_bal == nullptr),
          pt.use_rest && (in_rest == nullptr),
          pt.use_rest && pt.use_dual_rest && (in_rest2 == nullptr));
      exact_cache_hit = false;
    }
  }
  else {
    const GpuCacheMatchInfo cache_match = evaluate_gpu_cache_match(
        *state, config, io_particles, init_n, in_pos, in_vel, in_id);
    cur_grid_hash = cache_match.cur_grid_hash;
    cur_pt_cfg_hash = cache_match.cur_pt_cfg_hash;
    exact_cache_hit = cache_match.exact_cache_hit;
    append_prefix_hit = cache_match.append_prefix_hit;
    append_suffix_hit = cache_match.append_suffix_hit;
    particle_cache_hit = cache_match.particle_cache_hit;
    grid_cache_hit = cache_match.grid_cache_hit;
  }

  if (r_stats != nullptr) {
    r_stats->cache_hit_particles = particle_cache_hit;
    r_stats->cache_hit_grid = grid_cache_hit;
  }

  const bool need_apic_bootstrap = use_apic && (effective_init_n > 0) && !particle_cache_hit &&
                                   (in_ax == nullptr || in_ay == nullptr || in_az == nullptr);

  if (append_prefix_hit || append_suffix_hit) {
    const int prev_n = state->last_out_particle_count;
    const int add_n = init_n - prev_n;
    const int src_off = append_prefix_hit ? prev_n : 0;
    const size_t init_cap = std::max<size_t>(size_t(init_n) + 1024, 1024);
    if (!pt.ensure_preserve_all(init_cap, prev_n, num_pf, num_pv3, stream) ||
        !pt_alt.ensure_all(init_cap, num_pf, num_pv3))
    {
      state->has_prev_grid_state = false;
      r_error = "FLIP CUDA: failed growing particle SoA buffers for incremental append";
      return false;
    }
    pt.count = init_n;
    io_particles.next_id = std::max(io_particles.next_id, state->last_out_next_id);
    if (in_id != nullptr) {
      for (int i = src_off; i < src_off + add_n; ++i) {
        if (in_id[i] >= io_particles.next_id) {
          io_particles.next_id = in_id[i] + 1;
        }
      }
    }
    const int64_t base_next_id = io_particles.next_id;
    if (in_id == nullptr) {
      io_particles.next_id += int64_t(add_n);
    }
    bool ok = pt.pos.upload_at(
        reinterpret_cast<const float3 *>(in_pos + src_off), prev_n, add_n, stream);
    if (in_vel != nullptr) {
      ok = ok && pt.vel.upload_at(
                     reinterpret_cast<const float3 *>(in_vel + src_off), prev_n, add_n, stream);
    }
    if (in_id != nullptr) {
      ok = ok && pt.id.upload_at(in_id + src_off, prev_n, add_n, stream);
    }
    if (in_src != nullptr) {
      ok = ok && pt.source_index.upload_at(in_src + src_off, prev_n, add_n, stream);
    }
    if (in_rad != nullptr) {
      const int old_off = append_prefix_hit ? 0 : add_n;
      const uint64_t old_rad_sig = compute_float_signature_and_max(prev_n, in_rad + old_off);
      if (old_rad_sig != state->last_in_rad_sig) {
        if (append_prefix_hit) {
          ok = ok && pt.radius.upload(in_rad, init_n, stream);
        }
        else {
          ok = ok && pt.radius.upload(in_rad + add_n, prev_n, stream) &&
               pt.radius.upload_at(in_rad, prev_n, add_n, stream);
        }
      }
      else {
        ok = ok && pt.radius.upload_at(in_rad + src_off, prev_n, add_n, stream);
      }
      state->has_custom_in_rad = true;
      state->max_particle_radius = std::max(default_radius, in_rad_max);
      state->last_in_rad_sig = in_rad_sig;
    }
    else {
      state->max_particle_radius = std::max(state->max_particle_radius, default_radius);
      state->last_in_rad_sig = 0ULL;
    }
    if (pt.use_age && in_age != nullptr) {
      ok = ok && pt.age.upload_at(in_age + src_off, prev_n, add_n, stream);
      if (in_life != nullptr) {
        ok = ok && pt.life.upload_at(in_life + src_off, prev_n, add_n, stream);
      }
    }
    if (pt.use_viscosity && in_visc != nullptr) {
      if (in_visc_sig != state->last_in_visc_sig) {
        ok = ok && pt.viscosity.upload(in_visc, init_n, stream);
        state->last_in_visc_sig = in_visc_sig;
      }
      else {
        ok = ok && pt.viscosity.upload_at(in_visc + src_off, prev_n, add_n, stream);
      }
    }
    if (pt.use_density && in_dens != nullptr) {
      ok = ok && pt.density.upload_at(in_dens + src_off, prev_n, add_n, stream);
    }
    if (!ok) {
      state->has_prev_grid_state = false;
      r_error = "FLIP CUDA: failed uploading incrementally appended particles";
      return false;
    }
    k_init_particle_defaults<<<grid_blocks(add_n), 256, 0, stream>>>(
        pt.view(),
        prev_n,
        init_n,
        base_next_id,
        default_radius,
        config.viscosity,
        config.density,
        in_id == nullptr,
        in_src == nullptr,
        in_rad == nullptr,
        in_vel == nullptr,
        pt.use_apic,
        pt.use_age && (in_age == nullptr),
        pt.use_vorticity,
        pt.use_viscosity && (in_visc == nullptr),
        pt.use_density && (in_dens == nullptr),
        pt.use_divergence,
        pt.use_droplet,
        pt.use_ballistic,
        pt.use_rest,
        pt.use_rest && pt.use_dual_rest);
  }
  else if (!particle_cache_hit) {
    const size_t init_cap = std::max<size_t>(size_t(init_n) + 1024, 1024);
    state->max_particle_radius = default_radius;
    state->has_custom_in_rad = false;
    state->last_in_rad_sig = 0ULL;
    if (!pt.ensure_all(init_cap, num_pf, num_pv3) || !pt_alt.ensure_all(init_cap, num_pf, num_pv3)) {
      state->has_prev_grid_state = false;
      r_error = "FLIP CUDA: failed allocating initial particle SoA buffers";
      return false;
    }
    pt.count = init_n;

    if (init_n > 0) {
      if (in_id != nullptr) {
        for (int i = 0; i < init_n; ++i) {
          if (in_id[i] >= io_particles.next_id) {
            io_particles.next_id = in_id[i] + 1;
          }
        }
      }
      const int64_t base_next_id = io_particles.next_id;
      if (in_id == nullptr) {
        io_particles.next_id += int64_t(init_n);
      }

      bool ok = pt.pos.upload(reinterpret_cast<const float3 *>(in_pos), init_n, stream);
      if (in_vel != nullptr) {
        ok = ok && pt.vel.upload(reinterpret_cast<const float3 *>(in_vel), init_n, stream);
      }
      if (in_id != nullptr) {
        ok = ok && pt.id.upload(in_id, init_n, stream);
      }
      if (in_src != nullptr) {
        ok = ok && pt.source_index.upload(in_src, init_n, stream);
      }
      if (in_rad != nullptr) {
        ok = ok && pt.radius.upload(in_rad, init_n, stream);
        state->has_custom_in_rad = true;
        state->max_particle_radius = std::max(default_radius, in_rad_max);
        state->last_in_rad_sig = in_rad_sig;
      }
      if (pt.use_apic && in_ax != nullptr && in_ay != nullptr && in_az != nullptr) {
        GrowBuffer<float3> tmp_apic;
        if (tmp_apic.upload(reinterpret_cast<const float3 *>(in_ax), init_n, stream)) {
          k_pack_float3_to_half3<<<grid_blocks(init_n), 256, 0, stream>>>(
              tmp_apic.data(), pt.apic_cx.data(), init_n);
        }
        else {
          ok = false;
        }
        if (ok && tmp_apic.upload(reinterpret_cast<const float3 *>(in_ay), init_n, stream)) {
          k_pack_float3_to_half3<<<grid_blocks(init_n), 256, 0, stream>>>(
              tmp_apic.data(), pt.apic_cy.data(), init_n);
        }
        else {
          ok = false;
        }
        if (ok && tmp_apic.upload(reinterpret_cast<const float3 *>(in_az), init_n, stream)) {
          k_pack_float3_to_half3<<<grid_blocks(init_n), 256, 0, stream>>>(
              tmp_apic.data(), pt.apic_cz.data(), init_n);
        }
        else {
          ok = false;
        }
      }
      if (pt.use_age && in_age != nullptr) {
        ok = ok && pt.age.upload(in_age, init_n, stream);
        if (in_life != nullptr) {
          ok = ok && pt.life.upload(in_life, init_n, stream);
        }
      }
      if (pt.use_vorticity && in_vort != nullptr) {
        ok = ok && pt.vorticity.upload(in_vort, init_n, stream);
      }
      if (pt.use_viscosity && in_visc != nullptr) {
        ok = ok && pt.viscosity.upload(in_visc, init_n, stream);
        state->last_in_visc_sig = in_visc_sig;
      }
      else {
        state->last_in_visc_sig = 0ULL;
      }
      if (pt.use_density && in_dens != nullptr) {
        ok = ok && pt.density.upload(in_dens, init_n, stream);
      }
      if (pt.use_divergence && in_div != nullptr) {
        ok = ok && pt.divergence.upload(in_div, init_n, stream);
      }
      if (pt.use_droplet && in_drop != nullptr) {
        ok = ok && pt.droplet.upload(in_drop, init_n, stream);
      }
      if (pt.use_ballistic && in_bal != nullptr) {
        ok = ok && pt.ballistic.upload(in_bal, init_n, stream);
      }
      if (pt.use_rest) {
        if (in_rest != nullptr) {
          ok = ok && pt.rest.upload(reinterpret_cast<const float3 *>(in_rest), init_n, stream);
        }
        if (pt.use_dual_rest && in_rest2 != nullptr) {
          ok = ok && pt.rest2.upload(reinterpret_cast<const float3 *>(in_rest2), init_n, stream);
        }
      }
      for (size_t i = 0; i < num_pf; ++i) {
        if (int(io_particles.paired_floats[i].values.size()) == init_n) {
          ok = ok &&
               pt.paired_floats[i].upload(io_particles.paired_floats[i].values.data(), init_n, stream);
        }
        else {
          ok = ok && pt.paired_floats[i].zero(init_n, stream);
        }
      }
      for (size_t i = 0; i < num_pv3; ++i) {
        if (int(io_particles.paired_vec3s[i].values.size()) == init_n) {
          ok = ok && pt.paired_vec3s[i].upload(
                         reinterpret_cast<const float3 *>(io_particles.paired_vec3s[i].values.data()),
                         init_n,
                         stream);
        }
        else {
          ok = ok && pt.paired_vec3s[i].zero(init_n, stream);
        }
      }
      if (!ok) {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed uploading particle channels";
        return false;
      }

      k_init_particle_defaults<<<grid_blocks(init_n), 256, 0, stream>>>(
          pt.view(),
          0,
          init_n,
          base_next_id,
          default_radius,
          config.viscosity,
          config.density,
          in_id == nullptr,
          in_src == nullptr,
          in_rad == nullptr,
          in_vel == nullptr,
          pt.use_apic && (in_ax == nullptr || in_ay == nullptr || in_az == nullptr),
          pt.use_age && (in_age == nullptr),
          pt.use_vorticity && (in_vort == nullptr),
          pt.use_viscosity && (in_visc == nullptr),
          pt.use_density && (in_dens == nullptr),
          pt.use_divergence && (in_div == nullptr),
          pt.use_droplet && (in_drop == nullptr),
          pt.use_ballistic && (in_bal == nullptr),
          pt.use_rest && (in_rest == nullptr),
          pt.use_rest && pt.use_dual_rest && (in_rest2 == nullptr));
    }
  }
  else {
    io_particles.next_id = std::max(io_particles.next_id, state->last_out_next_id);
    if (!restored_from_snapshot) {
      /* Preserve existing sequential fast-path field uploads when host supplies updates. */
    }
    if (exact_cache_hit && pt.use_viscosity && in_visc != nullptr &&
        int(in_attr_sz) == pt.count && in_visc_sig != state->last_in_visc_sig)
    {
      if (!pt.viscosity.upload(in_visc, pt.count, stream)) {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed uploading updated field viscosity";
        return false;
      }
      state->last_in_visc_sig = in_visc_sig;
    }
    if (exact_cache_hit && in_rad != nullptr && int(in_attr_sz) == pt.count &&
        in_rad_sig != state->last_in_rad_sig)
    {
      if (!pt.radius.upload(in_rad, pt.count, stream)) {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed uploading updated particle radii";
        return false;
      }
      state->has_custom_in_rad = true;
      state->max_particle_radius = std::max(default_radius, in_rad_max);
      state->last_in_rad_sig = in_rad_sig;
    }
  }

  if (in_custom_f_n == pt.count && pt.count > 0 && total_dt > 0.0f) {
    if (!state->d_custom_force.ensure(pt.count) ||
        !state->d_custom_force.upload(reinterpret_cast<const float3 *>(in_custom_f_ptr), pt.count, stream))
    {
      state->has_prev_grid_state = false;
      r_error = "FLIP CUDA: failed uploading custom forces";
      return false;
    }
    k_add_custom_force_vel<<<grid_blocks(pt.count), 256, 0, stream>>>(
        pt.vel.data(), pt.alive.data(), state->d_custom_force.data(), pt.count, total_dt);
  }

  /* 3. Prepare persistent GPU sparse grid container & paired NB grid channels. */
  GpuSparseGrid &g = state->g;
  if (!grid_cache_hit) {
    g.topo.num_tiles = 0;
  }
  g.paired_scalars.resize(num_pf);
  for (size_t i = 0; i < num_pf; ++i) {
    g.paired_scalars[i].name = io_particles.paired_floats[i].name;
  }
  g.paired_vec3s.resize(num_pv3);
  for (size_t i = 0; i < num_pv3; ++i) {
    g.paired_vec3s[i].name = io_particles.paired_vec3s[i].name;
  }
  if (!g.d_float_slots.ensure(8) || !g.d_double_slots.ensure(8) || !g.d_int_slots.ensure(16) ||
      !g.d_pair_slots.ensure(2) || !g.d_pcg_ctrl.ensure(1) || !g.d_stats_accum.ensure(1) ||
      !g.d_frame_ctrl.ensure(1))
  {
    state->has_prev_grid_state = false;
    r_error = "FLIP CUDA: failed allocating scalar reduction slots";
    return false;
  }

  const CudaCoopCaps &caps = get_coop_caps();
  FlipCudaDetailStats detail{};
  g.pinned_scalars = state->ensure_pinned_scalars();
  g.detail = flip_profile_detail_enabled() ? &detail : nullptr;

  /* 4. Adaptive CFL Substep Loop (100% VRAM-resident, zero mid-frame syncs + safe retry!). */
  /* Ensure domain bounds & grid scalars are always initialized before Stage 01a separation
   * (on Frame 2 substep 0, Stage 02b has not run yet so g.topo would otherwise hold {1,1,1}). */
  g.topo.dx = config.dx;
  g.topo.inv_dx = 1.0f / config.dx;
  g.topo.origin = to_f3(config.origin);
  g.topo.domain_min = to_f3(config.domain_min);
  g.topo.domain_max = to_f3(config.domain_max);
  g.topo.domain_min_cell = to_i3(config.domain_min_cell);
  g.topo.domain_max_cell = to_i3(config.domain_max_cell);
  g.topo.closed_bounds_mask = config.closed_bounds_mask;
  g.topo.implicit_box_domain = config.implicit_box_domain;
  g.topo.sdf_background = sdf_bg;

  const int min_sub = std::max(1, config.min_substeps);
  const int max_sub = std::max(min_sub, config.max_substeps);
  const float max_dt_sub = total_dt / float(min_sub);
  const float min_dt_sub = total_dt / float(max_sub);
  const float collider_max_speed = mesh_col.enabled ? mesh_collider->max_speed : 0.0f;

  const bool init_has_prev_nb_surface =
      (grid_cache_hit && state->last_had_nb_surface) || (!grid_cache_hit && in_vdb.has_surface);
  const bool init_has_prev_nb_vel =
      (grid_cache_hit && state->last_had_nb_vel) || (!grid_cache_hit && in_vdb.has_vel);
  const int init_pt_count = pt.count;
  const int cap_limit = std::max(1, config.max_particles_cap);
  const float st_cap_dt = (config.surface_tension > 0.0f) ?
                              0.5f * std::sqrt(std::max(config.density, 1.0e-3f) * config.dx *
                                               config.dx * config.dx /
                                               (2.0f * 3.14159265f * config.surface_tension)) :
                              max_dt_sub;

  float v_start = 0.0f;
  float v_est_start = collider_max_speed;
  if (config.adaptive_substeps && min_sub < max_sub) {
    const bool can_use_prev =
        state->has_prev_end_max_speed && particle_cache_hit &&
        (in_custom_f_n != init_pt_count || total_dt <= 0.0f) &&
        !(mesh_col.enabled && mesh_col.animated) && !(in_vdb.has_vel && !grid_cache_hit);
    if (can_use_prev) {
      v_start = state->prev_end_max_speed;
      v_est_start = fmaxf(collider_max_speed, v_start);
    }
    else {
      const bool check_pt = (init_pt_count > 0);
      const bool check_nb = (config.enable_narrow_band && init_has_prev_nb_vel && g.topo.num_tiles > 0);
      if (check_pt || check_nb) {
        cudaMemsetAsync(g.d_float_slots.data(), 0, sizeof(float), stream);
        if (check_pt) {
          k_reduce_max_particle_speed<<<std::min(grid_blocks(init_pt_count), 1024), 256, 0, stream>>>(
              pt.vel.data(), pt.alive.data(), init_pt_count, nullptr, g.d_float_slots.data());
        }
        if (check_nb) {
          const int nvox_init = g.topo.num_tiles * TILE_VOXELS;
          k_reduce_max_grid_speed<<<std::min(grid_blocks(nvox_init), 1024), 256, 0, stream>>>(
              nvox_init, g.vel_u.data(), g.vel_v.data(), g.vel_w.data(), g.d_float_slots.data());
        }
        float gpu_spd_local = 0.0f;
        float *gpu_spd_dst =
            (g.pinned_scalars != nullptr) ? &g.pinned_scalars->float_slots[0] : &gpu_spd_local;
        cudaMemcpyAsync(
            gpu_spd_dst, g.d_float_slots.data(), sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        v_start = *gpu_spd_dst;
      }
      v_est_start = fmaxf(collider_max_speed, v_start);
    }
  }

  int forced_substeps = 0;
  float retry_dt_cap = max_dt_sub;
  int forced_pt_cap = 0;
  float tile_lookahead_scale = 1.85f;
  bool replay_misses = false;
  state->checkpoint.valid = false;
  int substep = 0;
  bool deferred_compact_needed = false;
  bool has_prev_nb_surface = init_has_prev_nb_surface;
  bool has_prev_nb_vel = init_has_prev_nb_vel;

  /* Prepare GPU multi-physics coupling buffers once per frame (zero mid-frame sync). */
  const int32_t num_coupling_bodies =
      (coupling_in != nullptr && coupling_in->want_collider_wrenches && coupling_out != nullptr &&
       coupling_in->num_collider_bodies > 0) ?
          coupling_in->num_collider_bodies :
          0;
  const bool want_gpu_wrenches = (num_coupling_bodies > 0);
  if (want_gpu_wrenches) {
    if (!g.d_wrench_accum.ensure(size_t(num_coupling_bodies)) ||
        !g.d_collider_coms.ensure(size_t(num_coupling_bodies)) ||
        !g.d_wrenches_out.ensure(size_t(num_coupling_bodies)))
    {
      r_error = "FLIP CUDA: failed allocating collider wrench buffers";
      return false;
    }
    if (coupling_in->collider_coms != nullptr) {
      if (!g.d_collider_coms.upload(reinterpret_cast<const float3 *>(coupling_in->collider_coms),
                                    size_t(num_coupling_bodies),
                                    stream))
      {
        r_error = "FLIP CUDA: failed uploading collider COMs";
        return false;
      }
    }
    else {
      cudaMemsetAsync(
          g.d_collider_coms.data(), 0, size_t(num_coupling_bodies) * sizeof(float3), stream);
    }
  }

  const int32_t num_porous_in =
      (coupling_in != nullptr && coupling_in->porous_deposits != nullptr &&
       coupling_in->num_porous_deposits > 0) ?
          int32_t(std::min<size_t>(coupling_in->num_porous_deposits, 1u << 20)) :
          0;
  if (num_porous_in > 0) {
    if (!g.d_porous_in.upload(coupling_in->porous_deposits, size_t(num_porous_in), stream)) {
      r_error = "FLIP CUDA: failed uploading porous momentum deposits";
      return false;
    }
  }

  DeviceForeignFieldView pyro_fv{};
  bool pyro_fv_valid = false;
  if (coupling_in != nullptr && coupling_in->pyro_field != nullptr &&
      coupling_in->pyro_field->valid && coupling_in->pyro_field->num_tiles > 0 &&
      coupling_in->pyro_field->tile_coords != nullptr)
  {
    const coupling::MultiCudaFieldView &pf = *coupling_in->pyro_field;
    const int32_t *d_tile_coords = pf.tile_coords;
    const float *d_vx = pf.vel_x;
    const float *d_vy = pf.vel_y;
    const float *d_vz = pf.vel_z;
    const float *d_pres = pf.pressure;
    const float *d_temp = pf.temperature;
    const float *d_dens = pf.density;
    bool upload_ok = true;
    if (!pf.on_device) {
      const size_t nvox_f = size_t(pf.num_tiles) * 512u;
      upload_ok = g.d_foreign_tile_coords.upload(pf.tile_coords, size_t(pf.num_tiles) * 3u, stream);
      if (upload_ok && pf.vel_x != nullptr) {
        upload_ok = g.d_foreign_vel_x.upload(pf.vel_x, nvox_f, stream);
        d_vx = g.d_foreign_vel_x.data();
      }
      if (upload_ok && pf.vel_y != nullptr) {
        upload_ok = g.d_foreign_vel_y.upload(pf.vel_y, nvox_f, stream);
        d_vy = g.d_foreign_vel_y.data();
      }
      if (upload_ok && pf.vel_z != nullptr) {
        upload_ok = g.d_foreign_vel_z.upload(pf.vel_z, nvox_f, stream);
        d_vz = g.d_foreign_vel_z.data();
      }
      if (upload_ok && pf.pressure != nullptr) {
        upload_ok = g.d_foreign_pressure.upload(pf.pressure, nvox_f, stream);
        d_pres = g.d_foreign_pressure.data();
      }
      if (upload_ok && pf.temperature != nullptr) {
        upload_ok = g.d_foreign_temperature.upload(pf.temperature, nvox_f, stream);
        d_temp = g.d_foreign_temperature.data();
      }
      if (upload_ok && pf.density != nullptr) {
        upload_ok = g.d_foreign_density.upload(pf.density, nvox_f, stream);
        d_dens = g.d_foreign_density.data();
      }
      if (upload_ok) {
        d_tile_coords = g.d_foreign_tile_coords.data();
      }
    }
    uint32_t hcap = 64u;
    const uint32_t htarget = uint32_t(pf.num_tiles) * 2u + 16u;
    while (hcap < htarget && hcap < (1u << 24)) {
      hcap <<= 1u;
    }
    if (upload_ok && g.d_foreign_hash_keys.ensure(hcap) && g.d_foreign_hash_ids.ensure(hcap)) {
      cudaMemsetAsync(g.d_foreign_hash_keys.data(), 0xFF, size_t(hcap) * sizeof(uint64_t), stream);
      k_build_foreign_tile_hash<<<grid_blocks(pf.num_tiles), 256, 0, stream>>>(
          d_tile_coords,
          pf.num_tiles,
          hcap - 1u,
          g.d_foreign_hash_keys.data(),
          g.d_foreign_hash_ids.data());
      pyro_fv.num_tiles = pf.num_tiles;
      pyro_fv.dx = fmaxf(pf.dx, 1.0e-5f);
      pyro_fv.inv_dx = 1.0f / pyro_fv.dx;
      pyro_fv.origin = make_float3(pf.origin.x, pf.origin.y, pf.origin.z);
      pyro_fv.fluid_density = (pf.fluid_density > 0.0f) ? pf.fluid_density : 1.225f;
      pyro_fv.vel_is_mac = pf.vel_is_mac_staggered;
      pyro_fv.tile_coords = d_tile_coords;
      pyro_fv.vel_x = d_vx;
      pyro_fv.vel_y = d_vy;
      pyro_fv.vel_z = d_vz;
      pyro_fv.pressure = d_pres;
      pyro_fv.temperature = d_temp;
      pyro_fv.density = d_dens;
      pyro_fv.hash_mask = hcap - 1u;
      pyro_fv.hash_keys = g.d_foreign_hash_keys.data();
      pyro_fv.hash_ids = g.d_foreign_hash_ids.data();
      pyro_fv_valid = true;
    }
  }

  constexpr int32_t MAX_GPU_SPRAY = 1024;
  const bool want_gpu_spray = (coupling_out != nullptr);
  if (want_gpu_spray) {
    if (!g.d_spray_out.ensure(MAX_GPU_SPRAY) || !g.d_spray_count.ensure(1)) {
      r_error = "FLIP CUDA: failed allocating spray emission buffer";
      return false;
    }
  }
  const float particle_mass = fmaxf(config.density, 1.0f) * dp * dp * dp;

  for (int attempt = 0; attempt < 5; ++attempt) {
    if (want_gpu_wrenches) {
      cudaMemsetAsync(g.d_wrench_accum.data(),
                      0,
                      size_t(num_coupling_bodies) * sizeof(DeviceWrenchAccum),
                      stream);
    }
    if (want_gpu_spray) {
      cudaMemsetAsync(g.d_spray_count.data(), 0, sizeof(int32_t), stream);
    }
    size_t desired_cap = std::max<size_t>(1, size_t(init_pt_count));
    if (has_reseed_or_source) {
      if (forced_pt_cap > 0) {
        desired_cap = std::min<size_t>(size_t(std::max(init_pt_count, cap_limit)),
                                       size_t(forced_pt_cap) + 65536u);
      }
      else if (init_pt_count == 0) {
        desired_cap = std::min<size_t>(
            size_t(cap_limit), std::max<size_t>(65536u, size_t(in_vdb.topo.num_tiles) * 512u));
      }
      else {
        const size_t margin = std::max<size_t>(
            16384u, std::min<size_t>(size_t(init_pt_count) / 8u + 16384u, state->prev_frame_spawn_margin));
        desired_cap = std::min<size_t>(size_t(std::max(init_pt_count, cap_limit)),
                                       size_t(init_pt_count) + margin);
      }
      desired_cap = std::max<size_t>(desired_cap, size_t(std::max(1, init_pt_count)));
      if (!pt.ensure_preserve_all(desired_cap, init_pt_count, num_pf, num_pv3, stream) ||
          !pt_alt.ensure_all(desired_cap, num_pf, num_pv3))
      {
        state->has_prev_grid_state = false;
        r_error = "FLIP CUDA: failed growing particle SoA headroom buffers";
        return false;
      }
    }
    const int pt_alloc_cap = int(std::min<size_t>(pt.pos.capacity(), size_t(INT_MAX / 2)));
    const int pt_host_ub = has_reseed_or_source ? std::min<int>(pt_alloc_cap, int(desired_cap)) :
                                                  init_pt_count;

    int N_sub_est = min_sub;
    if (config.adaptive_substeps && min_sub < max_sub) {
      if (forced_substeps > 0) {
        N_sub_est = std::clamp(forced_substeps, min_sub, max_sub);
      }
      else {
        float dt_est = max_dt_sub;
        if (v_est_start > 1.0e-5f) {
          dt_est = (fmaxf(config.cfl_number, 0.05f) * config.dx) / v_est_start;
        }
        if (config.surface_tension > 0.0f) {
          dt_est = std::min(dt_est, st_cap_dt);
        }
        dt_est = fclamp(dt_est, min_dt_sub, max_dt_sub);
        N_sub_est = std::clamp(
            int(std::ceil(total_dt / std::max(dt_est, 1.0e-7f) - 1.0e-5f)), min_sub, max_sub);
      }
    }

    const int3 dom_min_tile = make_int3(floor_div8(config.domain_min_cell.x - 1),
                                        floor_div8(config.domain_min_cell.y - 1),
                                        floor_div8(config.domain_min_cell.z - 1));
    const int3 dom_max_tile = make_int3(floor_div8(config.domain_max_cell.x + 1),
                                        floor_div8(config.domain_max_cell.y + 1),
                                        floor_div8(config.domain_max_cell.z + 1));
    const int64_t dom_box_tiles = int64_t(std::max(1, dom_max_tile.x - dom_min_tile.x + 1)) *
                                  std::max(1, dom_max_tile.y - dom_min_tile.y + 1) *
                                  std::max(1, dom_max_tile.z - dom_min_tile.z + 1);
    const bool fill_full_box =
        (config.enable_waterline && config.implicit_box_domain && dom_box_tiles <= 262144);

    const int miss_words = config.implicit_box_domain && !fill_full_box && dom_box_tiles <= (1 << 22) &&
                           !std::getenv("GN_FLIP_NO_REPLAY") ? int((dom_box_tiles + 31) / 32) : 0;
    if (miss_words && attempt == 0) {
      if (!g.missed_pages.ensure(miss_words) ||
          !check_cuda(cudaMemsetAsync(g.missed_pages.data(), 0, size_t(miss_words)*4, stream),
                      "clear coverage bitmap", r_error)) return false;
    }
    const bool use_dev_adaptive = config.adaptive_substeps && (min_sub < max_sub);
    const float *d_dt_sub = use_dev_adaptive ? &g.d_frame_ctrl.data()->cur_dt_sub : nullptr;
    const float *d_alpha_end = use_dev_adaptive ? &g.d_frame_ctrl.data()->cur_alpha_end : nullptr;
    const bool can_cfl_retry = use_dev_adaptive;
    const bool can_pt_retry = has_reseed_or_source && (pt_host_ub < cap_limit);
    const bool can_tile_retry = !fill_full_box && (N_sub_est > 1);
    if (attempt == 0 && (can_cfl_retry || can_pt_retry || can_tile_retry)) {
      const size_t chk_est_bytes =
          size_t(init_pt_count) * 128u + size_t(g.topo.num_tiles) * 16384u;
      if (chk_est_bytes <= (size_t(1536) << 20)) {
        save_frame_checkpoint(*state, io_particles, has_prev_nb_surface, has_prev_nb_vel, stream);
      }
    }

    if (r_stats != nullptr && caps.supported) {
      k_init_stats_accum<<<1, 1, 0, stream>>>(g.d_stats_accum.data());
    }
    k_init_frame_control<<<1, 1, 0, stream>>>(
        g.d_frame_ctrl.data(), init_pt_count, io_particles.next_id);
    struct DCountPtrGuard {
      const int32_t **ptr;
      ~DCountPtrGuard() { *ptr = nullptr; }
    } dcount_guard{&pt.d_count_ptr};
    pt.d_count_ptr = &g.d_frame_ctrl.data()->pt_count;

    float t_accum = 0.0f;
    substep = 0;
    int pt_sub_ub = init_pt_count;
    has_prev_nb_surface = init_has_prev_nb_surface;
    has_prev_nb_vel = init_has_prev_nb_vel;

    while (substep < N_sub_est && (use_dev_adaptive || t_accum < total_dt - 1.0e-7f)) {
      const float remaining = total_dt - t_accum;
      const float dt_sub =
          (substep == N_sub_est - 1) ? remaining : std::min(remaining, total_dt / float(N_sub_est));
      const float alpha_end = fclamp((t_accum + dt_sub) / total_dt, 0.0f, 1.0f);
      const uint32_t step_seed = config.random_seed ^ uint32_t(io_particles.sim_frame * 1315423911u) ^
                                 uint32_t(substep * 2654435761u);

      /* ---- [Stage 00: Dual Rest Coordinates] ---- */
      if (substep == 0 && pt.use_rest) {
        const float delay = fmaxf(config.rest_frame_delay, 1.0f);
        const int frame_i = io_particles.sim_frame;
        const int half_delay = std::max(1, int(std::round(0.5f * delay)));
        const int full_delay = std::max(1, int(std::round(delay)));
        const bool reset1 = (!io_particles.initialized) || ((frame_i % full_delay) == 0);
        const bool reset2 = (!io_particles.initialized) ||
                            (((frame_i + half_delay) % full_delay) == 0);
        if (init_pt_count > 0 && (reset1 || reset2)) {
          k_update_rest_attributes<<<grid_blocks(init_pt_count), 256, 0, stream>>>(
              pt.rest.data(),
              pt.rest2.data(),
              pt.pos.data(),
              init_pt_count,
              reset1,
              reset2,
              pt.use_dual_rest);
        }
        const float phase1 = std::fmod(float(frame_i), delay) / delay;
        const float phase2 = std::fmod(float(frame_i) + 0.5f * delay, delay) / delay;
        io_particles.rest_ratio = 1.0f - std::fabs(2.0f * phase1 - 1.0f);
        io_particles.rest2_ratio = 1.0f - std::fabs(2.0f * phase2 - 1.0f);
      }

      /* ---- [Stage 01a: Spatial-Hash Jacobi Particle Separation] ---- */
      if (config.enable_particle_separation && pt_sub_ub > 1 && config.separation_iterations > 0) {
        if (substep > 0) {
          DeviceFrameControlBlock sep_ctrl{};
          cudaMemcpyAsync(&sep_ctrl,
                          g.d_frame_ctrl.data(),
                          sizeof(DeviceFrameControlBlock),
                          cudaMemcpyDeviceToHost,
                          stream);
          cudaStreamSynchronize(stream);
          pt.count = sep_ctrl.pt_count;
          if (sep_ctrl.has_dead != 0 && pt.count > 0) {
            pt.d_count_ptr = nullptr;
            if (!gpu_compact_alive_particles(g, pt, pt_alt, stream, r_error)) {
              return false;
            }
            pt.d_count_ptr = &g.d_frame_ctrl.data()->pt_count;
            sep_ctrl.pt_count = pt.count;
            sep_ctrl.has_dead = 0;
            cudaMemcpyAsync(g.d_frame_ctrl.data(),
                            &sep_ctrl,
                            sizeof(DeviceFrameControlBlock),
                            cudaMemcpyHostToDevice,
                            stream);
          }
          pt_sub_ub = pt.count;
        }
        if (pt.count > 1) {
          const auto t_sep0 = Clock::now();
          const float d_min = fmaxf(config.separation_scale, 0.25f) * dp;
          const float inv_h = 1.0f / d_min;
          const uint32_t tbl_cap = next_pow2_u32(std::max<uint32_t>(1024u, uint32_t(pt.count) * 2u));
          const uint32_t tbl_mask = tbl_cap - 1u;
          int key_bits = 0;
          for (uint32_t bits = tbl_mask; bits != 0; bits >>= 1u) {
            ++key_bits;
          }
          if (!g.sep_keys_in.ensure(pt.count) || !g.sep_keys_out.ensure(pt.count) ||
              !g.sep_idx_in.ensure(pt.count) || !g.sep_idx_out.ensure(pt.count) ||
              !g.sep_start.ensure(tbl_cap) || !g.sep_end.ensure(tbl_cap) ||
              !g.sep_pos_alt.ensure(pt.count) || !g.sep_sorted.ensure(pt.count))
          {
            r_error = "FLIP CUDA: OOM allocating particle separation hash buffers";
            return false;
          }
          for (int sit = 0; sit < config.separation_iterations; ++sit) {
            k_fill_int32<<<grid_blocks(int(tbl_cap)), 256, 0, stream>>>(
                g.sep_start.data(), int(tbl_cap), -1);
            k_compute_sep_hash_keys<<<grid_blocks(pt.count), 256, 0, stream>>>(
                pt.pos.data(), pt.count, inv_h, tbl_mask, g.sep_keys_in.data(), g.sep_idx_in.data());
            size_t temp_bytes = 0;
            if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                                nullptr, temp_bytes, g.sep_keys_in.data(),
                                g.sep_keys_out.data(), g.sep_idx_in.data(),
                                g.sep_idx_out.data(), pt.count, 0,
                                key_bits, stream),
                            "cub::DeviceRadixSort::SortPairs", r_error)) {
              return false;
            }
            if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
              r_error = "FLIP CUDA: OOM cub temp in particle separation";
              return false;
            }
            if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                                g.cub_temp.data(), temp_bytes,
                                g.sep_keys_in.data(), g.sep_keys_out.data(),
                                g.sep_idx_in.data(), g.sep_idx_out.data(),
                                pt.count, 0, key_bits, stream),
                            "cub::DeviceRadixSort::SortPairs", r_error)) {
              return false;
            }
            k_build_sep_bucket_ranges<<<grid_blocks(pt.count), 256, 0, stream>>>(
                g.sep_keys_out.data(), pt.count, g.sep_start.data(), g.sep_end.data(),
                pt.pos.data(), g.sep_idx_out.data(), g.sep_sorted.data());
            k_separate_particles_jacobi<<<grid_blocks(pt.count), 256, 0, stream>>>(
                g.sep_sorted.data(),
                g.sep_pos_alt.data(),
                pt.count,
                g.sep_start.data(),
                g.sep_end.data(),
                tbl_mask,
                d_min,
                inv_h,
                config.separation_amount,
                0.25f * dp,
                g.topo,
                (g.topo.num_tiles > 0) ? g.phi_solid.data() : nullptr,
                (g.topo.num_tiles > 0 && !config.implicit_box_domain) ? g.phi_domain.data() : nullptr,
                config.boundary_padding);
            pt.pos.swap(g.sep_pos_alt);
          }
          if (r_stats != nullptr) {
            r_stats->separation_ms += elapsed_ms(t_sep0);
          }
        }
      }

      /* ---- [Stage 02b: Sparse Tile Activation at Frame Start + Zero-Sync Substep Coverage] ---- */
      bool rebuild_tiles = false;
      if (substep == 0) {
        rebuild_tiles =
            replay_misses || (!grid_cache_hit) || (g.topo.num_tiles <= 0) ||
            (((io_particles.sim_frame & 31) == 0) && g.topo.num_tiles > 4096) ||
            (in_vdb.topo.num_tiles > 0 &&
             (!grid_cache_hit || has_boundaries || has_force || in_vdb.has_domain ||
              in_vdb.has_solid_vdb)) ||
            (has_boundaries && g.phi_source.data() == nullptr) ||
            (has_force && g.force_cell.data() == nullptr);
        if (!rebuild_tiles && !fill_full_box && pt_sub_ub > 0) {
          const int halo_cells = compute_particle_halo_cells(config, phys_cfl_number);
          const float dt_check = (N_sub_est > 1) ? (total_dt * tile_lookahead_scale) : dt_sub;
          cudaMemsetAsync(g.d_int_slots.data(), 0, sizeof(int32_t), stream);
          k_check_particles_covered_by_topo<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              g.topo,
              pt.pos.data(),
              pt.vel.data(),
              pt.alive.data(),
              pt_sub_ub,
              dt_check,
              halo_cells,
              config.implicit_box_domain,
              dom_min_tile,
              dom_max_tile,
              g.d_int_slots.data(),
              &g.d_frame_ctrl.data()->pt_count);
          int32_t missing_local = 0;
          int32_t *missing_dst =
              (g.pinned_scalars != nullptr) ? &g.pinned_scalars->int_slots[0] : &missing_local;
          cudaMemcpyAsync(
              missing_dst, g.d_int_slots.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
          cudaStreamSynchronize(stream);
          rebuild_tiles = (*missing_dst != 0);
        }
      }
      else if (!fill_full_box && pt_sub_ub > 0) {
        const int halo_cells = compute_particle_halo_cells(config, phys_cfl_number);
        k_check_particles_covered_by_topo<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
            g.topo,
            pt.pos.data(),
            pt.vel.data(),
            pt.alive.data(),
            pt_sub_ub,
            dt_sub,
            halo_cells,
            config.implicit_box_domain,
            dom_min_tile,
            dom_max_tile,
            &g.d_frame_ctrl.data()->tile_overflow,
            &g.d_frame_ctrl.data()->pt_count,
            miss_words ? g.missed_pages.data() : nullptr);
      }

      if (rebuild_tiles) {
        const float dt_activate = (N_sub_est > 1) ? (total_dt * tile_lookahead_scale) : dt_sub;
        if (!gpu_activate_sparse_tiles(g,
                                       in_vdb,
                                       pt,
                                       config,
                                       phys_cfl_number,
                                       has_boundaries,
                                       has_force,
                                       has_viscosity,
                                       has_reseed_or_source,
                                       dt_activate,
                                       sdf_bg,
                                       true,
                                       grid_cache_hit,
                                       replay_misses ? miss_words : 0,
                                       stream,
                                       r_error))
        {
          state->has_prev_grid_state = false;
          return false;
        }
      }
      else {
        if (!g.ensure_voxels(stream,
                             g.topo.num_tiles,
                             has_boundaries,
                             has_force,
                             has_viscosity,
                             config.use_multigrid_preconditioner,
                             use_apic,
                             !config.implicit_box_domain,
                             config.surface_tension > 0.0f,
                             has_reseed_or_source))
        {
          state->has_prev_grid_state = false;
          r_error = "FLIP CUDA: failed allocating optional voxel buffers on cached topology";
          return false;
        }
        const int nvox_cur = g.topo.num_tiles * TILE_VOXELS;
        k_fill_float<<<grid_blocks(nvox_cur), 256, 0, stream>>>(
            g.density_cell.data(), nvox_cur, config.density);
        k_fill_float<<<grid_blocks(nvox_cur), 256, 0, stream>>>(
            g.viscosity_cell.data(), nvox_cur, config.viscosity);
        cudaMemsetAsync(g.goal_div.data(), 0, size_t(nvox_cur) * sizeof(float), stream);
      }
      const int nt = g.topo.num_tiles;
      if (nt <= 0) {
        t_accum += dt_sub;
        substep++;
        continue;
      }
      const int nvox = nt * TILE_VOXELS;
      if (r_stats != nullptr) {
        r_stats->active_tiles = nt;
      }

      /* Device-side CPU-parity adaptive dt_sub calculation at substep start (zero sync). */
      if (use_dev_adaptive) {
        const float cfl_dx = fmaxf(config.cfl_number, 0.05f) * config.dx;
        const float min_dt_speed_thresh_pre = cfl_dx / std::max(1.0e-7f, min_dt_sub);
        const bool has_st_cap = (config.surface_tension > 0.0f);
        const bool has_st_clamp_pre = has_st_cap && (st_cap_dt < min_dt_sub);
        cudaMemsetAsync(&g.d_frame_ctrl.data()->sub_max_speed, 0, sizeof(float), stream);
        if (pt_sub_ub > 0) {
          k_reduce_max_particle_speed<<<std::min(grid_blocks(pt_sub_ub), 1024), 256, 0, stream>>>(
              pt.vel.data(),
              pt.alive.data(),
              pt_sub_ub,
              &g.d_frame_ctrl.data()->pt_count,
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        if (config.enable_narrow_band && has_prev_nb_vel && nt > 0 &&
            (substep > 0 || grid_cache_hit || in_vdb.has_vel))
        {
          k_reduce_max_grid_speed<<<std::min(grid_blocks(nvox), 1024), 256, 0, stream>>>(
              nvox,
              g.vel_u.data(),
              g.vel_v.data(),
              g.vel_w.data(),
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        k_begin_adaptive_substep<<<1, 1, 0, stream>>>(
            g.d_frame_ctrl.data(),
            collider_max_speed,
            cfl_dx,
            st_cap_dt,
            has_st_cap,
            min_dt_sub,
            retry_dt_cap,
            min_dt_speed_thresh_pre,
            has_st_clamp_pre,
            total_dt,
            substep,
            (attempt >= 4) ? N_sub_est : max_sub,
            0.0f);
      }

      /* ---- [Stage 01b & 01d: Particle Aging/Reaping & External Forces] ---- */
      {
        const auto t_grav0 = Clock::now();
        if (pt_sub_ub > 0) {
          k_apply_particle_forces_and_aging<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              pt.view_with_limit(pt_sub_ub),
              g.topo,
              has_force ? g.force_cell.data() : nullptr,
              to_f3(config.gravity),
              config.drag,
              config.density,
              config.varying_density,
              pt.use_age,
              config.reap_expired_particles,
              dt_sub,
              &g.d_frame_ctrl.data()->has_dead,
              d_dt_sub);
          if (pyro_fv_valid) {
            k_apply_pyro_to_flip_particles<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                g.topo,
                pt.view_with_limit(pt_sub_ub),
                g.phi_surface.data(),
                pyro_fv,
                config.density,
                default_radius,
                coupling_in->pyro_blast_scale,
                coupling_in->pyro_evap_rate,
                dt_sub,
                d_dt_sub,
                want_gpu_spray ? g.d_spray_out.data() : nullptr,
                want_gpu_spray ? g.d_spray_count.data() : nullptr,
                MAX_GPU_SPRAY,
                &g.d_frame_ctrl.data()->has_dead);
          }
        }
      if (config.enable_narrow_band && has_prev_nb_vel) {
        k_apply_narrowband_volume_forces<<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            g.phi_surface.data(),
            has_force ? g.force_cell.data() : nullptr,
            g.density_cell.data(),
            g.vel_u.data(),
            g.vel_v.data(),
            g.vel_w.data(),
            to_f3(config.gravity),
            config.drag,
            config.density,
            config.varying_density,
            dt_sub,
            d_dt_sub);
      }
      if (r_stats != nullptr) {
        r_stats->gravity_ms += elapsed_ms_sync(t_grav0, stream);
      }
    }

    /* ---- [Stage 02c: Particle Binning, Particle-to-SDF, NB Blend & FIM Reinit] ---- */
    {
      const auto t_bin0 = Clock::now();
      if (!gpu_bin_particles(g, pt, pt_sub_ub, &g.d_frame_ctrl.data()->pt_count, stream, r_error)) {
        return false;
      }
      /* Periodic physical SoA particle reordering every 4 frames: converts random indirect gathers
       * across P2G, G2P, SDF, RK3 advection, and Surface Meshing into sequential 128B L2 reads. */
      if (substep == 0 && pt_sub_ub == init_pt_count && init_pt_count >= 32768 &&
          ((io_particles.sim_frame & 7) == 0))
      {
        const size_t min_alt_cap = std::max<size_t>(size_t(pt_host_ub), size_t(init_pt_count));
        if (pt_alt.ensure_all(min_alt_cap, num_pf, num_pv3)) {
          k_reorder_particles_soa<<<grid_blocks(init_pt_count), 256, 0, stream>>>(
              pt.view_with_limit(init_pt_count),
              pt_alt.view_with_limit(init_pt_count),
              g.p_idx_out.data(),
              init_pt_count);
          for (size_t i = 0; i < num_pf; ++i) {
            k_reorder_float_array<<<grid_blocks(init_pt_count), 256, 0, stream>>>(
                pt.paired_floats[i].data(),
                g.p_idx_out.data(),
                init_pt_count,
                pt_alt.paired_floats[i].data());
          }
          for (size_t i = 0; i < num_pv3; ++i) {
            k_reorder_vec3_array<<<grid_blocks(init_pt_count), 256, 0, stream>>>(
                pt.paired_vec3s[i].data(),
                g.p_idx_out.data(),
                init_pt_count,
                pt_alt.paired_vec3s[i].data());
          }
          pt_alt.count = init_pt_count;
          pt.swap_all(pt_alt);
          k_fill_iota<<<grid_blocks(init_pt_count), 256, 0, stream>>>(
              g.p_idx_out.data(), init_pt_count);
        }
      }
      if (r_stats != nullptr) {
        r_stats->particle_binning_ms += elapsed_ms_sync(t_bin0, stream);
      }

      const auto t_nb0 = Clock::now();
      const float delta_erode = std::max(0.0f, min_sdf_radius - default_radius);
      {
        const float max_p_rad = std::max(state->max_particle_radius, default_radius);
        const bool uniform_le_min =
            !state->has_custom_in_rad || (state->max_particle_radius <= min_sdf_radius);
        const float uniform_r_eff = state->has_custom_in_rad ?
                                        min_sdf_radius :
                                        fmaxf(default_radius, min_sdf_radius);
        const float max_r_eff = fmaxf(max_p_rad, min_sdf_radius);
        k_particles_to_sdf<<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            pt.pos.data(),
            uniform_le_min ? nullptr : pt.radius.data(),
            g.p_idx_out.data(),
            g.cell_start.data(),
            g.cell_end.data(),
            uniform_r_eff,
            min_sdf_radius,
            max_r_eff,
            g.phi_particles.data());
        k_nb_blend_surface<<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            g.phi_particles.data(),
            has_boundaries ? g.phi_sink.data() : nullptr,
            config.enable_narrow_band,
            has_prev_nb_surface,
            g.phi_surface.data());
        if (config.implicit_box_domain) {
          k_mirror_closed_wall_phi<<<nt, TILE_VOXELS, 0, stream>>>(g.topo, g.phi_surface.data());
        }
        const float fim_band = config.enable_narrow_band ? (config.narrow_band_width + 3.0f) : 4.0f;
        const int fim_sweeps = config.enable_narrow_band ?
                                   6 :
                                   ((config.surface_tension > 0.0f) ?
                                        8 :
                                        ((in_vdb.has_solid_vdb || mesh_col.enabled ||
                                          config.store_coupling_grid) ?
                                             2 :
                                             0));
        if (fim_sweeps > 0 &&
            !gpu_fim_reinitialize_sdf(g, g.phi_surface, fim_band, fim_sweeps, stream, r_error)) {
          return false;
        }
        if (pt_sub_ub > 0 && delta_erode > 0.0f) {
          k_erode_surface_sdf<<<grid_blocks(nvox), 256, 0, stream>>>(
              nvox,
              delta_erode,
              fim_band * config.dx,
              has_boundaries ? g.phi_sink.data() : nullptr,
              g.phi_surface.data());
        }
        if (config.implicit_box_domain) {
          if (config.enable_narrow_band) {
            k_finalize_closed_wall_phi_halo<<<nt, TILE_VOXELS, 0, stream>>>(
                g.topo, sdf_bg, g.phi_surface.data());
          }
          else {
            k_reset_out_of_domain_phi<<<nt, TILE_VOXELS, 0, stream>>>(
                g.topo, sdf_bg, g.phi_surface.data());
          }
        }
      }
      if (config.enable_narrow_band) {
        has_prev_nb_surface = true;
      }
      if (r_stats != nullptr) {
        r_stats->narrow_band_ms += elapsed_ms_sync(t_nb0, stream);
      }

      if (substep == 0 && need_apic_bootstrap && pt_sub_ub > 0) {
        if (config.enable_narrow_band && has_prev_nb_vel) {
          cudaMemcpyAsync(
              g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(
              g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(
              g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        for (int bpass = 0; bpass < 2; ++bpass) {
          cudaMemsetAsync(g.vel_u.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(g.vel_v.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(g.vel_w.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(g.w_u.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(g.w_v.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(g.w_w.data(), 0, nvox * sizeof(float), stream);
          if (use_bspline) {
            if (flip_smem_p2g_enabled() && g.last_bin_chunk_cap > 0) {
              k_p2g_scatter_mac_bspline_tile_smem<true><<<g.last_bin_chunk_cap, 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  flip_adaptive_p2g_enabled() ? g.p_keys_out.data() : nullptr,
                  g.chunk_tile_id.data(),
                  g.chunk_begin.data(),
                  g.chunk_end.data(),
                  &g.d_int_slots.data()[15],
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
            else {
              k_p2g_scatter_mac_bspline_fast<true><<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  g.p_keys_out.data(),
                  nvox,
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
          }
          else {
            k_p2g_scatter_mac<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(g.topo,
                                                                         pt.view_with_limit(pt_sub_ub),
                                                                         g.p_idx_out.data(),
                                                                         g.p_keys_out.data(),
                                                                         nvox,
                                                                         true,
                                                                         use_bspline,
                                                                         config.varying_density,
                                                                         false,
                                                                         false,
                                                                         config.density,
                                                                         config.viscosity,
                                                                         g.vel_u.data(),
                                                                         g.vel_v.data(),
                                                                         g.vel_w.data(),
                                                                         g.w_u.data(),
                                                                         g.w_v.data(),
                                                                         g.w_w.data(),
                                                                         nullptr,
                                                                         nullptr,
                                                                         nullptr,
                                                                         nullptr);
          }
          k_p2g_normalize_mac<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                              g.vel_u.data(),
                                                              g.vel_v.data(),
                                                              g.vel_w.data(),
                                                              g.w_u.data(),
                                                              g.w_v.data(),
                                                              g.w_w.data(),
                                                              g.valid_u.data(),
                                                              g.valid_v.data(),
                                                              g.valid_w.data());
          k_g2p_apic_affines_only<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(g.topo,
                                                                             pt.view_with_limit(pt_sub_ub),
                                                                             g.p_idx_out.data(),
                                                                             g.p_keys_out.data(),
                                                                             nvox,
                                                                             g.vel_u.data(),
                                                                             g.vel_v.data(),
                                                                             g.vel_w.data(),
                                                                             use_bspline);
        }
        if (config.enable_narrow_band && has_prev_nb_vel) {
          cudaMemcpyAsync(
              g.vel_u.data(), g.temp_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(
              g.vel_v.data(), g.temp_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(
              g.vel_w.data(), g.temp_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
      }
    }

    /* ---- [Stage 02d: Multi-Collider BVH Refit & Sparse Tile Rasterization] ---- */
    bool has_any_solid = false;
    {
      const auto t_col0 = Clock::now();
      if (!mesh_col.update_substep(alpha_end, stream, r_error, d_alpha_end)) {
        return false;
      }
      const bool use_vdb_col = in_vdb.has_solid_vdb && !(mesh_col.enabled && mesh_col.animated);
      const bool use_mesh_raster = mesh_col.enabled && (!use_vdb_col);
      has_any_solid = use_vdb_col || use_mesh_raster;
      const bool reuse_static_solid =
          use_mesh_raster && !mesh_col.animated && collider_hit && !rebuild_tiles &&
          state->solid_field_valid;
      if (!reuse_static_solid) {
        state->solid_field_valid = false;
        if (use_vdb_col) {
          k_transfer_float_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo, in_vdb.topo, in_vdb.phi_solid_vdb.data(), g.phi_scratch.data(), sdf_bg);
        }
        if (use_vdb_col && in_vdb.has_solid_vel_vdb) {
          k_transfer_vec3_tiles<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                in_vdb.topo,
                                                                in_vdb.solid_vel_vdb.data(),
                                                                g.vec3_scratch.data(),
                                                                make_float3(0, 0, 0));
        }
        if (has_any_solid) {
          const float col_pad = float(std::max(4, int(std::ceil(config.stick_cells)) + 2)) *
                                    config.dx +
                                mesh_col.default_thickness;
          GpuMeshColliderView raster_mesh_view = mesh_col.view();
          raster_mesh_view.enabled = use_mesh_raster;
          k_rasterize_colliders_tiles<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo,
              raster_mesh_view,
              use_vdb_col ? g.phi_scratch.data() : nullptr,
              (use_vdb_col && in_vdb.has_solid_vel_vdb) ? g.vec3_scratch.data() : nullptr,
              col_pad,
              g.phi_solid.data(),
              g.solid_vel_cell.data(),
              g.solid_collider_id.data());
          k_compute_solid_face_vels<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo, g.solid_vel_cell.data(), g.solid_u.data(), g.solid_v.data(), g.solid_w.data());
          state->solid_field_valid = (use_mesh_raster && !mesh_col.animated && !in_vdb.has_solid_vdb);
        }
        else if (substep == 0 || rebuild_tiles) {
          k_fill_float<<<grid_blocks(nvox), 256, 0, stream>>>(g.phi_solid.data(), nvox, sdf_bg);
          cudaMemsetAsync(g.solid_vel_cell.data(), 0, size_t(nvox) * sizeof(float3), stream);
          cudaMemsetAsync(g.solid_collider_id.data(), 0xFF, size_t(nvox) * sizeof(int32_t), stream);
          cudaMemsetAsync(g.solid_u.data(), 0, size_t(nvox) * sizeof(float), stream);
          cudaMemsetAsync(g.solid_v.data(), 0, size_t(nvox) * sizeof(float), stream);
          cudaMemsetAsync(g.solid_w.data(), 0, size_t(nvox) * sizeof(float), stream);
        }
      }
      if (r_stats != nullptr) {
        r_stats->collider_ms += elapsed_ms_sync(t_col0, stream);
      }
      if (g.detail != nullptr) {
        g.detail->col_ms += elapsed_ms_detail(t_col0, stream);
      }
    }

    /* ---- [Stage 02e: P2G MAC APIC / FLIP / PIC Transfer & Narrow-Band Blend] ---- */
    {
      const auto t_p2g0 = Clock::now();
      if (config.enable_narrow_band && has_prev_nb_vel) {
        cudaMemcpyAsync(
            g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }
      cudaMemsetAsync(g.vel_u.data(), 0, nvox * sizeof(float), stream);
      cudaMemsetAsync(g.vel_v.data(), 0, nvox * sizeof(float), stream);
      cudaMemsetAsync(g.vel_w.data(), 0, nvox * sizeof(float), stream);
      cudaMemsetAsync(g.w_u.data(), 0, nvox * sizeof(float), stream);
      cudaMemsetAsync(g.w_v.data(), 0, nvox * sizeof(float), stream);
      cudaMemsetAsync(g.w_w.data(), 0, nvox * sizeof(float), stream);

      const bool need_scalar_p2g = config.varying_density || config.varying_viscosity ||
                                   pt.use_divergence;
      if (need_scalar_p2g) {
        cudaMemsetAsync(g.scalar_weight.data(), 0, nvox * sizeof(float), stream);
        if (config.varying_density)
          cudaMemsetAsync(g.density_cell.data(), 0, nvox * sizeof(float), stream);
        if (config.varying_viscosity)
          cudaMemsetAsync(g.viscosity_cell.data(), 0, nvox * sizeof(float), stream);
        if (pt.use_divergence) cudaMemsetAsync(g.goal_div.data(), 0, nvox * sizeof(float), stream);
      }

      if (pt_sub_ub > 0) {
        const auto t_p2g_sc0 = Clock::now();
        if (use_bspline && !need_scalar_p2g) {
          const bool use_smem_p2g = flip_smem_p2g_enabled() && (g.last_bin_chunk_cap > 0);
          if (use_apic) {
            if (use_smem_p2g) {
              k_p2g_scatter_mac_bspline_tile_smem<true><<<g.last_bin_chunk_cap, 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  flip_adaptive_p2g_enabled() ? g.p_keys_out.data() : nullptr,
                  g.chunk_tile_id.data(),
                  g.chunk_begin.data(),
                  g.chunk_end.data(),
                  &g.d_int_slots.data()[15],
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
            else {
              k_p2g_scatter_mac_bspline_fast<true><<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  g.p_keys_out.data(),
                  nvox,
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
          }
          else {
            if (use_smem_p2g) {
              k_p2g_scatter_mac_bspline_tile_smem<false><<<g.last_bin_chunk_cap, 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  flip_adaptive_p2g_enabled() ? g.p_keys_out.data() : nullptr,
                  g.chunk_tile_id.data(),
                  g.chunk_begin.data(),
                  g.chunk_end.data(),
                  &g.d_int_slots.data()[15],
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
            else {
              k_p2g_scatter_mac_bspline_fast<false><<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  g.p_idx_out.data(),
                  g.p_keys_out.data(),
                  nvox,
                  config.varying_density,
                  config.density,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  g.w_u.data(),
                  g.w_v.data(),
                  g.w_w.data());
            }
          }
        }
        else {
          k_p2g_scatter_mac<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              g.topo,
              pt.view_with_limit(pt_sub_ub),
              g.p_idx_out.data(),
              g.p_keys_out.data(),
              nvox,
              use_apic,
              use_bspline,
              config.varying_density,
              config.varying_viscosity,
              pt.use_divergence,
              config.density,
              config.viscosity,
              g.vel_u.data(),
              g.vel_v.data(),
              g.vel_w.data(),
              g.w_u.data(),
              g.w_v.data(),
              g.w_w.data(),
              g.density_cell.data(),
              g.viscosity_cell.data(),
              g.goal_div.data(),
              g.scalar_weight.data());
        }
        if (g.detail != nullptr) {
          g.detail->p2g_scatter_ms += elapsed_ms_detail(t_p2g_sc0, stream);
          g.detail->p2g_scatter_launches++;
        }
      }

      const auto t_p2g_n0 = Clock::now();
      k_p2g_normalize_mac<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                          g.vel_u.data(),
                                                          g.vel_v.data(),
                                                          g.vel_w.data(),
                                                          g.w_u.data(),
                                                          g.w_v.data(),
                                                          g.w_w.data(),
                                                          g.valid_u.data(),
                                                          g.valid_v.data(),
                                                          g.valid_w.data());
      if (num_porous_in > 0) {
        const float porous_w = use_dev_adaptive ? (1.0f / float(std::max(1, N_sub_est))) :
                                                  (dt_sub / fmaxf(total_dt, 1.0e-6f));
        k_apply_flip_porous_deposits<<<grid_blocks(num_porous_in), 256, 0, stream>>>(
            g.topo,
            g.d_porous_in.data(),
            num_porous_in,
            config.density,
            porous_w,
            g.phi_solid.data(),
            mesh_col.enabled && mesh_col.has_thin_tris,
            g.vel_u.data(),
            g.vel_v.data(),
            g.vel_w.data());
      }
      if (g.detail != nullptr) {
        g.detail->p2g_norm_ms += elapsed_ms_detail(t_p2g_n0, stream);
      }

      if (config.enable_narrow_band && has_prev_nb_vel) {
        cudaMemcpyAsync(
            g.old_u.data(), g.temp_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.old_v.data(), g.temp_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.old_w.data(), g.temp_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }
      const auto t_p2g_ex0 = Clock::now();
      if (!gpu_extrapolate_mac(g, 2, false, false, has_boundaries, stream, r_error)) {
        return false;
      }
      if (g.detail != nullptr) {
        g.detail->p2g_extrap_ms += elapsed_ms_detail(t_p2g_ex0, stream);
      }
      if (config.enable_narrow_band && has_prev_nb_vel) {
        k_p2g_nb_blend_mac<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                           g.phi_surface.data(),
                                                           config.narrow_band_width,
                                                           g.old_u.data(),
                                                           g.old_v.data(),
                                                           g.old_w.data(),
                                                           g.vel_u.data(),
                                                           g.vel_v.data(),
                                                           g.vel_w.data(),
                                                           g.valid_u.data(),
                                                           g.valid_v.data(),
                                                           g.valid_w.data());
      }
      if (config.enable_narrow_band) {
        has_prev_nb_vel = true;
      }

      if (need_scalar_p2g) {
        k_p2g_normalize_scalars<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                g.scalar_weight.data(),
                                                                g.phi_surface.data(),
                                                                config.enable_narrow_band,
                                                                config.narrow_band_width,
                                                                config.varying_density,
                                                                config.varying_viscosity,
                                                                pt.use_divergence,
                                                                config.density,
                                                                config.viscosity,
                                                                g.density_cell.data(),
                                                                g.viscosity_cell.data(),
                                                                g.goal_div.data(),
                                                                g.scalar_valid.data());
        for (int l = 0; l < 2; ++l) {
          if (config.varying_density) {
            k_extrapolate_scalar_layer<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                       g.density_cell.data(),
                                                                       g.scalar_valid.data(),
                                                                       g.scalar_scratch_a.data(),
                                                                       g.scalar_valid_alt.data());
            g.density_cell.swap(g.scalar_scratch_a);
          }
          if (config.varying_viscosity) {
            k_extrapolate_scalar_layer<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                       g.viscosity_cell.data(),
                                                                       g.scalar_valid.data(),
                                                                       g.scalar_scratch_a.data(),
                                                                       g.scalar_valid_alt.data());
            g.viscosity_cell.swap(g.scalar_scratch_a);
          }
          g.scalar_valid.swap(g.scalar_valid_alt);
        }
      }

      if (pt_sub_ub > 0) {
        for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
          auto &ps = g.paired_scalars[i];
          cudaMemsetAsync(ps.temp.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(ps.weight.data(), 0, nvox * sizeof(float), stream);
          k_p2g_scatter_paired_float<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              g.topo,
              pt.pos.data(),
              pt.alive.data(),
              pt.paired_floats[i].data(),
              pt_sub_ub,
              ps.temp.data(),
              ps.weight.data(),
              &g.d_frame_ctrl.data()->pt_count);
          k_p2g_normalize_paired_float<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                       g.phi_surface.data(),
                                                                       config.enable_narrow_band,
                                                                       config.narrow_band_width,
                                                                       ps.temp.data(),
                                                                       ps.weight.data(),
                                                                       ps.data.data());
        }
        for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
          auto &pv = g.paired_vec3s[i];
          cudaMemsetAsync(pv.num_x.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(pv.num_y.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(pv.num_z.data(), 0, nvox * sizeof(float), stream);
          cudaMemsetAsync(pv.weight.data(), 0, nvox * sizeof(float), stream);
          k_p2g_scatter_paired_vec3<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              g.topo,
              pt.pos.data(),
              pt.alive.data(),
              pt.paired_vec3s[i].data(),
              pt_sub_ub,
              pv.num_x.data(),
              pv.num_y.data(),
              pv.num_z.data(),
              pv.weight.data(),
              &g.d_frame_ctrl.data()->pt_count);
          k_p2g_normalize_paired_vec3<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                      g.phi_surface.data(),
                                                                      config.enable_narrow_band,
                                                                      config.narrow_band_width,
                                                                      pv.num_x.data(),
                                                                      pv.num_y.data(),
                                                                      pv.num_z.data(),
                                                                      pv.weight.data(),
                                                                      pv.data.data());
        }
      }

      cudaMemcpyAsync(
          g.old_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(
          g.old_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(
          g.old_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);

      if (config.vorticity_confinement > 0.0f) {
        k_vorticity_compute_curl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                 g.vel_u.data(),
                                                                 g.vel_v.data(),
                                                                 g.vel_w.data(),
                                                                 g.vec3_scratch.data(),
                                                                 g.scalar_scratch_a.data());
        k_vorticity_confinement_apply<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                      g.phi_surface.data(),
                                                                      g.vec3_scratch.data(),
                                                                      g.scalar_scratch_a.data(),
                                                                      config.vorticity_confinement,
                                                                      dt_sub,
                                                                      g.vel_u.data(),
                                                                      g.vel_v.data(),
                                                                      g.vel_w.data(),
                                                                      d_dt_sub);
      }
      if (r_stats != nullptr) {
        r_stats->p2g_ms += elapsed_ms_sync(t_p2g0, stream);
      }
    }

    /* ---- [Stage 03a: Cut-Cell Face Fractions & Surface Weights] ---- */
    {
      const auto t_cut0 = Clock::now();
      if (has_viscosity) {
        k_compute_cutcell_and_surface_weights<true><<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            has_any_solid ? g.phi_solid.data() : nullptr,
            g.phi_surface.data(),
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            config.surface_extrapolation,
            g.open_u.data(),
            g.open_v.data(),
            g.open_w.data(),
            g.surf_u.data(),
            g.surf_v.data(),
            g.surf_w.data());
      }
      else {
        k_compute_cutcell_and_surface_weights<false><<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            has_any_solid ? g.phi_solid.data() : nullptr,
            nullptr,
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            config.surface_extrapolation,
            g.open_u.data(),
            g.open_v.data(),
            g.open_w.data(),
            nullptr,
            nullptr,
            nullptr);
      }
      if (g.detail != nullptr) {
        g.detail->cutcell_ms += elapsed_ms_detail(t_cut0, stream);
      }
    }

    /* ---- [Stage 03b: Curvature Surface Tension Pressure] ---- */
    if (config.surface_tension > 0.0f) {
      const auto t_st0 = Clock::now();
      k_compute_sdf_normals<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo, g.phi_surface.data(), g.vec3_scratch.data());
      k_compute_mean_curvature<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo, g.phi_surface.data(), g.vec3_scratch.data(), g.scalar_scratch_a.data());
      if (config.curvature_blur && config.curvature_blur_radius > 0.0f) {
        const int brad = std::max(1, int(std::round(config.curvature_blur_radius)));
        for (int axis = 0; axis < 3; ++axis) {
          k_box_blur_axis<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                          g.phi_surface.data(),
                                                          g.scalar_scratch_a.data(),
                                                          g.scalar_scratch_b.data(),
                                                          axis,
                                                          brad);
          g.scalar_scratch_a.swap(g.scalar_scratch_b);
        }
      }
      k_scale_surface_pressure<<<grid_blocks(nvox), 256, 0, stream>>>(
          nvox, config.surface_tension, g.scalar_scratch_a.data(), g.surface_pressure.data());
      if (r_stats != nullptr) {
        r_stats->surface_tension_ms += elapsed_ms(t_st0);
      }
    }

    /* ---- [Stage 03c: Stick on Collision] ---- */
    {
      const auto t_stick0 = Clock::now();
      if (config.enable_stick && config.stick_scale > 0.0f) {
        cudaMemcpyAsync(
            g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        k_stick_or_slip_collision<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                  g.phi_solid.data(),
                                                                  g.solid_vel_cell.data(),
                                                                  g.temp_u.data(),
                                                                  g.temp_v.data(),
                                                                  g.temp_w.data(),
                                                                  g.vel_u.data(),
                                                                  g.vel_v.data(),
                                                                  g.vel_w.data(),
                                                                  config.stick_scale,
                                                                  config.stick_cells,
                                                                  config.stick_bias,
                                                                  false);
      }

      k_enforce_domain_and_guiding<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          g.open_u.data(),
          g.open_v.data(),
          g.open_w.data(),
          g.solid_u.data(),
          g.solid_v.data(),
          g.solid_w.data(),
          has_boundaries ? g.phi_velsurface.data() : nullptr,
          has_boundaries ? g.phi_guidingsurface.data() : nullptr,
          has_boundaries ? g.phi_pressuresurface.data() : nullptr,
          has_boundaries ? g.boundary_vel.data() : nullptr,
          has_boundaries,
          true,
          g.vel_u.data(),
          g.vel_v.data(),
          g.vel_w.data(),
          g.valid_u.data(),
          g.valid_v.data(),
          g.valid_w.data());
      if (g.detail != nullptr) {
        g.detail->stick_ms += elapsed_ms_detail(t_stick0, stream);
      }
    }

    /* ---- [Stage 03d: Variational Coupled Full-Tensor Implicit Viscosity] ---- */
    if (has_viscosity) {
      if (!gpu_solve_variational_viscosity(
              g, config, has_boundaries, dt_sub, stream, r_stats, r_error, d_dt_sub))
      {
        return false;
      }
    }
    else if (g.visc_pressure.data() != nullptr) {
      cudaMemsetAsync(g.visc_pressure.data(), 0, nvox * sizeof(float), stream);
    }

    /* ---- [Stage 03e: Variational Cut-Cell GFM Pressure Projection (6-Level MG-PCG)] ---- */
    if (!gpu_solve_variational_pressure(
            g, config, has_boundaries, dt_sub, false, true, stream, r_stats, r_error, d_dt_sub, pt_sub_ub))
    {
      return false;
    }

    if (want_gpu_wrenches && has_any_solid && mesh_col.has_tri_collider_id) {
      const float wrench_w = dt_sub / fmaxf(total_dt, 1.0e-6f);
      k_reduce_flip_collider_wrenches<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          g.pressure.data(),
          g.phi_surface.data(),
          g.phi_solid.data(),
          g.solid_collider_id.data(),
          g.open_u.data(),
          g.open_v.data(),
          g.open_w.data(),
          g.vel_u.data(),
          g.vel_v.data(),
          g.vel_w.data(),
          g.solid_vel_cell.data(),
          g.d_collider_coms.data(),
          num_coupling_bodies,
          config.density,
          total_dt,
          wrench_w,
          d_dt_sub,
          g.d_wrench_accum.data());
    }

    /* ---- [Stage 03f: Wavefront MAC Velocity Extrapolation & Boundary Enforcement] ---- */
    {
      const auto t_ext0 = Clock::now();
      int extrap_layers = std::max(
          config.extrapolation_layers,
          config.auto_extrapolate_cfl ? (int(std::ceil(1.25f * phys_cfl_number)) + 2) : 0);
      if (max_sub == 1 && !has_any_solid && !has_boundaries && !use_bspline) {
        extrap_layers = std::min(extrap_layers, 3);
      }
      if (!gpu_extrapolate_mac(
              g, extrap_layers, has_any_solid, use_apic, has_boundaries, stream, r_error))
      {
        return false;
      }
      k_enforce_domain_and_guiding<<<nt, TILE_VOXELS, 0, stream>>>(
          g.topo,
          g.open_u.data(),
          g.open_v.data(),
          g.open_w.data(),
          g.solid_u.data(),
          g.solid_v.data(),
          g.solid_w.data(),
          has_boundaries ? g.phi_velsurface.data() : nullptr,
          has_boundaries ? g.phi_guidingsurface.data() : nullptr,
          has_boundaries ? g.phi_pressuresurface.data() : nullptr,
          has_boundaries ? g.boundary_vel.data() : nullptr,
          has_boundaries,
          false,
          g.vel_u.data(),
          g.vel_v.data(),
          g.vel_w.data(),
          g.valid_u.data(),
          g.valid_v.data(),
          g.valid_w.data());
      if (r_stats != nullptr) {
        r_stats->extrapolation_ms += elapsed_ms_sync(t_ext0, stream);
      }
    }

    /* ---- [Stage 04a: Zero-Sync In-Place Dynamic Reseeding, Culling & Boundary Emission] ---- */
    {
      cudaMemsetAsync(&g.d_frame_ctrl.data()->did_emit, 0, sizeof(int32_t), stream);
      if (has_reseed_or_source) {
        const auto t_rs0 = Clock::now();
        cudaMemsetAsync(g.d_int_slots.data(), 0, 6 * sizeof(int32_t), stream);
        if (pt_sub_ub > 0) {
          k_reseed_mark_sinks_and_nb_cull<<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
              g.topo,
              pt.view_with_limit(pt_sub_ub),
              g.phi_surface.data(),
              has_boundaries ? g.phi_sink.data() : nullptr,
              config.implicit_box_domain ? nullptr : g.phi_domain.data(),
              config.enable_narrow_band,
              config.narrow_band_width,
              config.kill_outside_domain,
              &g.d_int_slots.data()[0],
              &g.d_int_slots.data()[1],
              &g.d_int_slots.data()[2],
              &g.d_frame_ctrl.data()->has_dead);
        }

        const float sp_ratio = config.dx / std::max(config.particle_spacing, 1.0e-6f);
        const float nat_ppc = sp_ratio * sp_ratio * sp_ratio;
        const int eff_target_ppc = std::min(
            config.target_particles_per_cell,
            std::max(2, int(std::ceil(nat_ppc * 1.25f))));
        const int eff_min_ppc = std::min(
            config.min_particles_per_cell, std::max(1, eff_target_ppc / 2));
        const int eff_max_ppc = std::max(config.max_particles_per_cell, eff_target_ppc * 2);
        k_reseed_cell_cull_and_count<<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            pt.view_with_limit(pt_sub_ub),
            g.p_idx_out.data(),
            g.cell_start.data(),
            g.cell_end.data(),
            g.phi_surface.data(),
            g.phi_particles.data(),
            g.phi_solid.data(),
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            has_boundaries ? g.phi_source.data() : nullptr,
            has_boundaries ? g.phi_sink.data() : nullptr,
            has_boundaries ? g.phi_velsurface.data() : nullptr,
            has_boundaries ? g.phi_guidingsurface.data() : nullptr,
            has_boundaries ? g.phi_pressuresurface.data() : nullptr,
            g.is_dof.data(),
            g.pressure.data(),
            has_boundaries ? g.boundary_pressure.data() : nullptr,
            config.reseeding,
            config.enable_narrow_band,
            config.narrow_band_width,
            eff_target_ppc,
            eff_min_ppc,
            eff_max_ppc,
            config.surface_oversampling,
            config.oversampling_band,
            step_seed,
            g.spawn_counts.data(),
            g.spawn_is_source.data(),
            &g.d_int_slots.data()[2],
            &g.d_int_slots.data()[4],
            &g.d_frame_ctrl.data()->has_dead);

        size_t temp_bytes = 0;
        if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                            nullptr, temp_bytes, g.spawn_counts.data(),
                            g.spawn_offsets.data(), nvox, stream),
                        "cub::DeviceScan::ExclusiveSum", r_error)) {
          return false;
        }
        if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
          r_error = "FLIP CUDA: OOM cub temp in reseeding scan";
          return false;
        }
        if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                            g.cub_temp.data(), temp_bytes,
                            g.spawn_counts.data(), g.spawn_offsets.data(), nvox,
                            stream),
                        "cub::DeviceScan::ExclusiveSum", r_error)) {
          return false;
        }

        k_reseed_prepare_emit<<<1, 1, 0, stream>>>(nvox,
                                                   g.spawn_offsets.data(),
                                                   g.spawn_counts.data(),
                                                   g.d_frame_ctrl.data(),
                                                   cap_limit,
                                                   pt_host_ub);
        k_reseed_emit_particles<<<nt, TILE_VOXELS, 0, stream>>>(
            g.topo,
            pt.view_with_limit(pt_host_ub),
            pt.view_with_limit(pt_host_ub),
            0,
            pt_host_ub,
            0,
            g.spawn_counts.data(),
            g.spawn_offsets.data(),
            g.spawn_is_source.data(),
            g.p_idx_out.data(),
            g.cell_start.data(),
            g.cell_end.data(),
            g.phi_surface.data(),
            has_boundaries ? g.phi_source.data() : nullptr,
            g.phi_solid.data(),
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            g.vel_u.data(),
            g.vel_v.data(),
            g.vel_w.data(),
            has_boundaries ? g.boundary_vel.data() : nullptr,
            g.density_cell.data(),
            g.viscosity_cell.data(),
            default_radius,
            config.density,
            config.viscosity,
            dp,
            step_seed,
            &g.d_int_slots.data()[3],
            g.d_frame_ctrl.data(),
            &g.d_frame_ctrl.data()->has_dead);
        k_reseed_finalize_emit<<<1, 1, 0, stream>>>(g.d_frame_ctrl.data());
        pt_sub_ub = pt_host_ub;
        if (pt_sub_ub > 0) {
          const int emit_blocks = std::min(grid_blocks(pt_sub_ub), 512);
          for (size_t i = 0; i < num_pf; ++i) {
            k_init_emitted_paired_float<<<emit_blocks, 256, 0, stream>>>(
                g.topo,
                pt.pos.data(),
                0,
                0,
                g.paired_scalars[i].data.data(),
                pt.paired_floats[i].data(),
                g.d_frame_ctrl.data());
          }
          for (size_t i = 0; i < num_pv3; ++i) {
            k_init_emitted_paired_vec3<<<emit_blocks, 256, 0, stream>>>(
                g.topo,
                pt.pos.data(),
                0,
                0,
                g.paired_vec3s[i].data.data(),
                pt.paired_vec3s[i].data(),
                g.d_frame_ctrl.data());
          }
        }

        if (r_stats != nullptr) {
          if (caps.supported) {
            k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                             g.d_int_slots.data(),
                                                             g.d_double_slots.data(),
                                                             g.d_float_slots.data(),
                                                             4,
                                                             g.d_stats_accum.data());
          }
          else {
            int32_t rs_local[5] = {};
            int32_t *rs_counts =
                (g.pinned_scalars != nullptr) ? g.pinned_scalars->int_slots : rs_local;
            cudaMemcpyAsync(
                rs_counts, g.d_int_slots.data(), 5 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            r_stats->particles_killed_sink += rs_counts[0];
            r_stats->particles_killed_domain += rs_counts[1];
            r_stats->particles_culled += rs_counts[2];
            r_stats->particles_seeded += rs_counts[3];
            r_stats->narrow_band_cells = rs_counts[4];
          }
          r_stats->reseeding_ms += elapsed_ms_sync(t_rs0, stream);
        }
      }
    }

    /* ---- [Stage 04b-05: Droplets, Vorticity, Fused/Split G2P & Dual-Velocity RK3 Advection] ---- */
    {
      const bool has_mesh_col_adv =
          (config.particle_collision_mode == 1 && mesh_col.enabled && mesh_col.num_tris > 0);
      const bool has_adv_extras =
          has_any_solid || !config.implicit_box_domain || (has_boundaries && in_vdb.has_sink);
      const bool g2p_has_extras = config.detect_droplets || pt.use_vorticity || has_boundaries;
      const DeviceFrameControlBlock *emit_ctrl_ptr =
          (has_reseed_or_source && !config.detect_droplets) ? g.d_frame_ctrl.data() : nullptr;
      /* Split 2-kernel `(256, 3)` outperforms fused on 27-node B-spline, while 8-node trilinear
       * (`!use_bspline`) has low register pressure and benefits from fused G2P + 1-lookup Midpoint Advect. */
      const bool can_fuse_g2p_advect = !use_bspline && !g2p_has_extras && !has_adv_extras &&
                                       !has_mesh_col_adv && !has_viscosity &&
                                       config.implicit_box_domain && (emit_ctrl_ptr == nullptr);

      /* Split 2-kernel `(256, 3)` (`0` spills, 50-67% occ) outperforms `(256, 2)` fused at 500k. */
      const auto t_g2p0 = Clock::now();
      if (pt_sub_ub > 0) {
        if (config.detect_droplets) {
          if (!gpu_bin_particles(
                  g, pt, pt_sub_ub, &g.d_frame_ctrl.data()->pt_count, stream, r_error))
          {
            return false;
          }
          const float gs = (config.particle_spacing > 1.0e-6f) ?
                               (config.dx / config.particle_spacing) :
                               fmaxf(config.grid_scale, 1.0f);
          const float nat_ppc = fmaxf(1.0f, gs * gs * gs);
          const float norm_ppc = config.reseeding ?
                                     fminf(fmaxf(1.0f, float(config.target_particles_per_cell)),
                                           nat_ppc) :
                                     nat_ppc;
          k_count_non_droplet_cells<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                    pt.view_with_limit(pt_sub_ub),
                                                                    g.p_idx_out.data(),
                                                                    g.cell_start.data(),
                                                                    g.cell_end.data(),
                                                                    norm_ppc,
                                                                    g.scalar_scratch_b.data());
        }
        if (pt.use_vorticity) {
          k_vorticity_compute_curl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                   g.vel_u.data(),
                                                                   g.vel_v.data(),
                                                                   g.vel_w.data(),
                                                                   g.vec3_scratch.data(),
                                                                   g.scalar_scratch_a.data());
        }

        /* Sub-grid viscous momentum diffusion: damp particle-to-grid velocity discrepancy
         * proportional to 1 - exp(-2 * mu * dt / (rho * dx^2)). Zero extra damping for water,
         * while high-viscosity honey/ice-cream moves as a cohesive non-splashing body. */
        const float visc_cfl_g2p =
            has_viscosity ?
                ((config.viscosity * dt_sub) /
                 (fmaxf(config.density, 1.0e-3f) * config.dx * config.dx)) :
                0.0f;
        const float visc_pic_floor =
            (visc_cfl_g2p > 0.01f) ? (1.0f - expf(-2.0f * visc_cfl_g2p)) : 0.0f;
        const float base_alpha_pic = config.use_houdini_smoothing ?
                                         fclamp(config.velocity_smoothing * dt_sub * 24.0f, 0.0f, 1.0f) :
                                         fclamp(1.0f - config.flip_ratio, 0.0f, 1.0f);
        const float alpha_pic = fmaxf(base_alpha_pic, visc_pic_floor);
        cudaMemsetAsync(g.d_int_slots.data(), 0, 2 * sizeof(int32_t), stream);
        const int32_t *g2p_order = g.p_idx_out.data();
        const int32_t *g2p_keys = g.p_keys_out.data();
        const bool use_smem_g2p = flip_smem_g2p_enabled() && (g.last_bin_chunk_cap > 0);
        auto launch_g2p = [&](auto tag_apic, auto tag_bspline, auto tag_extras, auto tag_fuse) {
          if (use_smem_g2p) {
            k_g2p_and_attributes_tile_smem<decltype(tag_apic)::value,
                                           decltype(tag_bspline)::value,
                                           decltype(tag_extras)::value,
                                           decltype(tag_fuse)::value>
                <<<g.last_bin_chunk_cap * 2, 256, 0, stream>>>(
                    g.topo,
                    pt.view_with_limit(pt_sub_ub),
                    g2p_order,
                    g.chunk_tile_id.data(),
                    g.chunk_begin.data(),
                    g.chunk_end.data(),
                    &g.d_int_slots.data()[15],
                    g.vel_u.data(),
                    g.vel_v.data(),
                    g.vel_w.data(),
                    use_apic ? nullptr : g.old_u.data(),
                    use_apic ? nullptr : g.old_v.data(),
                    use_apic ? nullptr : g.old_w.data(),
                    g.valid_u.data(),
                    g.valid_v.data(),
                    g.valid_w.data(),
                    config.detect_droplets ? g.scalar_scratch_b.data() : nullptr,
                    pt.use_vorticity ? g.scalar_scratch_a.data() : nullptr,
                    has_boundaries ? g.phi_velsurface.data() : nullptr,
                    has_boundaries ? g.phi_guidingsurface.data() : nullptr,
                    has_boundaries ? g.boundary_vel.data() : nullptr,
                    alpha_pic,
                    config.detect_droplets,
                    config.droplet_min_density,
                    config.droplet_max_density,
                    config.droplet_behavior,
                    pt.use_vorticity,
                    dt_sub,
                    &g.d_int_slots.data()[0],
                    &g.d_int_slots.data()[1],
                    &g.d_frame_ctrl.data()->has_dead,
                    d_dt_sub,
                    config.particle_cfl,
                    config.boundary_padding,
                    config.kill_outside_domain);
          }
          else {
            k_g2p_and_attributes<decltype(tag_apic)::value,
                                 decltype(tag_bspline)::value,
                                 decltype(tag_extras)::value,
                                 decltype(tag_fuse)::value>
                <<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                    g.topo,
                    pt.view_with_limit(pt_sub_ub),
                    g2p_order,
                    g2p_keys,
                    nvox,
                    g.vel_u.data(),
                    g.vel_v.data(),
                    g.vel_w.data(),
                    use_apic ? nullptr : g.old_u.data(),
                    use_apic ? nullptr : g.old_v.data(),
                    use_apic ? nullptr : g.old_w.data(),
                    g.valid_u.data(),
                    g.valid_v.data(),
                    g.valid_w.data(),
                    config.detect_droplets ? g.scalar_scratch_b.data() : nullptr,
                    pt.use_vorticity ? g.scalar_scratch_a.data() : nullptr,
                    has_boundaries ? g.phi_velsurface.data() : nullptr,
                    has_boundaries ? g.phi_guidingsurface.data() : nullptr,
                    has_boundaries ? g.boundary_vel.data() : nullptr,
                    alpha_pic,
                    config.detect_droplets,
                    config.droplet_min_density,
                    config.droplet_max_density,
                    config.droplet_behavior,
                    pt.use_vorticity,
                    dt_sub,
                    &g.d_int_slots.data()[0],
                    &g.d_int_slots.data()[1],
                    emit_ctrl_ptr,
                    &g.d_frame_ctrl.data()->has_dead,
                    d_dt_sub);
          }
          if (emit_ctrl_ptr != nullptr) {
            k_g2p_and_attributes<decltype(tag_apic)::value,
                                 decltype(tag_bspline)::value,
                                 decltype(tag_extras)::value>
                <<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                    g.topo,
                    pt.view_with_limit(pt_sub_ub),
                    nullptr,
                    nullptr,
                    nvox,
                    g.vel_u.data(),
                    g.vel_v.data(),
                    g.vel_w.data(),
                    use_apic ? nullptr : g.old_u.data(),
                    use_apic ? nullptr : g.old_v.data(),
                    use_apic ? nullptr : g.old_w.data(),
                    g.valid_u.data(),
                    g.valid_v.data(),
                    g.valid_w.data(),
                    config.detect_droplets ? g.scalar_scratch_b.data() : nullptr,
                    pt.use_vorticity ? g.scalar_scratch_a.data() : nullptr,
                    has_boundaries ? g.phi_velsurface.data() : nullptr,
                    has_boundaries ? g.phi_guidingsurface.data() : nullptr,
                    has_boundaries ? g.boundary_vel.data() : nullptr,
                    alpha_pic,
                    config.detect_droplets,
                    config.droplet_min_density,
                    config.droplet_max_density,
                    config.droplet_behavior,
                    pt.use_vorticity,
                    dt_sub,
                    &g.d_int_slots.data()[0],
                    &g.d_int_slots.data()[1],
                    emit_ctrl_ptr,
                    &g.d_frame_ctrl.data()->has_dead,
                    d_dt_sub,
                    config.particle_cfl,
                    config.boundary_padding,
                    config.kill_outside_domain);
          }
        };
        auto dispatch_g2p = [&](auto tag_extras, auto tag_fuse) {
          if (use_apic) {
            if (use_bspline) {
              launch_g2p(std::true_type{}, std::true_type{}, tag_extras, tag_fuse);
            }
            else {
              launch_g2p(std::true_type{}, std::false_type{}, tag_extras, tag_fuse);
            }
          }
          else {
            if (use_bspline) {
              launch_g2p(std::false_type{}, std::true_type{}, tag_extras, tag_fuse);
            }
            else {
              launch_g2p(std::false_type{}, std::false_type{}, tag_extras, tag_fuse);
            }
          }
        };
        if (g2p_has_extras) {
          dispatch_g2p(std::true_type{}, std::false_type{});
        }
        else if (can_fuse_g2p_advect) {
          dispatch_g2p(std::false_type{}, std::true_type{});
        }
        else {
          dispatch_g2p(std::false_type{}, std::false_type{});
        }
        if (g.detail != nullptr && config.detect_droplets) {
          g.detail->g2p_drop_ms += elapsed_ms_detail(t_g2p0, stream);
        }
        if (r_stats != nullptr && config.detect_droplets) {
          if (caps.supported) {
            k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                             g.d_int_slots.data(),
                                                             g.d_double_slots.data(),
                                                             g.d_float_slots.data(),
                                                             6,
                                                             g.d_stats_accum.data());
          }
          else {
            int32_t d_local[2] = {};
            int32_t *d_counts =
                (g.pinned_scalars != nullptr) ? g.pinned_scalars->int_slots : d_local;
            cudaMemcpyAsync(
                d_counts, g.d_int_slots.data(), 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            r_stats->droplet_count = d_counts[0];
            r_stats->particles_killed_droplet += d_counts[1];
          }
        }
      }
      if (r_stats != nullptr) {
        r_stats->g2p_ms += elapsed_ms_sync(t_g2p0, stream);
      }

      /* Device-side CFL surge safety guard on post-G2P speeds BEFORE advection. */
      if (use_dev_adaptive) {
        const float cfl_dx = fmaxf(config.cfl_number, 0.05f) * config.dx;
        const float cfl_speed_limit = cfl_dx / std::max(1.0e-7f, dt_sub);
        const float min_dt_speed_thresh = cfl_dx / std::max(1.0e-7f, min_dt_sub);
        const bool has_st_clamp = (config.surface_tension > 0.0f) && (st_cap_dt < min_dt_sub);
        cudaMemsetAsync(&g.d_frame_ctrl.data()->sub_max_speed, 0, sizeof(float), stream);
        if (pt_sub_ub > 0) {
          k_reduce_max_particle_speed<<<std::min(grid_blocks(pt_sub_ub), 1024), 256, 0, stream>>>(
              pt.vel.data(),
              pt.alive.data(),
              pt_sub_ub,
              &g.d_frame_ctrl.data()->pt_count,
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        if (config.enable_narrow_band && has_prev_nb_vel && nt > 0) {
          k_reduce_max_grid_speed<<<std::min(grid_blocks(nvox), 1024), 256, 0, stream>>>(
              nvox,
              g.vel_u.data(),
              g.vel_v.data(),
              g.vel_w.data(),
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        k_check_cfl_substep<<<1, 1, 0, stream>>>(g.d_frame_ctrl.data(),
                                                 collider_max_speed,
                                                 cfl_speed_limit * 1.5f,
                                                 min_dt_speed_thresh,
                                                 has_st_clamp,
                                                 N_sub_est,
                                                 max_sub,
                                                 false,
                                                 cfl_dx * 1.5f);
      }

      const auto t_adv0 = Clock::now();
      if (!can_fuse_g2p_advect && pt_sub_ub > 0) {
        cudaMemsetAsync(g.d_int_slots.data(), 0, 3 * sizeof(int32_t), stream);
        const bool use_vdb_col_adv = in_vdb.has_solid_vdb && !(mesh_col.enabled && mesh_col.animated);
        const int32_t *adv_order = g.p_idx_out.data();
        const int32_t *adv_keys = g.p_keys_out.data();
        const DeviceFrameControlBlock *emit_ctrl_adv =
            (has_reseed_or_source && !config.detect_droplets) ? g.d_frame_ctrl.data() : nullptr;
        const bool pass_impact_wrench =
            (want_gpu_wrenches && has_any_solid && mesh_col.has_tri_collider_id);
        const float inv_tot_dt_arg =
            pass_impact_wrench ? (1.0f / fmaxf(total_dt, 1.0e-4f)) : 0.0f;
        auto launch_adv = [&](auto tag_mesh, auto tag_extras) {
          k_advect_particles_rk3_collide<decltype(tag_mesh)::value, decltype(tag_extras)::value>
              <<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                  g.topo,
                  pt.view_with_limit(pt_sub_ub),
                  adv_order,
                  adv_keys,
                  nvox,
                  g.vel_u.data(),
                  g.vel_v.data(),
                  g.vel_w.data(),
                  has_any_solid ? g.phi_solid.data() : nullptr,
                  has_any_solid ? g.solid_vel_cell.data() : nullptr,
                  config.implicit_box_domain ? nullptr : g.phi_domain.data(),
                  (has_boundaries && in_vdb.has_sink) ? g.phi_sink.data() : nullptr,
                  mesh_col.view(),
                  config.particle_cfl,
                  config.particle_collision_mode,
                  use_vdb_col_adv,
                  mesh_col.default_friction,
                  mesh_col.default_bounce,
                  mesh_col.default_stick,
                  mesh_col.default_kill,
                  config.boundary_padding,
                  config.kill_outside_domain,
                  to_f3(config.gravity),
                  config.enable_slip ? fclamp(config.slip_scale, 0.0f, 1.0f) : 0.0f,
                  has_viscosity,
                  dt_sub,
                  &g.d_int_slots.data()[0],
                  &g.d_int_slots.data()[1],
                  &g.d_int_slots.data()[2],
                  emit_ctrl_adv,
                  &g.d_frame_ctrl.data()->has_dead,
                  d_dt_sub,
                  pass_impact_wrench ? g.d_wrench_accum.data() : nullptr,
                  pass_impact_wrench ? g.d_collider_coms.data() : nullptr,
                  pass_impact_wrench ? num_coupling_bodies : 0,
                  pass_impact_wrench ? particle_mass : 0.0f,
                  inv_tot_dt_arg,
                  pass_impact_wrench ? g.solid_collider_id.data() : nullptr,
                  pass_impact_wrench ? g.phi_surface.data() : nullptr);
          if (emit_ctrl_adv != nullptr) {
            k_advect_particles_rk3_collide<decltype(tag_mesh)::value, decltype(tag_extras)::value>
                <<<grid_blocks(pt_sub_ub), 256, 0, stream>>>(
                    g.topo,
                    pt.view_with_limit(pt_sub_ub),
                    nullptr,
                    nullptr,
                    nvox,
                    g.vel_u.data(),
                    g.vel_v.data(),
                    g.vel_w.data(),
                    has_any_solid ? g.phi_solid.data() : nullptr,
                    has_any_solid ? g.solid_vel_cell.data() : nullptr,
                    config.implicit_box_domain ? nullptr : g.phi_domain.data(),
                    (has_boundaries && in_vdb.has_sink) ? g.phi_sink.data() : nullptr,
                    mesh_col.view(),
                    config.particle_cfl,
                    config.particle_collision_mode,
                    use_vdb_col_adv,
                    mesh_col.default_friction,
                    mesh_col.default_bounce,
                    mesh_col.default_stick,
                    mesh_col.default_kill,
                    config.boundary_padding,
                    config.kill_outside_domain,
                    to_f3(config.gravity),
                    config.enable_slip ? fclamp(config.slip_scale, 0.0f, 1.0f) : 0.0f,
                    has_viscosity,
                    dt_sub,
                    &g.d_int_slots.data()[0],
                    &g.d_int_slots.data()[1],
                    &g.d_int_slots.data()[2],
                    emit_ctrl_adv,
                    &g.d_frame_ctrl.data()->has_dead,
                    d_dt_sub,
                    pass_impact_wrench ? g.d_wrench_accum.data() : nullptr,
                    pass_impact_wrench ? g.d_collider_coms.data() : nullptr,
                    pass_impact_wrench ? num_coupling_bodies : 0,
                    pass_impact_wrench ? particle_mass : 0.0f,
                    inv_tot_dt_arg,
                    pass_impact_wrench ? g.solid_collider_id.data() : nullptr,
                    pass_impact_wrench ? g.phi_surface.data() : nullptr);
          }
        };
        auto dispatch_adv = [&](auto tag_extras) {
          if (has_mesh_col_adv) {
            launch_adv(std::true_type{}, tag_extras);
          }
          else {
            launch_adv(std::false_type{}, tag_extras);
          }
        };
        if (has_adv_extras) {
          dispatch_adv(std::true_type{});
        }
        else {
          dispatch_adv(std::false_type{});
        }

        if (r_stats != nullptr && !caps.supported) {
          int32_t adv_local[3] = {};
          int32_t *adv_counts =
              (g.pinned_scalars != nullptr) ? g.pinned_scalars->int_slots : adv_local;
          cudaMemcpyAsync(
              adv_counts, g.d_int_slots.data(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
          cudaStreamSynchronize(stream);
          r_stats->collider_particles_projected += adv_counts[0];
          r_stats->particles_killed_domain += adv_counts[1];
          r_stats->particles_killed_sink += adv_counts[2];
        }
        else if (r_stats != nullptr && caps.supported) {
          k_accumulate_pressure_stats<<<1, 1, 0, stream>>>(g.d_pcg_ctrl.data(),
                                                           g.d_int_slots.data(),
                                                           g.d_double_slots.data(),
                                                           g.d_float_slots.data(),
                                                           5,
                                                           g.d_stats_accum.data());
        }
      }
      if (r_stats != nullptr) {
        r_stats->advection_ms += elapsed_ms_sync(t_adv0, stream);
      }

      /* On final substep, record exact post-bounce end speed for next frame's start estimate. */
      if (use_dev_adaptive && (substep == N_sub_est - 1)) {
        cudaMemsetAsync(&g.d_frame_ctrl.data()->sub_max_speed, 0, sizeof(float), stream);
        if (pt_sub_ub > 0) {
          k_reduce_max_particle_speed<<<std::min(grid_blocks(pt_sub_ub), 1024), 256, 0, stream>>>(
              pt.vel.data(),
              pt.alive.data(),
              pt_sub_ub,
              &g.d_frame_ctrl.data()->pt_count,
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        if (config.enable_narrow_band && has_prev_nb_vel && nt > 0) {
          k_reduce_max_grid_speed<<<std::min(grid_blocks(nvox), 1024), 256, 0, stream>>>(
              nvox,
              g.vel_u.data(),
              g.vel_v.data(),
              g.vel_w.data(),
              &g.d_frame_ctrl.data()->sub_max_speed);
        }
        k_check_cfl_substep<<<1, 1, 0, stream>>>(
            g.d_frame_ctrl.data(), collider_max_speed, 0.0f, 0.0f, false, max_sub, max_sub, false);
      }
    }

    /* ---- [Stage 06: Post-Source Narrow-Band & Pressure Eulerian Advection] ---- */
    if (config.enable_narrow_band || config.export_surface_tiles || config.export_velocity_tiles)
    {
      const auto t_gadv0 = Clock::now();
      if (config.warm_start_pressure && config.enable_narrow_band) {
        k_advect_cell_scalar_sl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                g.vel_u.data(),
                                                                g.vel_v.data(),
                                                                g.vel_w.data(),
                                                                g.pressure.data(),
                                                                g.scalar_scratch_a.data(),
                                                                0.0f,
                                                                dt_sub,
                                                                d_dt_sub);
        g.pressure.swap(g.scalar_scratch_a);
      }
      if (config.enable_narrow_band) {
        k_advect_cell_scalar_sl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                g.vel_u.data(),
                                                                g.vel_v.data(),
                                                                g.vel_w.data(),
                                                                g.phi_surface.data(),
                                                                g.phi_scratch.data(),
                                                                sdf_bg,
                                                                dt_sub,
                                                                d_dt_sub);
        g.phi_surface.swap(g.phi_scratch);
        k_clip_and_union_nb_surface<<<grid_blocks(nvox), 256, 0, stream>>>(
            nvox,
            g.phi_solid.data(),
            has_boundaries ? g.phi_source.data() : nullptr,
            has_boundaries ? g.phi_sink.data() : nullptr,
            g.phi_surface.data());
        if (config.implicit_box_domain) {
          k_mirror_closed_wall_phi<<<nt, TILE_VOXELS, 0, stream>>>(g.topo, g.phi_surface.data());
        }
        if (!gpu_fim_reinitialize_sdf(
                g, g.phi_surface, config.narrow_band_width + 3.0f, 6, stream, r_error))
        {
          return false;
        }
        if (config.implicit_box_domain) {
          k_finalize_closed_wall_phi_halo<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo, (config.narrow_band_width + 3.0f) * config.dx, g.phi_surface.data());
        }

        k_advect_mac_vel_sl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                            g.vel_u.data(),
                                                            g.vel_v.data(),
                                                            g.vel_w.data(),
                                                            g.temp_u.data(),
                                                            g.temp_v.data(),
                                                            g.temp_w.data(),
                                                            dt_sub,
                                                            d_dt_sub);
        k_advect_mac_vel_mc_limit<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                  g.vel_u.data(),
                                                                  g.vel_v.data(),
                                                                  g.vel_w.data(),
                                                                  g.temp_u.data(),
                                                                  g.temp_v.data(),
                                                                  g.temp_w.data(),
                                                                  g.old_u.data(),
                                                                  g.old_v.data(),
                                                                  g.old_w.data(),
                                                                  dt_sub,
                                                                  d_dt_sub);
        g.vel_u.swap(g.old_u);
        g.vel_v.swap(g.old_v);
        g.vel_w.swap(g.old_w);
        if (config.implicit_box_domain) {
          k_zero_closed_outer_mac_vel<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo, g.vel_u.data(), g.vel_v.data(), g.vel_w.data());
        }
        has_prev_nb_vel = true;

        for (auto &ps : g.paired_scalars) {
          k_advect_cell_scalar_sl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                  g.vel_u.data(),
                                                                  g.vel_v.data(),
                                                                  g.vel_w.data(),
                                                                  ps.data.data(),
                                                                  ps.temp.data(),
                                                                  0.0f,
                                                                  dt_sub,
                                                                  d_dt_sub);
          k_advect_cell_scalar_mc_bwd_limit<<<nt, TILE_VOXELS, 0, stream>>>(
              g.topo,
              g.vel_u.data(),
              g.vel_v.data(),
              g.vel_w.data(),
              ps.data.data(),
              ps.temp.data(),
              g.scalar_scratch_a.data(),
              0.0f,
              dt_sub,
              d_dt_sub);
          ps.data.swap(g.scalar_scratch_a);
        }
        for (auto &pv : g.paired_vec3s) {
          k_advect_cell_vec3_sl<<<nt, TILE_VOXELS, 0, stream>>>(g.topo,
                                                                g.vel_u.data(),
                                                                g.vel_v.data(),
                                                                g.vel_w.data(),
                                                                pv.data.data(),
                                                                pv.temp.data(),
                                                                dt_sub,
                                                                d_dt_sub);
          pv.data.swap(pv.temp);
        }
      }
      if (r_stats != nullptr) {
        r_stats->grid_advection_ms += elapsed_ms_sync(t_gadv0, stream);
      }
    }

    t_accum += dt_sub;
    substep++;
  }

    if (use_dev_adaptive) {
      k_finalize_adaptive_frame<<<1, 1, 0, stream>>>(
          g.d_frame_ctrl.data(), total_dt, min_dt_sub, N_sub_est, max_sub);
    }
    pt.d_count_ptr = nullptr;
    DeviceFrameStatsAccum h_accum_local{};
    DeviceFrameStatsAccum *h_accum_ptr =
        (g.pinned_scalars != nullptr) ? &g.pinned_scalars->accum : &h_accum_local;
    if (r_stats != nullptr && caps.supported) {
      cudaMemcpyAsync(h_accum_ptr,
                      g.d_stats_accum.data(),
                      sizeof(DeviceFrameStatsAccum),
                      cudaMemcpyDeviceToHost,
                      stream);
    }
    DeviceFrameControlBlock h_ctrl_local{};
    DeviceFrameControlBlock *h_ctrl_ptr =
        (g.pinned_scalars != nullptr) ? &g.pinned_scalars->frame_ctrl : &h_ctrl_local;
    if (!check_cuda(cudaMemcpyAsync(h_ctrl_ptr,
                                    g.d_frame_ctrl.data(),
                                    sizeof(DeviceFrameControlBlock),
                                    cudaMemcpyDeviceToHost,
                                    stream),
                    "frame ctrl readback",
                    r_error) ||
        !check_cuda(cudaStreamSynchronize(stream), "frame ctrl sync", r_error))
    {
      return false;
    }
    const DeviceFrameControlBlock h_ctrl = *h_ctrl_ptr;
    const bool need_cfl_shrink = use_dev_adaptive && (h_ctrl.actual_substeps > 0) &&
                                 (h_ctrl.actual_substeps < N_sub_est);
    const bool need_cfl_grow = use_dev_adaptive && (h_ctrl.cfl_overflow != 0) &&
                               (N_sub_est < max_sub) && !need_cfl_shrink;
    const bool need_cfl_retry = need_cfl_grow || need_cfl_shrink;
    const bool need_retry = (h_ctrl.pt_overflow != 0) || (h_ctrl.tile_overflow != 0) || need_cfl_retry;
    if (std::getenv("GN_FLUID_POOL_LOG")) {
      fprintf(stderr,"[FlipDispatch] frame=%d planned=%d actual=%d retry=%d tiles=%d particles=%d cfl=%d small=%d\n",
              io_particles.sim_frame,N_sub_est,h_ctrl.actual_substeps,int(need_retry),
              h_ctrl.tile_overflow,h_ctrl.pt_overflow,int(need_cfl_retry),
              int(g.topo.num_tiles<4096 && !std::getenv("GN_FLIP_CUB_SCAN")));
    }
    if (need_retry && state->checkpoint.valid && attempt < 4) {
      if (!restore_frame_checkpoint(*state,
                                    config,
                                    has_boundaries,
                                    has_force,
                                    has_viscosity,
                                    has_reseed_or_source,
                                    io_particles,
                                    has_prev_nb_surface,
                                    has_prev_nb_vel,
                                    stream,
                                    r_error))
      {
        r_error = "FLIP CUDA: failed restoring frame checkpoint for overflow retry";
        return false;
      }
      if (h_ctrl.pt_overflow != 0) {
        forced_pt_cap = std::max(forced_pt_cap, h_ctrl.needed_pt_cap);
      }
      if (h_ctrl.tile_overflow != 0) {
        if (!miss_words || replay_misses) tile_lookahead_scale *= 2.0f;
        replay_misses = miss_words > 0;
      }
      if (need_cfl_shrink) {
        forced_substeps = std::clamp(h_ctrl.actual_substeps, min_sub, N_sub_est - 1);
      }
      else if (need_cfl_grow) {
        const int need_n =
            (h_ctrl.needed_substeps > N_sub_est) ? h_ctrl.needed_substeps : (N_sub_est + 1);
        forced_substeps = std::clamp(need_n, N_sub_est + 1, max_sub);
        /* A post-transfer surge may request more ticks even though the old
         * schedule consumed the entire frame. Increasing only the launch
         * budget then repeats the same dt sequence and oscillates between
         * grow and shrink. Tighten the cap only on that retry. Keep the
         * original CFL, per-step speed check, frame duration and limits. */
        if (total_dt - h_ctrl.t_accum <= 1.0e-5f * fmaxf(total_dt, 1.0f) &&
            !std::getenv("GN_FLIP_UNCAPPED_RETRY"))
        {
          retry_dt_cap = fmaxf(min_dt_sub, fminf(retry_dt_cap, total_dt / float(forced_substeps)));
        }
      }
      if (r_stats != nullptr) {
        const bool c_col = r_stats->cache_hit_collider;
        const bool c_pt = r_stats->cache_hit_particles;
        const bool c_gr = r_stats->cache_hit_grid;
        *r_stats = FlipCudaStepStats();
        r_stats->cache_hit_collider = c_col;
        r_stats->cache_hit_particles = c_pt;
        r_stats->cache_hit_grid = c_gr;
      }
      continue;
    }

    if (use_dev_adaptive && h_ctrl.actual_substeps > 0) {
      substep = h_ctrl.actual_substeps;
    }
    pt.count = std::max(0, h_ctrl.pt_count);
    io_particles.next_id = std::max(io_particles.next_id, h_ctrl.next_id);
    if (config.adaptive_substeps && min_sub < max_sub) {
      state->has_prev_end_max_speed = true;
      state->prev_pos_speed_delta = std::clamp(h_ctrl.end_max_speed - v_start, 0.0f, 10.0f);
      state->prev_end_max_speed = h_ctrl.end_max_speed;
    }
    const size_t net_growth = size_t(std::max(0, pt.count - init_pt_count));
    state->prev_frame_spawn_margin = std::max<size_t>(16384u, net_growth * 2u + 8192u);
    if (r_stats != nullptr) {
      r_stats->cfl_clamped = r_stats->cfl_clamped || (h_ctrl.cfl_clamped != 0);
      r_stats->collider_cfl_clamped =
          r_stats->collider_cfl_clamped || (h_ctrl.collider_cfl_clamped != 0);
    }
    deferred_compact_needed = (h_ctrl.has_dead != 0);
    if (r_stats != nullptr && caps.supported) {
      const DeviceFrameStatsAccum &h_accum = *h_accum_ptr;
      r_stats->fluid_cells = h_accum.fluid_cells;
      r_stats->narrow_band_cells = h_accum.narrow_band_cells;
      r_stats->particles_seeded += h_accum.particles_seeded;
      r_stats->particles_culled += h_accum.particles_culled;
      r_stats->particles_killed_sink += h_accum.particles_killed_sink;
      r_stats->particles_killed_domain += h_accum.particles_killed_domain;
      r_stats->particles_killed_droplet += h_accum.particles_killed_droplet;
      r_stats->droplet_count = h_accum.droplet_count;
      r_stats->collider_particles_projected += h_accum.collider_particles_projected;
      r_stats->pressure_iterations += h_accum.pressure_iterations;
      r_stats->pressure_relative_residual = h_accum.pressure_rel_res;
      r_stats->pressure_converged = (h_accum.pressure_converged != 0);
      r_stats->pressure_breakdown = (h_accum.pressure_breakdown != 0);
      r_stats->mean_div_before =
          (h_accum.fluid_cells > 0) ? (h_accum.div_before_sum / double(h_accum.fluid_cells)) : 0.0;
      r_stats->max_div_before = double(h_accum.div_before_max);
      r_stats->mean_div_after =
          (h_accum.fluid_cells > 0) ? (h_accum.div_after_sum / double(h_accum.fluid_cells)) : 0.0;
      r_stats->max_div_after = double(h_accum.div_after_max);
      r_stats->viscosity_iterations += h_accum.viscosity_iterations;
      r_stats->viscosity_relative_residual = h_accum.viscosity_rel_res;
      r_stats->viscosity_converged = (h_accum.viscosity_converged != 0);
      r_stats->viscosity_breakdown = (h_accum.viscosity_breakdown != 0);
    }
    break;
  }
  state->checkpoint.valid = false;

  /* Compact any dead particles once at end-of-frame rather than syncing every substep. */
  if (deferred_compact_needed && pt.count > 0) {
    if (!gpu_compact_alive_particles(g, pt, pt_alt, stream, r_error)) {
      return false;
    }
  }

  /* Create immutable CoW VRAM snapshot + ready event for downstream GPU consumers & rewind.
   * If nothing external references the previous frame's snapshot (e.g. uncached playback),
   * recycle its VRAM into DevicePool first so the new snapshot reuses buffers with 0 cudaMallocs. */
  const bool prev_handle_pinned =
      (state->last_emitted_handle != nullptr && state->last_emitted_handle.use_count() > 1);
  if (state->last_emitted_handle && state->last_emitted_handle.use_count() == 1) {
    state->last_emitted_handle.reset();
  }
  state->has_prev_grid_state = (g.topo.num_tiles > 0);
  state->last_had_nb_surface = has_prev_nb_surface;
  state->last_had_nb_vel = has_prev_nb_vel;
  const auto t_snapshot = Clock::now();
  std::shared_ptr<FlipCudaResidentFluidHandle> out_resident = create_resident_fluid_handle(
      *state,
      config,
      io_particles,
      has_prev_nb_surface,
      has_prev_nb_vel,
      default_radius,
      cur_grid_hash,
      cur_pt_cfg_hash,
      stream,
      r_error,
      prev_handle_pinned);
  if (!out_resident) {
    return false;
  }
  if (g.detail != nullptr) {
    std::fprintf(stderr, "[FLIP SNAPSHOT] f=%d bytes=%zu host_ms=%.3f\n",
                 io_particles.sim_frame, out_resident->vram_bytes, elapsed_ms(t_snapshot));
  }
  state->last_emitted_handle = out_resident;
  if (r_stats != nullptr) {
    r_stats->resident_handle = out_resident;
  }

  /* Download tiny GPU coupling outputs (`N_bodies * 44` bytes wrenches + bounded spray deposits)
   * and export zero-copy GPU `MultiCudaFieldView` pointing directly into `out_resident` VRAM. */
  if (coupling_out != nullptr) {
    bool need_coupling_sync = false;
    if (want_gpu_wrenches) {
      k_finalize_flip_wrenches<<<grid_blocks(num_coupling_bodies), 64, 0, stream>>>(
          g.d_wrench_accum.data(),
          g.d_collider_coms.data(),
          num_coupling_bodies,
          g.d_wrenches_out.data());
      coupling_out->collider_wrenches.resize(size_t(num_coupling_bodies));
      if (!check_cuda(cudaMemcpyAsync(coupling_out->collider_wrenches.data(),
                                      g.d_wrenches_out.data(),
                                      size_t(num_coupling_bodies) *
                                          sizeof(coupling::CouplingBodyWrench),
                                      cudaMemcpyDeviceToHost,
                                      stream),
                      "D2H collider wrenches",
                      r_error))
      {
        return false;
      }
      need_coupling_sync = true;
    }
    int32_t h_spray_count = 0;
    if (want_gpu_spray && pt.count > 0) {
      k_collect_flip_spray_emissions<<<grid_blocks(pt.count), 256, 0, stream>>>(
          g.topo,
          pt.view_with_limit(pt.count),
          g.phi_surface.data(),
          particle_mass,
          6.25f,
          g.d_spray_out.data(),
          g.d_spray_count.data(),
          MAX_GPU_SPRAY);
      cudaMemcpyAsync(
          &h_spray_count, g.d_spray_count.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      need_coupling_sync = true;
    }
    if (need_coupling_sync) {
      if (!check_cuda(cudaStreamSynchronize(stream), "coupling D2H sync", r_error)) {
        return false;
      }
      if (want_gpu_spray && h_spray_count > 0) {
        const int32_t dl_n = std::min(h_spray_count, MAX_GPU_SPRAY);
        coupling_out->pyro_spray_emissions.resize(size_t(dl_n));
        if (!check_cuda(cudaMemcpy(coupling_out->pyro_spray_emissions.data(),
                                   g.d_spray_out.data(),
                                   size_t(dl_n) * sizeof(coupling::CouplingMomentumDeposit),
                                   cudaMemcpyDeviceToHost),
                        "D2H spray emissions",
                        r_error))
        {
          return false;
        }
      }
    }
    if (coupling_in != nullptr && coupling_in->want_field_view && out_resident) {
      flip_cuda_resident_acquire_field_view(*out_resident, coupling_out->field_view);
    }
  }

  /* 5. Async-batched pinned D2H download of active output particles ONLY when host PointCloud needed. */
  const auto t_d2h0 = Clock::now();
  const int out_n = pt.count;
  FlipCudaVec3 *out_pos_ptr = nullptr;
  FlipCudaVec3 *out_vel_ptr = nullptr;
  int64_t *out_id_ptr = nullptr;
  float *out_rad_ptr = nullptr;

  if (config.export_cpu_pointcloud) {
    const bool use_direct_out = (hv.alloc_out_vec3 != nullptr);
    const bool minimal_download =
        config.use_persistent_cache && (config.solver_cache_key != 0ULL) &&
        !config.export_internal_attributes;

    int32_t *out_src_ptr = nullptr;
    float *out_und_ptr = nullptr;
    FlipCudaVec3 *out_ax_ptr = nullptr;
    FlipCudaVec3 *out_ay_ptr = nullptr;
    FlipCudaVec3 *out_az_ptr = nullptr;
    float *out_age_ptr = nullptr;
    float *out_life_ptr = nullptr;
    float *out_vort_ptr = nullptr;
    float *out_visc_ptr = nullptr;
    float *out_dens_ptr = nullptr;
    float *out_div_ptr = nullptr;
    float *out_drop_ptr = nullptr;
    float *out_bal_ptr = nullptr;
    FlipCudaVec3 *out_rest_ptr = nullptr;
    FlipCudaVec3 *out_rest2_ptr = nullptr;

    const bool want_id = config.enable_id;
    const bool want_src = !minimal_download || config.export_source_indices;
    const bool want_rad = !minimal_download || pt.use_droplet || (in_rad != nullptr);
    const bool want_und = !minimal_download;
    const bool want_apic = pt.use_apic && !minimal_download;
    const bool want_age = pt.use_age;
    const bool want_vort = pt.use_vorticity;
    const bool want_visc = pt.use_viscosity && (!minimal_download || config.varying_viscosity);
    const bool want_dens = pt.use_density && (!minimal_download || config.varying_density);
    const bool want_div = pt.use_divergence && !minimal_download;
    const bool want_drop = pt.use_droplet;
    const bool want_bal = pt.use_ballistic && !minimal_download;
    const bool want_rest = pt.use_rest && (!minimal_download || config.enable_rest);
    const bool want_rest2 = want_rest && pt.use_dual_rest;

  if (use_direct_out) {
    void *ctx = hv.output_user_data;
    out_pos_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_POSITION, out_n);
    out_vel_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_VELOCITY, out_n);
    out_id_ptr = hv.alloc_out_int64(ctx, FLIP_CUDA_CH_ID, want_id ? out_n : 0);
    out_src_ptr = hv.alloc_out_int32(ctx, FLIP_CUDA_CH_SOURCE_INDEX, want_src ? out_n : 0);
    out_rad_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_RADIUS, want_rad ? out_n : 0);
    out_und_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_UNDERRESOLVED, want_und ? out_n : 0);
    out_ax_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_APIC_CX, want_apic ? out_n : 0);
    out_ay_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_APIC_CY, want_apic ? out_n : 0);
    out_az_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_APIC_CZ, want_apic ? out_n : 0);
    out_age_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_AGE, want_age ? out_n : 0);
    out_life_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_LIFE, want_age ? out_n : 0);
    out_vort_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_VORTICITY, want_vort ? out_n : 0);
    out_visc_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_VISCOSITY, want_visc ? out_n : 0);
    out_dens_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_DENSITY, want_dens ? out_n : 0);
    out_div_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_DIVERGENCE, want_div ? out_n : 0);
    out_drop_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_DROPLET, want_drop ? out_n : 0);
    out_bal_ptr = hv.alloc_out_float(ctx, FLIP_CUDA_CH_BALLISTIC, want_bal ? out_n : 0);
    out_rest_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_REST, want_rest ? out_n : 0);
    out_rest2_ptr = hv.alloc_out_vec3(ctx, FLIP_CUDA_CH_REST2, want_rest2 ? out_n : 0);
  }
  else {
    io_particles.positions.resize(out_n);
    io_particles.velocities.resize(out_n);
    out_pos_ptr = io_particles.positions.data();
    out_vel_ptr = io_particles.velocities.data();
    if (want_id) {
      io_particles.ids.resize(out_n);
      out_id_ptr = io_particles.ids.data();
    }
    else {
      io_particles.ids.clear();
    }
    if (want_src) {
      io_particles.source_indices.resize(out_n);
      out_src_ptr = io_particles.source_indices.data();
    }
    else {
      io_particles.source_indices.clear();
    }
    if (want_rad) {
      io_particles.radii.resize(out_n);
      out_rad_ptr = io_particles.radii.data();
    }
    else {
      io_particles.radii.clear();
    }
    if (want_und) {
      io_particles.underresolved.resize(out_n);
      out_und_ptr = io_particles.underresolved.data();
    }
    else {
      io_particles.underresolved.clear();
    }
    if (want_apic) {
      io_particles.apic_cx.resize(out_n);
      io_particles.apic_cy.resize(out_n);
      io_particles.apic_cz.resize(out_n);
      out_ax_ptr = io_particles.apic_cx.data();
      out_ay_ptr = io_particles.apic_cy.data();
      out_az_ptr = io_particles.apic_cz.data();
    }
    else {
      io_particles.apic_cx.clear();
      io_particles.apic_cy.clear();
      io_particles.apic_cz.clear();
    }
    if (want_age) {
      io_particles.ages.resize(out_n);
      io_particles.lives.resize(out_n);
      out_age_ptr = io_particles.ages.data();
      out_life_ptr = io_particles.lives.data();
    }
    else {
      io_particles.ages.clear();
      io_particles.lives.clear();
    }
    if (want_vort) {
      io_particles.vorticities.resize(out_n);
      out_vort_ptr = io_particles.vorticities.data();
    }
    else {
      io_particles.vorticities.clear();
    }
    if (want_visc) {
      io_particles.viscosities.resize(out_n);
      out_visc_ptr = io_particles.viscosities.data();
    }
    else {
      io_particles.viscosities.clear();
    }
    if (want_dens) {
      io_particles.densities.resize(out_n);
      out_dens_ptr = io_particles.densities.data();
    }
    else {
      io_particles.densities.clear();
    }
    if (want_div) {
      io_particles.divergences.resize(out_n);
      out_div_ptr = io_particles.divergences.data();
    }
    else {
      io_particles.divergences.clear();
    }
    if (want_drop) {
      io_particles.droplets.resize(out_n);
      out_drop_ptr = io_particles.droplets.data();
    }
    else {
      io_particles.droplets.clear();
    }
    if (want_bal) {
      io_particles.ballistics.resize(out_n);
      out_bal_ptr = io_particles.ballistics.data();
    }
    else {
      io_particles.ballistics.clear();
    }
    if (want_rest) {
      io_particles.rest.resize(out_n);
      out_rest_ptr = io_particles.rest.data();
      if (want_rest2) {
        io_particles.rest2.resize(out_n);
        out_rest2_ptr = io_particles.rest2.data();
      }
      else {
        io_particles.rest2.clear();
      }
    }
    else {
      io_particles.rest.clear();
      io_particles.rest2.clear();
    }
  }

  struct CopyJob {
    const void *dev_ptr;
    void *host_dst;
    size_t bytes;
    size_t stage_off;
  };
  std::vector<CopyJob> jobs;
  if (out_n > 0) {
    jobs.reserve(20 + num_pf + num_pv3);
    auto add_job = [&](const void *dev_p, void *dst_p, const size_t elem_sz) {
      if (dev_p != nullptr && dst_p != nullptr) {
        jobs.push_back({dev_p, dst_p, size_t(out_n) * elem_sz, 0});
      }
    };
    add_job(pt.pos.data(), out_pos_ptr, sizeof(FlipCudaVec3));
    add_job(pt.vel.data(), out_vel_ptr, sizeof(FlipCudaVec3));
    if (want_id) add_job(pt.id.data(), out_id_ptr, sizeof(int64_t));
    if (want_src) add_job(pt.source_index.data(), out_src_ptr, sizeof(int32_t));
    if (want_rad) add_job(pt.radius.data(), out_rad_ptr, sizeof(float));
    if (want_und) add_job(pt.underresolved.data(), out_und_ptr, sizeof(float));
    if (want_apic && out_n > 0 &&
        g.d2h_apic_x.ensure(out_n) && g.d2h_apic_y.ensure(out_n) && g.d2h_apic_z.ensure(out_n))
    {
      k_unpack_half3_to_float3<<<grid_blocks(out_n), 256, 0, stream>>>(
          pt.apic_cx.data(), g.d2h_apic_x.data(), out_n);
      k_unpack_half3_to_float3<<<grid_blocks(out_n), 256, 0, stream>>>(
          pt.apic_cy.data(), g.d2h_apic_y.data(), out_n);
      k_unpack_half3_to_float3<<<grid_blocks(out_n), 256, 0, stream>>>(
          pt.apic_cz.data(), g.d2h_apic_z.data(), out_n);
      add_job(g.d2h_apic_x.data(), out_ax_ptr, sizeof(FlipCudaVec3));
      add_job(g.d2h_apic_y.data(), out_ay_ptr, sizeof(FlipCudaVec3));
      add_job(g.d2h_apic_z.data(), out_az_ptr, sizeof(FlipCudaVec3));
    }
    if (want_age) {
      add_job(pt.age.data(), out_age_ptr, sizeof(float));
      add_job(pt.life.data(), out_life_ptr, sizeof(float));
    }
    if (want_vort) add_job(pt.vorticity.data(), out_vort_ptr, sizeof(float));
    if (want_visc) add_job(pt.viscosity.data(), out_visc_ptr, sizeof(float));
    if (want_dens) add_job(pt.density.data(), out_dens_ptr, sizeof(float));
    if (want_div) add_job(pt.divergence.data(), out_div_ptr, sizeof(float));
    if (want_drop) add_job(pt.droplet.data(), out_drop_ptr, sizeof(float));
    if (want_bal) add_job(pt.ballistic.data(), out_bal_ptr, sizeof(float));
    if (want_rest) {
      add_job(pt.rest.data(), out_rest_ptr, sizeof(FlipCudaVec3));
      if (want_rest2) {
        add_job(pt.rest2.data(), out_rest2_ptr, sizeof(FlipCudaVec3));
      }
    }
    for (size_t i = 0; i < num_pf; ++i) {
      io_particles.paired_floats[i].values.resize(out_n);
      add_job(pt.paired_floats[i].data(), io_particles.paired_floats[i].values.data(), sizeof(float));
    }
    for (size_t i = 0; i < num_pv3; ++i) {
      io_particles.paired_vec3s[i].values.resize(out_n);
      add_job(pt.paired_vec3s[i].data(),
              io_particles.paired_vec3s[i].values.data(),
              sizeof(FlipCudaVec3));
    }

    size_t total_stage = 0;
    for (CopyJob &j : jobs) {
      j.stage_off = (total_stage + 63u) & ~size_t(63u);
      total_stage = j.stage_off + j.bytes;
    }
    uint8_t *pinned = state->ensure_pinned(total_stage);
    if (pinned != nullptr) {
      for (const CopyJob &j : jobs) {
        if (!check_cuda(
                cudaMemcpyAsync(pinned + j.stage_off, j.dev_ptr, j.bytes, cudaMemcpyDeviceToHost, stream),
                "pinned D2H particle copy",
                r_error))
        {
          return false;
        }
      }
    }
    else {
      for (const CopyJob &j : jobs) {
        if (!check_cuda(
                cudaMemcpyAsync(j.host_dst, j.dev_ptr, j.bytes, cudaMemcpyDeviceToHost, stream),
                "D2H particle copy",
                r_error))
        {
          return false;
        }
      }
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "frame synchronize", r_error)) {
      return false;
    }
    if (pinned != nullptr) {
      if (out_n >= 8192) {
        struct CopySlice {
          uint8_t *dst;
          const uint8_t *src;
          size_t bytes;
        };
        constexpr size_t kSliceBytes = 512u * 1024u;
        std::vector<CopySlice> slices;
        slices.reserve(jobs.size() * 4);
        for (const CopyJob &j : jobs) {
          uint8_t *dst_base = static_cast<uint8_t *>(j.host_dst);
          const uint8_t *src_base = pinned + j.stage_off;
          for (size_t off = 0; off < j.bytes; off += kSliceBytes) {
            const size_t chunk = std::min(kSliceBytes, j.bytes - off);
            slices.push_back({dst_base + off, src_base + off, chunk});
          }
        }
        PersistentHostWorkers::get().run_parallel(int(slices.size()), [&](const int si) {
          const CopySlice &s = slices[size_t(si)];
          std::memcpy(s.dst, s.src, s.bytes);
        });
      }
      else {
        for (const CopyJob &j : jobs) {
          std::memcpy(j.host_dst, pinned + j.stage_off, j.bytes);
        }
      }
    }
  }
  else {
    for (auto &c : io_particles.paired_floats) c.values.clear();
    for (auto &c : io_particles.paired_vec3s) c.values.clear();
    if (!check_cuda(cudaStreamSynchronize(stream), "frame synchronize empty", r_error)) {
      return false;
    }
  }
  }
  else {
    for (auto &c : io_particles.paired_floats) c.values.clear();
    for (auto &c : io_particles.paired_vec3s) c.values.clear();
  }

  io_particles.initialized = true;
  if (g.detail != nullptr) {
    g.detail->d2h_ms += elapsed_ms(t_d2h0);
  }

  /* 6. Download frame-end sparse VDB tiles ONLY when explicitly demanded on host. */
  if (r_output_tiles != nullptr && g.topo.num_tiles > 0) {
    const int nt = g.topo.num_tiles;
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const bool want_surf = config.export_surface_tiles;
    const bool want_vel = config.export_velocity_tiles;
    const bool want_press = config.export_pressure_tiles;
    const bool want_paired = config.enable_narrow_band && (want_surf || want_vel);

    if (want_surf || want_vel || want_press ||
        (want_paired && (!g.paired_scalars.empty() || !g.paired_vec3s.empty())))
    {
      r_output_tiles->tile_coords.resize(nt);
      if (!g.tile_coords.download(
              reinterpret_cast<int3 *>(r_output_tiles->tile_coords.data()), nt, stream))
      {
        r_error = "FLIP CUDA: failed downloading output tile coords";
        return false;
      }
      if (want_surf) {
        r_output_tiles->phi_surface.resize(nvox);
        if (!g.phi_surface.download(r_output_tiles->phi_surface.data(), nvox, stream)) return false;
      }
      if (want_vel) {
        r_output_tiles->vel_u.resize(nvox);
        r_output_tiles->vel_v.resize(nvox);
        r_output_tiles->vel_w.resize(nvox);
        if (!g.vel_u.download(r_output_tiles->vel_u.data(), nvox, stream) ||
            !g.vel_v.download(r_output_tiles->vel_v.data(), nvox, stream) ||
            !g.vel_w.download(r_output_tiles->vel_w.data(), nvox, stream))
        {
          return false;
        }
      }
      if (want_press) {
        r_output_tiles->pressure.resize(nvox);
        if (!g.pressure.download(r_output_tiles->pressure.data(), nvox, stream)) return false;
      }
      if (want_paired) {
        r_output_tiles->paired_scalar_tiles.resize(g.paired_scalars.size());
        for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
          r_output_tiles->paired_scalar_tiles[i].name = g.paired_scalars[i].name;
          r_output_tiles->paired_scalar_tiles[i].values.resize(nvox);
          if (!g.paired_scalars[i].data.download(
                  r_output_tiles->paired_scalar_tiles[i].values.data(), nvox, stream))
          {
            return false;
          }
        }
        r_output_tiles->paired_vec3_tiles.resize(g.paired_vec3s.size());
        for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
          r_output_tiles->paired_vec3_tiles[i].name = g.paired_vec3s[i].name;
          r_output_tiles->paired_vec3_tiles[i].values.resize(nvox);
          if (!g.paired_vec3s[i].data.download(
                  reinterpret_cast<float3 *>(r_output_tiles->paired_vec3_tiles[i].values.data()),
                  nvox,
                  stream))
          {
            return false;
          }
        }
      }
      if (!check_cuda(cudaStreamSynchronize(stream), "output VDB download sync", r_error)) {
        return false;
      }
    }
  }

  /* Record exact post-step VRAM persistence tokens for next frame. */
  if (config.use_persistent_cache && config.solver_cache_key != 0ULL) {
    const auto t_sig0 = Clock::now();
    state->last_sim_frame = config.sim_frame;
    state->last_grid_hash = cur_grid_hash;
    state->last_pt_cfg_hash = cur_pt_cfg_hash;
    state->last_out_particle_count = int64_t(out_n);
    if (config.export_cpu_pointcloud) {
      state->last_out_particle_sig =
          compute_particle_signature(out_n, out_pos_ptr, out_vel_ptr, out_id_ptr);
      if (out_rad_ptr != nullptr && out_n > 0) {
        float out_rad_max = default_radius;
        state->last_in_rad_sig = compute_float_signature_and_max(out_n, out_rad_ptr, &out_rad_max);
        state->max_particle_radius = std::max(default_radius, out_rad_max);
      }
      else {
        state->last_in_rad_sig = 0ULL;
      }
    }
    else {
      state->last_out_particle_sig = 0ULL;
      if (!state->has_custom_in_rad && !pt.use_droplet) {
        state->last_in_rad_sig = 0ULL;
      }
    }
    state->last_out_next_id = io_particles.next_id;
    state->has_prev_grid_state = (g.topo.num_tiles > 0);
    state->last_had_nb_surface = has_prev_nb_surface;
    state->last_had_nb_vel = has_prev_nb_vel;
    if (g.detail != nullptr) {
      g.detail->out_sig_ms += elapsed_ms(t_sig0);
    }
  }

  if (r_stats != nullptr) {
    r_stats->internal_substeps = substep;
    r_stats->gpu_total_ms = elapsed_ms(t_total0);
  }
  if (g.detail != nullptr) {
    std::fprintf(
        stderr,
        "[FLIP DETAIL] f=%d sub=%d nt=%d bin_sort=%.2f bin_ch=%.2f col=%.2f "
        "p2g_sc=%.2f(n=%d) p2g_norm=%.2f p2g_ex=%.2f cut=%.2f stick=%.2f "
        "p_wall=%.2f(wp=%d,trig=%d) drop=%.2f d2h=%.2f sig=%.2f\n",
        io_particles.sim_frame,
        substep,
        g.topo.num_tiles,
        detail.bin_sort_ms,
        detail.bin_chunks_ms,
        detail.col_ms,
        detail.p2g_scatter_ms,
        detail.p2g_scatter_launches,
        detail.p2g_norm_ms,
        detail.p2g_extrap_ms,
        detail.cutcell_ms,
        detail.stick_ms,
        detail.pres_wall_ms,
        detail.pres_wpasses,
        detail.pres_wall_triggers,
        detail.g2p_drop_ms,
        detail.d2h_ms,
        detail.out_sig_ms);
    g.detail = nullptr;
  }
  return true;
}

bool flip_surface_cuda_build_sdf(const FlipSurfaceCudaParams &params,
                                 const FlipCudaVec3 *positions,
                                 const float *radii,
                                 const size_t particle_count,
                                 FlipSurfaceCudaOutput &r_output,
                                 std::string &r_error)
{
  r_output.tile_coords.clear();
  r_output.interior_tile_coords.clear();
  r_output.phi_tiles.clear();
  r_output.active_masks.clear();
  r_output.gpu_ms = 0.0;

  if (!flip_solver_cuda_is_available() || particle_count == 0 || positions == nullptr) {
    return (particle_count == 0);
  }
  if (particle_count > size_t(INT_MAX / 4)) {
    r_error = "FLIP Surface CUDA: particle count exceeds 32-bit kernel index limit";
    return false;
  }

  const auto t0 = Clock::now();
  PersistentSurfaceCache &sc = get_surface_cache();
  std::lock_guard<std::mutex> lock(sc.mutex);
  sc.ensure_stream();
  const cudaStream_t stream = sc.stream;

  const int count = int(particle_count);
  const float dx = std::max(1.0e-5f, params.dx);
  const float inv_dx = 1.0f / dx;
  const float hb_world = std::max(params.half_band_world, 2.0f * dx);

  if (!sc.d_pos.upload(reinterpret_cast<const float3 *>(positions), count, stream)) {
    r_error = "FLIP Surface CUDA: failed uploading particle positions";
    return false;
  }

  float max_r = std::max(params.particle_radius, dx);
  const bool have_rad_array = (params.use_pscale && radii != nullptr);
  if (have_rad_array) {
    if (!sc.d_rad.upload(radii, count, stream) || !sc.d_max_r.zero(1, stream)) {
      r_error = "FLIP Surface CUDA: failed uploading particle radii";
      return false;
    }
    k_reduce_max_float<<<std::min(grid_blocks(count), 1024), 256, 0, stream>>>(
        count, sc.d_rad.data(), sc.d_max_r.data());
    float host_max_r = max_r;
    if (!check_cuda(cudaMemcpyAsync(&host_max_r, sc.d_max_r.data(),
                                    sizeof(float), cudaMemcpyDeviceToHost,
                                    stream),
                    "cudaMemcpyAsync", r_error)) {
      return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                    r_error)) {
      return false;
    }
    max_r = std::max(max_r, host_max_r);
  }

  const float R = std::max(params.influence_radius_world, dx);
  const float r_query =
      (params.method == 1) ? std::max(R, max_r + hb_world) : (max_r + hb_world);
  const float bin_size = std::max(dx * 2.0f, r_query * 0.5f);
  const float inv_bin_size = 1.0f / bin_size;
  const int bin_search_rad = std::clamp(int(std::ceil(r_query * inv_bin_size)), 1, 3);

  /* 1. Spatial bin sort & RLE for cache-coherent neighborhood queries. */
  if (!sc.d_keys_in.ensure(count) || !sc.d_keys_out.ensure(count) ||
      !sc.d_idx_in.ensure(count) || !sc.d_idx_out.ensure(count) ||
      !sc.d_sorted_pos.ensure(count) || !sc.d_sorted_rad.ensure(count) ||
      !sc.d_unique_bins.ensure(count) || !sc.d_bin_counts.ensure(count) ||
      !sc.d_bin_starts.ensure(count) || !sc.d_num_bins.ensure(1))
  {
    r_error = "FLIP Surface CUDA: OOM allocating spatial sort buffers";
    return false;
  }

  k_surface_compute_bin_keys<<<grid_blocks(count), 256, 0, stream>>>(
      sc.d_pos.data(), count, inv_bin_size, sc.d_keys_in.data(), sc.d_idx_in.data());

  size_t temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                      nullptr, temp_bytes, sc.d_keys_in.data(),
                      sc.d_keys_out.data(), sc.d_idx_in.data(),
                      sc.d_idx_out.data(), count, 0, sizeof(uint64_t) * 8,
                      stream),
                  "cub::DeviceRadixSort::SortPairs", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM cub sort temp";
    return false;
  }
  if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_keys_in.data(),
                      sc.d_keys_out.data(), sc.d_idx_in.data(),
                      sc.d_idx_out.data(), count, 0, sizeof(uint64_t) * 8,
                      stream),
                  "cub::DeviceRadixSort::SortPairs", r_error)) {
    return false;
  }

  k_surface_gather_sorted_particles<<<grid_blocks(count), 256, 0, stream>>>(
      sc.d_idx_out.data(),
      sc.d_pos.data(),
      have_rad_array ? sc.d_rad.data() : nullptr,
      params.particle_radius,
      params.min_particle_radius,
      count,
      sc.d_sorted_pos.data(),
      sc.d_sorted_rad.data(),
      nullptr);

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceRunLengthEncode::Encode(
                      nullptr, temp_bytes, sc.d_keys_out.data(),
                      sc.d_unique_bins.data(), sc.d_bin_counts.data(),
                      sc.d_num_bins.data(), count, stream),
                  "cub::DeviceRunLengthEncode::Encode", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM cub RLE temp";
    return false;
  }
  if (!check_cuda(cub::DeviceRunLengthEncode::Encode(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_keys_out.data(),
                      sc.d_unique_bins.data(), sc.d_bin_counts.data(),
                      sc.d_num_bins.data(), count, stream),
                  "cub::DeviceRunLengthEncode::Encode", r_error)) {
    return false;
  }

  int32_t num_bins = 0;
  if (!check_cuda(cudaMemcpyAsync(&num_bins, sc.d_num_bins.data(),
                                  sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }
  if (num_bins <= 0) {
    return true;
  }

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      nullptr, temp_bytes, sc.d_bin_counts.data(),
                      sc.d_bin_starts.data(), num_bins, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM cub scan temp";
    return false;
  }
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_bin_counts.data(),
                      sc.d_bin_starts.data(), num_bins, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }

  const uint32_t bin_hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(num_bins) * 4u));
  if (!sc.d_bin_hash_keys.ensure(bin_hcap) || !sc.d_bin_hash_ids.ensure(bin_hcap)) {
    r_error = "FLIP Surface CUDA: OOM bin hash";
    return false;
  }
  k_fill_empty_hash<<<grid_blocks(int(bin_hcap)), 256, 0, stream>>>(
      sc.d_bin_hash_keys.data(), sc.d_bin_hash_ids.data(), bin_hcap);
  k_surface_fill_bin_hash<<<grid_blocks(num_bins), 256, 0, stream>>>(sc.d_unique_bins.data(),
                                                                    num_bins,
                                                                    sc.d_bin_hash_keys.data(),
                                                                    sc.d_bin_hash_ids.data(),
                                                                    bin_hcap - 1u);

  /* 2. Seed and dilate sparse 8x8x8 OpenVDB leaf tile coordinates around all particles. */
  const uint32_t tile_est = std::min<uint32_t>(
      std::max<uint32_t>(4096u, uint32_t(count) / 2u + uint32_t(num_bins) * 16u), 1u << 19);
  const uint32_t build_cap = next_pow2_u32(std::min<uint32_t>(tile_est * 8u, 1u << 21));
  const uint32_t build_mask = build_cap - 1u;

  if (!sc.d_tile_hash_a.ensure(build_cap) || !sc.d_tile_hash_b.ensure(build_cap) ||
      !sc.d_valid_flags.ensure(build_cap) || !sc.d_compact_keys.ensure(build_cap) ||
      !sc.d_sorted_keys.ensure(build_cap) || !sc.d_num_tiles.ensure(1))
  {
    r_error = "FLIP Surface CUDA: OOM tile hash buffers";
    return false;
  }
  if (!check_cuda(cudaMemsetAsync(sc.d_tile_hash_b.data(), 0xFF,
                                  build_cap * sizeof(uint64_t), stream),
                  "cudaMemsetAsync", r_error)) {
    return false;
  }
  k_surface_seed_particle_aabb_tiles<<<grid_blocks(count), 256, 0, stream>>>(
      sc.d_sorted_pos.data(), count, inv_dx, r_query + 2.0f * dx, sc.d_tile_hash_b.data(), build_mask);
  k_mark_valid_hash_slots<<<grid_blocks(int(build_cap)), 256, 0, stream>>>(
      sc.d_tile_hash_b.data(), sc.d_valid_flags.data(), build_cap);
  if (!check_cuda(cudaGetLastError(), "tile activation kernels", r_error)) {
    return false;
  }

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceSelect::Flagged(
                      nullptr, temp_bytes, sc.d_tile_hash_b.data(),
                      sc.d_valid_flags.data(), sc.d_compact_keys.data(),
                      sc.d_num_tiles.data(), int(build_cap), stream),
                  "cub::DeviceSelect::Flagged", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM tile select temp";
    return false;
  }
  if (!check_cuda(cub::DeviceSelect::Flagged(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_tile_hash_b.data(),
                      sc.d_valid_flags.data(), sc.d_compact_keys.data(),
                      sc.d_num_tiles.data(), int(build_cap), stream),
                  "cub::DeviceSelect::Flagged", r_error)) {
    return false;
  }
  int32_t nt = 0;
  if (!check_cuda(cudaMemcpyAsync(&nt, sc.d_num_tiles.data(), sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }
  if (nt <= 0) {
    return true;
  }

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes,
                                                 sc.d_compact_keys.data(),
                                                 sc.d_sorted_keys.data(), nt, 0,
                                                 sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM tile sort temp";
    return false;
  }
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(
                      sc.d_cub_temp.data(), temp_bytes,
                      sc.d_compact_keys.data(), sc.d_sorted_keys.data(), nt, 0,
                      sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }

  const size_t nvox = size_t(nt) * TILE_VOXELS;
  if (!sc.d_tile_coords.ensure(nt) || !sc.d_phi_tiles.ensure(nvox) ||
      !sc.d_active_masks.ensure(size_t(nt) * 8) || !sc.d_tile_class.ensure(nt) ||
      !sc.d_active_flags.ensure(nt) || !sc.d_active_off.ensure(nt) ||
      !sc.d_int_flags.ensure(nt) || !sc.d_int_off.ensure(nt) || !sc.d_pair_out.ensure(2) ||
      !sc.d_out_active_coords.ensure(nt) || !sc.d_out_active_phi.ensure(nvox) ||
      !sc.d_out_active_masks.ensure(size_t(nt) * 8) || !sc.d_out_interior_coords.ensure(nt))
  {
    r_error = "FLIP Surface CUDA: OOM allocating SDF tile output buffers";
    return false;
  }

  k_unpack_sorted_tile_coords<<<grid_blocks(nt), 256, 0, stream>>>(
      sc.d_sorted_keys.data(), nt, sc.d_tile_coords.data());

  /* 3. Evaluate SDF directly in OpenVDB leaf voxel order & classify surface vs interior tiles. */
  k_surface_eval_sdf_tiles<<<nt, TILE_VOXELS, 0, stream>>>(sc.d_tile_coords.data(),
                                                           nt,
                                                           dx,
                                                           params.method,
                                                           R,
                                                           params.zb_r_scale,
                                                           hb_world,
                                                           bin_size,
                                                           inv_bin_size,
                                                           bin_search_rad,
                                                           r_query,
                                                           sc.d_sorted_pos.data(),
                                                           sc.d_sorted_rad.data(),
                                                           sc.d_bin_hash_keys.data(),
                                                           sc.d_bin_hash_ids.data(),
                                                           bin_hcap - 1u,
                                                           sc.d_bin_starts.data(),
                                                           sc.d_bin_counts.data(),
                                                           sc.d_phi_tiles.data(),
                                                           sc.d_active_masks.data(),
                                                           sc.d_tile_class.data());

  /* 4. Compact active surface leaves & deep interior constant tiles before downloading. */
  k_surface_mark_class_flags<<<grid_blocks(nt), 256, 0, stream>>>(
      sc.d_tile_class.data(), nt, sc.d_active_flags.data(), sc.d_int_flags.data());

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      nullptr, temp_bytes, sc.d_active_flags.data(),
                      sc.d_active_off.data(), nt, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    return false;
  }
  if (!check_cuda(
          cub::DeviceScan::ExclusiveSum(sc.d_cub_temp.data(), temp_bytes,
                                        sc.d_active_flags.data(),
                                        sc.d_active_off.data(), nt, stream),
          "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_int_flags.data(),
                      sc.d_int_off.data(), nt, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }

  k_pack_scan_totals<<<1, 1, 0, stream>>>(sc.d_active_off.data(),
                                          sc.d_active_flags.data(),
                                          nt,
                                          sc.d_int_off.data(),
                                          sc.d_int_flags.data(),
                                          nt,
                                          sc.d_pair_out.data());
  int32_t out_counts[2] = {};
  if (!check_cuda(cudaMemcpyAsync(out_counts, sc.d_pair_out.data(),
                                  sizeof(out_counts), cudaMemcpyDeviceToHost,
                                  stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }

  const int num_active = out_counts[0];
  const int num_interior = out_counts[1];
  if (num_active > 0 || num_interior > 0) {
    k_surface_compact_tiles<<<nt, TILE_VOXELS, 0, stream>>>(sc.d_tile_coords.data(),
                                                            sc.d_phi_tiles.data(),
                                                            sc.d_active_masks.data(),
                                                            sc.d_tile_class.data(),
                                                            sc.d_active_off.data(),
                                                            sc.d_int_off.data(),
                                                            nt,
                                                            sc.d_out_active_coords.data(),
                                                            sc.d_out_active_phi.data(),
                                                            sc.d_out_active_masks.data(),
                                                            sc.d_out_interior_coords.data());
    if (num_active > 0) {
      r_output.tile_coords.resize(num_active);
      r_output.phi_tiles.resize(size_t(num_active) * TILE_VOXELS);
      r_output.active_masks.resize(size_t(num_active) * 8);
      if (!sc.d_out_active_coords.download(
              reinterpret_cast<int3 *>(r_output.tile_coords.data()), num_active, stream) ||
          !sc.d_out_active_phi.download(
              r_output.phi_tiles.data(), size_t(num_active) * TILE_VOXELS, stream) ||
          !sc.d_out_active_masks.download(
              r_output.active_masks.data(), size_t(num_active) * 8, stream))
      {
        r_error = "FLIP Surface CUDA: failed downloading SDF leaf tiles";
        return false;
      }
    }
    if (num_interior > 0) {
      r_output.interior_tile_coords.resize(num_interior);
      if (!sc.d_out_interior_coords.download(
              reinterpret_cast<int3 *>(r_output.interior_tile_coords.data()), num_interior, stream))
      {
        r_error = "FLIP Surface CUDA: failed downloading interior tile coords";
        return false;
      }
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "surface_cuda_build_sdf", r_error)) {
      return false;
    }
  }
  r_output.gpu_ms = elapsed_ms(t0);
  return true;
}

bool flip_surface_cuda_build_mesh(const FlipSurfaceCudaParams &params,
                                  const FlipCudaVec3 *positions,
                                  const float *radii,
                                  const FlipCudaVec3 *in_velocities,
                                  const size_t particle_count,
                                  const FlipCudaMeshColliderIO *subtract_colliders,
                                  const float collider_offset,
                                  const bool clip_bounds,
                                  const FlipCudaVec3 clip_min,
                                  const FlipCudaVec3 clip_max,
                                  const int smooth_iterations,
                                  FlipSurfaceCudaMeshOutput &r_output,
                                  std::string &r_error,
                                  const FlipSurfaceCudaDirectBuffers *direct_buffers,
                                  const FlipSurfaceCudaNbInput *nb_union,
                                  const FlipCudaResidentFluidHandle *resident_fluid)
{
  r_output.vertices.clear();
  r_output.quad_indices.clear();
  r_output.velocities.clear();
  r_output.gpu_ms = 0.0;

  const bool has_nb_host =
      (nb_union != nullptr && nb_union->enabled &&
       (nb_union->num_leaves > 0 || nb_union->num_neg_boxes > 0));
  const bool use_res_pt = (resident_fluid != nullptr && (positions == nullptr || particle_count == 0));
  const bool use_res_nb = (resident_fluid != nullptr && nb_union != nullptr && nb_union->enabled &&
                           !has_nb_host && resident_fluid->meta.has_nb_surface &&
                           resident_fluid->tile_coords.count > 0);
  const bool has_nb = has_nb_host || use_res_nb;
  const int count = use_res_pt ? resident_fluid->count :
                                 ((positions != nullptr) ? int(particle_count) : 0);
  if (!flip_solver_cuda_is_available() || (!has_nb && count <= 0)) {
    return (count == 0 && !has_nb);
  }
  if (!use_res_pt && particle_count > size_t(INT_MAX / 4)) {
    r_error = "FLIP Surface CUDA: particle count exceeds 32-bit kernel index limit";
    return false;
  }

  const auto t0 = Clock::now();
  PersistentSurfaceCache &sc = get_surface_cache();
  std::lock_guard<std::mutex> lock(sc.mutex);
  sc.ensure_stream();
  const cudaStream_t stream = sc.stream;
  ResidentPinGuard res_pin;
  if (resident_fluid != nullptr && !res_pin.pin(resident_fluid, stream, r_error)) {
    return false;
  }
  PinnedSurfaceScalars s_local{};
  PinnedSurfaceScalars *ss = sc.ensure_pinned_scalars();
  if (ss == nullptr) {
    ss = &s_local;
  }

  const float dx = std::max(1.0e-5f, params.dx);
  const float inv_dx = 1.0f / dx;
  const float hb_world = std::max(2.2f * dx, std::fabs(params.iso_offset) + 1.8f * dx);

  const float3 *dev_pos_ptr = nullptr;
  const float *dev_rad_ptr = nullptr;
  const float3 *dev_vel_ptr = nullptr;
  bool have_rad_array = false;
  bool want_vel = false;
  const bool use_direct = (direct_buffers != nullptr && direct_buffers->allocate != nullptr);
  const int extra_f_cnt =
      (use_direct && direct_buffers->extra_float_count > 0 &&
       direct_buffers->extra_floats != nullptr &&
       direct_buffers->allocate_extra_float != nullptr && count > 0) ?
          direct_buffers->extra_float_count :
          0;
  const bool want_extra_f = (extra_f_cnt > 0);
  float max_r = std::max(params.particle_radius, dx);

  const auto parallel_copy_bytes = [](void *dst_p, const void *src_p, const size_t bytes) {
    if (bytes < 65536) {
      std::memcpy(dst_p, src_p, bytes);
      return;
    }
    constexpr int kWorkers = 8;
    uint8_t *dst = static_cast<uint8_t *>(dst_p);
    const uint8_t *src = static_cast<const uint8_t *>(src_p);
    PersistentHostWorkers::get().run_parallel(kWorkers, [&](const int w) {
      const size_t s = (bytes * size_t(w)) / size_t(kWorkers);
      const size_t e = (bytes * size_t(w + 1)) / size_t(kWorkers);
      if (e > s) {
        std::memcpy(dst + s, src + s, e - s);
      }
    });
  };

  const auto t_h2d0 = Clock::now();
  if (use_res_pt) {
    if (count > 0) {
      dev_pos_ptr = resident_fluid->pos.ptr;
      have_rad_array = params.use_pscale && resident_fluid->meta.has_custom_radius &&
                       (resident_fluid->radius.ptr != nullptr);
      dev_rad_ptr = have_rad_array ? resident_fluid->radius.ptr : nullptr;
      want_vel = (params.transfer_velocity || in_velocities != nullptr) &&
                 (resident_fluid->vel.ptr != nullptr);
      dev_vel_ptr = want_vel ? resident_fluid->vel.ptr : nullptr;
      if (want_vel && !sc.d_sorted_vel.ensure(count)) {
        r_error = "FLIP Surface CUDA: OOM allocating velocity buffer";
        return false;
      }
      if (have_rad_array) {
        max_r = std::max(max_r, resident_fluid->meta.max_particle_radius);
      }
    }
  }
  else {
    have_rad_array = (count > 0 && params.use_pscale && radii != nullptr);
    want_vel = (count > 0 && in_velocities != nullptr);
    const size_t bytes_pos_in = size_t(count) * sizeof(float3);
    const size_t bytes_rad_in = have_rad_array ? (size_t(count) * sizeof(float)) : 0;
    const size_t bytes_vel_in = want_vel ? (size_t(count) * sizeof(float3)) : 0;
    const size_t total_h2d = bytes_pos_in + bytes_rad_in + bytes_vel_in;
    uint8_t *pinned_in = (total_h2d > 0) ? sc.ensure_pinned_in(total_h2d) : nullptr;

    if ((count > 0 && !sc.d_pos.ensure(count)) ||
        (have_rad_array && (!sc.d_rad.ensure(count) || !sc.d_max_r.zero(1, stream))) ||
        (want_vel && (!sc.d_sn_verts.ensure(count) || !sc.d_sorted_vel.ensure(count))))
    {
      r_error = "FLIP Surface CUDA: OOM allocating input buffers";
      return false;
    }

    if (count > 0 && pinned_in != nullptr) {
      parallel_copy_bytes(pinned_in, positions, bytes_pos_in);
      if (!check_cuda(
              cudaMemcpyAsync(sc.d_pos.data(), pinned_in, bytes_pos_in, cudaMemcpyHostToDevice, stream),
              "pinned H2D surface pos",
              r_error))
      {
        return false;
      }
      if (have_rad_array) {
        parallel_copy_bytes(pinned_in + bytes_pos_in, radii, bytes_rad_in);
        if (!check_cuda(cudaMemcpyAsync(sc.d_rad.data(),
                                        pinned_in + bytes_pos_in,
                                        bytes_rad_in,
                                        cudaMemcpyHostToDevice,
                                        stream),
                        "pinned H2D surface rad",
                        r_error))
        {
          return false;
        }
      }
      if (want_vel) {
        parallel_copy_bytes(pinned_in + bytes_pos_in + bytes_rad_in, in_velocities, bytes_vel_in);
        if (!check_cuda(cudaMemcpyAsync(sc.d_sn_verts.data(),
                                        pinned_in + bytes_pos_in + bytes_rad_in,
                                        bytes_vel_in,
                                        cudaMemcpyHostToDevice,
                                        stream),
                        "pinned H2D surface vel",
                        r_error))
        {
          return false;
        }
      }
    }
    else if (count > 0) {
      if (!sc.d_pos.upload(reinterpret_cast<const float3 *>(positions), count, stream)) {
        r_error = "FLIP Surface CUDA: failed uploading particle positions";
        return false;
      }
      if (have_rad_array && !sc.d_rad.upload(radii, count, stream)) {
        r_error = "FLIP Surface CUDA: failed uploading particle radii";
        return false;
      }
      if (want_vel && !sc.d_sn_verts.upload(reinterpret_cast<const float3 *>(in_velocities), count, stream)) {
        r_error = "FLIP Surface CUDA: failed uploading particle velocities";
        return false;
      }
    }

    dev_pos_ptr = sc.d_pos.data();
    dev_rad_ptr = have_rad_array ? sc.d_rad.data() : nullptr;
    dev_vel_ptr = want_vel ? sc.d_sn_verts.data() : nullptr;

    if (have_rad_array) {
      k_reduce_max_float<<<std::min(grid_blocks(count), 1024), 256, 0, stream>>>(
          count, sc.d_rad.data(), sc.d_max_r.data());
      if (!check_cuda(cudaMemcpyAsync(&ss->max_r, sc.d_max_r.data(),
                                      sizeof(float), cudaMemcpyDeviceToHost,
                                      stream),
                      "cudaMemcpyAsync", r_error)) {
        return false;
      }
      if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                      r_error)) {
        return false;
      }
      max_r = std::max(max_r, ss->max_r);
    }
  }

  const bool have_col = (subtract_colliders != nullptr && subtract_colliders->enabled &&
                         !subtract_colliders->triangles.empty() &&
                         !subtract_colliders->current_positions.empty());
  const bool allow_interior_skip = (!have_col && !clip_bounds);
  if (have_col) {
    const uint64_t ch = compute_collider_hash(subtract_colliders);
    if (ch != sc.col_hash || !sc.col_state.enabled) {
      if (!sc.col_state.build_and_upload(subtract_colliders, stream, r_error)) {
        sc.col_hash = 0ULL;
        return false;
      }
      sc.col_hash = ch;
    }
  }
  else {
    sc.col_state.enabled = false;
  }

  DeviceNbUnionView nb_view{};
  int nb_est_leaves = 0;
  int nb_est_boxes = 0;
  if (use_res_nb) {
    const int n_leaves = int(resident_fluid->tile_coords.count);
    nb_est_leaves = n_leaves;
    const uint32_t nb_hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(n_leaves) * 4u));
    if (!sc.d_nb_hash_keys.ensure(nb_hcap) || !sc.d_nb_hash_ids.ensure(nb_hcap) ||
        !sc.d_nb_leaf_phi.ensure(size_t(n_leaves) * TILE_VOXELS))
    {
      r_error = "FLIP Surface CUDA: OOM allocating GPU NB transpose buffers";
      return false;
    }
    k_surface_transpose_solver_phi<<<n_leaves, TILE_VOXELS, 0, stream>>>(
        resident_fluid->phi_surface.ptr, n_leaves, sc.d_nb_leaf_phi.data());
    k_fill_empty_hash<<<grid_blocks(int(nb_hcap)), 256, 0, stream>>>(
        sc.d_nb_hash_keys.data(), sc.d_nb_hash_ids.data(), nb_hcap);
    k_surface_fill_nb_hash<<<grid_blocks(n_leaves), 256, 0, stream>>>(resident_fluid->tile_coords.ptr,
                                                                      n_leaves,
                                                                      sc.d_nb_hash_keys.data(),
                                                                      sc.d_nb_hash_ids.data(),
                                                                      nb_hcap - 1u);
    nb_view.enabled = true;
    nb_view.dx_sim = std::max(1.0e-5f, resident_fluid->meta.dx);
    nb_view.inv_dx_sim = 1.0f / nb_view.dx_sim;
    nb_view.nb_bg = std::max(1.0e-5f, resident_fluid->meta.nb_bg);
    nb_view.erosion_offset = nb_union->erosion_offset;
    nb_view.origin = make_float3(resident_fluid->meta.origin.x + 0.5f * nb_view.dx_sim,
                                 resident_fluid->meta.origin.y + 0.5f * nb_view.dx_sim,
                                 resident_fluid->meta.origin.z + 0.5f * nb_view.dx_sim);
    nb_view.same_grid = (std::fabs(dx - nb_view.dx_sim) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.x) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.y) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.z) <= 1.0e-5f * nb_view.dx_sim);
    nb_view.clip_domain = nb_union->clip_domain;
    nb_view.domain_min = to_f3(nb_union->domain_min);
    nb_view.domain_max = to_f3(nb_union->domain_max);
    nb_view.allow_interior_skip = allow_interior_skip;
    nb_view.deep_neg_valid = (-nb_view.nb_bg + nb_view.erosion_offset) <= (-hb_world + 1.0e-5f);
    nb_view.num_leaves = n_leaves;
    nb_view.num_neg_boxes = 0;
    nb_view.leaf_coords = resident_fluid->tile_coords.ptr;
    nb_view.leaf_phi = sc.d_nb_leaf_phi.data();
    nb_view.nb_hash_keys = sc.d_nb_hash_keys.data();
    nb_view.nb_hash_ids = sc.d_nb_hash_ids.data();
    nb_view.nb_hash_mask = nb_hcap - 1u;
    nb_view.neg_boxes = nullptr;
  }
  else if (has_nb_host) {
    const int n_leaves = int(nb_union->num_leaves);
    const int n_boxes = int(nb_union->num_neg_boxes);
    nb_est_leaves = n_leaves;
    nb_est_boxes = n_boxes;
    const uint32_t nb_hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(n_leaves) * 4u));
    if (!sc.d_nb_hash_keys.ensure(nb_hcap) || !sc.d_nb_hash_ids.ensure(nb_hcap) ||
        (n_leaves > 0 && (!sc.d_nb_leaf_coords.upload(
                              reinterpret_cast<const int3 *>(nb_union->leaf_coords), n_leaves, stream) ||
                          !sc.d_nb_leaf_phi.upload(
                              nb_union->leaf_phi, size_t(n_leaves) * TILE_VOXELS, stream))) ||
        (n_boxes > 0 && !sc.d_nb_neg_boxes.upload(
                            reinterpret_cast<const DeviceNbBox *>(nb_union->neg_boxes),
                            n_boxes,
                            stream)))
    {
      r_error = "FLIP Surface CUDA: failed uploading narrow-band surface union grids";
      return false;
    }
    k_fill_empty_hash<<<grid_blocks(int(nb_hcap)), 256, 0, stream>>>(
        sc.d_nb_hash_keys.data(), sc.d_nb_hash_ids.data(), nb_hcap);
    if (n_leaves > 0) {
      k_surface_fill_nb_hash<<<grid_blocks(n_leaves), 256, 0, stream>>>(
          sc.d_nb_leaf_coords.data(), n_leaves, sc.d_nb_hash_keys.data(), sc.d_nb_hash_ids.data(), nb_hcap - 1u);
    }
    nb_view.enabled = true;
    nb_view.dx_sim = std::max(1.0e-5f, nb_union->dx_sim);
    nb_view.inv_dx_sim = 1.0f / nb_view.dx_sim;
    nb_view.nb_bg = std::max(1.0e-5f, nb_union->nb_bg);
    nb_view.erosion_offset = nb_union->erosion_offset;
    nb_view.origin = to_f3(nb_union->origin);
    nb_view.same_grid = (std::fabs(dx - nb_view.dx_sim) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.x) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.y) <= 1.0e-5f * nb_view.dx_sim) &&
                        (std::fabs(nb_view.origin.z) <= 1.0e-5f * nb_view.dx_sim);
    nb_view.clip_domain = nb_union->clip_domain;
    nb_view.domain_min = to_f3(nb_union->domain_min);
    nb_view.domain_max = to_f3(nb_union->domain_max);
    nb_view.allow_interior_skip = allow_interior_skip;
    nb_view.deep_neg_valid = (-nb_view.nb_bg + nb_view.erosion_offset) <= (-hb_world + 1.0e-5f);
    nb_view.num_leaves = n_leaves;
    nb_view.num_neg_boxes = n_boxes;
    nb_view.leaf_coords = (n_leaves > 0) ? sc.d_nb_leaf_coords.data() : nullptr;
    nb_view.leaf_phi = (n_leaves > 0) ? sc.d_nb_leaf_phi.data() : nullptr;
    nb_view.nb_hash_keys = sc.d_nb_hash_keys.data();
    nb_view.nb_hash_ids = sc.d_nb_hash_ids.data();
    nb_view.nb_hash_mask = nb_hcap - 1u;
    nb_view.neg_boxes = (n_boxes > 0) ? sc.d_nb_neg_boxes.data() : nullptr;
  }

  const double ms_surf_h2d = elapsed_ms_detail(t_h2d0, stream);

  const float R = std::max(params.influence_radius_world, dx);
  const float r_query =
      (params.method == 1) ? std::max(R, max_r + hb_world) : (max_r + hb_world);
  const float bin_size = std::max(dx * 2.5f, r_query);
  const float inv_bin_size = 1.0f / bin_size;

  const auto t_sort0 = Clock::now();
  size_t temp_bytes = 0;
  int32_t num_bins = 0;
  uint32_t bin_hcap = 32u;

  if (count > 0) {
    /* 1. Spatial bin sort & RLE for cache-coherent neighborhood queries (bin_search_rad = 1 -> 27 bins). */
    if (!sc.d_keys_in.ensure(count) || !sc.d_keys_out.ensure(count) ||
        !sc.d_idx_in.ensure(count) || !sc.d_idx_out.ensure(count) ||
        !sc.d_sorted_pos_rad.ensure(count) ||
        ((want_vel || want_extra_f) && !sc.d_sorted_pos.ensure(count)) ||
        !sc.d_unique_bins.ensure(count) || !sc.d_bin_counts.ensure(count) ||
        !sc.d_bin_starts.ensure(count) || !sc.d_num_bins.ensure(1))
    {
      r_error = "FLIP Surface CUDA: OOM allocating spatial sort buffers";
      return false;
    }

    k_surface_compute_bin_keys<<<grid_blocks(count), 256, 0, stream>>>(
        dev_pos_ptr, count, inv_bin_size, sc.d_keys_in.data(), sc.d_idx_in.data());

    temp_bytes = 0;
    if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                        nullptr, temp_bytes, sc.d_keys_in.data(),
                        sc.d_keys_out.data(), sc.d_idx_in.data(),
                        sc.d_idx_out.data(), count, 0, sizeof(uint64_t) * 8,
                        stream),
                    "cub::DeviceRadixSort::SortPairs", r_error)) {
      return false;
    }
    if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
      r_error = "FLIP Surface CUDA: OOM cub sort temp";
      return false;
    }
    if (!check_cuda(cub::DeviceRadixSort::SortPairs(
                        sc.d_cub_temp.data(), temp_bytes, sc.d_keys_in.data(),
                        sc.d_keys_out.data(), sc.d_idx_in.data(),
                        sc.d_idx_out.data(), count, 0, sizeof(uint64_t) * 8,
                        stream),
                    "cub::DeviceRadixSort::SortPairs", r_error)) {
      return false;
    }

    k_surface_gather_sorted_particles<<<grid_blocks(count), 256, 0, stream>>>(
        sc.d_idx_out.data(),
        dev_pos_ptr,
        dev_rad_ptr,
        params.particle_radius,
        params.min_particle_radius,
        count,
        (want_vel || want_extra_f) ? sc.d_sorted_pos.data() : nullptr,
        nullptr,
        sc.d_sorted_pos_rad.data());

    if (want_vel) {
      k_surface_gather_sorted_vec3<<<grid_blocks(count), 256, 0, stream>>>(
          sc.d_idx_out.data(), dev_vel_ptr, count, sc.d_sorted_vel.data());
    }

    temp_bytes = 0;
    if (!check_cuda(cub::DeviceRunLengthEncode::Encode(
                        nullptr, temp_bytes, sc.d_keys_out.data(),
                        sc.d_unique_bins.data(), sc.d_bin_counts.data(),
                        sc.d_num_bins.data(), count, stream),
                    "cub::DeviceRunLengthEncode::Encode", r_error)) {
      return false;
    }
    if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
      r_error = "FLIP Surface CUDA: OOM cub RLE temp";
      return false;
    }
    if (!check_cuda(cub::DeviceRunLengthEncode::Encode(
                        sc.d_cub_temp.data(), temp_bytes, sc.d_keys_out.data(),
                        sc.d_unique_bins.data(), sc.d_bin_counts.data(),
                        sc.d_num_bins.data(), count, stream),
                    "cub::DeviceRunLengthEncode::Encode", r_error)) {
      return false;
    }

    if (!check_cuda(cudaMemcpyAsync(&ss->num_bins, sc.d_num_bins.data(),
                                    sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    stream),
                    "cudaMemcpyAsync", r_error)) {
      return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                    r_error)) {
      return false;
    }
    num_bins = ss->num_bins;
    if (num_bins <= 0 && !has_nb) {
      return true;
    }

    if (num_bins > 0) {
      temp_bytes = 0;
      if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                          nullptr, temp_bytes, sc.d_bin_counts.data(),
                          sc.d_bin_starts.data(), num_bins, stream),
                      "cub::DeviceScan::ExclusiveSum", r_error)) {
        return false;
      }
      if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
        r_error = "FLIP Surface CUDA: OOM cub scan temp";
        return false;
      }
      if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                          sc.d_cub_temp.data(), temp_bytes,
                          sc.d_bin_counts.data(), sc.d_bin_starts.data(),
                          num_bins, stream),
                      "cub::DeviceScan::ExclusiveSum", r_error)) {
        return false;
      }

      bin_hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(num_bins) * 4u));
      if (!sc.d_bin_hash_keys.ensure(bin_hcap) || !sc.d_bin_hash_ids.ensure(bin_hcap)) {
        r_error = "FLIP Surface CUDA: OOM bin hash";
        return false;
      }
      k_fill_empty_hash<<<grid_blocks(int(bin_hcap)), 256, 0, stream>>>(
          sc.d_bin_hash_keys.data(), sc.d_bin_hash_ids.data(), bin_hcap);
      k_surface_fill_bin_hash<<<grid_blocks(num_bins), 256, 0, stream>>>(sc.d_unique_bins.data(),
                                                                        num_bins,
                                                                        sc.d_bin_hash_keys.data(),
                                                                        sc.d_bin_hash_ids.data(),
                                                                        bin_hcap - 1u);
    }
  }

  /* 2. Seed and dilate sparse 8x8x8 leaf tiles around particles & NB union shell. */
  const uint32_t nb_est =
      has_nb ? uint32_t(nb_est_leaves * 4u + nb_est_boxes * 16u + 1024u) : 0u;
  const uint32_t tile_est = std::min<uint32_t>(
      std::max<uint32_t>(4096u, uint32_t(count) / 16u + uint32_t(num_bins) / 8u + nb_est), 1u << 18);
  const uint32_t build_cap = next_pow2_u32(std::min<uint32_t>(tile_est * 8u, 1u << 21));
  const uint32_t build_mask = build_cap - 1u;

  if (!sc.d_tile_hash_a.ensure(build_cap) || !sc.d_tile_hash_b.ensure(build_cap) ||
      !sc.d_valid_flags.ensure(build_cap) || !sc.d_compact_keys.ensure(build_cap) ||
      !sc.d_sorted_keys.ensure(build_cap) || !sc.d_num_tiles.ensure(1))
  {
    r_error = "FLIP Surface CUDA: OOM tile hash buffers";
    return false;
  }
  if (!check_cuda(cudaMemsetAsync(sc.d_tile_hash_b.data(), 0xFF,
                                  build_cap * sizeof(uint64_t), stream),
                  "cudaMemsetAsync", r_error)) {
    return false;
  }
  if (count > 0) {
    k_surface_seed_particle_aabb_tiles<<<grid_blocks(count), 256, 0, stream>>>(
        dev_pos_ptr, count, inv_dx, r_query + 1.2f * dx, sc.d_tile_hash_b.data(), build_mask);
  }
  if (has_nb) {
    const float nb_seed_pad =
        std::max(nb_view.dx_sim, dx) + hb_world + std::fabs(nb_view.erosion_offset) + 0.5f * dx;
    if (nb_view.num_leaves > 0) {
      k_surface_seed_nb_leaf_tiles<<<grid_blocks(nb_view.num_leaves), 256, 0, stream>>>(
          nb_view, inv_dx, nb_seed_pad, sc.d_tile_hash_b.data(), build_mask);
    }
    if (nb_view.num_neg_boxes > 0) {
      k_surface_seed_nb_box_tiles<<<nb_view.num_neg_boxes, 256, 0, stream>>>(
          nb_view,
          inv_dx,
          nb_seed_pad,
          sc.col_state.view(),
          collider_offset,
          hb_world,
          clip_bounds,
          to_f3(clip_min),
          to_f3(clip_max),
          sc.d_tile_hash_b.data(),
          build_mask);
    }
  }
  k_mark_valid_hash_slots<<<grid_blocks(int(build_cap)), 256, 0, stream>>>(
      sc.d_tile_hash_b.data(), sc.d_valid_flags.data(), build_cap);
  if (!check_cuda(cudaGetLastError(), "tile activation kernels", r_error)) {
    return false;
  }

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceSelect::Flagged(
                      nullptr, temp_bytes, sc.d_tile_hash_b.data(),
                      sc.d_valid_flags.data(), sc.d_compact_keys.data(),
                      sc.d_num_tiles.data(), int(build_cap), stream),
                  "cub::DeviceSelect::Flagged", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM tile select temp";
    return false;
  }
  if (!check_cuda(cub::DeviceSelect::Flagged(
                      sc.d_cub_temp.data(), temp_bytes, sc.d_tile_hash_b.data(),
                      sc.d_valid_flags.data(), sc.d_compact_keys.data(),
                      sc.d_num_tiles.data(), int(build_cap), stream),
                  "cub::DeviceSelect::Flagged", r_error)) {
    return false;
  }
  if (!check_cuda(cudaMemcpyAsync(&ss->num_tiles, sc.d_num_tiles.data(),
                                  sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }
  const int32_t nt = ss->num_tiles;
  if (nt <= 0) {
    return true;
  }
  const double ms_surf_prep = elapsed_ms_detail(t_sort0, stream);

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes,
                                                 sc.d_compact_keys.data(),
                                                 sc.d_sorted_keys.data(), nt, 0,
                                                 sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM tile sort temp";
    return false;
  }
  if (!check_cuda(cub::DeviceRadixSort::SortKeys(
                      sc.d_cub_temp.data(), temp_bytes,
                      sc.d_compact_keys.data(), sc.d_sorted_keys.data(), nt, 0,
                      sizeof(uint64_t) * 8, stream),
                  "cub::DeviceRadixSort::SortKeys", r_error)) {
    return false;
  }

  const size_t nvox = size_t(nt) * TILE_VOXELS;
  const uint32_t tile_hcap = next_pow2_u32(std::max<uint32_t>(32u, uint32_t(nt) * 4u));
  if (!sc.d_tile_coords.ensure(nt) || !sc.d_phi_tiles.ensure(nvox) ||
      !sc.d_tile_class.ensure(nt) || !sc.d_band_tiles.ensure(nt) ||
      !sc.d_band_count.ensure(1) || !sc.d_tile_hash_a.ensure(tile_hcap) ||
      !sc.d_int_flags.ensure(tile_hcap) || !sc.d_tile_nbrs.ensure(size_t(nt) * NBR_COUNT) ||
      !sc.d_cell_vert_id.ensure(nvox) || !sc.d_edge_quad_off.ensure(nvox) ||
      !sc.d_tile_vert_cnt.ensure(nt) || !sc.d_tile_quad_cnt.ensure(nt) ||
      !sc.d_tile_vert_off.ensure(nt) || !sc.d_tile_quad_off.ensure(nt) ||
      !sc.d_cell_vert_pos.ensure(nvox) || !sc.d_pair_out.ensure(2))
  {
    r_error = "FLIP Surface CUDA: OOM allocating GPU Surface Nets buffers";
    return false;
  }

  k_unpack_sorted_tile_coords<<<grid_blocks(nt), 256, 0, stream>>>(
      sc.d_sorted_keys.data(), nt, sc.d_tile_coords.data());

  /* 3. Preclassify exterior & deep-interior tiles, evaluate SDF band + optional NB union. */
  const auto t_eval0 = Clock::now();
  if (!check_cuda(
          cudaMemsetAsync(sc.d_band_count.data(), 0, sizeof(int32_t), stream),
          "cudaMemsetAsync", r_error)) {
    return false;
  }
  if (count > 0 && num_bins > 0) {
    if (params.method == 1) {
      k_surface_preclassify_tiles<1><<<nt, 64, 0, stream>>>(sc.d_tile_coords.data(),
                                                            nt,
                                                            dx,
                                                            R,
                                                            params.zb_r_scale,
                                                            params.iso_offset,
                                                            hb_world,
                                                            bin_size,
                                                            inv_bin_size,
                                                            r_query,
                                                            allow_interior_skip,
                                                            sc.d_sorted_pos_rad.data(),
                                                            sc.d_bin_hash_keys.data(),
                                                            sc.d_bin_hash_ids.data(),
                                                            bin_hcap - 1u,
                                                            sc.d_bin_starts.data(),
                                                            sc.d_bin_counts.data(),
                                                            sc.d_phi_tiles.data(),
                                                            sc.d_tile_class.data(),
                                                            sc.d_band_tiles.data(),
                                                            sc.d_band_count.data());
      k_surface_eval_sdf_band_tiles<1><<<nt, TILE_VOXELS, 0, stream>>>(sc.d_tile_coords.data(),
                                                                       sc.d_band_tiles.data(),
                                                                       sc.d_band_count.data(),
                                                                       dx,
                                                                       R,
                                                                       params.zb_r_scale,
                                                                       hb_world,
                                                                       bin_size,
                                                                       inv_bin_size,
                                                                       r_query,
                                                                       sc.d_sorted_pos_rad.data(),
                                                                       sc.d_bin_hash_keys.data(),
                                                                       sc.d_bin_hash_ids.data(),
                                                                       bin_hcap - 1u,
                                                                       sc.d_bin_starts.data(),
                                                                       sc.d_bin_counts.data(),
                                                                       sc.d_phi_tiles.data());
    }
    else {
      k_surface_preclassify_tiles<0><<<nt, 64, 0, stream>>>(sc.d_tile_coords.data(),
                                                            nt,
                                                            dx,
                                                            R,
                                                            params.zb_r_scale,
                                                            params.iso_offset,
                                                            hb_world,
                                                            bin_size,
                                                            inv_bin_size,
                                                            r_query,
                                                            allow_interior_skip,
                                                            sc.d_sorted_pos_rad.data(),
                                                            sc.d_bin_hash_keys.data(),
                                                            sc.d_bin_hash_ids.data(),
                                                            bin_hcap - 1u,
                                                            sc.d_bin_starts.data(),
                                                            sc.d_bin_counts.data(),
                                                            sc.d_phi_tiles.data(),
                                                            sc.d_tile_class.data(),
                                                            sc.d_band_tiles.data(),
                                                            sc.d_band_count.data());
      k_surface_eval_sdf_band_tiles<0><<<nt, TILE_VOXELS, 0, stream>>>(sc.d_tile_coords.data(),
                                                                       sc.d_band_tiles.data(),
                                                                       sc.d_band_count.data(),
                                                                       dx,
                                                                       R,
                                                                       params.zb_r_scale,
                                                                       hb_world,
                                                                       bin_size,
                                                                       inv_bin_size,
                                                                       r_query,
                                                                       sc.d_sorted_pos_rad.data(),
                                                                       sc.d_bin_hash_keys.data(),
                                                                       sc.d_bin_hash_ids.data(),
                                                                       bin_hcap - 1u,
                                                                       sc.d_bin_starts.data(),
                                                                       sc.d_bin_counts.data(),
                                                                       sc.d_phi_tiles.data());
    }
  }
  else {
    k_fill_float<<<grid_blocks(int(nvox)), 256, 0, stream>>>(sc.d_phi_tiles.data(), int(nvox), hb_world);
    if (!check_cuda(cudaMemsetAsync(sc.d_tile_class.data(), 0,
                                    size_t(nt) * sizeof(uint8_t), stream),
                    "cudaMemsetAsync", r_error)) {
      return false;
    }
  }
  if (has_nb) {
    k_surface_eval_nb_union<<<nt, TILE_VOXELS, 0, stream>>>(
        sc.d_tile_coords.data(), nt, dx, hb_world, nb_view, sc.d_phi_tiles.data(), sc.d_tile_class.data());
  }
  const double ms_surf_eval = elapsed_ms_detail(t_eval0, stream);
  const auto t_sn0 = Clock::now();

  /* Optional GPU collider subtraction & domain box clip on active tiles. */
  if (have_col || clip_bounds) {
    k_surface_apply_collider_clip<<<nt, TILE_VOXELS, 0, stream>>>(
        sc.d_tile_coords.data(),
        nt,
        dx,
        hb_world,
        sc.col_state.view(),
        collider_offset,
        clip_bounds,
        to_f3(clip_min),
        to_f3(clip_max),
        sc.d_phi_tiles.data());
  }

  /* 4. Build 27-neighbor LUT for fast shared-memory Surface Nets extraction. */
  k_fill_empty_hash<<<grid_blocks(int(tile_hcap)), 256, 0, stream>>>(
      sc.d_tile_hash_a.data(), sc.d_int_flags.data(), tile_hcap);
  k_surface_fill_bin_hash<<<grid_blocks(nt), 256, 0, stream>>>(sc.d_sorted_keys.data(),
                                                              nt,
                                                              sc.d_tile_hash_a.data(),
                                                              sc.d_int_flags.data(),
                                                              tile_hcap - 1u);
  k_surface_build_tile_nbrs<<<grid_blocks(nt * NBR_COUNT), 256, 0, stream>>>(
      sc.d_tile_coords.data(),
      nt,
      sc.d_tile_hash_a.data(),
      sc.d_int_flags.data(),
      tile_hcap - 1u,
      sc.d_tile_nbrs.data(),
      nb_view,
      dx,
      hb_world,
      sc.col_state.view(),
      collider_offset,
      clip_bounds,
      to_f3(clip_min),
      to_f3(clip_max));

  /* 5. Mark & count dual vertices and quads (per-tile SMEM scan + nt-element scan!). */
  k_sn_mark_and_count<<<nt, TILE_VOXELS, 0, stream>>>(sc.d_tile_coords.data(),
                                                      nt,
                                                      sc.d_tile_nbrs.data(),
                                                      sc.d_tile_class.data(),
                                                      sc.d_phi_tiles.data(),
                                                      dx,
                                                      hb_world,
                                                      params.iso_offset,
                                                      sc.d_cell_vert_pos.data(),
                                                      sc.d_cell_vert_id.data(),
                                                      sc.d_edge_quad_off.data(),
                                                      sc.d_tile_vert_cnt.data(),
                                                      sc.d_tile_quad_cnt.data());

  temp_bytes = 0;
  if (!check_cuda(cub::DeviceScan::ExclusiveSum(
                      nullptr, temp_bytes, sc.d_tile_vert_cnt.data(),
                      sc.d_tile_vert_off.data(), nt, stream),
                  "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
    r_error = "FLIP Surface CUDA: OOM cub Surface Nets scan temp";
    return false;
  }
  if (!check_cuda(
          cub::DeviceScan::ExclusiveSum(sc.d_cub_temp.data(), temp_bytes,
                                        sc.d_tile_vert_cnt.data(),
                                        sc.d_tile_vert_off.data(), nt, stream),
          "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }
  if (!check_cuda(
          cub::DeviceScan::ExclusiveSum(sc.d_cub_temp.data(), temp_bytes,
                                        sc.d_tile_quad_cnt.data(),
                                        sc.d_tile_quad_off.data(), nt, stream),
          "cub::DeviceScan::ExclusiveSum", r_error)) {
    return false;
  }

  k_pack_scan_totals<<<1, 1, 0, stream>>>(sc.d_tile_vert_off.data(),
                                          sc.d_tile_vert_cnt.data(),
                                          nt,
                                          sc.d_tile_quad_off.data(),
                                          sc.d_tile_quad_cnt.data(),
                                          nt,
                                          sc.d_pair_out.data());
  if (!check_cuda(cudaMemcpyAsync(ss->pair_out, sc.d_pair_out.data(),
                                  2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream),
                  "cudaMemcpyAsync", r_error)) {
    return false;
  }
  if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                  r_error)) {
    return false;
  }

  const int num_verts = ss->pair_out[0];
  const int num_quads = ss->pair_out[1];
  if (num_verts <= 0 || num_quads <= 0) {
    r_output.gpu_ms = elapsed_ms(t0);
    return true;
  }

  /* 6. Compact vertices & emit watertight quads + O(1) zero-sort edge extraction. */
  const int num_slots = num_verts * 3;
  const int num_half = num_quads * 4;
  if (!sc.d_sn_verts.ensure(num_verts) || !sc.d_sn_quads.ensure(num_quads)) {
    r_error = "FLIP Surface CUDA: OOM Surface Nets output buffers";
    return false;
  }
  if (use_direct) {
    if (!sc.d_edge_flags.ensure(num_slots) || !sc.d_edge_ids.ensure(num_slots) ||
        !sc.d_half_corners_in.ensure(num_slots) || !sc.d_corner_edges.ensure(num_half))
    {
      r_error = "FLIP Surface CUDA: OOM O(1) GPU edge buffers";
      return false;
    }
    if (!check_cuda(cudaMemsetAsync(sc.d_edge_flags.data(), 0,
                                    size_t(num_slots) * sizeof(int32_t),
                                    stream),
                    "cudaMemsetAsync", r_error)) {
      return false;
    }
  }
  k_sn_emit_mesh<<<nt, TILE_VOXELS, 0, stream>>>(
      nt,
      sc.d_tile_nbrs.data(),
      sc.d_tile_class.data(),
      sc.d_phi_tiles.data(),
      hb_world,
      params.iso_offset,
      sc.d_cell_vert_pos.data(),
      sc.d_cell_vert_id.data(),
      sc.d_edge_quad_off.data(),
      sc.d_tile_vert_cnt.data(),
      sc.d_tile_quad_cnt.data(),
      sc.d_tile_vert_off.data(),
      sc.d_tile_quad_off.data(),
      sc.d_sn_verts.data(),
      sc.d_sn_quads.data(),
      use_direct ? sc.d_edge_flags.data() : nullptr,
      use_direct ? sc.d_half_corners_in.data() : nullptr,
      use_direct ? sc.d_corner_edges.data() : nullptr);

  int num_edges = 0;
  if (use_direct) {
    temp_bytes = 0;
    if (!check_cuda(cub::DeviceScan::InclusiveSum(
                        nullptr, temp_bytes, sc.d_edge_flags.data(),
                        sc.d_edge_ids.data(), num_slots, stream),
                    "cub::DeviceScan::InclusiveSum", r_error)) {
      return false;
    }
    if (!ensure_cub_temp(sc.d_cub_temp, temp_bytes)) {
      r_error = "FLIP Surface CUDA: OOM cub edge scan temp";
      return false;
    }
    if (!check_cuda(cub::DeviceScan::InclusiveSum(
                        sc.d_cub_temp.data(), temp_bytes,
                        sc.d_edge_flags.data(), sc.d_edge_ids.data(), num_slots,
                        stream),
                    "cub::DeviceScan::InclusiveSum", r_error)) {
      return false;
    }
    if (!check_cuda(cudaMemcpyAsync(&ss->pair_out[2],
                                    sc.d_edge_ids.data() + (num_slots - 1),
                                    sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    stream),
                    "cudaMemcpyAsync", r_error)) {
      return false;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                    r_error)) {
      return false;
    }
    num_edges = ss->pair_out[2];
    if (num_edges <= 0 || !sc.d_sn_edges.ensure(num_edges)) {
      r_error = "FLIP Surface CUDA: invalid/OOM GPU edge count";
      return false;
    }
    k_sn_write_unique_edges_direct<<<grid_blocks(num_verts), 256, 0, stream>>>(
        num_verts,
        sc.d_edge_flags.data(),
        sc.d_edge_ids.data(),
        sc.d_half_corners_in.data(),
        sc.d_sn_edges.data());
    k_sn_remap_corner_edges<<<grid_blocks(num_half), 256, 0, stream>>>(
        num_half, sc.d_edge_ids.data(), sc.d_corner_edges.data());
  }

  if (smooth_iterations > 0) {
    if (!sc.d_smooth_xyz.ensure(size_t(num_verts) * 3) || !sc.d_smooth_cnt.ensure(num_verts)) {
      r_error = "FLIP Surface CUDA: OOM smoothing buffers";
      return false;
    }
    const int n_passes = std::clamp(smooth_iterations, 1, 8);
    for (int sit = 0; sit < n_passes; ++sit) {
      const float lambdas[2] = {0.45f, -0.47f};
      for (int half = 0; half < 2; ++half) {
        if (!check_cuda(cudaMemsetAsync(sc.d_smooth_xyz.data(), 0,
                                        size_t(num_verts) * 3 * sizeof(float),
                                        stream),
                        "cudaMemsetAsync", r_error)) {
          return false;
        }
        if (!check_cuda(cudaMemsetAsync(sc.d_smooth_cnt.data(), 0,
                                        size_t(num_verts) * sizeof(float),
                                        stream),
                        "cudaMemsetAsync", r_error)) {
          return false;
        }
        k_sn_smooth_accumulate<<<grid_blocks(num_quads), 256, 0, stream>>>(
            sc.d_sn_verts.data(),
            sc.d_sn_quads.data(),
            num_quads,
            sc.d_smooth_xyz.data(),
            sc.d_smooth_cnt.data());
        k_sn_smooth_apply<<<grid_blocks(num_verts), 256, 0, stream>>>(
            num_verts, sc.d_smooth_xyz.data(), sc.d_smooth_cnt.data(), lambdas[half], sc.d_sn_verts.data());
      }
    }
  }

  if (want_vel) {
    if (!sc.d_sn_out_vel.ensure(num_verts)) {
      r_error = "FLIP Surface CUDA: OOM output velocity buffer";
      return false;
    }
    const float transfer_r = std::max(params.influence_radius_world, 2.0f * dx);
    k_surface_transfer_vel_elendt<<<grid_blocks(num_verts), 256, 0, stream>>>(
        sc.d_sn_verts.data(),
        num_verts,
        transfer_r,
        bin_size,
        inv_bin_size,
        sc.d_sorted_pos.data(),
        sc.d_sorted_vel.data(),
        sc.d_bin_hash_keys.data(),
        sc.d_bin_hash_ids.data(),
        bin_hcap - 1u,
        sc.d_bin_starts.data(),
        sc.d_bin_counts.data(),
        sc.d_sn_out_vel.data());
  }

  std::vector<bool> extra_f_ready(size_t(extra_f_cnt), false);
  int ready_extra_cnt = 0;
  if (want_extra_f) {
    sc.d_extra_out.resize(size_t(extra_f_cnt));
    if (!sc.d_extra_sorted.ensure(count)) {
      r_error = "FLIP Surface CUDA: OOM sorted extra attribute buffer";
      return false;
    }
    const float transfer_r = std::max(params.influence_radius_world, 2.0f * dx);
    for (int a = 0; a < extra_f_cnt; ++a) {
      const FlipSurfaceCudaExtraFloatAttr &ea = direct_buffers->extra_floats[a];
      const float *dev_src = nullptr;
      if (ea.resident_attr_name != nullptr && use_res_pt) {
        const std::string_view nm(ea.resident_attr_name);
        auto pick_res_buf = [&](const ResidentVramBuffer<float> &b) -> const float * {
          return (b.ptr != nullptr && b.count == size_t(count)) ? b.ptr : nullptr;
        };
        if (nm == "vorticity") dev_src = pick_res_buf(resident_fluid->vorticity);
        else if (nm == "viscosity") dev_src = pick_res_buf(resident_fluid->viscosity);
        else if (nm == "age") dev_src = pick_res_buf(resident_fluid->age);
        else if (nm == "life") dev_src = pick_res_buf(resident_fluid->life);
        else if (nm == "density" || nm == "massdensity")
          dev_src = pick_res_buf(resident_fluid->density);
        else if (nm == "droplet") dev_src = pick_res_buf(resident_fluid->droplet);
        else if (nm == "radius" || nm == "pscale")
          dev_src = resident_fluid->meta.has_custom_radius ?
                        pick_res_buf(resident_fluid->radius) :
                        nullptr;
        else if (nm == "divergence") dev_src = pick_res_buf(resident_fluid->divergence);
        else if (nm == "underresolved") dev_src = pick_res_buf(resident_fluid->underresolved);
        else if (nm == "ballistic") dev_src = pick_res_buf(resident_fluid->ballistic);
        else {
          for (const auto &pf : resident_fluid->paired_floats) {
            if (pf.name == nm) {
              dev_src = pick_res_buf(pf.buf);
              break;
            }
          }
        }
      }
      else if (ea.host_src != nullptr) {
        if (!sc.d_extra_in.ensure(count) || !sc.d_extra_in.upload(ea.host_src, count, stream)) {
          r_error = "FLIP Surface CUDA: failed uploading extra scalar point attribute";
          return false;
        }
        dev_src = sc.d_extra_in.data();
      }
      if (dev_src == nullptr) {
        continue;
      }
      if (!sc.d_extra_out[size_t(a)].ensure(num_verts)) {
        r_error = "FLIP Surface CUDA: OOM output extra scalar attribute buffer";
        return false;
      }
      k_surface_gather_sorted_float<<<grid_blocks(count), 256, 0, stream>>>(
          sc.d_idx_out.data(), dev_src, count, sc.d_extra_sorted.data());
      k_surface_transfer_float_elendt<<<grid_blocks(num_verts), 256, 0, stream>>>(
          sc.d_sn_verts.data(),
          num_verts,
          transfer_r,
          bin_size,
          inv_bin_size,
          sc.d_sorted_pos.data(),
          sc.d_extra_sorted.data(),
          sc.d_bin_hash_keys.data(),
          sc.d_bin_hash_ids.data(),
          bin_hcap - 1u,
          sc.d_bin_starts.data(),
          sc.d_bin_counts.data(),
          sc.d_extra_out[size_t(a)].data());
      extra_f_ready[size_t(a)] = true;
      ready_extra_cnt++;
    }
  }

  const double ms_surf_sn_count = elapsed_ms_detail(t_sn0, stream);
  const auto t_emit0 = Clock::now();
  /* 7. Enqueue D2H DMA transfers BEFORE allocating Blender Mesh so host page setup overlaps GPU! */
  const size_t bytes_verts = size_t(num_verts) * sizeof(float3);
  const size_t bytes_quads = size_t(num_quads) * sizeof(int4);
  const size_t bytes_edges = use_direct ? (size_t(num_edges) * sizeof(int2)) : 0;
  const size_t bytes_corner_edges = use_direct ? (size_t(num_quads) * 4 * sizeof(int32_t)) : 0;
  const size_t bytes_vel = want_vel ? (size_t(num_verts) * sizeof(float3)) : 0;
  const size_t bytes_one_extra = size_t(num_verts) * sizeof(float);
  const size_t bytes_all_extra = size_t(ready_extra_cnt) * bytes_one_extra;
  const size_t total_d2h =
      bytes_verts + bytes_quads + bytes_edges + bytes_corner_edges + bytes_vel + bytes_all_extra;
  uint8_t *pinned_out = sc.ensure_pinned(total_d2h);

  size_t off = 0;
  const size_t off_v = off;
  off += bytes_verts;
  const size_t off_q = off;
  off += bytes_quads;
  const size_t off_e = off;
  off += bytes_edges;
  const size_t off_ce = off;
  off += bytes_corner_edges;
  const size_t off_vel = off;
  off += bytes_vel;
  std::vector<size_t> off_extra(size_t(extra_f_cnt), 0);
  for (int a = 0; a < extra_f_cnt; ++a) {
    if (extra_f_ready[size_t(a)]) {
      off_extra[size_t(a)] = off;
      off += bytes_one_extra;
    }
  }

  bool queued_pinned = false;
  if (pinned_out != nullptr && total_d2h > 0) {
    queued_pinned = (cudaMemcpyAsync(pinned_out + off_v,
                                     sc.d_sn_verts.data(),
                                     bytes_verts,
                                     cudaMemcpyDeviceToHost,
                                     stream) == cudaSuccess) &&
                    (cudaMemcpyAsync(pinned_out + off_q,
                                     sc.d_sn_quads.data(),
                                     bytes_quads,
                                     cudaMemcpyDeviceToHost,
                                     stream) == cudaSuccess);
    if (queued_pinned && use_direct) {
      queued_pinned = (cudaMemcpyAsync(pinned_out + off_e,
                                       sc.d_sn_edges.data(),
                                       bytes_edges,
                                       cudaMemcpyDeviceToHost,
                                       stream) == cudaSuccess) &&
                      (cudaMemcpyAsync(pinned_out + off_ce,
                                       sc.d_corner_edges.data(),
                                       bytes_corner_edges,
                                       cudaMemcpyDeviceToHost,
                                       stream) == cudaSuccess);
    }
    if (queued_pinned && want_vel) {
      queued_pinned = (cudaMemcpyAsync(pinned_out + off_vel,
                                       sc.d_sn_out_vel.data(),
                                       bytes_vel,
                                       cudaMemcpyDeviceToHost,
                                       stream) == cudaSuccess);
    }
    for (int a = 0; queued_pinned && a < extra_f_cnt; ++a) {
      if (extra_f_ready[size_t(a)]) {
        queued_pinned = (cudaMemcpyAsync(pinned_out + off_extra[size_t(a)],
                                         sc.d_extra_out[size_t(a)].data(),
                                         bytes_one_extra,
                                         cudaMemcpyDeviceToHost,
                                         stream) == cudaSuccess);
      }
    }
  }

  FlipCudaVec3 *dir_verts = nullptr;
  FlipCudaInt2 *dir_edges = nullptr;
  int32_t *dir_cverts = nullptr;
  int32_t *dir_cedges = nullptr;
  FlipCudaVec3 *dir_vel = nullptr;
  std::vector<float *> dir_extra(size_t(extra_f_cnt), nullptr);
  if (use_direct) {
    if (!direct_buffers->allocate(direct_buffers->user_data,
                                  num_verts,
                                  num_edges,
                                  num_quads,
                                  want_vel,
                                  &dir_verts,
                                  &dir_edges,
                                  &dir_cverts,
                                  &dir_cedges,
                                  &dir_vel))
    {
      r_error = "FLIP Surface CUDA: failed allocating direct Mesh destination";
      return false;
    }
    for (int a = 0; a < extra_f_cnt; ++a) {
      if (extra_f_ready[size_t(a)]) {
        dir_extra[size_t(a)] = direct_buffers->allocate_extra_float(
            direct_buffers->user_data, a, num_verts);
      }
    }
  }
  else {
    r_output.vertices.resize(num_verts);
    r_output.quad_indices.resize(size_t(num_quads) * 4);
    if (want_vel) {
      r_output.velocities.resize(num_verts);
    }
  }

  if (queued_pinned) {
    if (!check_cuda(cudaStreamSynchronize(stream), "surface_cuda_build_mesh", r_error)) {
      return false;
    }
    if (use_direct) {
      parallel_copy_bytes(dir_verts, pinned_out + off_v, bytes_verts);
      parallel_copy_bytes(dir_cverts, pinned_out + off_q, bytes_quads);
      parallel_copy_bytes(dir_edges, pinned_out + off_e, bytes_edges);
      parallel_copy_bytes(dir_cedges, pinned_out + off_ce, bytes_corner_edges);
      if (want_vel && dir_vel != nullptr) {
        parallel_copy_bytes(dir_vel, pinned_out + off_vel, bytes_vel);
      }
      for (int a = 0; a < extra_f_cnt; ++a) {
        if (extra_f_ready[size_t(a)] && dir_extra[size_t(a)] != nullptr) {
          parallel_copy_bytes(
              dir_extra[size_t(a)], pinned_out + off_extra[size_t(a)], bytes_one_extra);
        }
      }
    }
    else {
      parallel_copy_bytes(r_output.vertices.data(), pinned_out + off_v, bytes_verts);
      parallel_copy_bytes(r_output.quad_indices.data(), pinned_out + off_q, bytes_quads);
      if (want_vel) {
        parallel_copy_bytes(r_output.velocities.data(), pinned_out + off_vel, bytes_vel);
      }
    }
  }
  else {
    void *dst_v = use_direct ? static_cast<void *>(dir_verts) : r_output.vertices.data();
    void *dst_q = use_direct ? static_cast<void *>(dir_cverts) : r_output.quad_indices.data();
    if (!sc.d_sn_verts.download(reinterpret_cast<float3 *>(dst_v), num_verts, stream) ||
        !sc.d_sn_quads.download(reinterpret_cast<int4 *>(dst_q), num_quads, stream))
    {
      r_error = "FLIP Surface CUDA: failed downloading mesh verts/quads";
      return false;
    }
    if (use_direct) {
      if (!sc.d_sn_edges.download(reinterpret_cast<int2 *>(dir_edges), num_edges, stream) ||
          !sc.d_corner_edges.download(dir_cedges, num_quads * 4, stream))
      {
        r_error = "FLIP Surface CUDA: failed downloading mesh edges/corners";
        return false;
      }
    }
    if (want_vel) {
      void *dst_vl = use_direct ? static_cast<void *>(dir_vel) : r_output.velocities.data();
      if (dst_vl != nullptr &&
          !sc.d_sn_out_vel.download(reinterpret_cast<float3 *>(dst_vl), num_verts, stream))
      {
        r_error = "FLIP Surface CUDA: failed downloading mesh velocities";
        return false;
      }
    }
    for (int a = 0; a < extra_f_cnt; ++a) {
      if (extra_f_ready[size_t(a)] && dir_extra[size_t(a)] != nullptr &&
          !sc.d_extra_out[size_t(a)].download(dir_extra[size_t(a)], num_verts, stream))
      {
        r_error = "FLIP Surface CUDA: failed downloading extra scalar attribute";
        return false;
      }
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "surface_cuda_build_mesh", r_error)) {
      return false;
    }
  }
  r_output.gpu_ms = elapsed_ms(t0);
  {
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b <= (size_t(8) << 30) &&
        free_b < (size_t(768) << 20))
    {
      DevicePool::get().trim_to(size_t(128) << 20);
      fluid_pages::trim(0);
    }
    else {
      cudaGetLastError();
    }
  }
  if (flip_profile_sync_enabled() || flip_profile_detail_enabled()) {
    int32_t h_band = nt;
    cudaMemcpy(&h_band, sc.d_band_count.data(), sizeof(int32_t), cudaMemcpyDeviceToHost);
    std::fprintf(stderr,
                 "[FLIP SURF CUDA] pts=%d tiles=%d(band=%d) verts=%d edges=%d quads=%d vel=%d total_ms=%.2f "
                 "(h2d=%.2f prep=%.2f eval=%.2f sn_cnt=%.2f emit_d2h=%.2f)\n",
                 count,
                 nt,
                 h_band,
                 num_verts,
                 num_edges,
                 num_quads,
                 int(want_vel),
                 r_output.gpu_ms,
                 ms_surf_h2d,
                 ms_surf_prep,
                 ms_surf_eval,
                 ms_surf_sn_count,
                 elapsed_ms(t_emit0));
  }
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Zero-Copy CUDA-Vulkan & CUDA-OpenGL FLIP Viewport Renderer
 * \{ */

namespace {

struct SharedFlipVkColor {
  cudaExternalMemory_t memory = nullptr;
  cudaExternalSemaphore_t external_timeline = nullptr;
  cudaMipmappedArray_t mip = nullptr;
  cudaSurfaceObject_t surface = 0;
  int bits = 16;

  ~SharedFlipVkColor()
  {
    if (surface) cudaDestroySurfaceObject(surface);
    if (mip) cudaFreeMipmappedArray(mip);
    if (memory) cudaDestroyExternalMemory(memory);
    if (external_timeline) cudaDestroyExternalSemaphore(external_timeline);
  }
};

struct SharedFlipVkDepth {
  cudaExternalMemory_t memory = nullptr;
  cudaMipmappedArray_t mip = nullptr;
  cudaSurfaceObject_t surface = 0;

  ~SharedFlipVkDepth()
  {
    if (surface) cudaDestroySurfaceObject(surface);
    if (mip) cudaFreeMipmappedArray(mip);
    if (memory) cudaDestroyExternalMemory(memory);
  }
};

struct SharedFlipGlImage {
  cudaGraphicsResource_t res = nullptr;
  int bits = 16;
  int is_depth = 0;

  ~SharedFlipGlImage()
  {
    if (res) cudaGraphicsUnregisterResource(res);
  }
};

struct FlipViewportScratch {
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

  bool ensure(const int w, const int h, const bool need_cpu_rgba)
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
};

static FlipViewportScratch &get_flip_vp_scratch()
{
  static FlipViewportScratch *s = new FlipViewportScratch();
  return *s;
}

static DeviceFlipViewportCam to_device_vp_cam(const FlipCudaViewportCamera &c)
{
  DeviceFlipViewportCam d{};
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
  d.viscosity = c.viscosity;
  d.has_material_override = c.has_material_override;
  d.alpha_is_transmittance = c.alpha_is_transmittance;
  d.reversed_z = c.reversed_z;
  d.smooth_surface = c.smooth_surface;
  return d;
}

static bool launch_flip_viewport_kernels(FlipViewportScratch &sc,
                                         const FlipCudaResidentFluidHandle &handle,
                                         const FlipCudaViewportCamera &cam,
                                         const cudaSurfaceObject_t color_surf,
                                         const int color_bits,
                                         const cudaSurfaceObject_t scene_depth_surf,
                                         float4 *d_cpu_rgba)
{
  const cudaStream_t stream = sc.stream;
  const DeviceFlipViewportCam dcam = to_device_vp_cam(cam);
  const dim3 block2d(16, 16);
  const dim3 grid2d((cam.w + 15) / 16, (cam.h + 15) / 16);
  const int npix = cam.w * cam.h;

  k_flip_viewport_clear_and_depth<<<grid2d, block2d, 0, stream>>>(
      dcam,
      scene_depth_surf,
      scene_depth_surf != 0 ? 1 : 0,
      sc.d_depth_u32.data(),
      sc.d_thick_a.data(),
      sc.d_vel.data(),
      sc.d_wsum.data(),
      sc.d_scene_eye_z.data());

  const int count = handle.count;
  if (count > 0 && handle.pos.ptr != nullptr) {
    k_flip_viewport_splat_particles<<<grid_blocks(count, 256), 256, 0, stream>>>(
        dcam,
        handle.pos.ptr,
        handle.vel.ptr,
        handle.radius.ptr,
        count,
        sc.d_scene_eye_z.data(),
        sc.d_depth_u32.data(),
        sc.d_thick_a.data(),
        sc.d_vel.data(),
        sc.d_wsum.data());
  }

  k_flip_viewport_unpack_depth<<<grid_blocks(npix, 256), 256, 0, stream>>>(
      dcam, sc.d_depth_u32.data(), sc.d_depth_a.data());

  const float *final_depth = sc.d_depth_a.data();
  const float *final_thick = sc.d_thick_a.data();
  if (dcam.smooth_surface && count > 0) {
    for (int pass = 0; pass < 2; ++pass) {
      k_flip_viewport_bilateral_1d<0><<<grid2d, block2d, 0, stream>>>(
          dcam, sc.d_depth_a.data(), sc.d_thick_a.data(), sc.d_depth_b.data(), sc.d_thick_b.data());
      k_flip_viewport_bilateral_1d<1><<<grid2d, block2d, 0, stream>>>(
          dcam, sc.d_depth_b.data(), sc.d_thick_b.data(), sc.d_depth_a.data(), sc.d_thick_a.data());
    }
    final_depth = sc.d_depth_a.data();
    final_thick = sc.d_thick_a.data();
  }

  k_flip_viewport_shade_composite<<<grid2d, block2d, 0, stream>>>(dcam,
                                                                   final_depth,
                                                                   final_thick,
                                                                   sc.d_vel.data(),
                                                                   sc.d_wsum.data(),
                                                                   sc.d_scene_eye_z.data(),
                                                                   color_surf,
                                                                   color_bits,
                                                                   d_cpu_rgba);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

void *flip_cuda_viewport_vk_map_color(const uint64_t handle,
                                      const uint64_t bytes,
                                      const unsigned char *uuid,
                                      const int w,
                                      const int h,
                                      const int bits,
                                      const uint64_t timeline_handle)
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
  auto img = std::make_unique<SharedFlipVkColor>();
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

void flip_cuda_viewport_vk_unmap_color(void *mapped)
{
  delete static_cast<SharedFlipVkColor *>(mapped);
}

void *flip_cuda_viewport_vk_map_depth(const uint64_t handle,
                                      const uint64_t bytes,
                                      const unsigned char *uuid,
                                      const int w,
                                      const int h)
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
  auto dep = std::make_unique<SharedFlipVkDepth>();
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

void flip_cuda_viewport_vk_unmap_depth(void *mapped)
{
  delete static_cast<SharedFlipVkDepth *>(mapped);
}

void *flip_cuda_viewport_gl_map_image(const uint32_t gl_tex_id, const int bits, const int is_depth)
{
  if (gl_tex_id == 0) {
    return nullptr;
  }
  auto img = std::make_unique<SharedFlipGlImage>();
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

void flip_cuda_viewport_gl_unmap_image(void *mapped)
{
  delete static_cast<SharedFlipGlImage *>(mapped);
}

bool flip_cuda_viewport_draw_vk(const FlipCudaResidentFluidHandle &handle,
                                const FlipCudaViewportCamera &cam,
                                void *cuda_color,
                                const uint64_t wait_value,
                                void *cuda_depth)
{
  auto *col = static_cast<SharedFlipVkColor *>(cuda_color);
  auto *dep = static_cast<SharedFlipVkDepth *>(cuda_depth);
  if (col == nullptr || col->surface == 0 || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  FlipViewportScratch &sc = get_flip_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, false)) {
    return false;
  }
  ResidentPinGuard pin;
  std::string err;
  if (!pin.pin(&handle, sc.stream, err)) {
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
  const bool ok = launch_flip_viewport_kernels(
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

bool flip_cuda_viewport_draw_gl(const FlipCudaResidentFluidHandle &handle,
                                const FlipCudaViewportCamera &cam,
                                void *gl_color,
                                void *gl_depth)
{
  auto *col = static_cast<SharedFlipGlImage *>(gl_color);
  auto *dep = static_cast<SharedFlipGlImage *>(gl_depth);
  if (col == nullptr || col->res == nullptr || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  FlipViewportScratch &sc = get_flip_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, false)) {
    return false;
  }
  ResidentPinGuard pin;
  std::string err;
  if (!pin.pin(&handle, sc.stream, err)) {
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
      ok = launch_flip_viewport_kernels(sc, handle, cam, surf_col, col->bits, surf_dep, nullptr);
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

bool flip_cuda_viewport_draw_cpu(const FlipCudaResidentFluidHandle &handle,
                                 const FlipCudaViewportCamera &cam,
                                 float *out_rgba)
{
  if (out_rgba == nullptr || cam.w <= 0 || cam.h <= 0) {
    return false;
  }
  FlipViewportScratch &sc = get_flip_vp_scratch();
  std::lock_guard<std::mutex> lk(sc.lock);
  if (!sc.ensure(cam.w, cam.h, true)) {
    return false;
  }
  ResidentPinGuard pin;
  std::string err;
  if (!pin.pin(&handle, sc.stream, err)) {
    return false;
  }
  if (!launch_flip_viewport_kernels(sc, handle, cam, 0, 32, 0, sc.d_cpu_rgba.data())) {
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

/** \} */

}  // namespace blender::geometry::cuda
