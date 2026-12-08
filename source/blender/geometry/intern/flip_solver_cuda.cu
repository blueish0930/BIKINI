/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * 100% Feature-Parity Houdini-aligned CUDA 12.8 (`sm_89`) FLIP/APIC Liquid Solver Backend.
 *
 * Implements VRAM-resident 8x8x8 sparse tile management, dynamic geometric DevicePool growth
 * (no fixed particle cap), spatial-hash separation, Narrow-Band SDF + FIM Eikonal reinit,
 * GPU BVH + VDB multi-collider rasterization & swept contact, Quadratic B-Spline / Trilinear
 * MAC APIC & FLIP/PIC transfer, curvature surface tension, Stick/Slip, coupled full-tensor
 * variational viscosity PCG, Batty cut-cell GFM pressure projection with 4-level Tile Galerkin
 * MG-PCG, wavefront extrapolation, single-pass dynamic reseeding/sourcing/sinks, droplets,
 * dual-velocity RK3 streamline advection, and MacCormack Narrow-Band Eulerian advection.
 *
 * Standalone `nvcc.exe` compatible: zero Blender (`BLI_*`/`BKE_*`/`DNA_*`) headers.
 */

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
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

/** Thread-safe GPU memory pool reusing power-of-two allocations across substeps and frames. */
class DevicePool {
  struct Entry {
    void *ptr = nullptr;
    size_t bytes = 0;
  };
  static constexpr size_t max_cached_bytes_ = size_t(2) << 30; /* 2 GiB cache limit. */
  std::mutex mutex_;
  std::vector<Entry> entries_;
  size_t cached_bytes_ = 0;

 public:
  static DevicePool &get()
  {
    /* Intentionally leaked so CUDA runtime teardown at process exit never races destructors. */
    static DevicePool *instance = new DevicePool();
    return *instance;
  }

  void *acquire(const size_t bytes)
  {
    const size_t alloc_bytes = std::max<size_t>(bytes, 256);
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
    const size_t alloc_bytes = std::max<size_t>(bytes, 256);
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

  void clear()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const Entry &e : entries_) {
      cudaFree(e.ptr);
    }
    entries_.clear();
    cached_bytes_ = 0;
  }
};

template<typename T> class GrowBuffer {
  T *ptr_ = nullptr;
  size_t cap_ = 0;
  size_t bytes_ = 0;

 public:
  GrowBuffer() = default;
  GrowBuffer(const GrowBuffer &) = delete;
  GrowBuffer &operator=(const GrowBuffer &) = delete;
  GrowBuffer(GrowBuffer &&o) noexcept : ptr_(o.ptr_), cap_(o.cap_), bytes_(o.bytes_)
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
      DevicePool::get().release(ptr_, bytes_);
      ptr_ = nullptr;
      cap_ = 0;
      bytes_ = 0;
    }
  }

  bool ensure(const size_t count)
  {
    const size_t req = std::max<size_t>(count, 1);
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

  bool zero(const size_t count)
  {
    if (!this->ensure(count)) {
      return false;
    }
    return cudaMemset(ptr_, 0, count * sizeof(T)) == cudaSuccess;
  }

  bool upload(const T *src, const size_t count)
  {
    if (!this->ensure(count)) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    return cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool download(T *dst, const size_t count) const
  {
    if (count == 0) {
      return true;
    }
    return cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  void swap(GrowBuffer<T> &other) noexcept
  {
    std::swap(ptr_, other.ptr_);
    std::swap(cap_, other.cap_);
    std::swap(bytes_, other.bytes_);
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
  int num_verts = 0;
  int num_tris = 0;
  int num_nodes = 0;
  float default_thickness = 0.0f;
  float default_friction = 0.0f;
  float default_bounce = 0.0f;
  float default_stick = 0.0f;
  bool default_kill = false;
  float3 bounds_min = {0.0f, 0.0f, 0.0f};
  float3 bounds_max = {0.0f, 0.0f, 0.0f};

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

  bool has_tri_friction = false;
  bool has_tri_bounce = false;
  bool has_tri_stick = false;
  bool has_tri_thickness = false;
  bool has_tri_kill = false;

  bool build_and_upload(const FlipCudaMeshColliderIO *io, std::string &r_error)
  {
    enabled = false;
    if (io == nullptr || !io->enabled || io->triangles.empty() || io->current_positions.empty()) {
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

    /* Build balanced top-down median-split binary BVH on host once per frame. */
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
    if (!nodes.upload(host_nodes.data(), host_nodes.size()) ||
        !curr_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                           num_verts) ||
        !interp_verts.upload(reinterpret_cast<const float3 *>(io->current_positions.data()),
                             num_verts) ||
        !tris.upload(reinterpret_cast<const int3 *>(io->triangles.data()), num_tris) ||
        !refit_flags.ensure(num_nodes))
    {
      r_error = "FLIP CUDA: failed allocating collider BVH buffers";
      return false;
    }

    if (animated) {
      if (!prev_verts.upload(reinterpret_cast<const float3 *>(io->previous_positions.data()),
                             num_verts))
      {
        r_error = "FLIP CUDA: failed uploading previous collider vertices";
        return false;
      }
    }
    if (io->vertex_velocities.size() == io->current_positions.size()) {
      if (!vert_vels.upload(reinterpret_cast<const float3 *>(io->vertex_velocities.data()),
                            num_verts))
      {
        r_error = "FLIP CUDA: failed uploading collider vertex velocities";
        return false;
      }
    }
    else {
      if (!vert_vels.zero(num_verts)) {
        r_error = "FLIP CUDA: failed zeroing collider vertex velocities";
        return false;
      }
    }

    has_tri_friction = (int(io->tri_friction.size()) == num_tris);
    has_tri_bounce = (int(io->tri_bounce.size()) == num_tris);
    has_tri_stick = (int(io->tri_stick.size()) == num_tris);
    has_tri_thickness = (int(io->tri_thickness.size()) == num_tris);
    has_tri_kill = (int(io->tri_kill.size()) == num_tris);

    if (has_tri_friction && !tri_friction.upload(io->tri_friction.data(), num_tris)) return false;
    if (has_tri_bounce && !tri_bounce.upload(io->tri_bounce.data(), num_tris)) return false;
    if (has_tri_stick && !tri_stick.upload(io->tri_stick.data(), num_tris)) return false;
    if (has_tri_thickness && !tri_thickness.upload(io->tri_thickness.data(), num_tris))
      return false;
    if (has_tri_kill && !tri_kill.upload(io->tri_kill.data(), num_tris)) return false;

    /* Ensure tight root AABB matches initial vertices. */
    if (num_nodes > 0) {
      k_bvh_refit_leaves<<<grid_blocks(num_nodes), 256>>>(
          nodes.data(), interp_verts.data(), tris.data(), num_nodes, refit_flags.data());
      k_bvh_refit_bottom_up<<<grid_blocks(num_nodes), 256>>>(
          nodes.data(), num_nodes, refit_flags.data());
    }
    enabled = true;
    return check_cuda(cudaGetLastError(), "collider BVH upload", r_error);
  }

  bool update_substep(const float alpha, std::string &r_error)
  {
    if (!enabled || !animated) {
      return true;
    }
    const float a = fclamp(alpha, 0.0f, 1.0f);
    k_interp_collider_verts<<<grid_blocks(num_verts), 256>>>(
        prev_verts.data(), curr_verts.data(), interp_verts.data(), num_verts, a);
    k_bvh_refit_leaves<<<grid_blocks(num_nodes), 256>>>(
        nodes.data(), interp_verts.data(), tris.data(), num_nodes, refit_flags.data());
    k_bvh_refit_bottom_up<<<grid_blocks(num_nodes), 256>>>(
        nodes.data(), num_nodes, refit_flags.data());

    /* Update root bounds from node 0 for conservative tile culling. */
    GpuBvhNode root;
    if (cudaMemcpy(&root, nodes.data(), sizeof(GpuBvhNode), cudaMemcpyDeviceToHost) == cudaSuccess) {
      const float pad = default_thickness + 1.0e-3f;
      bounds_min = vsub(root.bmin, make_float3(pad, pad, pad));
      bounds_max = vadd(root.bmax, make_float3(pad, pad, pad));
    }
    return check_cuda(cudaGetLastError(), "collider BVH refit", r_error);
  }

  GpuMeshColliderView view() const
  {
    GpuMeshColliderView v;
    v.enabled = enabled;
    v.num_nodes = num_nodes;
    v.num_tris = num_tris;
    v.num_verts = num_verts;
    v.default_thickness = default_thickness;
    v.default_friction = default_friction;
    v.default_bounce = default_bounce;
    v.default_stick = default_stick;
    v.default_kill = default_kill;
    v.bounds_min = bounds_min;
    v.bounds_max = bounds_max;
    v.nodes = nodes.data();
    v.verts = interp_verts.data();
    v.vert_vels = vert_vels.data();
    v.tris = tris.data();
    v.tri_friction = has_tri_friction ? tri_friction.data() : nullptr;
    v.tri_bounce = has_tri_bounce ? tri_bounce.data() : nullptr;
    v.tri_stick = has_tri_stick ? tri_stick.data() : nullptr;
    v.tri_thickness = has_tri_thickness ? tri_thickness.data() : nullptr;
    v.tri_kill = has_tri_kill ? tri_kill.data() : nullptr;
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
              std::string &r_error)
  {
    topo.num_tiles = 0;
    topo.hash_mask = 0;
    topo.dx = cfg.dx;
    topo.inv_dx = 1.0f / cfg.dx;
    topo.origin = to_f3(cfg.origin);
    topo.sdf_background = sdf_bg;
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

    if (!tile_coords.upload(reinterpret_cast<const int3 *>(in->tile_coords.data()), nt) ||
        !hash_keys.upload(hkeys.data(), hcap) || !hash_ids.upload(hids.data(), hcap))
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
      return !flag || dst.upload(src.data(), nvox);
    };
    auto up_v3 = [&](const std::vector<FlipCudaVec3> &src,
                     GrowBuffer<float3> &dst,
                     bool &flag) -> bool {
      flag = (src.size() == nvox);
      return !flag || dst.upload(reinterpret_cast<const float3 *>(src.data()), nvox);
    };

    if (!up_f(in->phi_surface, phi_surface, has_surface) ||
        !up_f(in->vel_u, vel_u, has_vel) ||
        (has_vel && (!vel_v.upload(in->vel_v.data(), nvox) ||
                     !vel_w.upload(in->vel_w.data(), nvox))) ||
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
        if (!paired_scalar_in[i].upload(in->paired_scalar_tiles[i].values.data(), nvox)) {
          r_error = "FLIP CUDA: failed uploading paired scalar VDB tile";
          return false;
        }
      }
    }
    paired_vec3_in.resize(in->paired_vec3_tiles.size());
    for (size_t i = 0; i < in->paired_vec3_tiles.size(); ++i) {
      if (in->paired_vec3_tiles[i].values.size() == nvox) {
        if (!paired_vec3_in[i].upload(
                reinterpret_cast<const float3 *>(in->paired_vec3_tiles[i].values.data()), nvox))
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
  GrowBuffer<float3> pos;
  GrowBuffer<float3> vel;
  GrowBuffer<float3> vel_ballistic;
  GrowBuffer<int64_t> id;
  GrowBuffer<int32_t> source_index;

  GrowBuffer<float3> apic_cx;
  GrowBuffer<float3> apic_cy;
  GrowBuffer<float3> apic_cz;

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

  DeviceParticlesView view() const
  {
    DeviceParticlesView v;
    v.count = count;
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
};

struct GpuMgLevel {
  GrowBuffer<float> diag;
  GrowBuffer<float> dir_excess;
  GrowBuffer<float> px, py, pz;
  GrowBuffer<float> inv_diag;
  GrowBuffer<float> rhs;
  GrowBuffer<float> x;
  GrowBuffer<float> x_alt;

  bool ensure(const size_t n)
  {
    return diag.ensure(n) && dir_excess.ensure(n) && px.ensure(n) && py.ensure(n) &&
           pz.ensure(n) && inv_diag.ensure(n) && rhs.ensure(n) && x.ensure(n) && x_alt.ensure(n);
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
  GrowBuffer<float> phi_source, phi_sink, phi_velsurface, phi_guidingsurface, phi_pressuresurface;
  GrowBuffer<float3> boundary_vel;
  GrowBuffer<float> boundary_pressure;
  GrowBuffer<float3> force_cell;

  GrowBuffer<float> pressure, prev_pressure, visc_pressure, surface_pressure;
  GrowBuffer<float> density_cell, viscosity_cell, goal_div, scalar_weight;
  GrowBuffer<uint8_t> scalar_valid, scalar_valid_alt;
  GrowBuffer<float3> vec3_scratch;
  GrowBuffer<float> scalar_scratch_a, scalar_scratch_b;

  /* Particle cell CSR binning. */
  GrowBuffer<int32_t> cell_start, cell_end;
  GrowBuffer<int32_t> p_keys_in, p_keys_out, p_idx_in, p_idx_out;

  /* Separation spatial hash. */
  GrowBuffer<uint32_t> sep_keys_in, sep_keys_out;
  GrowBuffer<int32_t> sep_idx_in, sep_idx_out, sep_start, sep_end;
  GrowBuffer<float3> sep_pos_alt;

  /* Reseeding scratch. */
  GrowBuffer<int32_t> spawn_counts, spawn_offsets, alive_flags, alive_offsets;
  GrowBuffer<uint8_t> spawn_is_source;

  /* Pressure & 4-level MG-PCG buffers. */
  GpuMgLevel mg0, mg1, mg2, mg3;
  GrowBuffer<float> pcg_r, pcg_z, pcg_p, pcg_ap;
  GrowBuffer<uint8_t> is_dof, touches_wall, wall_detached;

  /* Coupled Viscosity PCG buffers. */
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

  /* Paired NB attribute grids. */
  std::vector<GpuPairedFloatGrid> paired_scalars;
  std::vector<GpuPairedVec3Grid> paired_vec3s;

  /* Small scalar device reduction slots. */
  GrowBuffer<double> d_double_slots; /* [0..7] */
  GrowBuffer<float> d_float_slots;   /* [0..7] */
  GrowBuffer<int32_t> d_int_slots;   /* [0..15] */

  bool ensure_voxels(const int num_tiles,
                     const bool alloc_boundaries,
                     const bool alloc_force,
                     const bool alloc_viscosity,
                     const bool alloc_mg)
  {
    const size_t nvox = size_t(std::max(num_tiles, 1)) * TILE_VOXELS;
    bool ok = vel_u.ensure(nvox) && vel_v.ensure(nvox) && vel_w.ensure(nvox) &&
              old_u.ensure(nvox) && old_v.ensure(nvox) && old_w.ensure(nvox) &&
              temp_u.ensure(nvox) && temp_v.ensure(nvox) && temp_w.ensure(nvox) &&
              w_u.ensure(nvox) && w_v.ensure(nvox) && w_w.ensure(nvox) &&
              open_u.ensure(nvox) && open_v.ensure(nvox) && open_w.ensure(nvox) &&
              surf_u.ensure(nvox) && surf_v.ensure(nvox) && surf_w.ensure(nvox) &&
              solid_u.ensure(nvox) && solid_v.ensure(nvox) && solid_w.ensure(nvox) &&
              valid_u.ensure(nvox) && valid_v.ensure(nvox) && valid_w.ensure(nvox) &&
              valid_alt_u.ensure(nvox) && valid_alt_v.ensure(nvox) && valid_alt_w.ensure(nvox) &&
              valid_init_u.ensure(nvox) && valid_init_v.ensure(nvox) && valid_init_w.ensure(nvox) &&
              dlt_u.ensure(nvox) && dlt_v.ensure(nvox) && dlt_w.ensure(nvox) &&
              dlt_alt_u.ensure(nvox) && dlt_alt_v.ensure(nvox) && dlt_alt_w.ensure(nvox) &&
              phi_surface.ensure(nvox) && phi_particles.ensure(nvox) && phi_scratch.ensure(nvox) &&
              phi_proj.ensure(nvox) && fim_anchor.ensure(nvox) && phi_solid.ensure(nvox) &&
              phi_domain.ensure(nvox) && solid_vel_cell.ensure(nvox) && pressure.ensure(nvox) &&
              visc_pressure.ensure(nvox) && surface_pressure.ensure(nvox) &&
              density_cell.ensure(nvox) && viscosity_cell.ensure(nvox) && goal_div.ensure(nvox) &&
              scalar_weight.ensure(nvox) && scalar_valid.ensure(nvox) &&
              scalar_valid_alt.ensure(nvox) && vec3_scratch.ensure(nvox) &&
              scalar_scratch_a.ensure(nvox) && scalar_scratch_b.ensure(nvox) &&
              cell_start.ensure(nvox) && cell_end.ensure(nvox) && spawn_counts.ensure(nvox) &&
              spawn_offsets.ensure(nvox) && spawn_is_source.ensure(nvox) && mg0.ensure(nvox) &&
              pcg_r.ensure(nvox) && pcg_z.ensure(nvox) && pcg_p.ensure(nvox) &&
              pcg_ap.ensure(nvox) && is_dof.ensure(nvox) && touches_wall.ensure(nvox) &&
              wall_detached.ensure(nvox) && d_double_slots.ensure(8) && d_float_slots.ensure(8) &&
              d_int_slots.ensure(16);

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
      ok = ok && slip_u.ensure(nvox) && slip_v.ensure(nvox) && slip_w.ensure(nvox) &&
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
           visc_ap_v.ensure(nvox) && visc_ap_w.ensure(nvox);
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
                              std::string &r_error)
{
  const int nvox = g.topo.num_tiles * TILE_VOXELS;
  if (nvox <= 0) {
    return true;
  }
  k_fill_int32<<<grid_blocks(nvox), 256>>>(g.cell_start.data(), nvox, -1);
  k_fill_int32<<<grid_blocks(nvox), 256>>>(g.cell_end.data(), nvox, 0);
  if (pt.count <= 0) {
    return check_cuda(cudaGetLastError(), "bin_particles empty", r_error);
  }
  if (!g.p_keys_in.ensure(pt.count) || !g.p_keys_out.ensure(pt.count) ||
      !g.p_idx_in.ensure(pt.count) || !g.p_idx_out.ensure(pt.count))
  {
    r_error = "FLIP CUDA: failed allocating particle binning buffers";
    return false;
  }
  k_compute_particle_cell_keys<<<grid_blocks(pt.count), 256>>>(
      g.topo, pt.pos.data(), pt.count, g.p_keys_in.data(), g.p_idx_in.data(), nullptr);

  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(nullptr,
                                  temp_bytes,
                                  g.p_keys_in.data(),
                                  g.p_keys_out.data(),
                                  g.p_idx_in.data(),
                                  g.p_idx_out.data(),
                                  pt.count);
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in particle binning";
    return false;
  }
  cub::DeviceRadixSort::SortPairs(g.cub_temp.data(),
                                  temp_bytes,
                                  g.p_keys_in.data(),
                                  g.p_keys_out.data(),
                                  g.p_idx_in.data(),
                                  g.p_idx_out.data(),
                                  pt.count);
  k_build_cell_ranges<<<grid_blocks(pt.count), 256>>>(
      g.p_keys_out.data(), pt.count, nvox, g.cell_start.data(), g.cell_end.data());
  return check_cuda(cudaGetLastError(), "bin_particles", r_error);
}

static bool gpu_fim_reinitialize_sdf(GpuSparseGrid &g,
                                     GrowBuffer<float> &phi,
                                     const float bandwidth_cells,
                                     const int sweeps,
                                     std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0) {
    return true;
  }
  const float band_dist = fmaxf(bandwidth_cells, 2.0f) * g.topo.dx;
  k_fim_init_interface<<<nt, TILE_VOXELS>>>(
      g.topo, phi.data(), g.phi_scratch.data(), g.fim_anchor.data(), band_dist);
  phi.swap(g.phi_scratch);
  for (int s = 0; s < sweeps; ++s) {
    k_fim_eikonal_sweep<<<nt, TILE_VOXELS>>>(
        g.topo, phi.data(), g.fim_anchor.data(), g.phi_scratch.data(), band_dist);
    phi.swap(g.phi_scratch);
  }
  return check_cuda(cudaGetLastError(), "fim_reinitialize", r_error);
}

static bool gpu_extrapolate_mac(GpuSparseGrid &g,
                                const int layers,
                                const bool into_solids_first,
                                const bool preserve_apic_p2g_gradient,
                                const bool has_boundaries,
                                std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0) {
    return true;
  }
  const int nvox = nt * TILE_VOXELS;
  if (preserve_apic_p2g_gradient) {
    k_init_apic_delta<<<grid_blocks(nvox), 256>>>(nvox,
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
    k_extrapolate_mac_layer<<<nt, TILE_VOXELS>>>(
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
    k_apply_apic_delta_extrap<<<nt, TILE_VOXELS>>>(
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

static double gpu_dot_pair(GpuSparseGrid &g, const int n, const float *a, const float *b)
{
  cudaMemset(g.d_double_slots.data(), 0, sizeof(double));
  const int blocks = std::min(grid_blocks(n), 1024);
  if (blocks > 0) {
    k_pcg_dot_pair<<<blocks, 256>>>(n, a, b, g.d_double_slots.data());
  }
  double val = 0.0;
  cudaMemcpy(&val, g.d_double_slots.data(), sizeof(double), cudaMemcpyDeviceToHost);
  return val;
}

static double gpu_dot_triple(GpuSparseGrid &g,
                             const int n,
                             const float *a0,
                             const float *b0,
                             const float *a1,
                             const float *b1,
                             const float *a2,
                             const float *b2)
{
  cudaMemset(g.d_double_slots.data(), 0, sizeof(double));
  const int blocks = std::min(grid_blocks(n), 1024);
  if (blocks > 0) {
    k_pcg_dot_triple<<<blocks, 256>>>(n, a0, b0, a1, b1, a2, b2, g.d_double_slots.data());
  }
  double val = 0.0;
  cudaMemcpy(&val, g.d_double_slots.data(), sizeof(double), cudaMemcpyDeviceToHost);
  return val;
}

/** 4-level Tile-Aligned Galerkin Multigrid V-Cycle (`z = M^-1 r`), strictly SPD. */
static void gpu_mg_vcycle(GpuSparseGrid &g, const float *r_in, float *z_out)
{
  const int nt = g.topo.num_tiles;
  const int n0 = nt * 512;
  const int n1 = nt * 64;
  const int n2 = nt * 8;
  const int n3 = nt;
  constexpr float omega = 2.0f / 3.0f;

  /* Level 0 pre-smooth (2 symmetric damped-Jacobi sweeps from 0). */
  k_mg_smooth_from_zero<<<grid_blocks(n0), 256>>>(
      n0, g.mg0.inv_diag.data(), r_in, g.mg0.x_alt.data(), omega);
  k_mg_smooth_jacobi<3><<<grid_blocks(n0), 256>>>(g.topo,
                                                  g.mg0.diag.data(),
                                                  g.mg0.inv_diag.data(),
                                                  g.mg0.px.data(),
                                                  g.mg0.py.data(),
                                                  g.mg0.pz.data(),
                                                  r_in,
                                                  g.mg0.x_alt.data(),
                                                  z_out,
                                                  omega);

  /* Restrict 0 -> 1. */
  k_mg_restrict_residual<3><<<grid_blocks(n1), 256>>>(g.topo,
                                                      g.mg0.diag.data(),
                                                      g.mg0.px.data(),
                                                      g.mg0.py.data(),
                                                      g.mg0.pz.data(),
                                                      r_in,
                                                      z_out,
                                                      g.mg1.rhs.data());

  /* Level 1 pre-smooth x2. */
  k_mg_smooth_from_zero<<<grid_blocks(n1), 256>>>(
      n1, g.mg1.inv_diag.data(), g.mg1.rhs.data(), g.mg1.x_alt.data(), omega);
  k_mg_smooth_jacobi<2><<<grid_blocks(n1), 256>>>(g.topo,
                                                  g.mg1.diag.data(),
                                                  g.mg1.inv_diag.data(),
                                                  g.mg1.px.data(),
                                                  g.mg1.py.data(),
                                                  g.mg1.pz.data(),
                                                  g.mg1.rhs.data(),
                                                  g.mg1.x_alt.data(),
                                                  g.mg1.x.data(),
                                                  omega);

  /* Restrict 1 -> 2. */
  k_mg_restrict_residual<2><<<grid_blocks(n2), 256>>>(g.topo,
                                                      g.mg1.diag.data(),
                                                      g.mg1.px.data(),
                                                      g.mg1.py.data(),
                                                      g.mg1.pz.data(),
                                                      g.mg1.rhs.data(),
                                                      g.mg1.x.data(),
                                                      g.mg2.rhs.data());

  /* Level 2 pre-smooth x2. */
  k_mg_smooth_from_zero<<<grid_blocks(n2), 256>>>(
      n2, g.mg2.inv_diag.data(), g.mg2.rhs.data(), g.mg2.x_alt.data(), omega);
  k_mg_smooth_jacobi<1><<<grid_blocks(n2), 256>>>(g.topo,
                                                  g.mg2.diag.data(),
                                                  g.mg2.inv_diag.data(),
                                                  g.mg2.px.data(),
                                                  g.mg2.py.data(),
                                                  g.mg2.pz.data(),
                                                  g.mg2.rhs.data(),
                                                  g.mg2.x_alt.data(),
                                                  g.mg2.x.data(),
                                                  omega);

  /* Restrict 2 -> 3. */
  k_mg_restrict_residual<1><<<grid_blocks(n3), 256>>>(g.topo,
                                                      g.mg2.diag.data(),
                                                      g.mg2.px.data(),
                                                      g.mg2.py.data(),
                                                      g.mg2.pz.data(),
                                                      g.mg2.rhs.data(),
                                                      g.mg2.x.data(),
                                                      g.mg3.rhs.data());

  /* Level 3 coarse solve (24 damped-Jacobi sweeps; shared-memory fast path for <= 2048 tiles). */
  constexpr int coarse_sweeps = 24;
  if (n3 <= 2048) {
    const int threads = std::min(256, std::max(32, n3));
    const size_t smem_bytes = size_t(n3) * 2 * sizeof(float);
    k_mg_solve_level3_shared<<<1, threads, smem_bytes>>>(g.topo,
                                                         g.mg3.diag.data(),
                                                         g.mg3.inv_diag.data(),
                                                         g.mg3.px.data(),
                                                         g.mg3.py.data(),
                                                         g.mg3.pz.data(),
                                                         g.mg3.rhs.data(),
                                                         g.mg3.x.data(),
                                                         coarse_sweeps,
                                                         omega);
  }
  else {
    k_mg_smooth_from_zero<<<grid_blocks(n3), 256>>>(
        n3, g.mg3.inv_diag.data(), g.mg3.rhs.data(), g.mg3.x.data(), omega);
    for (int s = 1; s < coarse_sweeps; ++s) {
      k_mg_smooth_jacobi<0><<<grid_blocks(n3), 256>>>(g.topo,
                                                      g.mg3.diag.data(),
                                                      g.mg3.inv_diag.data(),
                                                      g.mg3.px.data(),
                                                      g.mg3.py.data(),
                                                      g.mg3.pz.data(),
                                                      g.mg3.rhs.data(),
                                                      g.mg3.x.data(),
                                                      g.mg3.x_alt.data(),
                                                      omega);
      g.mg3.x.swap(g.mg3.x_alt);
    }
  }

  /* Prolongate 3 -> 2 & post-smooth x2. */
  k_mg_prolongate_add<0><<<grid_blocks(n2), 256>>>(
      g.topo, g.mg2.diag.data(), g.mg3.x.data(), g.mg2.x.data());
  k_mg_smooth_jacobi<1><<<grid_blocks(n2), 256>>>(g.topo,
                                                  g.mg2.diag.data(),
                                                  g.mg2.inv_diag.data(),
                                                  g.mg2.px.data(),
                                                  g.mg2.py.data(),
                                                  g.mg2.pz.data(),
                                                  g.mg2.rhs.data(),
                                                  g.mg2.x.data(),
                                                  g.mg2.x_alt.data(),
                                                  omega);
  k_mg_smooth_jacobi<1><<<grid_blocks(n2), 256>>>(g.topo,
                                                  g.mg2.diag.data(),
                                                  g.mg2.inv_diag.data(),
                                                  g.mg2.px.data(),
                                                  g.mg2.py.data(),
                                                  g.mg2.pz.data(),
                                                  g.mg2.rhs.data(),
                                                  g.mg2.x_alt.data(),
                                                  g.mg2.x.data(),
                                                  omega);

  /* Prolongate 2 -> 1 & post-smooth x2. */
  k_mg_prolongate_add<1><<<grid_blocks(n1), 256>>>(
      g.topo, g.mg1.diag.data(), g.mg2.x.data(), g.mg1.x.data());
  k_mg_smooth_jacobi<2><<<grid_blocks(n1), 256>>>(g.topo,
                                                  g.mg1.diag.data(),
                                                  g.mg1.inv_diag.data(),
                                                  g.mg1.px.data(),
                                                  g.mg1.py.data(),
                                                  g.mg1.pz.data(),
                                                  g.mg1.rhs.data(),
                                                  g.mg1.x.data(),
                                                  g.mg1.x_alt.data(),
                                                  omega);
  k_mg_smooth_jacobi<2><<<grid_blocks(n1), 256>>>(g.topo,
                                                  g.mg1.diag.data(),
                                                  g.mg1.inv_diag.data(),
                                                  g.mg1.px.data(),
                                                  g.mg1.py.data(),
                                                  g.mg1.pz.data(),
                                                  g.mg1.rhs.data(),
                                                  g.mg1.x_alt.data(),
                                                  g.mg1.x.data(),
                                                  omega);

  /* Prolongate 1 -> 0 & post-smooth x2. */
  k_mg_prolongate_add<2><<<grid_blocks(n0), 256>>>(
      g.topo, g.mg0.diag.data(), g.mg1.x.data(), z_out);
  k_mg_smooth_jacobi<3><<<grid_blocks(n0), 256>>>(g.topo,
                                                  g.mg0.diag.data(),
                                                  g.mg0.inv_diag.data(),
                                                  g.mg0.px.data(),
                                                  g.mg0.py.data(),
                                                  g.mg0.pz.data(),
                                                  r_in,
                                                  z_out,
                                                  g.mg0.x_alt.data(),
                                                  omega);
  k_mg_smooth_jacobi<3><<<grid_blocks(n0), 256>>>(g.topo,
                                                  g.mg0.diag.data(),
                                                  g.mg0.inv_diag.data(),
                                                  g.mg0.px.data(),
                                                  g.mg0.py.data(),
                                                  g.mg0.pz.data(),
                                                  r_in,
                                                  g.mg0.x_alt.data(),
                                                  z_out,
                                                  omega);
}

static bool gpu_solve_variational_pressure(GpuSparseGrid &g,
                                           const FlipCudaSolverConfig &cfg,
                                           const bool has_boundaries,
                                           const float dt_sub,
                                           const bool write_to_visc,
                                           const bool allow_warm_start,
                                           FlipCudaStepStats *stats,
                                           std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0 || dt_sub <= 1.0e-12f) {
    return true;
  }
  const int nvox = nt * TILE_VOXELS;
  const float rho0 = fmaxf(cfg.density, 1.0e-3f);
  const float p_scale = dt_sub / (rho0 * cfg.dx);
  const float inv_p_scale = (rho0 * cfg.dx) / dt_sub;

  cudaMemset(g.wall_detached.data(), 0, nvox * sizeof(uint8_t));

  const int max_wall_passes = (!write_to_visc && cfg.wall_separation) ? 3 : 1;
  bool warm = allow_warm_start && cfg.warm_start_pressure && !write_to_visc;
  int total_iters = 0;
  double final_rel_res = 0.0;
  bool converged = true;
  bool breakdown = false;
  int fluid_cells = 0;
  double mean_div_before = 0.0;
  double max_div_before = 0.0;

  for (int wpass = 0; wpass < max_wall_passes; ++wpass) {
    const auto t_build0 = Clock::now();
    k_pressure_build_proj_sdf<<<nt, TILE_VOXELS>>>(
        g.topo,
        g.phi_surface.data(),
        g.phi_solid.data(),
        cfg.implicit_box_domain ? nullptr : g.phi_domain.data(),
        has_boundaries ? g.phi_pressuresurface.data() : nullptr,
        (wpass > 0) ? g.wall_detached.data() : nullptr,
        cfg.surface_extrapolation,
        g.phi_proj.data());

    /* Reset pre-projection divergence counters. */
    cudaMemset(g.d_int_slots.data(), 0, 4 * sizeof(int32_t));
    cudaMemset(g.d_double_slots.data(), 0, 2 * sizeof(double));
    cudaMemset(g.d_float_slots.data(), 0, 2 * sizeof(float));

    k_pressure_assemble_variational<<<nt, TILE_VOXELS>>>(
        g.topo,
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
        &g.d_int_slots.data()[0],
        &g.d_double_slots.data()[0],
        &g.d_float_slots.data()[0]);

    int32_t fc_host = 0;
    double div_sum_host = 0.0;
    float div_max_host = 0.0f;
    cudaMemcpy(&fc_host, &g.d_int_slots.data()[0], sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (wpass == 0) {
      cudaMemcpy(&div_sum_host, &g.d_double_slots.data()[0], sizeof(double), cudaMemcpyDeviceToHost);
      cudaMemcpy(&div_max_host, &g.d_float_slots.data()[0], sizeof(float), cudaMemcpyDeviceToHost);
      fluid_cells = fc_host;
      mean_div_before = (fc_host > 0) ? (div_sum_host / double(fc_host)) : 0.0;
      max_div_before = double(div_max_host);
    }

    if (fc_host <= 0) {
      cudaMemset(g.mg0.x.data(), 0, nvox * sizeof(float));
      break;
    }

    /* Gauge fixing for completely sealed fluid domains. */
    const int32_t init_first_dof = INT_MAX;
    const int32_t init_has_dir = 0;
    cudaMemcpy(&g.d_int_slots.data()[1], &init_first_dof, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(&g.d_int_slots.data()[2], &init_has_dir, sizeof(int32_t), cudaMemcpyHostToDevice);
    k_pressure_pin_sealed_check<<<grid_blocks(nvox), 256>>>(nvox,
                                                            g.is_dof.data(),
                                                            g.mg0.dir_excess.data(),
                                                            &g.d_int_slots.data()[1],
                                                            &g.d_int_slots.data()[2]);
    k_pressure_apply_pin<<<1, 1>>>(&g.d_int_slots.data()[1],
                                   &g.d_int_slots.data()[2],
                                   g.mg0.diag.data(),
                                   g.mg0.dir_excess.data(),
                                   g.mg0.inv_diag.data());

    /* Build 4-level Galerkin MG hierarchy if enabled. */
    if (cfg.use_multigrid_preconditioner) {
      const int n1 = nt * 64;
      const int n2 = nt * 8;
      const int n3 = nt;
      k_mg_build_coarse_offdiag<3><<<grid_blocks(n1), 256>>>(g.topo,
                                                             g.mg0.dir_excess.data(),
                                                             g.mg0.px.data(),
                                                             g.mg0.py.data(),
                                                             g.mg0.pz.data(),
                                                             g.mg1.dir_excess.data(),
                                                             g.mg1.px.data(),
                                                             g.mg1.py.data(),
                                                             g.mg1.pz.data());
      k_mg_finalize_coarse_diag<2><<<grid_blocks(n1), 256>>>(g.topo,
                                                             g.mg1.dir_excess.data(),
                                                             g.mg1.px.data(),
                                                             g.mg1.py.data(),
                                                             g.mg1.pz.data(),
                                                             g.mg1.diag.data(),
                                                             g.mg1.inv_diag.data());

      k_mg_build_coarse_offdiag<2><<<grid_blocks(n2), 256>>>(g.topo,
                                                             g.mg1.dir_excess.data(),
                                                             g.mg1.px.data(),
                                                             g.mg1.py.data(),
                                                             g.mg1.pz.data(),
                                                             g.mg2.dir_excess.data(),
                                                             g.mg2.px.data(),
                                                             g.mg2.py.data(),
                                                             g.mg2.pz.data());
      k_mg_finalize_coarse_diag<1><<<grid_blocks(n2), 256>>>(g.topo,
                                                             g.mg2.dir_excess.data(),
                                                             g.mg2.px.data(),
                                                             g.mg2.py.data(),
                                                             g.mg2.pz.data(),
                                                             g.mg2.diag.data(),
                                                             g.mg2.inv_diag.data());

      k_mg_build_coarse_offdiag<1><<<grid_blocks(n3), 256>>>(g.topo,
                                                             g.mg2.dir_excess.data(),
                                                             g.mg2.px.data(),
                                                             g.mg2.py.data(),
                                                             g.mg2.pz.data(),
                                                             g.mg3.dir_excess.data(),
                                                             g.mg3.px.data(),
                                                             g.mg3.py.data(),
                                                             g.mg3.pz.data());
      k_mg_finalize_coarse_diag<0><<<grid_blocks(n3), 256>>>(g.topo,
                                                             g.mg3.dir_excess.data(),
                                                             g.mg3.px.data(),
                                                             g.mg3.py.data(),
                                                             g.mg3.pz.data(),
                                                             g.mg3.diag.data(),
                                                             g.mg3.inv_diag.data());
    }
    if (!write_to_visc && stats != nullptr) {
      stats->pressure_build_ms += elapsed_ms(t_build0);
    }

    const auto t_solve0 = Clock::now();
    /* Initialize solution vector x. */
    if (wpass == 0) {
      if (warm) {
        k_scale_float<<<grid_blocks(nvox), 256>>>(
            g.pressure.data(), g.mg0.x.data(), nvox, p_scale);
      }
      else {
        cudaMemset(g.mg0.x.data(), 0, nvox * sizeof(float));
      }
    }

    /* Mask initial x to active DOFs by computing r = b - A*x (inactive entries in A are 0). */
    const double rhs_norm = std::sqrt(
        gpu_dot_pair(g, nvox, g.mg0.rhs.data(), g.mg0.rhs.data()));
    if (rhs_norm <= 1.0e-15) {
      cudaMemset(g.mg0.x.data(), 0, nvox * sizeof(float));
      final_rel_res = 0.0;
      converged = true;
      break;
    }

    if (warm || wpass > 0) {
      k_spmv_level<3><<<grid_blocks(nvox), 256>>>(g.topo,
                                                  g.mg0.diag.data(),
                                                  g.mg0.px.data(),
                                                  g.mg0.py.data(),
                                                  g.mg0.pz.data(),
                                                  g.mg0.x.data(),
                                                  g.pcg_ap.data());
      k_pcg_init_residual<<<grid_blocks(nvox), 256>>>(
          nvox, g.mg0.rhs.data(), g.pcg_ap.data(), g.pcg_r.data());
      const double warm_res = std::sqrt(gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data()));
      if (!std::isfinite(warm_res) || warm_res > rhs_norm * 1.5) {
        cudaMemset(g.mg0.x.data(), 0, nvox * sizeof(float));
        cudaMemcpy(g.pcg_r.data(), g.mg0.rhs.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      }
    }
    else {
      cudaMemcpy(g.pcg_r.data(), g.mg0.rhs.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    const double tol = std::max(double(cfg.pressure_tolerance), 1.0e-9);
    const double abs_tol = std::max(tol * rhs_norm, 1.0e-12);
    double r_norm = std::sqrt(gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data()));
    final_rel_res = r_norm / rhs_norm;
    converged = (r_norm <= abs_tol);

    if (!converged) {
      if (cfg.use_multigrid_preconditioner) {
        gpu_mg_vcycle(g, g.pcg_r.data(), g.pcg_z.data());
      }
      else {
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
            nvox, g.mg0.inv_diag.data(), g.pcg_r.data(), g.pcg_z.data());
      }
      cudaMemcpy(g.pcg_p.data(), g.pcg_z.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      double rz = gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_z.data());

      const int max_it = std::max(1, cfg.pressure_max_iterations);
      for (int it = 0; it < max_it; ++it) {
        if (!std::isfinite(rz) || rz <= 1.0e-30) {
          if (r_norm > abs_tol) {
            breakdown = true;
          }
          break;
        }
        k_spmv_level<3><<<grid_blocks(nvox), 256>>>(g.topo,
                                                    g.mg0.diag.data(),
                                                    g.mg0.px.data(),
                                                    g.mg0.py.data(),
                                                    g.mg0.pz.data(),
                                                    g.pcg_p.data(),
                                                    g.pcg_ap.data());
        const double pAp = gpu_dot_pair(g, nvox, g.pcg_p.data(), g.pcg_ap.data());
        if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
          breakdown = true;
          break;
        }
        const float alpha = float(rz / pAp);
        k_pcg_update_xr<<<grid_blocks(nvox), 256>>>(
            nvox, alpha, g.pcg_p.data(), g.pcg_ap.data(), g.mg0.x.data(), g.pcg_r.data());
        total_iters++;

        r_norm = std::sqrt(gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_r.data()));
        final_rel_res = r_norm / rhs_norm;
        if (r_norm <= abs_tol) {
          converged = true;
          break;
        }

        if (cfg.use_multigrid_preconditioner) {
          gpu_mg_vcycle(g, g.pcg_r.data(), g.pcg_z.data());
        }
        else {
          k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
              nvox, g.mg0.inv_diag.data(), g.pcg_r.data(), g.pcg_z.data());
        }
        const double rz_new = gpu_dot_pair(g, nvox, g.pcg_r.data(), g.pcg_z.data());
        if (!std::isfinite(rz_new) || rz_new <= 0.0) {
          breakdown = true;
          break;
        }
        const float beta = float(rz_new / rz);
        k_pcg_update_p<<<grid_blocks(nvox), 256>>>(nvox, beta, g.pcg_z.data(), g.pcg_p.data());
        rz = rz_new;
      }
    }
    if (!write_to_visc && stats != nullptr) {
      stats->pressure_solve_ms += elapsed_ms(t_solve0);
    }

    /* Check negative-pressure wall detachment. */
    if (wpass + 1 < max_wall_passes && converged) {
      cudaMemset(&g.d_int_slots.data()[3], 0, sizeof(int32_t));
      const float neg_thresh = 1.0e-2f * rho0 * cfg.dx * p_scale;
      k_pressure_wall_separation<<<grid_blocks(nvox), 256>>>(nvox,
                                                             g.is_dof.data(),
                                                             g.touches_wall.data(),
                                                             g.mg0.x.data(),
                                                             neg_thresh,
                                                             g.wall_detached.data(),
                                                             &g.d_int_slots.data()[3]);
      int32_t detached_now = 0;
      cudaMemcpy(&detached_now, &g.d_int_slots.data()[3], sizeof(int32_t), cudaMemcpyDeviceToHost);
      if (detached_now <= 0) {
        break;
      }
      warm = true;
    }
    else {
      break;
    }
  }

  /* Project MAC velocity and measure post-projection divergence. */
  const auto t_proj0 = Clock::now();
  k_pressure_project_velocity<<<nt, TILE_VOXELS>>>(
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
      g.valid_w.data());

  if (!write_to_visc && stats != nullptr) {
    cudaMemset(g.d_double_slots.data(), 0, sizeof(double));
    cudaMemset(g.d_float_slots.data(), 0, sizeof(float));
    k_pressure_measure_post_div<<<nt, TILE_VOXELS>>>(g.topo,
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
    double div_after_sum = 0.0;
    float div_after_max = 0.0f;
    cudaMemcpy(&div_after_sum, &g.d_double_slots.data()[0], sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&div_after_max, &g.d_float_slots.data()[0], sizeof(float), cudaMemcpyDeviceToHost);

    stats->pressure_project_ms += elapsed_ms(t_proj0);
    stats->fluid_cells = fluid_cells;
    stats->pressure_iterations += total_iters;
    stats->pressure_relative_residual = final_rel_res;
    stats->mean_div_before = mean_div_before;
    stats->max_div_before = max_div_before;
    stats->mean_div_after = (fluid_cells > 0) ? (div_after_sum / double(fluid_cells)) : 0.0;
    stats->max_div_after = double(div_after_max);
    stats->pressure_converged = stats->pressure_converged && converged;
    stats->pressure_breakdown = stats->pressure_breakdown || breakdown;
  }

  return check_cuda(cudaGetLastError(), "solve_variational_pressure", r_error);
}

static bool gpu_solve_variational_viscosity(GpuSparseGrid &g,
                                            const FlipCudaSolverConfig &cfg,
                                            const bool has_boundaries,
                                            const float dt_sub,
                                            FlipCudaStepStats *stats,
                                            std::string &r_error)
{
  const int nt = g.topo.num_tiles;
  if (nt <= 0 || dt_sub <= 1.0e-12f) {
    return true;
  }
  const int nvox = nt * TILE_VOXELS;
  float max_mu = cfg.viscosity;
  if (cfg.varying_viscosity) {
    cudaMemset(g.d_float_slots.data(), 0, sizeof(float));
    k_reduce_max_float<<<std::min(grid_blocks(nvox), 1024), 256>>>(
        nvox, g.viscosity_cell.data(), g.d_float_slots.data());
    cudaMemcpy(&max_mu, g.d_float_slots.data(), sizeof(float), cudaMemcpyDeviceToHost);
  }
  if (max_mu <= 1.0e-5f) {
    cudaMemset(g.visc_pressure.data(), 0, nvox * sizeof(float));
    return true;
  }

  const auto t0 = Clock::now();
  /* Optional pre-viscosity divergence projection into `visc_pressure` + 2-layer halo extrap. */
  if (cfg.pre_project_viscosity) {
    if (!gpu_solve_variational_pressure(
            g, cfg, has_boundaries, dt_sub, true, false, nullptr, r_error))
    {
      return false;
    }
    if (!gpu_extrapolate_mac(g, 2, false, (cfg.velocity_transfer == 1), has_boundaries, r_error)) {
      return false;
    }
  }
  else {
    cudaMemset(g.visc_pressure.data(), 0, nvox * sizeof(float));
  }

  /* Optional tangential wall slip velocity (`gasSlipOnCollision`). */
  const float *s_u = g.solid_u.data();
  const float *s_v = g.solid_v.data();
  const float *s_w = g.solid_w.data();
  if (cfg.enable_slip && cfg.slip_scale > 0.0f) {
    cudaMemcpy(g.slip_u.data(), g.solid_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(g.slip_v.data(), g.solid_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(g.slip_w.data(), g.solid_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
    k_stick_or_slip_collision<<<nt, TILE_VOXELS>>>(g.topo,
                                                   g.phi_solid.data(),
                                                   g.solid_vel_cell.data(),
                                                   g.vel_u.data(),
                                                   g.vel_v.data(),
                                                   g.vel_w.data(),
                                                   g.slip_u.data(),
                                                   g.slip_v.data(),
                                                   g.slip_w.data(),
                                                   cfg.slip_scale,
                                                   fmaxf(cfg.stick_cells, 1.0f),
                                                   0.9f,
                                                   true);
    s_u = g.slip_u.data();
    s_v = g.slip_v.data();
    s_w = g.slip_w.data();
  }

  const float dt_inv_dx2 = dt_sub / (cfg.dx * cfg.dx);
  k_viscosity_prepare_stencils<<<nt, TILE_VOXELS>>>(g.topo,
                                                    g.phi_surface.data(),
                                                    g.phi_solid.data(),
                                                    g.viscosity_cell.data(),
                                                    cfg.viscosity,
                                                    cfg.varying_viscosity,
                                                    g.visc_vol_c.data(),
                                                    g.visc_mu_c.data(),
                                                    g.visc_mv_xy.data(),
                                                    g.visc_mv_xz.data(),
                                                    g.visc_mv_yz.data());
  k_viscosity_fill_dirichlet_bc<<<grid_blocks(nvox), 256>>>(nvox,
                                                            g.open_u.data(),
                                                            g.open_v.data(),
                                                            g.open_w.data(),
                                                            s_u,
                                                            s_v,
                                                            s_w,
                                                            g.visc_bc_u.data(),
                                                            g.visc_bc_v.data(),
                                                            g.visc_bc_w.data());
  k_viscosity_build_system<<<nt, TILE_VOXELS>>>(g.topo,
                                                g.open_u.data(),
                                                g.open_v.data(),
                                                g.open_w.data(),
                                                g.surf_u.data(),
                                                g.surf_v.data(),
                                                g.surf_w.data(),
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
                                                g.visc_x_w.data());

  const double rhs_norm = std::sqrt(gpu_dot_triple(g,
                                                   nvox,
                                                   g.visc_rhs_u.data(),
                                                   g.visc_rhs_u.data(),
                                                   g.visc_rhs_v.data(),
                                                   g.visc_rhs_v.data(),
                                                   g.visc_rhs_w.data(),
                                                   g.visc_rhs_w.data()));
  int iters = 0;
  double rel_res = 0.0;
  bool converged = true;
  bool breakdown = false;

  if (rhs_norm > 1.0e-15) {
    /* Initial residual r = b - A*x0 (warm-started from u*). */
    k_viscosity_spmv<<<nt, TILE_VOXELS>>>(g.topo,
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
                                          g.visc_ap_w.data());
    k_pcg_init_residual<<<grid_blocks(nvox), 256>>>(
        nvox, g.visc_rhs_u.data(), g.visc_ap_u.data(), g.visc_r_u.data());
    k_pcg_init_residual<<<grid_blocks(nvox), 256>>>(
        nvox, g.visc_rhs_v.data(), g.visc_ap_v.data(), g.visc_r_v.data());
    k_pcg_init_residual<<<grid_blocks(nvox), 256>>>(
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
                                             g.visc_r_w.data()));
    rel_res = r_norm / rhs_norm;
    converged = (r_norm <= abs_tol);

    if (!converged) {
      k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
          nvox, g.visc_invd_u.data(), g.visc_r_u.data(), g.visc_z_u.data());
      k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
          nvox, g.visc_invd_v.data(), g.visc_r_v.data(), g.visc_z_v.data());
      k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
          nvox, g.visc_invd_w.data(), g.visc_r_w.data(), g.visc_z_w.data());
      cudaMemcpy(g.visc_p_u.data(), g.visc_z_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.visc_p_v.data(), g.visc_z_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.visc_p_w.data(), g.visc_z_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);

      double rz = gpu_dot_triple(g,
                                 nvox,
                                 g.visc_r_u.data(),
                                 g.visc_z_u.data(),
                                 g.visc_r_v.data(),
                                 g.visc_z_v.data(),
                                 g.visc_r_w.data(),
                                 g.visc_z_w.data());
      const int max_it = std::max(1, cfg.viscosity_max_iterations);
      for (int it = 0; it < max_it; ++it) {
        if (!std::isfinite(rz) || rz <= 1.0e-30) {
          if (r_norm > abs_tol) {
            breakdown = true;
          }
          break;
        }
        k_viscosity_spmv<<<nt, TILE_VOXELS>>>(g.topo,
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
                                              g.visc_ap_w.data());
        const double pAp = gpu_dot_triple(g,
                                          nvox,
                                          g.visc_p_u.data(),
                                          g.visc_ap_u.data(),
                                          g.visc_p_v.data(),
                                          g.visc_ap_v.data(),
                                          g.visc_p_w.data(),
                                          g.visc_ap_w.data());
        if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
          breakdown = true;
          break;
        }
        const float alpha = float(rz / pAp);
        k_pcg_update_xr<<<grid_blocks(nvox), 256>>>(
            nvox, alpha, g.visc_p_u.data(), g.visc_ap_u.data(), g.visc_x_u.data(), g.visc_r_u.data());
        k_pcg_update_xr<<<grid_blocks(nvox), 256>>>(
            nvox, alpha, g.visc_p_v.data(), g.visc_ap_v.data(), g.visc_x_v.data(), g.visc_r_v.data());
        k_pcg_update_xr<<<grid_blocks(nvox), 256>>>(
            nvox, alpha, g.visc_p_w.data(), g.visc_ap_w.data(), g.visc_x_w.data(), g.visc_r_w.data());
        iters++;

        r_norm = std::sqrt(gpu_dot_triple(g,
                                          nvox,
                                          g.visc_r_u.data(),
                                          g.visc_r_u.data(),
                                          g.visc_r_v.data(),
                                          g.visc_r_v.data(),
                                          g.visc_r_w.data(),
                                          g.visc_r_w.data()));
        rel_res = r_norm / rhs_norm;
        if (r_norm <= abs_tol) {
          converged = true;
          break;
        }
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
            nvox, g.visc_invd_u.data(), g.visc_r_u.data(), g.visc_z_u.data());
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
            nvox, g.visc_invd_v.data(), g.visc_r_v.data(), g.visc_z_v.data());
        k_pcg_jacobi_apply<<<grid_blocks(nvox), 256>>>(
            nvox, g.visc_invd_w.data(), g.visc_r_w.data(), g.visc_z_w.data());
        const double rz_new = gpu_dot_triple(g,
                                             nvox,
                                             g.visc_r_u.data(),
                                             g.visc_z_u.data(),
                                             g.visc_r_v.data(),
                                             g.visc_z_v.data(),
                                             g.visc_r_w.data(),
                                             g.visc_z_w.data());
        if (!std::isfinite(rz_new) || rz_new <= 0.0) {
          breakdown = true;
          break;
        }
        const float beta = float(rz_new / rz);
        k_pcg_update_p<<<grid_blocks(nvox), 256>>>(nvox, beta, g.visc_z_u.data(), g.visc_p_u.data());
        k_pcg_update_p<<<grid_blocks(nvox), 256>>>(nvox, beta, g.visc_z_v.data(), g.visc_p_v.data());
        k_pcg_update_p<<<grid_blocks(nvox), 256>>>(nvox, beta, g.visc_z_w.data(), g.visc_p_w.data());
        rz = rz_new;
      }
    }

    k_viscosity_commit<<<grid_blocks(nvox), 256>>>(nvox,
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
  return check_cuda(cudaGetLastError(), "solve_variational_viscosity", r_error);
}

/** Rebuild sparse 8x8x8 active tile topology in VRAM, preserving dynamic state & input VDBs. */
static bool gpu_activate_sparse_tiles(GpuSparseGrid &g,
                                      const GpuInputVdbGrid &in_vdb,
                                      const GpuParticleBuffers &pt,
                                      const FlipCudaSolverConfig &cfg,
                                      const bool has_boundaries,
                                      const bool has_force,
                                      const bool has_viscosity,
                                      const float dt_sub,
                                      const float sdf_bg,
                                      const bool is_first_substep,
                                      std::string &r_error)
{
  const int3 min_tile = make_int3(floor_div8(cfg.domain_min_cell.x) - 1,
                                  floor_div8(cfg.domain_min_cell.y) - 1,
                                  floor_div8(cfg.domain_min_cell.z) - 1);
  const int3 max_tile = make_int3(floor_div8(cfg.domain_max_cell.x - 1) + 1,
                                  floor_div8(cfg.domain_max_cell.y - 1) + 1,
                                  floor_div8(cfg.domain_max_cell.z - 1) + 1);
  const int box_tiles_x = std::max(1, max_tile.x - min_tile.x + 1);
  const int box_tiles_y = std::max(1, max_tile.y - min_tile.y + 1);
  const int box_tiles_z = std::max(1, max_tile.z - min_tile.z + 1);
  const int64_t box_total_tiles = int64_t(box_tiles_x) * box_tiles_y * box_tiles_z;

  const int est_tiles = std::max<int>(
      1024,
      std::max<int>(g.topo.num_tiles * 2,
                    std::max<int>(in_vdb.topo.num_tiles * 2,
                                  int(std::min<int64_t>(box_total_tiles, 262144)))));
  const uint32_t build_cap = next_pow2_u32(std::min<uint32_t>(uint32_t(est_tiles) * 8u, 1u << 22));
  const uint32_t build_mask = build_cap - 1u;

  if (!g.build_keys_a.ensure(build_cap) || !g.build_keys_b.ensure(build_cap) ||
      !g.valid_flags.ensure(build_cap) || !g.compact_keys.ensure(build_cap) ||
      !g.sorted_keys.ensure(build_cap) || !g.d_num_selected.ensure(1))
  {
    r_error = "FLIP CUDA: failed allocating tile activation hash buffers";
    return false;
  }

  /* Clear seed hash table to EMPTY_TILE_KEY (~0ULL). */
  cudaMemset(g.build_keys_a.data(), 0xFF, build_cap * sizeof(uint64_t));

  const bool clamp_box = cfg.implicit_box_domain;
  if (!cfg.dynamic_resize && cfg.implicit_box_domain && box_total_tiles <= 262144) {
    k_insert_box_tiles<<<grid_blocks(int(box_total_tiles)), 256>>>(
        min_tile, max_tile, g.build_keys_a.data(), build_mask);
  }
  else {
    if (pt.count > 0) {
      k_insert_particle_tiles<<<grid_blocks(pt.count), 256>>>(pt.pos.data(),
                                                              pt.vel.data(),
                                                              pt.count,
                                                              to_f3(cfg.origin),
                                                              1.0f / cfg.dx,
                                                              dt_sub,
                                                              clamp_box,
                                                              min_tile,
                                                              max_tile,
                                                              g.build_keys_a.data(),
                                                              build_mask);
    }
    if (in_vdb.topo.num_tiles > 0) {
      k_insert_tile_coords<<<grid_blocks(in_vdb.topo.num_tiles), 256>>>(
          in_vdb.tile_coords.data(),
          in_vdb.topo.num_tiles,
          clamp_box,
          min_tile,
          max_tile,
          g.build_keys_a.data(),
          build_mask);
    }
    if (g.topo.num_tiles > 0) {
      const float keep_thresh = cfg.enable_narrow_band ?
                                    ((cfg.narrow_band_width + 2.0f) * cfg.dx) :
                                    (2.0f * cfg.dx);
      k_insert_active_fluid_tiles<<<g.topo.num_tiles, TILE_VOXELS>>>(
          g.tile_coords.data(),
          g.phi_surface.data(),
          g.topo.num_tiles,
          keep_thresh,
          cfg.implicit_box_domain,
          to_i3(cfg.domain_min_cell),
          to_i3(cfg.domain_max_cell),
          g.build_keys_a.data(),
          build_mask);
    }
    if (cfg.enable_waterline && cfg.implicit_box_domain && box_total_tiles <= 262144) {
      k_insert_box_tiles<<<grid_blocks(int(box_total_tiles)), 256>>>(
          min_tile, max_tile, g.build_keys_a.data(), build_mask);
    }
  }

  /* Dilate active tiles by >= 1 halo tile (so upper MAC faces & extrapolation stencil always exist). */
  const int extrap_cells = std::max(cfg.extrapolation_layers,
                                    cfg.auto_extrapolate_cfl ?
                                        int(std::ceil(1.25f * cfg.cfl_number)) + 2 :
                                        0);
  const int dilation_tiles = std::min(
      2,
      std::max(1,
               (std::max(extrap_cells,
                         cfg.enable_narrow_band ? int(std::ceil(cfg.narrow_band_width)) : 2) +
                2 + 7) /
                   8));

  cudaMemset(g.build_keys_b.data(), 0xFF, build_cap * sizeof(uint64_t));
  k_dilate_hash_tiles<<<grid_blocks(build_cap), 256>>>(g.build_keys_a.data(),
                                                       build_cap,
                                                       dilation_tiles,
                                                       clamp_box,
                                                       min_tile,
                                                       max_tile,
                                                       g.build_keys_b.data(),
                                                       build_mask);

  k_mark_valid_hash_slots<<<grid_blocks(build_cap), 256>>>(
      g.build_keys_b.data(), g.valid_flags.data(), build_cap);

  size_t temp_bytes = 0;
  cub::DeviceSelect::Flagged(nullptr,
                             temp_bytes,
                             g.build_keys_b.data(),
                             g.valid_flags.data(),
                             g.compact_keys.data(),
                             g.d_num_selected.data(),
                             int(build_cap));
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in tile compaction";
    return false;
  }
  cub::DeviceSelect::Flagged(g.cub_temp.data(),
                             temp_bytes,
                             g.build_keys_b.data(),
                             g.valid_flags.data(),
                             g.compact_keys.data(),
                             g.d_num_selected.data(),
                             int(build_cap));

  int32_t new_num_tiles = 0;
  cudaMemcpy(&new_num_tiles, g.d_num_selected.data(), sizeof(int32_t), cudaMemcpyDeviceToHost);

  if (new_num_tiles <= 0) {
    g.topo.num_tiles = 0;
    return true;
  }

  /* Sort tile keys deterministically. */
  temp_bytes = 0;
  cub::DeviceRadixSort::SortKeys(
      nullptr, temp_bytes, g.compact_keys.data(), g.sorted_keys.data(), new_num_tiles);
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in tile sort";
    return false;
  }
  cub::DeviceRadixSort::SortKeys(
      g.cub_temp.data(), temp_bytes, g.compact_keys.data(), g.sorted_keys.data(), new_num_tiles);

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
  k_fill_empty_hash<<<grid_blocks(new_hcap), 256>>>(
      g.hash_keys.data(), g.hash_ids.data(), new_hcap);
  k_populate_tile_table<<<grid_blocks(new_num_tiles), 256>>>(g.sorted_keys.data(),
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

  k_build_tile_neighbors27<<<grid_blocks(new_num_tiles), 256>>>(g.topo, g.tile_neighbors.data());

  if (!g.ensure_voxels(new_num_tiles,
                       has_boundaries,
                       has_force,
                       has_viscosity,
                       cfg.use_multigrid_preconditioner))
  {
    r_error = "FLIP CUDA: failed allocating sparse voxel buffers";
    return false;
  }

  const int nt = new_num_tiles;
  const int nvox = nt * TILE_VOXELS;

  /* Transfer state fields from previous substep (or input VDBs on substep 0). */
  if (had_prev) {
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, g.prev_topo, g.prev_phi_surface.data(), g.phi_surface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, g.prev_topo, g.prev_vel_u.data(), g.vel_u.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, g.prev_topo, g.prev_vel_v.data(), g.vel_v.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, g.prev_topo, g.prev_vel_w.data(), g.vel_w.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, g.prev_topo, g.prev_pressure.data(), g.pressure.data(), 0.0f);
    for (auto &ps : g.paired_scalars) {
      k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
          g.topo, g.prev_topo, ps.prev_data.data(), ps.data.data(), 0.0f);
    }
    for (auto &pv : g.paired_vec3s) {
      k_transfer_vec3_tiles<<<nt, TILE_VOXELS>>>(
          g.topo, g.prev_topo, pv.prev_data.data(), pv.data.data(), make_float3(0, 0, 0));
    }
  }
  else {
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_surface ? in_vdb.phi_surface.data() : nullptr, g.phi_surface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_u.data() : nullptr, g.vel_u.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_v.data() : nullptr, g.vel_v.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_vel ? in_vdb.vel_w.data() : nullptr, g.vel_w.data(), 0.0f);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_pressure ? in_vdb.pressure.data() : nullptr, g.pressure.data(), 0.0f);
    for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
      const float *src = (i < in_vdb.paired_scalar_in.size()) ? in_vdb.paired_scalar_in[i].data() :
                                                                nullptr;
      k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
          g.topo, in_vdb.topo, src, g.paired_scalars[i].data.data(), 0.0f);
    }
    for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
      const float3 *src = (i < in_vdb.paired_vec3_in.size()) ? in_vdb.paired_vec3_in[i].data() :
                                                               nullptr;
      k_transfer_vec3_tiles<<<nt, TILE_VOXELS>>>(
          g.topo, in_vdb.topo, src, g.paired_vec3s[i].data.data(), make_float3(0, 0, 0));
    }
  }

  /* Populate static domain / boundary / force channels from input VDB hash table. */
  if (!cfg.implicit_box_domain) {
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_domain ? in_vdb.phi_domain.data() : nullptr, g.phi_domain.data(), sdf_bg);
  }
  if (has_boundaries) {
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_source ? in_vdb.phi_source.data() : nullptr, g.phi_source.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_sink ? in_vdb.phi_sink.data() : nullptr, g.phi_sink.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_velsurface ? in_vdb.phi_velsurface.data() : nullptr, g.phi_velsurface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_guidingsurface ? in_vdb.phi_guidingsurface.data() : nullptr, g.phi_guidingsurface.data(), sdf_bg);
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_pressuresurface ? in_vdb.phi_pressuresurface.data() : nullptr, g.phi_pressuresurface.data(), sdf_bg);
    k_transfer_vec3_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_boundary_vel ? in_vdb.boundary_vel.data() : nullptr, g.boundary_vel.data(), make_float3(0, 0, 0));
    k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_boundary_pressure ? in_vdb.boundary_pressure.data() : nullptr, g.boundary_pressure.data(), 0.0f);

    if (cfg.enable_waterline) {
      k_init_waterline_boundary<<<nt, TILE_VOXELS>>>(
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
    k_transfer_vec3_tiles<<<nt, TILE_VOXELS>>>(
        g.topo, in_vdb.topo, in_vdb.has_force ? in_vdb.force_vec.data() : nullptr, g.force_cell.data(), make_float3(0, 0, 0));
  }

  /* Initialize default density / viscosity / divergence fields. */
  k_fill_float<<<grid_blocks(nvox), 256>>>(g.density_cell.data(), nvox, cfg.density);
  k_fill_float<<<grid_blocks(nvox), 256>>>(g.viscosity_cell.data(), nvox, cfg.viscosity);
  cudaMemset(g.goal_div.data(), 0, nvox * sizeof(float));
  (void)is_first_substep;

  return check_cuda(cudaGetLastError(), "activate_sparse_tiles", r_error);
}

static bool gpu_compact_alive_particles(GpuSparseGrid &g,
                                        GpuParticleBuffers &pt,
                                        GpuParticleBuffers &pt_alt,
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
  k_extract_alive_flags<<<grid_blocks(n), 256>>>(pt.alive.data(), g.alive_flags.data(), n);

  size_t temp_bytes = 0;
  cub::DeviceScan::ExclusiveSum(
      nullptr, temp_bytes, g.alive_flags.data(), g.alive_offsets.data(), n);
  if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
    r_error = "FLIP CUDA: OOM cub temp in compaction scan";
    return false;
  }
  cub::DeviceScan::ExclusiveSum(
      g.cub_temp.data(), temp_bytes, g.alive_flags.data(), g.alive_offsets.data(), n);

  int32_t last_off = 0;
  int32_t last_flag = 0;
  cudaMemcpy(&last_off, &g.alive_offsets.data()[n - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(&last_flag, &g.alive_flags.data()[n - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
  const int surviving = last_off + last_flag;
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
  k_compact_particles<<<grid_blocks(n), 256>>>(pt.view(), pt_alt.view(), g.alive_offsets.data());
  for (size_t i = 0; i < pt.paired_floats.size(); ++i) {
    k_compact_float_array<<<grid_blocks(n), 256>>>(pt.paired_floats[i].data(),
                                                   pt.alive.data(),
                                                   g.alive_offsets.data(),
                                                   n,
                                                   pt_alt.paired_floats[i].data());
  }
  for (size_t i = 0; i < pt.paired_vec3s.size(); ++i) {
    k_compact_vec3_array<<<grid_blocks(n), 256>>>(pt.paired_vec3s[i].data(),
                                                  pt.alive.data(),
                                                  g.alive_offsets.data(),
                                                  n,
                                                  pt_alt.paired_vec3s[i].data());
  }
  pt.swap_all(pt_alt);
  return check_cuda(cudaGetLastError(), "compact_alive_particles", r_error);
}

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Public Entry Points (`flip_solver_cuda_is_available` & `flip_solver_cuda_step`)
 * \{ */

bool flip_solver_cuda_is_available()
{
  static std::mutex init_mutex;
  static bool checked = false;
  static bool available = false;
  std::lock_guard<std::mutex> lock(init_mutex);
  if (checked) {
    return available;
  }
  checked = true;
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    cudaGetLastError();
    available = false;
    return false;
  }
  for (int d = 0; d < device_count; ++d) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.major >= 7) {
      available = true;
      return true;
    }
  }
  available = false;
  return false;
}

bool flip_solver_cuda_step(const FlipCudaSolverConfig &config,
                           const float frame_dt,
                           FlipCudaParticlesIO &io_particles,
                           const FlipCudaSparseTilesIO *input_tiles,
                           const FlipCudaMeshColliderIO *mesh_collider,
                           FlipCudaSparseTilesIO *r_output_tiles,
                           FlipCudaStepStats *r_stats,
                           std::string &r_error)
{
  if (!flip_solver_cuda_is_available()) {
    r_error = "No supported CUDA device (>= sm_70) available";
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

  const float dp = (config.particle_spacing > 1.0e-7f) ?
                       config.particle_spacing :
                       (config.dx / fmaxf(config.grid_scale, 1.0f));
  const float default_radius = 0.5f * dp * fmaxf(config.particle_radius_scale, 0.25f);
  const float min_sdf_radius = 0.5f * 1.7320508f * config.dx *
                               fmaxf(config.classification_radius_scale, 0.25f);
  const float sdf_bg = (config.enable_narrow_band ? (config.narrow_band_width + 4.0f) : 4.0f) *
                       config.dx;

  const bool use_apic = (config.velocity_transfer == 1);
  const bool use_bspline = (config.transfer_kernel == 0);
  const bool has_viscosity = (config.viscosity > 1.0e-5f) || config.varying_viscosity;

  /* 1. Upload immutable input VDBs and collider BVH once per frame. */
  GpuInputVdbGrid in_vdb;
  if (!in_vdb.upload(input_tiles, config, sdf_bg, r_error)) {
    return false;
  }
  const bool has_boundaries = in_vdb.has_source || in_vdb.has_sink || in_vdb.has_velsurface ||
                              in_vdb.has_guidingsurface || in_vdb.has_pressuresurface ||
                              in_vdb.has_boundary_vel || in_vdb.has_boundary_pressure ||
                              config.enable_waterline;
  const bool has_force = in_vdb.has_force;

  const int init_n = int(io_particles.positions.size());
  const bool need_apic_bootstrap = use_apic && (init_n > 0) && io_particles.apic_cx.empty();
  if (init_n == 0 && !in_vdb.has_source && !in_vdb.has_surface && !config.enable_waterline) {
    return true;
  }

  GpuMeshColliderState mesh_col;
  if (!mesh_col.build_and_upload(mesh_collider, r_error)) {
    return false;
  }

  /* 2. Prepare and upload particle SoA channels once per frame. */
  GpuParticleBuffers pt, pt_alt;
  auto configure_pt_flags = [&](GpuParticleBuffers &b) {
    b.use_apic = use_apic;
    b.use_age = config.enable_age || config.reap_expired_particles || !io_particles.ages.empty();
    b.use_vorticity = config.enable_vorticity || !io_particles.vorticities.empty();
    b.use_viscosity = config.varying_viscosity || !io_particles.viscosities.empty();
    b.use_density = config.varying_density || !io_particles.densities.empty();
    b.use_divergence = !io_particles.divergences.empty();
    b.use_droplet = config.detect_droplets || !io_particles.droplets.empty();
    b.use_ballistic = !io_particles.ballistics.empty();
    b.use_rest = config.enable_rest || !io_particles.rest.empty();
    b.use_dual_rest = config.dual_rest;
  };
  configure_pt_flags(pt);
  configure_pt_flags(pt_alt);

  const size_t num_pf = io_particles.paired_floats.size();
  const size_t num_pv3 = io_particles.paired_vec3s.size();
  const size_t init_cap = std::max<size_t>(size_t(init_n) + 1024, 1024);
  if (!pt.ensure_all(init_cap, num_pf, num_pv3) || !pt_alt.ensure_all(init_cap, num_pf, num_pv3)) {
    r_error = "FLIP CUDA: failed allocating initial particle SoA buffers";
    return false;
  }
  pt.count = init_n;

  if (init_n > 0) {
    std::vector<FlipCudaVec3> vels = io_particles.velocities;
    if (int(vels.size()) != init_n) {
      vels.assign(init_n, {0.0f, 0.0f, 0.0f});
    }
    std::vector<int64_t> ids = io_particles.ids;
    if (int(ids.size()) != init_n) {
      ids.resize(init_n);
      for (int i = 0; i < init_n; ++i) {
        ids[i] = io_particles.next_id++;
      }
    }
    else {
      for (int64_t id_val : ids) {
        if (id_val >= io_particles.next_id) {
          io_particles.next_id = id_val + 1;
        }
      }
    }
    std::vector<int32_t> src_idx = io_particles.source_indices;
    if (int(src_idx.size()) != init_n) {
      src_idx.resize(init_n);
      std::iota(src_idx.begin(), src_idx.end(), 0);
    }
    std::vector<float> rads = io_particles.radii;
    if (int(rads.size()) != init_n) {
      rads.assign(init_n, default_radius);
    }

    bool ok = pt.pos.upload(reinterpret_cast<const float3 *>(io_particles.positions.data()), init_n) &&
              pt.vel.upload(reinterpret_cast<const float3 *>(vels.data()), init_n) &&
              pt.vel_ballistic.upload(reinterpret_cast<const float3 *>(vels.data()), init_n) &&
              pt.id.upload(ids.data(), init_n) &&
              pt.source_index.upload(src_idx.data(), init_n) &&
              pt.radius.upload(rads.data(), init_n) &&
              pt.underresolved.zero(init_n) &&
              pt.sourced.zero(init_n);
    std::vector<uint8_t> all_alive(init_n, 1u);
    ok = ok && pt.alive.upload(all_alive.data(), init_n);

    if (pt.use_apic) {
      if (int(io_particles.apic_cx.size()) == init_n &&
          int(io_particles.apic_cy.size()) == init_n &&
          int(io_particles.apic_cz.size()) == init_n)
      {
        ok = ok &&
             pt.apic_cx.upload(reinterpret_cast<const float3 *>(io_particles.apic_cx.data()), init_n) &&
             pt.apic_cy.upload(reinterpret_cast<const float3 *>(io_particles.apic_cy.data()), init_n) &&
             pt.apic_cz.upload(reinterpret_cast<const float3 *>(io_particles.apic_cz.data()), init_n);
      }
      else {
        ok = ok && pt.apic_cx.zero(init_n) && pt.apic_cy.zero(init_n) && pt.apic_cz.zero(init_n);
      }
    }
    if (pt.use_age) {
      std::vector<float> ages = io_particles.ages;
      if (int(ages.size()) != init_n) ages.assign(init_n, 0.0f);
      std::vector<float> lives = io_particles.lives;
      if (int(lives.size()) != init_n) lives.assign(init_n, 100.0f);
      ok = ok && pt.age.upload(ages.data(), init_n) && pt.life.upload(lives.data(), init_n);
    }
    if (pt.use_vorticity) {
      std::vector<float> vorts = io_particles.vorticities;
      if (int(vorts.size()) != init_n) vorts.assign(init_n, 0.0f);
      ok = ok && pt.vorticity.upload(vorts.data(), init_n);
    }
    if (pt.use_viscosity) {
      std::vector<float> viscs = io_particles.viscosities;
      if (int(viscs.size()) != init_n) viscs.assign(init_n, config.viscosity);
      ok = ok && pt.viscosity.upload(viscs.data(), init_n);
    }
    if (pt.use_density) {
      std::vector<float> dens = io_particles.densities;
      if (int(dens.size()) != init_n) dens.assign(init_n, config.density);
      ok = ok && pt.density.upload(dens.data(), init_n);
    }
    if (pt.use_divergence) {
      std::vector<float> divs = io_particles.divergences;
      if (int(divs.size()) != init_n) divs.assign(init_n, 0.0f);
      ok = ok && pt.divergence.upload(divs.data(), init_n);
    }
    if (pt.use_droplet) {
      std::vector<float> drops = io_particles.droplets;
      if (int(drops.size()) != init_n) drops.assign(init_n, 0.0f);
      ok = ok && pt.droplet.upload(drops.data(), init_n);
    }
    if (pt.use_ballistic) {
      std::vector<float> bals = io_particles.ballistics;
      if (int(bals.size()) != init_n) bals.assign(init_n, 0.0f);
      ok = ok && pt.ballistic.upload(bals.data(), init_n);
    }
    if (pt.use_rest) {
      if (int(io_particles.rest.size()) == init_n) {
        ok = ok && pt.rest.upload(reinterpret_cast<const float3 *>(io_particles.rest.data()), init_n);
      }
      else {
        ok = ok && pt.rest.upload(reinterpret_cast<const float3 *>(io_particles.positions.data()), init_n);
      }
      if (pt.use_dual_rest) {
        if (int(io_particles.rest2.size()) == init_n) {
          ok = ok && pt.rest2.upload(reinterpret_cast<const float3 *>(io_particles.rest2.data()), init_n);
        }
        else {
          ok = ok && pt.rest2.upload(reinterpret_cast<const float3 *>(io_particles.positions.data()), init_n);
        }
      }
    }
    for (size_t i = 0; i < num_pf; ++i) {
      std::vector<float> vals = io_particles.paired_floats[i].values;
      if (int(vals.size()) != init_n) vals.assign(init_n, 0.0f);
      ok = ok && pt.paired_floats[i].upload(vals.data(), init_n);
    }
    for (size_t i = 0; i < num_pv3; ++i) {
      std::vector<FlipCudaVec3> vals = io_particles.paired_vec3s[i].values;
      if (int(vals.size()) != init_n) vals.assign(init_n, {0.0f, 0.0f, 0.0f});
      ok = ok && pt.paired_vec3s[i].upload(reinterpret_cast<const float3 *>(vals.data()), init_n);
    }
    if (!ok) {
      r_error = "FLIP CUDA: failed uploading particle channels";
      return false;
    }
  }

  /* 3. Prepare GPU sparse grid container & paired NB grid channels. */
  GpuSparseGrid g;
  g.paired_scalars.resize(num_pf);
  for (size_t i = 0; i < num_pf; ++i) {
    g.paired_scalars[i].name = io_particles.paired_floats[i].name;
  }
  g.paired_vec3s.resize(num_pv3);
  for (size_t i = 0; i < num_pv3; ++i) {
    g.paired_vec3s[i].name = io_particles.paired_vec3s[i].name;
  }
  if (!g.d_float_slots.ensure(8) || !g.d_double_slots.ensure(8) || !g.d_int_slots.ensure(16)) {
    r_error = "FLIP CUDA: failed allocating scalar reduction slots";
    return false;
  }

  /* 4. Adaptive CFL Substep Loop (100% VRAM-resident!). */
  const int min_sub = std::max(1, config.min_substeps);
  const int max_sub = std::max(min_sub, config.max_substeps);
  const float max_dt_sub = total_dt / float(min_sub);
  const float min_dt_sub = total_dt / float(max_sub);
  const float collider_max_speed = (mesh_collider != nullptr && mesh_collider->enabled) ?
                                       mesh_collider->max_speed :
                                       0.0f;

  bool has_prev_nb_surface = in_vdb.has_surface;
  bool has_prev_nb_vel = in_vdb.has_vel;
  float t_accum = 0.0f;
  int substep = 0;

  while (t_accum < total_dt - 1.0e-7f && substep < max_sub) {
    /* Evaluate adaptive CFL dt_sub on GPU. */
    float dt_sub = max_dt_sub;
    const float remaining = total_dt - t_accum;
    if (config.adaptive_substeps) {
      float max_speed = collider_max_speed;
      if (pt.count > 0) {
        cudaMemset(g.d_float_slots.data(), 0, sizeof(float));
        k_reduce_max_particle_speed<<<std::min(grid_blocks(pt.count), 1024), 256>>>(
            pt.vel.data(), pt.count, g.d_float_slots.data());
        float p_spd = 0.0f;
        cudaMemcpy(&p_spd, g.d_float_slots.data(), sizeof(float), cudaMemcpyDeviceToHost);
        max_speed = fmaxf(max_speed, p_spd);
      }
      if (config.enable_narrow_band && has_prev_nb_vel && g.topo.num_tiles > 0) {
        const int nvox = g.topo.num_tiles * TILE_VOXELS;
        cudaMemset(g.d_float_slots.data(), 0, sizeof(float));
        k_reduce_max_grid_speed<<<std::min(grid_blocks(nvox), 1024), 256>>>(
            nvox, g.vel_u.data(), g.vel_v.data(), g.vel_w.data(), g.d_float_slots.data());
        float g_spd = 0.0f;
        cudaMemcpy(&g_spd, g.d_float_slots.data(), sizeof(float), cudaMemcpyDeviceToHost);
        max_speed = fmaxf(max_speed, g_spd);
      }
      if (max_speed > 1.0e-5f) {
        const float cfl_dt = (fmaxf(config.cfl_number, 0.05f) * config.dx) / max_speed;
        if (cfl_dt < min_dt_sub && r_stats != nullptr) {
          r_stats->cfl_clamped = true;
          if (collider_max_speed >= max_speed * 0.99f && collider_max_speed > 0.0f) {
            r_stats->collider_cfl_clamped = true;
          }
        }
        dt_sub = fclamp(cfl_dt, min_dt_sub, max_dt_sub);
      }
    }
    if (substep == max_sub - 1 || dt_sub >= remaining - 1.0e-6f) {
      dt_sub = remaining;
    }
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
      if (pt.count > 0 && (reset1 || reset2)) {
        k_update_rest_attributes<<<grid_blocks(pt.count), 256>>>(
            pt.rest.data(), pt.rest2.data(), pt.pos.data(), pt.count, reset1, reset2, pt.use_dual_rest);
      }
      const float phase1 = std::fmod(float(frame_i), delay) / delay;
      const float phase2 = std::fmod(float(frame_i) + 0.5f * delay, delay) / delay;
      io_particles.rest_ratio = 1.0f - std::fabs(2.0f * phase1 - 1.0f);
      io_particles.rest2_ratio = 1.0f - std::fabs(2.0f * phase2 - 1.0f);
    }

    /* ---- [Stage 01a: Spatial-Hash Jacobi Particle Separation] ---- */
    if (config.enable_particle_separation && pt.count > 1 && config.separation_iterations > 0) {
      const auto t_sep0 = Clock::now();
      const float d_min = fmaxf(config.separation_scale, 0.25f) * dp;
      const float inv_h = 1.0f / d_min;
      const uint32_t tbl_cap = next_pow2_u32(std::max<uint32_t>(1024u, uint32_t(pt.count) * 2u));
      const uint32_t tbl_mask = tbl_cap - 1u;
      if (!g.sep_keys_in.ensure(pt.count) || !g.sep_keys_out.ensure(pt.count) ||
          !g.sep_idx_in.ensure(pt.count) || !g.sep_idx_out.ensure(pt.count) ||
          !g.sep_start.ensure(tbl_cap) || !g.sep_end.ensure(tbl_cap) ||
          !g.sep_pos_alt.ensure(pt.count))
      {
        r_error = "FLIP CUDA: OOM allocating particle separation hash buffers";
        return false;
      }
      for (int sit = 0; sit < config.separation_iterations; ++sit) {
        k_fill_int32<<<grid_blocks(int(tbl_cap)), 256>>>(g.sep_start.data(), int(tbl_cap), -1);
        k_fill_int32<<<grid_blocks(int(tbl_cap)), 256>>>(g.sep_end.data(), int(tbl_cap), 0);
        k_compute_sep_hash_keys<<<grid_blocks(pt.count), 256>>>(
            pt.pos.data(), pt.count, inv_h, tbl_mask, g.sep_keys_in.data(), g.sep_idx_in.data());
        size_t temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr,
                                        temp_bytes,
                                        g.sep_keys_in.data(),
                                        g.sep_keys_out.data(),
                                        g.sep_idx_in.data(),
                                        g.sep_idx_out.data(),
                                        pt.count);
        if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
          r_error = "FLIP CUDA: OOM cub temp in particle separation";
          return false;
        }
        cub::DeviceRadixSort::SortPairs(g.cub_temp.data(),
                                        temp_bytes,
                                        g.sep_keys_in.data(),
                                        g.sep_keys_out.data(),
                                        g.sep_idx_in.data(),
                                        g.sep_idx_out.data(),
                                        pt.count);
        k_build_sep_bucket_ranges<<<grid_blocks(pt.count), 256>>>(
            g.sep_keys_out.data(), pt.count, g.sep_start.data(), g.sep_end.data());
        k_separate_particles_jacobi<<<grid_blocks(pt.count), 256>>>(
            pt.pos.data(),
            g.sep_pos_alt.data(),
            pt.count,
            g.sep_idx_out.data(),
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

    /* ---- [Stage 02b: Dynamic Sparse Tile Activation & State Preservation] ---- */
    if (!gpu_activate_sparse_tiles(g,
                                   in_vdb,
                                   pt,
                                   config,
                                   has_boundaries,
                                   has_force,
                                   has_viscosity,
                                   dt_sub,
                                   sdf_bg,
                                   substep == 0,
                                   r_error))
    {
      return false;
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

    /* ---- [Stage 01b & 01d: Particle Aging/Reaping & External Forces] ---- */
    {
      const auto t_grav0 = Clock::now();
      if (pt.count > 0) {
        k_apply_particle_forces_and_aging<<<grid_blocks(pt.count), 256>>>(
            pt.view(),
            g.topo,
            has_force ? g.force_cell.data() : nullptr,
            to_f3(config.gravity),
            config.drag,
            config.density,
            config.varying_density,
            pt.use_age,
            config.reap_expired_particles,
            dt_sub);
        if (config.reap_expired_particles && pt.use_age) {
          if (!gpu_compact_alive_particles(g, pt, pt_alt, r_error)) {
            return false;
          }
        }
      }
      /* ---- [Stage 02a: Narrow-Band Interior Volume Forces] ---- */
      if (config.enable_narrow_band && has_prev_nb_vel) {
        k_apply_narrowband_volume_forces<<<nt, TILE_VOXELS>>>(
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
            dt_sub);
      }
      if (r_stats != nullptr) {
        r_stats->gravity_ms += elapsed_ms(t_grav0);
      }
    }

    /* ---- [Stage 02c: Particle Binning, Particle-to-SDF, NB Blend & FIM Reinit] ---- */
    {
      const auto t_bin0 = Clock::now();
      if (!gpu_bin_particles(g, pt, r_error)) {
        return false;
      }
      if (r_stats != nullptr) {
        r_stats->particle_binning_ms += elapsed_ms(t_bin0);
      }

      const auto t_nb0 = Clock::now();
      k_particles_to_sdf<<<nt, TILE_VOXELS>>>(g.topo,
                                              pt.pos.data(),
                                              pt.radius.data(),
                                              g.p_idx_out.data(),
                                              g.cell_start.data(),
                                              g.cell_end.data(),
                                              default_radius,
                                              min_sdf_radius,
                                              g.phi_particles.data());
      k_nb_blend_surface<<<nt, TILE_VOXELS>>>(g.topo,
                                              g.phi_particles.data(),
                                              has_boundaries ? g.phi_sink.data() : nullptr,
                                              config.enable_narrow_band,
                                              has_prev_nb_surface,
                                              g.phi_surface.data());
      if (config.enable_narrow_band && config.implicit_box_domain) {
        k_mirror_closed_wall_phi<<<nt, TILE_VOXELS>>>(
            g.topo, g.phi_surface.data(), g.phi_scratch.data());
        g.phi_surface.swap(g.phi_scratch);
      }
      const float fim_band = config.enable_narrow_band ? (config.narrow_band_width + 3.0f) : 4.0f;
      if (!gpu_fim_reinitialize_sdf(g, g.phi_surface, fim_band, 6, r_error)) {
        return false;
      }
      /* Post-FIM morphological closing erosion: recovers exact physical water level while
       * keeping interior particle-grid pinholes sealed (`T02` < 1% hydrostatic pressure error). */
      const float delta_erode = std::max(0.0f, min_sdf_radius - default_radius);
      if (pt.count > 0 && delta_erode > 0.0f) {
        k_erode_surface_sdf<<<grid_blocks(nvox), 256>>>(
            nvox,
            delta_erode,
            fim_band * config.dx,
            has_boundaries ? g.phi_sink.data() : nullptr,
            g.phi_surface.data());
      }
      if (config.enable_narrow_band) {
        has_prev_nb_surface = true;
      }
      if (r_stats != nullptr) {
        r_stats->narrow_band_ms += elapsed_ms(t_nb0);
      }

      /* Step-1 APIC C_p bootstrap (2 passes: P2G scatter+normalize -> G2P affine-only, leaving
       * particle velocities and any previous NB Eulerian velocities untouched). */
      if (substep == 0 && need_apic_bootstrap && pt.count > 0) {
        if (config.enable_narrow_band && has_prev_nb_vel) {
          cudaMemcpy(g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
          cudaMemcpy(g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
          cudaMemcpy(g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        for (int bpass = 0; bpass < 2; ++bpass) {
          cudaMemset(g.vel_u.data(), 0, nvox * sizeof(float));
          cudaMemset(g.vel_v.data(), 0, nvox * sizeof(float));
          cudaMemset(g.vel_w.data(), 0, nvox * sizeof(float));
          cudaMemset(g.w_u.data(), 0, nvox * sizeof(float));
          cudaMemset(g.w_v.data(), 0, nvox * sizeof(float));
          cudaMemset(g.w_w.data(), 0, nvox * sizeof(float));
          k_p2g_scatter_mac<<<grid_blocks(pt.count), 256>>>(g.topo,
                                                            pt.view(),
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
          k_p2g_normalize_mac<<<nt, TILE_VOXELS>>>(g.topo,
                                                   g.vel_u.data(),
                                                   g.vel_v.data(),
                                                   g.vel_w.data(),
                                                   g.w_u.data(),
                                                   g.w_v.data(),
                                                   g.w_w.data(),
                                                   g.valid_u.data(),
                                                   g.valid_v.data(),
                                                   g.valid_w.data());
          k_g2p_apic_affines_only<<<grid_blocks(pt.count), 256>>>(
              g.topo, pt.view(), g.vel_u.data(), g.vel_v.data(), g.vel_w.data(), use_bspline);
        }
        if (config.enable_narrow_band && has_prev_nb_vel) {
          cudaMemcpy(g.vel_u.data(), g.temp_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
          cudaMemcpy(g.vel_v.data(), g.temp_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
          cudaMemcpy(g.vel_w.data(), g.temp_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        }
      }
    }

    /* ---- [Stage 02d: Multi-Collider BVH Refit & Sparse Tile Rasterization] ---- */
    {
      const auto t_col0 = Clock::now();
      if (!mesh_col.update_substep(alpha_end, r_error)) {
        return false;
      }
      /* When an animated mesh collider is present, skip static frame-end VDB SDF (prevents phantom
       * alpha=1 wall on intermediate substeps); when a static VDB SDF is present, skip redundant
       * per-voxel BVH rasterization while keeping BVH active for Stage 05 swept particle contact. */
      const bool use_vdb_col = in_vdb.has_solid_vdb && !(mesh_col.enabled && mesh_col.animated);
      const bool use_mesh_raster = mesh_col.enabled && (!use_vdb_col);
      if (use_vdb_col) {
        k_transfer_float_tiles<<<nt, TILE_VOXELS>>>(
            g.topo, in_vdb.topo, in_vdb.phi_solid_vdb.data(), g.phi_scratch.data(), sdf_bg);
      }
      if (use_vdb_col && in_vdb.has_solid_vel_vdb) {
        k_transfer_vec3_tiles<<<nt, TILE_VOXELS>>>(g.topo,
                                                   in_vdb.topo,
                                                   in_vdb.solid_vel_vdb.data(),
                                                   g.vec3_scratch.data(),
                                                   make_float3(0, 0, 0));
      }
      const float col_pad = float(std::max(4, int(std::ceil(config.stick_cells)) + 2)) * config.dx +
                            mesh_col.default_thickness;
      GpuMeshColliderView raster_mesh_view = mesh_col.view();
      raster_mesh_view.enabled = use_mesh_raster;
      k_rasterize_colliders_tiles<<<nt, TILE_VOXELS>>>(
          g.topo,
          raster_mesh_view,
          use_vdb_col ? g.phi_scratch.data() : nullptr,
          (use_vdb_col && in_vdb.has_solid_vel_vdb) ? g.vec3_scratch.data() : nullptr,
          col_pad,
          g.phi_solid.data(),
          g.solid_vel_cell.data());
      k_compute_solid_face_vels<<<nt, TILE_VOXELS>>>(
          g.topo, g.solid_vel_cell.data(), g.solid_u.data(), g.solid_v.data(), g.solid_w.data());
      if (r_stats != nullptr) {
        r_stats->collider_ms += elapsed_ms(t_col0);
      }
    }

    /* ---- [Stage 02e: P2G MAC APIC / FLIP / PIC Transfer & Narrow-Band Blend] ---- */
    {
      const auto t_p2g0 = Clock::now();
      if (config.enable_narrow_band && has_prev_nb_vel) {
        cudaMemcpy(g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      }
      cudaMemset(g.vel_u.data(), 0, nvox * sizeof(float));
      cudaMemset(g.vel_v.data(), 0, nvox * sizeof(float));
      cudaMemset(g.vel_w.data(), 0, nvox * sizeof(float));
      cudaMemset(g.w_u.data(), 0, nvox * sizeof(float));
      cudaMemset(g.w_v.data(), 0, nvox * sizeof(float));
      cudaMemset(g.w_w.data(), 0, nvox * sizeof(float));

      const bool need_scalar_p2g = config.varying_density || config.varying_viscosity ||
                                   pt.use_divergence;
      if (need_scalar_p2g) {
        cudaMemset(g.scalar_weight.data(), 0, nvox * sizeof(float));
        if (config.varying_density) cudaMemset(g.density_cell.data(), 0, nvox * sizeof(float));
        if (config.varying_viscosity) cudaMemset(g.viscosity_cell.data(), 0, nvox * sizeof(float));
        if (pt.use_divergence) cudaMemset(g.goal_div.data(), 0, nvox * sizeof(float));
      }

      if (pt.count > 0) {
        k_p2g_scatter_mac<<<grid_blocks(pt.count), 256>>>(
            g.topo,
            pt.view(),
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

      k_p2g_normalize_mac<<<nt, TILE_VOXELS>>>(g.topo,
                                               g.vel_u.data(),
                                               g.vel_v.data(),
                                               g.vel_w.data(),
                                               g.w_u.data(),
                                               g.w_v.data(),
                                               g.w_w.data(),
                                               g.valid_u.data(),
                                               g.valid_v.data(),
                                               g.valid_w.data());

      /* Stash temp_u/v/w safely in old_u/v/w while running 2-layer P2G gap extrapolation! */
      if (config.enable_narrow_band && has_prev_nb_vel) {
        cudaMemcpy(g.old_u.data(), g.temp_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(g.old_v.data(), g.temp_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(g.old_w.data(), g.temp_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      }
      if (!gpu_extrapolate_mac(g, 2, false, false, has_boundaries, r_error)) {
        return false;
      }
      if (config.enable_narrow_band && has_prev_nb_vel) {
        k_p2g_nb_blend_mac<<<nt, TILE_VOXELS>>>(g.topo,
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
        k_p2g_normalize_scalars<<<nt, TILE_VOXELS>>>(g.topo,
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
            k_extrapolate_scalar_layer<<<nt, TILE_VOXELS>>>(g.topo,
                                                            g.density_cell.data(),
                                                            g.scalar_valid.data(),
                                                            g.scalar_scratch_a.data(),
                                                            g.scalar_valid_alt.data());
            g.density_cell.swap(g.scalar_scratch_a);
          }
          if (config.varying_viscosity) {
            k_extrapolate_scalar_layer<<<nt, TILE_VOXELS>>>(g.topo,
                                                            g.viscosity_cell.data(),
                                                            g.scalar_valid.data(),
                                                            g.scalar_scratch_a.data(),
                                                            g.scalar_valid_alt.data());
            g.viscosity_cell.swap(g.scalar_scratch_a);
          }
          g.scalar_valid.swap(g.scalar_valid_alt);
        }
      }

      /* Transfer paired Narrow-Band particle channels to grids. */
      if (pt.count > 0) {
        for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
          auto &ps = g.paired_scalars[i];
          cudaMemset(ps.temp.data(), 0, nvox * sizeof(float));
          cudaMemset(ps.weight.data(), 0, nvox * sizeof(float));
          k_p2g_scatter_paired_float<<<grid_blocks(pt.count), 256>>>(g.topo,
                                                                     pt.pos.data(),
                                                                     pt.paired_floats[i].data(),
                                                                     pt.count,
                                                                     ps.temp.data(),
                                                                     ps.weight.data());
          k_p2g_normalize_paired_float<<<nt, TILE_VOXELS>>>(g.topo,
                                                            g.phi_surface.data(),
                                                            config.enable_narrow_band,
                                                            config.narrow_band_width,
                                                            ps.temp.data(),
                                                            ps.weight.data(),
                                                            ps.data.data());
        }
        for (size_t i = 0; i < g.paired_vec3s.size(); ++i) {
          auto &pv = g.paired_vec3s[i];
          cudaMemset(pv.num_x.data(), 0, nvox * sizeof(float));
          cudaMemset(pv.num_y.data(), 0, nvox * sizeof(float));
          cudaMemset(pv.num_z.data(), 0, nvox * sizeof(float));
          cudaMemset(pv.weight.data(), 0, nvox * sizeof(float));
          k_p2g_scatter_paired_vec3<<<grid_blocks(pt.count), 256>>>(g.topo,
                                                                    pt.pos.data(),
                                                                    pt.paired_vec3s[i].data(),
                                                                    pt.count,
                                                                    pv.num_x.data(),
                                                                    pv.num_y.data(),
                                                                    pv.num_z.data(),
                                                                    pv.weight.data());
          k_p2g_normalize_paired_vec3<<<nt, TILE_VOXELS>>>(g.topo,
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

      /* Always stash pre-solve P2G velocity (`vel -> old`) for both FLIP delta and APIC delta-extrap. */
      cudaMemcpy(g.old_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.old_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.old_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);

      /* Optional Vorticity Confinement. */
      if (config.vorticity_confinement > 0.0f) {
        k_vorticity_compute_curl<<<nt, TILE_VOXELS>>>(g.topo,
                                                      g.vel_u.data(),
                                                      g.vel_v.data(),
                                                      g.vel_w.data(),
                                                      g.vec3_scratch.data(),
                                                      g.scalar_scratch_a.data());
        k_vorticity_confinement_apply<<<nt, TILE_VOXELS>>>(g.topo,
                                                           g.phi_surface.data(),
                                                           g.vec3_scratch.data(),
                                                           g.scalar_scratch_a.data(),
                                                           config.vorticity_confinement,
                                                           dt_sub,
                                                           g.vel_u.data(),
                                                           g.vel_v.data(),
                                                           g.vel_w.data());
      }
      if (r_stats != nullptr) {
        r_stats->p2g_ms += elapsed_ms(t_p2g0);
      }
    }

    /* ---- [Stage 03a: Cut-Cell Face Fractions & Surface Weights] ---- */
    k_compute_cutcell_and_surface_weights<<<nt, TILE_VOXELS>>>(
        g.topo,
        g.phi_solid.data(),
        g.phi_surface.data(),
        config.implicit_box_domain ? nullptr : g.phi_domain.data(),
        config.surface_extrapolation,
        g.open_u.data(),
        g.open_v.data(),
        g.open_w.data(),
        g.surf_u.data(),
        g.surf_v.data(),
        g.surf_w.data());

    /* ---- [Stage 03b: Curvature Surface Tension Pressure] ---- */
    if (config.surface_tension > 0.0f) {
      const auto t_st0 = Clock::now();
      k_compute_sdf_normals<<<nt, TILE_VOXELS>>>(
          g.topo, g.phi_surface.data(), g.vec3_scratch.data());
      k_compute_mean_curvature<<<nt, TILE_VOXELS>>>(
          g.topo, g.phi_surface.data(), g.vec3_scratch.data(), g.scalar_scratch_a.data());
      if (config.curvature_blur && config.curvature_blur_radius > 0.0f) {
        const int brad = std::max(1, int(std::round(config.curvature_blur_radius)));
        for (int axis = 0; axis < 3; ++axis) {
          k_box_blur_axis<<<nt, TILE_VOXELS>>>(g.topo,
                                               g.phi_surface.data(),
                                               g.scalar_scratch_a.data(),
                                               g.scalar_scratch_b.data(),
                                               axis,
                                               brad);
          g.scalar_scratch_a.swap(g.scalar_scratch_b);
        }
      }
      k_scale_surface_pressure<<<grid_blocks(nvox), 256>>>(
          nvox, config.surface_tension, g.scalar_scratch_a.data(), g.surface_pressure.data());
      if (r_stats != nullptr) {
        r_stats->surface_tension_ms += elapsed_ms(t_st0);
      }
    }

    /* ---- [Stage 03c: Stick on Collision] ---- */
    if (config.enable_stick && config.stick_scale > 0.0f) {
      cudaMemcpy(g.temp_u.data(), g.vel_u.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.temp_v.data(), g.vel_v.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      cudaMemcpy(g.temp_w.data(), g.vel_w.data(), nvox * sizeof(float), cudaMemcpyDeviceToDevice);
      k_stick_or_slip_collision<<<nt, TILE_VOXELS>>>(g.topo,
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

    /* Pre-solve domain & solid boundary enforcement. */
    k_enforce_domain_and_guiding<<<nt, TILE_VOXELS>>>(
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

    /* ---- [Stage 03d: Variational Coupled Full-Tensor Implicit Viscosity] ---- */
    if (has_viscosity) {
      if (!gpu_solve_variational_viscosity(g, config, has_boundaries, dt_sub, r_stats, r_error)) {
        return false;
      }
    }
    else {
      cudaMemset(g.visc_pressure.data(), 0, nvox * sizeof(float));
    }

    /* ---- [Stage 03e: Variational Cut-Cell GFM Pressure Projection (4-Level MG-PCG)] ---- */
    if (!gpu_solve_variational_pressure(
            g, config, has_boundaries, dt_sub, false, true, r_stats, r_error))
    {
      return false;
    }

    /* ---- [Stage 03f: Wavefront MAC Velocity Extrapolation & Boundary Enforcement] ---- */
    {
      const auto t_ext0 = Clock::now();
      const int extrap_layers = std::max(
          config.extrapolation_layers,
          config.auto_extrapolate_cfl ? (int(std::ceil(1.25f * config.cfl_number)) + 2) : 0);
      if (!gpu_extrapolate_mac(g, extrap_layers, true, use_apic, has_boundaries, r_error)) {
        return false;
      }
      /* Post-extrapolation boundary enforcement: keep solid-halo extrapolated velocities intact
       * (`enforce_variational_solid = false`) so B-spline G2P near sloped ramps (`T05`) is not
       * dragged toward zero. */
      k_enforce_domain_and_guiding<<<nt, TILE_VOXELS>>>(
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
        r_stats->extrapolation_ms += elapsed_ms(t_ext0);
      }
    }

    /* ---- [Stage 04a: Single-Pass Dynamic Reseeding, Culling & Boundary Emission] ---- */
    {
      const auto t_rs0 = Clock::now();
      cudaMemset(g.d_int_slots.data(), 0, 8 * sizeof(int32_t));
      if (pt.count > 0) {
        k_reseed_mark_sinks_and_nb_cull<<<grid_blocks(pt.count), 256>>>(
            g.topo,
            pt.view(),
            g.phi_surface.data(),
            has_boundaries ? g.phi_sink.data() : nullptr,
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            config.enable_narrow_band,
            config.narrow_band_width,
            config.kill_outside_domain,
            &g.d_int_slots.data()[0], /* killed_sink */
            &g.d_int_slots.data()[1], /* killed_domain */
            &g.d_int_slots.data()[2]  /* culled */);
      }

      k_reseed_cell_cull_and_count<<<nt, TILE_VOXELS>>>(
          g.topo,
          pt.view(),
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
          config.target_particles_per_cell,
          config.min_particles_per_cell,
          config.max_particles_per_cell,
          config.surface_oversampling,
          config.oversampling_band,
          step_seed,
          g.spawn_counts.data(),
          g.spawn_is_source.data(),
          &g.d_int_slots.data()[2],
          &g.d_int_slots.data()[4]);

      /* Prefix-sum spawn counts across active voxels. */
      size_t temp_bytes = 0;
      cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes, g.spawn_counts.data(), g.spawn_offsets.data(), nvox);
      if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
        r_error = "FLIP CUDA: OOM cub temp in reseeding scan";
        return false;
      }
      cub::DeviceScan::ExclusiveSum(
          g.cub_temp.data(), temp_bytes, g.spawn_counts.data(), g.spawn_offsets.data(), nvox);

      int32_t last_sp_off = 0, last_sp_cnt = 0;
      cudaMemcpy(&last_sp_off, &g.spawn_offsets.data()[nvox - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
      cudaMemcpy(&last_sp_cnt, &g.spawn_counts.data()[nvox - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
      const int total_spawn = last_sp_off + last_sp_cnt;

      /* Compact surviving particles and grow capacity dynamically if needed. */
      int surviving = 0;
      if (pt.count > 0) {
        if (!g.alive_flags.ensure(pt.count) || !g.alive_offsets.ensure(pt.count)) {
          r_error = "FLIP CUDA: OOM in reseeding compaction";
          return false;
        }
        k_extract_alive_flags<<<grid_blocks(pt.count), 256>>>(
            pt.alive.data(), g.alive_flags.data(), pt.count);
        temp_bytes = 0;
        cub::DeviceScan::ExclusiveSum(
            nullptr, temp_bytes, g.alive_flags.data(), g.alive_offsets.data(), pt.count);
        if (!ensure_cub_temp(g.cub_temp, temp_bytes)) {
          r_error = "FLIP CUDA: OOM cub temp in alive scan";
          return false;
        }
        cub::DeviceScan::ExclusiveSum(
            g.cub_temp.data(), temp_bytes, g.alive_flags.data(), g.alive_offsets.data(), pt.count);
        int32_t lo = 0, lf = 0;
        cudaMemcpy(&lo, &g.alive_offsets.data()[pt.count - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&lf, &g.alive_flags.data()[pt.count - 1], sizeof(int32_t), cudaMemcpyDeviceToHost);
        surviving = lo + lf;
      }

      const int cap_limit = std::max(1, config.max_particles_cap);
      const int new_total = std::min(cap_limit, surviving + total_spawn);
      const int actual_spawn = std::max(0, new_total - surviving);

      if (surviving != pt.count || actual_spawn > 0) {
        if (!pt_alt.ensure_all(std::max(1, new_total), num_pf, num_pv3)) {
          r_error = "FLIP CUDA: OOM growing particle buffers dynamically";
          return false;
        }
        pt_alt.count = new_total;
        if (pt.count > 0 && surviving > 0) {
          k_compact_particles<<<grid_blocks(pt.count), 256>>>(
              pt.view(), pt_alt.view(), g.alive_offsets.data());
          for (size_t i = 0; i < num_pf; ++i) {
            k_compact_float_array<<<grid_blocks(pt.count), 256>>>(pt.paired_floats[i].data(),
                                                                  pt.alive.data(),
                                                                  g.alive_offsets.data(),
                                                                  pt.count,
                                                                  pt_alt.paired_floats[i].data());
          }
          for (size_t i = 0; i < num_pv3; ++i) {
            k_compact_vec3_array<<<grid_blocks(pt.count), 256>>>(pt.paired_vec3s[i].data(),
                                                                 pt.alive.data(),
                                                                 g.alive_offsets.data(),
                                                                 pt.count,
                                                                 pt_alt.paired_vec3s[i].data());
          }
        }
        if (actual_spawn > 0) {
          k_reseed_emit_particles<<<nt, TILE_VOXELS>>>(
              g.topo,
              pt.view(),
              pt_alt.view(),
              surviving,
              new_total,
              io_particles.next_id,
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
              &g.d_int_slots.data()[3]);
          io_particles.next_id += int64_t(actual_spawn);
          for (size_t i = 0; i < num_pf; ++i) {
            k_init_emitted_paired_float<<<grid_blocks(actual_spawn), 256>>>(
                g.topo,
                pt_alt.pos.data(),
                surviving,
                new_total,
                g.paired_scalars[i].data.data(),
                pt_alt.paired_floats[i].data());
          }
          for (size_t i = 0; i < num_pv3; ++i) {
            k_init_emitted_paired_vec3<<<grid_blocks(actual_spawn), 256>>>(
                g.topo,
                pt_alt.pos.data(),
                surviving,
                new_total,
                g.paired_vec3s[i].data.data(),
                pt_alt.paired_vec3s[i].data());
          }
        }
        pt.swap_all(pt_alt);
        if (actual_spawn > 0) {
          /* Compact out any rare spawn candidates rejected by solid interiors. */
          if (!gpu_compact_alive_particles(g, pt, pt_alt, r_error)) {
            return false;
          }
        }
      }

      if (r_stats != nullptr) {
        int32_t rs_counts[5] = {};
        cudaMemcpy(rs_counts, g.d_int_slots.data(), 5 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        r_stats->particles_killed_sink += rs_counts[0];
        r_stats->particles_killed_domain += rs_counts[1];
        r_stats->particles_culled += rs_counts[2];
        r_stats->particles_seeded += rs_counts[3];
        r_stats->narrow_band_cells = rs_counts[4];
        r_stats->reseeding_ms += elapsed_ms(t_rs0);
      }
    }

    /* ---- [Stage 04b-04d: Droplets, Underresolved, G2P (FLIP/PIC & MAC APIC) & Vorticity] ---- */
    {
      const auto t_g2p0 = Clock::now();
      if (pt.count > 0) {
        if (config.detect_droplets) {
          if (!gpu_bin_particles(g, pt, r_error)) {
            return false;
          }
          const float norm_ppc = float(std::max(1, config.target_particles_per_cell)) *
                                 fmaxf(config.surface_oversampling, 1.0f);
          k_count_non_droplet_cells<<<nt, TILE_VOXELS>>>(g.topo,
                                                         pt.view(),
                                                         g.p_idx_out.data(),
                                                         g.cell_start.data(),
                                                         g.cell_end.data(),
                                                         norm_ppc,
                                                         g.scalar_scratch_b.data());
        }
        if (pt.use_vorticity) {
          k_vorticity_compute_curl<<<nt, TILE_VOXELS>>>(g.topo,
                                                        g.vel_u.data(),
                                                        g.vel_v.data(),
                                                        g.vel_w.data(),
                                                        g.vec3_scratch.data(),
                                                        g.scalar_scratch_a.data());
        }

        const float alpha_pic = config.use_houdini_smoothing ?
                                    fclamp(config.velocity_smoothing * dt_sub * 24.0f, 0.0f, 1.0f) :
                                    fclamp(1.0f - config.flip_ratio, 0.0f, 1.0f);
        cudaMemset(g.d_int_slots.data(), 0, 4 * sizeof(int32_t));
        k_g2p_and_attributes<<<grid_blocks(pt.count), 256>>>(
            g.topo,
            pt.view(),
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
            use_apic,
            use_bspline,
            alpha_pic,
            config.detect_droplets,
            config.droplet_min_density,
            config.droplet_max_density,
            config.droplet_behavior,
            pt.use_vorticity,
            dt_sub,
            &g.d_int_slots.data()[0],
            &g.d_int_slots.data()[1]);
        if (r_stats != nullptr) {
          int32_t d_counts[2] = {};
          cudaMemcpy(d_counts, g.d_int_slots.data(), 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
          r_stats->droplet_count = d_counts[0];
          r_stats->particles_killed_droplet += d_counts[1];
        }
      }
      if (r_stats != nullptr) {
        r_stats->g2p_ms += elapsed_ms(t_g2p0);
      }
    }

    /* ---- [Stage 05: Dual-Velocity RK3 Advection & Swept BVH + SDF Collision] ---- */
    {
      const auto t_adv0 = Clock::now();
      if (pt.count > 0) {
        cudaMemset(g.d_int_slots.data(), 0, 4 * sizeof(int32_t));
        k_advect_particles_rk3_collide<<<grid_blocks(pt.count), 256>>>(
            g.topo,
            pt.view(),
            g.vel_u.data(),
            g.vel_v.data(),
            g.vel_w.data(),
            g.phi_solid.data(),
            g.solid_vel_cell.data(),
            config.implicit_box_domain ? nullptr : g.phi_domain.data(),
            has_boundaries ? g.phi_sink.data() : nullptr,
            mesh_col.view(),
            config.particle_cfl,
            config.particle_collision_mode,
            mesh_col.default_friction,
            mesh_col.default_bounce,
            mesh_col.default_stick,
            mesh_col.default_kill,
            config.boundary_padding,
            config.kill_outside_domain,
            dt_sub,
            &g.d_int_slots.data()[0],
            &g.d_int_slots.data()[1],
            &g.d_int_slots.data()[2]);

        int32_t adv_counts[3] = {};
        cudaMemcpy(adv_counts, g.d_int_slots.data(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (r_stats != nullptr) {
          r_stats->collider_particles_projected += adv_counts[0];
          r_stats->particles_killed_domain += adv_counts[1];
          r_stats->particles_killed_sink += adv_counts[2];
        }
        if (!gpu_compact_alive_particles(g, pt, pt_alt, r_error)) {
          return false;
        }
      }
      if (r_stats != nullptr) {
        r_stats->advection_ms += elapsed_ms(t_adv0);
      }
    }

    /* ---- [Stage 06: Post-Source Narrow-Band & Pressure Eulerian Advection] ---- */
    {
      const auto t_gadv0 = Clock::now();
      if (config.warm_start_pressure) {
        k_advect_cell_scalar_sl<<<nt, TILE_VOXELS>>>(g.topo,
                                                     g.vel_u.data(),
                                                     g.vel_v.data(),
                                                     g.vel_w.data(),
                                                     g.pressure.data(),
                                                     g.scalar_scratch_a.data(),
                                                     0.0f,
                                                     dt_sub);
        g.pressure.swap(g.scalar_scratch_a);
      }
      if (config.enable_narrow_band) {
        /* 1. Monotone Semi-Lagrangian advection of `phi_surface` + clip/union + FIM reinit. */
        k_advect_cell_scalar_sl<<<nt, TILE_VOXELS>>>(g.topo,
                                                     g.vel_u.data(),
                                                     g.vel_v.data(),
                                                     g.vel_w.data(),
                                                     g.phi_surface.data(),
                                                     g.phi_scratch.data(),
                                                     sdf_bg,
                                                     dt_sub);
        g.phi_surface.swap(g.phi_scratch);
        k_clip_and_union_nb_surface<<<grid_blocks(nvox), 256>>>(
            nvox,
            g.phi_solid.data(),
            has_boundaries ? g.phi_source.data() : nullptr,
            has_boundaries ? g.phi_sink.data() : nullptr,
            g.phi_surface.data());
        if (config.implicit_box_domain) {
          k_mirror_closed_wall_phi<<<nt, TILE_VOXELS>>>(
              g.topo, g.phi_surface.data(), g.phi_scratch.data());
          g.phi_surface.swap(g.phi_scratch);
        }
        if (!gpu_fim_reinitialize_sdf(
                g, g.phi_surface, config.narrow_band_width + 3.0f, 6, r_error))
        {
          return false;
        }

        /* 2. Clamped Modified MacCormack advection of MAC `vel`. */
        k_advect_mac_vel_sl<<<nt, TILE_VOXELS>>>(g.topo,
                                                 g.vel_u.data(),
                                                 g.vel_v.data(),
                                                 g.vel_w.data(),
                                                 g.temp_u.data(),
                                                 g.temp_v.data(),
                                                 g.temp_w.data(),
                                                 dt_sub);
        k_advect_mac_vel_mc_limit<<<nt, TILE_VOXELS>>>(g.topo,
                                                       g.vel_u.data(),
                                                       g.vel_v.data(),
                                                       g.vel_w.data(),
                                                       g.temp_u.data(),
                                                       g.temp_v.data(),
                                                       g.temp_w.data(),
                                                       g.old_u.data(),
                                                       g.old_v.data(),
                                                       g.old_w.data(),
                                                       dt_sub);
        g.vel_u.swap(g.old_u);
        g.vel_v.swap(g.old_v);
        g.vel_w.swap(g.old_w);

        /* 3. Clamped MacCormack advection of paired Narrow-Band grids. */
        for (auto &ps : g.paired_scalars) {
          k_advect_cell_scalar_sl<<<nt, TILE_VOXELS>>>(g.topo,
                                                       g.vel_u.data(),
                                                       g.vel_v.data(),
                                                       g.vel_w.data(),
                                                       ps.data.data(),
                                                       ps.temp.data(),
                                                       0.0f,
                                                       dt_sub);
          k_advect_cell_scalar_mc_bwd_limit<<<nt, TILE_VOXELS>>>(g.topo,
                                                                 g.vel_u.data(),
                                                                 g.vel_v.data(),
                                                                 g.vel_w.data(),
                                                                 ps.data.data(),
                                                                 ps.temp.data(),
                                                                 g.scalar_scratch_a.data(),
                                                                 0.0f,
                                                                 dt_sub);
          ps.data.swap(g.scalar_scratch_a);
        }
        for (auto &pv : g.paired_vec3s) {
          k_advect_cell_vec3_sl<<<nt, TILE_VOXELS>>>(g.topo,
                                                     g.vel_u.data(),
                                                     g.vel_v.data(),
                                                     g.vel_w.data(),
                                                     pv.data.data(),
                                                     pv.temp.data(),
                                                     dt_sub);
          pv.data.swap(pv.temp);
        }
      }
      if (r_stats != nullptr) {
        r_stats->grid_advection_ms += elapsed_ms(t_gadv0);
      }
    }

    t_accum += dt_sub;
    substep++;
  }

  /* 5. Synchronize and download final particles once per frame. */
  if (!check_cuda(cudaDeviceSynchronize(), "frame synchronize", r_error)) {
    return false;
  }

  const int out_n = pt.count;
  io_particles.positions.resize(out_n);
  io_particles.velocities.resize(out_n);
  io_particles.ids.resize(out_n);
  io_particles.source_indices.resize(out_n);
  io_particles.radii.resize(out_n);
  io_particles.underresolved.resize(out_n);

  if (out_n > 0) {
    bool ok = pt.pos.download(reinterpret_cast<float3 *>(io_particles.positions.data()), out_n) &&
              pt.vel.download(reinterpret_cast<float3 *>(io_particles.velocities.data()), out_n) &&
              pt.id.download(io_particles.ids.data(), out_n) &&
              pt.source_index.download(io_particles.source_indices.data(), out_n) &&
              pt.radius.download(io_particles.radii.data(), out_n) &&
              pt.underresolved.download(io_particles.underresolved.data(), out_n);

    if (pt.use_apic) {
      io_particles.apic_cx.resize(out_n);
      io_particles.apic_cy.resize(out_n);
      io_particles.apic_cz.resize(out_n);
      ok = ok &&
           pt.apic_cx.download(reinterpret_cast<float3 *>(io_particles.apic_cx.data()), out_n) &&
           pt.apic_cy.download(reinterpret_cast<float3 *>(io_particles.apic_cy.data()), out_n) &&
           pt.apic_cz.download(reinterpret_cast<float3 *>(io_particles.apic_cz.data()), out_n);
    }
    if (pt.use_age) {
      io_particles.ages.resize(out_n);
      io_particles.lives.resize(out_n);
      ok = ok && pt.age.download(io_particles.ages.data(), out_n) &&
           pt.life.download(io_particles.lives.data(), out_n);
    }
    if (pt.use_vorticity) {
      io_particles.vorticities.resize(out_n);
      ok = ok && pt.vorticity.download(io_particles.vorticities.data(), out_n);
    }
    if (pt.use_viscosity) {
      io_particles.viscosities.resize(out_n);
      ok = ok && pt.viscosity.download(io_particles.viscosities.data(), out_n);
    }
    if (pt.use_density) {
      io_particles.densities.resize(out_n);
      ok = ok && pt.density.download(io_particles.densities.data(), out_n);
    }
    if (pt.use_divergence) {
      io_particles.divergences.resize(out_n);
      ok = ok && pt.divergence.download(io_particles.divergences.data(), out_n);
    }
    if (pt.use_droplet) {
      io_particles.droplets.resize(out_n);
      ok = ok && pt.droplet.download(io_particles.droplets.data(), out_n);
    }
    if (pt.use_ballistic) {
      io_particles.ballistics.resize(out_n);
      ok = ok && pt.ballistic.download(io_particles.ballistics.data(), out_n);
    }
    if (pt.use_rest) {
      io_particles.rest.resize(out_n);
      ok = ok && pt.rest.download(reinterpret_cast<float3 *>(io_particles.rest.data()), out_n);
      if (pt.use_dual_rest) {
        io_particles.rest2.resize(out_n);
        ok = ok &&
             pt.rest2.download(reinterpret_cast<float3 *>(io_particles.rest2.data()), out_n);
      }
    }
    for (size_t i = 0; i < num_pf; ++i) {
      io_particles.paired_floats[i].values.resize(out_n);
      ok = ok && pt.paired_floats[i].download(io_particles.paired_floats[i].values.data(), out_n);
    }
    for (size_t i = 0; i < num_pv3; ++i) {
      io_particles.paired_vec3s[i].values.resize(out_n);
      ok = ok && pt.paired_vec3s[i].download(
                     reinterpret_cast<float3 *>(io_particles.paired_vec3s[i].values.data()),
                     out_n);
    }
    if (!ok) {
      r_error = "FLIP CUDA: failed downloading output particles";
      return false;
    }
  }
  else {
    io_particles.apic_cx.clear();
    io_particles.apic_cy.clear();
    io_particles.apic_cz.clear();
    io_particles.ages.clear();
    io_particles.lives.clear();
    io_particles.vorticities.clear();
    io_particles.viscosities.clear();
    io_particles.densities.clear();
    io_particles.divergences.clear();
    io_particles.droplets.clear();
    io_particles.ballistics.clear();
    io_particles.rest.clear();
    io_particles.rest2.clear();
    for (auto &c : io_particles.paired_floats) c.values.clear();
    for (auto &c : io_particles.paired_vec3s) c.values.clear();
  }

  io_particles.initialized = true;

  /* 6. Download frame-end sparse VDB tiles if requested. */
  if (r_output_tiles != nullptr && g.topo.num_tiles > 0) {
    const int nt = g.topo.num_tiles;
    const size_t nvox = size_t(nt) * TILE_VOXELS;
    const bool want_surf = config.export_surface_tiles || config.enable_narrow_band;
    const bool want_vel = config.export_velocity_tiles || config.enable_narrow_band;
    const bool want_press = config.export_pressure_tiles;

    if (want_surf || want_vel || want_press || !g.paired_scalars.empty() ||
        !g.paired_vec3s.empty())
    {
      r_output_tiles->tile_coords.resize(nt);
      if (!g.tile_coords.download(reinterpret_cast<int3 *>(r_output_tiles->tile_coords.data()), nt))
      {
        r_error = "FLIP CUDA: failed downloading output tile coords";
        return false;
      }
      if (want_surf) {
        r_output_tiles->phi_surface.resize(nvox);
        if (!g.phi_surface.download(r_output_tiles->phi_surface.data(), nvox)) return false;
      }
      if (want_vel) {
        r_output_tiles->vel_u.resize(nvox);
        r_output_tiles->vel_v.resize(nvox);
        r_output_tiles->vel_w.resize(nvox);
        if (!g.vel_u.download(r_output_tiles->vel_u.data(), nvox) ||
            !g.vel_v.download(r_output_tiles->vel_v.data(), nvox) ||
            !g.vel_w.download(r_output_tiles->vel_w.data(), nvox))
        {
          return false;
        }
      }
      if (want_press) {
        r_output_tiles->pressure.resize(nvox);
        if (!g.pressure.download(r_output_tiles->pressure.data(), nvox)) return false;
      }
      r_output_tiles->paired_scalar_tiles.resize(g.paired_scalars.size());
      for (size_t i = 0; i < g.paired_scalars.size(); ++i) {
        r_output_tiles->paired_scalar_tiles[i].name = g.paired_scalars[i].name;
        r_output_tiles->paired_scalar_tiles[i].values.resize(nvox);
        if (!g.paired_scalars[i].data.download(
                r_output_tiles->paired_scalar_tiles[i].values.data(), nvox))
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
                nvox))
        {
          return false;
        }
      }
    }
  }

  if (r_stats != nullptr) {
    r_stats->internal_substeps = substep;
    r_stats->gpu_total_ms = elapsed_ms(t_total0);
  }
  return true;
}

/** \} */

}  // namespace blender::geometry::cuda
