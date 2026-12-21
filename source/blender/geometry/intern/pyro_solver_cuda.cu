#include "../GEO_pyro_bricks.hh"
/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * CUDA 12.8 host orchestrator for the shared 8x8x8 Block-Sparse Pyro3D Engine.
 */

#include "pyro_solver_cuda_kernels.cuh"

#ifndef NOMINMAX
#  define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cuda_gl_interop.h>

#include <cub/cub.cuh>
#include "fluid_brick_pool.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace blender::geometry {

namespace {

static bool pyro_cuda_sync_diag_enabled()
{
  static const bool enabled =
      (std::getenv("BLENDER_PYRO_SYNC_DIAG") != nullptr &&
       std::getenv("BLENDER_PYRO_SYNC_DIAG")[0] == '1') ||
      (std::getenv("PYRO_CUDA_DEBUG") != nullptr && std::getenv("PYRO_CUDA_DEBUG")[0] == '1');
  return enabled;
}

static bool pyro_cuda_check_stage(const char *stage)
{
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess && pyro_cuda_sync_diag_enabled()) {
    err = cudaDeviceSynchronize();
  }
  if (err != cudaSuccess) {
    std::fprintf(stderr, "PYRO_CUDA_ERR[%s]: %s (%d)\n", stage, cudaGetErrorString(err), int(err));
    return false;
  }
  return true;
}

struct PyroCudaDeviceCaps {
  int dev = -1;
  int sm_count = 0;
  int coop_launch = 0;
  size_t l3_shared_bytes = 0;
  int blocks_per_sm_pcg = 0;
};

static const PyroCudaDeviceCaps &get_device_caps_cached(const void *pcg_kernel_ptr)
{
  static thread_local PyroCudaDeviceCaps cached{};
  int dev = 0;
  cudaGetDevice(&dev);
  if (cached.dev != dev) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    int bpsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, pcg_kernel_ptr, 256, 0);
    cached.dev = dev;
    cached.sm_count = prop.multiProcessorCount;
    cached.coop_launch = prop.cooperativeLaunch;
    cached.blocks_per_sm_pcg = bpsm;
    cached.l3_shared_bytes = prop.sharedMemPerBlock;
    const size_t opt_in = std::min<size_t>(prop.sharedMemPerBlockOptin, 98304);
    if (opt_in > cached.l3_shared_bytes) {
      if (cudaFuncSetAttribute(k_pyro_mg_l3_cheb_single_cta_g,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(opt_in)) == cudaSuccess) {
        cached.l3_shared_bytes = opt_in;
      } else {
        cudaGetLastError(); /* The ordinary shared-memory limit remains usable.
                             */
      }
    }
  }
  return cached;
}

static int get_mg_route_env()
{
  /* 0=auto, 1=coop, 2=graph */
  const char *e = std::getenv("BLENDER_PYRO_MG_ROUTE");
  if (e == nullptr) {
    return 0;
  }
  if (std::strcmp(e, "coop") == 0) {
    return 1;
  }
  if (std::strcmp(e, "graph") == 0) {
    return 2;
  }
  return 0;
}

static void get_l3_solver_env(int &r_mode, int &r_sweeps)
{
  /* mode 0 = RBGS (sweeps = half_sweeps), mode 1 = Chebyshev-Jacobi (sweeps = 4 or 6) */
  r_mode = 0;
  r_sweeps = 8;
  const char *e = std::getenv("BLENDER_PYRO_L3_MODE");
  if (e == nullptr) {
    return;
  }
  if (std::strcmp(e, "rbgs4") == 0) {
    r_mode = 0;
    r_sweeps = 4;
  }
  else if (std::strcmp(e, "rbgs2") == 0) {
    r_mode = 0;
    r_sweeps = 2;
  }
  else if (std::strcmp(e, "rbgs12") == 0) {
    r_mode = 0;
    r_sweeps = 12;
  }
  else if (std::strcmp(e, "rbgs16") == 0) {
    r_mode = 0;
    r_sweeps = 16;
  }
  else if (std::strcmp(e, "cheb4") == 0) {
    r_mode = 1;
    r_sweeps = 4;
  }
  else if (std::strcmp(e, "cheb6") == 0) {
    r_mode = 1;
    r_sweeps = 6;
  }
}

static std::mutex &pyro_cuda_mutex()
{
  static std::mutex *mtx = new std::mutex();
  return *mtx;
}

static int32_t host_floor_div8(const int32_t i)
{
  return i >> 3;
}

static uint32_t next_pow2_u32(uint32_t v)
{
  if (v <= 1u) {
    return 1u;
  }
  v--;
  v |= v >> 1u;
  v |= v >> 2u;
  v |= v >> 4u;
  v |= v >> 8u;
  v |= v >> 16u;
  return v + 1u;
}

static uint64_t hash_key(uint64_t x);
[[maybe_unused]] static uint64_t pack_key(const int tx, const int ty, const int tz)
{
  constexpr int64_t bias = 1 << 19;
  const uint64_t ux = uint64_t(int64_t(tx) + bias) & 0xFFFFFULL;
  const uint64_t uy = uint64_t(int64_t(ty) + bias) & 0xFFFFFULL;
  const uint64_t uz = uint64_t(int64_t(tz) + bias) & 0xFFFFFULL;
  return (1ULL << 63) | ux | (uy << 20) | (uz << 40);
}

[[maybe_unused]] static int3 unpack_key(const uint64_t key)
{
  constexpr int64_t bias = 1 << 19;
  const int tx = int(int64_t(key & 0xFFFFFULL) - bias);
  const int ty = int(int64_t((key >> 20) & 0xFFFFFULL) - bias);
  const int tz = int(int64_t((key >> 40) & 0xFFFFFULL) - bias);
  return make_int3(tx, ty, tz);
}

[[maybe_unused]] static uint64_t hash_key(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

template<typename T, bool Grid = false> class GpuBuf {
 private:
  T *ptr_ = nullptr;
  size_t cap_ = 0;

 public:
  GpuBuf() = default;
  ~GpuBuf()
  {
    this->free();
  }
  GpuBuf(const GpuBuf &) = delete;
  GpuBuf &operator=(const GpuBuf &) = delete;
  GpuBuf(GpuBuf &&o) noexcept : ptr_(o.ptr_), cap_(o.cap_)
  {
    o.ptr_ = nullptr;
    o.cap_ = 0;
  }
  GpuBuf &operator=(GpuBuf &&o) noexcept
  {
    if (this != &o) {
      this->free();
      ptr_ = o.ptr_;
      cap_ = o.cap_;
      o.ptr_ = nullptr;
      o.cap_ = 0;
    }
    return *this;
  }

  bool ensure(const size_t n)
  {
    if (n <= cap_ && (!Grid || cap_ <= std::max<size_t>(n * 2ULL, 2097152ULL))) {
      return true;
    }
    const size_t prev_cap = cap_;
    this->free();
    const size_t alloc_n = (prev_cap > 0) ?
                               std::max<size_t>(n, prev_cap + prev_cap / (Grid ? 4ULL : 2ULL)) :
                               n;
    if constexpr (Grid) {
      if (auto pool = fluid_pages::get()) {
        if (cudaMallocFromPoolAsync((void **)&ptr_, alloc_n * sizeof(T), pool, nullptr) !=
            cudaSuccess)
        {
          ptr_ = nullptr;
          return false;
        }
        cap_ = alloc_n;
        return true;
      }
    }
    if (cudaMalloc(&ptr_, alloc_n * sizeof(T)) != cudaSuccess) {
      ptr_ = nullptr;
      cap_ = 0;
      return false;
    }
    cap_ = alloc_n;
    return true;
  }

  void free()
  {
    if (ptr_ != nullptr) {
      if (Grid && fluid_pages::get()) cudaFreeAsync(ptr_,nullptr);
      else cudaFree(ptr_);
      ptr_ = nullptr;
    }
    cap_ = 0;
  }

  T *get() const
  {
    return ptr_;
  }
  size_t capacity_bytes() const
  {
    return cap_ * sizeof(T);
  }
};

struct GpuPyroMgBuffers {
  int dim = 8;
  int voxels_per_tile = 512;
  size_t stride = 0;
  GpuBuf<float, true> slab;

  bool ensure(const int num_tiles, const int d)
  {
    dim = d;
    voxels_per_tile = d * d * d;
    stride = size_t(std::max(num_tiles, 1)) * size_t(voxels_per_tile);
    return slab.ensure(stride * 8ULL);
  }

  DevicePyroMgLevel view() const
  {
    float *p = slab.get();
    DevicePyroMgLevel v{};
    v.dim = dim;
    v.voxels = voxels_per_tile;
    v.diag = p + stride * 0ULL;
    v.dir_excess = p + stride * 1ULL;
    v.px = p + stride * 2ULL;
    v.py = p + stride * 3ULL;
    v.pz = p + stride * 4ULL;
    v.rhs = p + stride * 5ULL;
    v.x = p + stride * 6ULL;
    v.r = p + stride * 7ULL;
    return v;
  }

  size_t bytes() const
  {
    return slab.capacity_bytes();
  }

  void free()
  {
    stride = 0;
    slab.free();
  }
};

struct GpuPyroFlatMgBuffers {
  int cap_per_color = 0;
  size_t need_c = 0;
  GpuBuf<int> d_counts;
  GpuBuf<int32_t, true> slab_i32; /* red_cids[c], black_cids[c], red_nbr6[6c], black_nbr6[6c] = 14*c */
  GpuBuf<float, true> slab_f32;   /* red_inv_diag[c], black_inv_diag[c], red_w6[6c], black_w6[6c] = 14*c */

  bool ensure(const int num_tiles, const int d)
  {
    const int voxels = d * d * d;
    const int need = (d == 1) ? std::max(num_tiles, 1) : std::max((num_tiles * voxels) / 2, 1);
    need_c = size_t(need);
    cap_per_color = std::max(cap_per_color, need);
    return d_counts.ensure(2) && slab_i32.ensure(need_c * 14ULL) && slab_f32.ensure(need_c * 14ULL);
  }

  DevicePyroFlatMgLevel view(const int num_tiles, const int d) const
  {
    const int voxels = d * d * d;
    const int need = (d == 1) ? std::max(num_tiles, 1) : std::max((num_tiles * voxels) / 2, 1);
    const size_t c = size_t(need);
    int32_t *ip = slab_i32.get();
    float *fp = slab_f32.get();
    DevicePyroFlatMgLevel f{};
    f.capacity = need;
    f.d_counts = d_counts.get();
    f.red_cids = ip;
    f.black_cids = ip + c;
    f.red_nbr6 = ip + c * 2ULL;
    f.black_nbr6 = ip + c * 8ULL;
    f.red_inv_diag = fp;
    f.black_inv_diag = fp + c;
    f.red_w6 = fp + c * 2ULL;
    f.black_w6 = fp + c * 8ULL;
    return f;
  }

  size_t bytes() const
  {
    return d_counts.capacity_bytes() + slab_i32.capacity_bytes() + slab_f32.capacity_bytes();
  }

  void free()
  {
    cap_per_color = 0;
    need_c = 0;
    d_counts.free();
    slab_i32.free();
    slab_f32.free();
  }
};

struct GpuPyroFieldSlot {
  size_t stride_vox = 0;
  GpuBuf<float, true> slab;

  bool ensure(const size_t n_vox)
  {
    stride_vox = std::max<size_t>(n_vox, 512);
    return slab.ensure(stride_vox * 16ULL);
  }

  DevicePyroFields view() const
  {
    float *p = slab.get();
    const size_t s = stride_vox;
    DevicePyroFields f{};
    f.density = p + s * 0ULL;
    f.temperature = p + s * 1ULL;
    f.fuel = p + s * 2ULL;
    f.flame = p + s * 3ULL;
    f.divergence = p + s * 4ULL;
    f.pressure = p + s * 5ULL;
    f.phi_solid = p + s * 6ULL;
    f.vel_x = p + s * 7ULL;
    f.vel_y = p + s * 8ULL;
    f.vel_z = p + s * 9ULL;
    f.open_x = p + s * 10ULL;
    f.open_y = p + s * 11ULL;
    f.open_z = p + s * 12ULL;
    f.svel_x = p + s * 13ULL;
    f.svel_y = p + s * 14ULL;
    f.svel_z = p + s * 15ULL;
    return f;
  }

  size_t bytes() const
  {
    return slab.capacity_bytes();
  }

  void free()
  {
    stride_vox = 0;
    slab.free();
  }
};

struct GpuPyroBvh {
  uint64_t hash = 0;
  int num_tris = 0;
  int num_nodes = 0;
  float solid_offset = 0.0f;
  float friction = 0.0f;
  bool animated = false;
  bool is_volume = false;

  GpuBuf<float4> tri_v0, tri_v1, tri_v2;
  GpuBuf<float4> tri_vel0, tri_vel1, tri_vel2;
  GpuBuf<float4> node_bmin, node_bmax;
  GpuBuf<int2> node_links;

  /* Volume SDF collider fields. */
  int vol_nx = 0;
  int vol_ny = 0;
  int vol_nz = 0;
  float vol_w2i[12] = {};
  float vol_bg_phi = 1.0f;
  float vol_voxel_size = 0.05f;
  bool vol_has_vel = false;
  GpuBuf<float> vol_sdf;
  GpuBuf<float> vol_vel;

  bool upload_vol_from_host(const PyroCudaMeshCollider &col)
  {
    is_volume = true;
    num_tris = 0;
    num_nodes = 0;
    if (!col.enabled || col.vol_nx < 2 || col.vol_ny < 2 || col.vol_nz < 2 ||
        col.vol_sdf == nullptr)
    {
      vol_nx = vol_ny = vol_nz = 0;
      return false;
    }
    const size_t n_vox = size_t(col.vol_nx) * size_t(col.vol_ny) * size_t(col.vol_nz);
    if (!vol_sdf.ensure(n_vox) ||
        cudaMemcpy(vol_sdf.get(), col.vol_sdf, n_vox * sizeof(float), cudaMemcpyHostToDevice) !=
            cudaSuccess)
    {
      vol_nx = vol_ny = vol_nz = 0;
      return false;
    }
    vol_has_vel = col.vol_has_vel && (col.vol_vel != nullptr);
    if (vol_has_vel) {
      if (!vol_vel.ensure(n_vox * 3) ||
          cudaMemcpy(vol_vel.get(),
                     col.vol_vel,
                     n_vox * 3 * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess)
      {
        vol_has_vel = false;
      }
    }
    vol_nx = col.vol_nx;
    vol_ny = col.vol_ny;
    vol_nz = col.vol_nz;
    for (int k = 0; k < 12; ++k) {
      vol_w2i[k] = col.vol_w2i[k];
    }
    vol_bg_phi = col.vol_bg_phi;
    vol_voxel_size = col.vol_voxel_size;
    solid_offset = col.solid_offset;
    friction = col.friction;
    animated = col.animated;
    hash = col.geometry_hash;
    return true;
  }

  bool upload_from_host(const PyroCudaMeshCollider &col)
  {
    if (col.is_volume) {
      return upload_vol_from_host(col);
    }
    is_volume = false;
    vol_nx = vol_ny = vol_nz = 0;
    if (!col.enabled || col.num_tris <= 0 || col.num_verts <= 0 || !col.vert_pos ||
        !col.tri_indices)
    {
      num_tris = 0;
      num_nodes = 0;
      return false;
    }

    struct TriBuild {
      float4 v0, v1, v2;
      float4 vv0, vv1, vv2;
      float3 bmin, bmax, cent;
    };
    std::vector<TriBuild> tris(size_t(col.num_tris));
    for (int i = 0; i < col.num_tris; ++i) {
      const int i0 = col.tri_indices[i * 3 + 0];
      const int i1 = col.tri_indices[i * 3 + 1];
      const int i2 = col.tri_indices[i * 3 + 2];
      auto load_v = [&](const int idx) -> float4 {
        return make_float4(col.vert_pos[idx * 3 + 0],
                           col.vert_pos[idx * 3 + 1],
                           col.vert_pos[idx * 3 + 2],
                           0.0f);
      };
      auto load_vv = [&](const int idx) -> float4 {
        if (!col.vert_vel) {
          return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return make_float4(col.vert_vel[idx * 3 + 0],
                           col.vert_vel[idx * 3 + 1],
                           col.vert_vel[idx * 3 + 2],
                           0.0f);
      };
      TriBuild &tb = tris[size_t(i)];
      tb.v0 = load_v(i0);
      tb.v1 = load_v(i1);
      tb.v2 = load_v(i2);
      tb.vv0 = load_vv(i0);
      tb.vv1 = load_vv(i1);
      tb.vv2 = load_vv(i2);
      tb.bmin = make_float3(std::min({tb.v0.x, tb.v1.x, tb.v2.x}),
                            std::min({tb.v0.y, tb.v1.y, tb.v2.y}),
                            std::min({tb.v0.z, tb.v1.z, tb.v2.z}));
      tb.bmax = make_float3(std::max({tb.v0.x, tb.v1.x, tb.v2.x}),
                            std::max({tb.v0.y, tb.v1.y, tb.v2.y}),
                            std::max({tb.v0.z, tb.v1.z, tb.v2.z}));
      tb.cent = make_float3((tb.v0.x + tb.v1.x + tb.v2.x) * (1.0f / 3.0f),
                            (tb.v0.y + tb.v1.y + tb.v2.y) * (1.0f / 3.0f),
                            (tb.v0.z + tb.v1.z + tb.v2.z) * (1.0f / 3.0f));
    }

    std::vector<float4> h_bmin, h_bmax;
    std::vector<int2> h_links;
    h_bmin.reserve(size_t(col.num_tris) * 2);
    h_bmax.reserve(size_t(col.num_tris) * 2);
    h_links.reserve(size_t(col.num_tris) * 2);

    auto build_node = [&](auto &self, const int start, const int end) -> int {
      const int node_idx = int(h_bmin.size());
      h_bmin.push_back(make_float4(0, 0, 0, 0));
      h_bmax.push_back(make_float4(0, 0, 0, 0));
      h_links.push_back(make_int2(0, 0));

      float3 bmin = make_float3(1.0e30f, 1.0e30f, 1.0e30f);
      float3 bmax = make_float3(-1.0e30f, -1.0e30f, -1.0e30f);
      float3 cmin = make_float3(1.0e30f, 1.0e30f, 1.0e30f);
      float3 cmax = make_float3(-1.0e30f, -1.0e30f, -1.0e30f);
      for (int i = start; i < end; ++i) {
        const TriBuild &tb = tris[size_t(i)];
        bmin = make_float3(
            std::min(bmin.x, tb.bmin.x), std::min(bmin.y, tb.bmin.y), std::min(bmin.z, tb.bmin.z));
        bmax = make_float3(
            std::max(bmax.x, tb.bmax.x), std::max(bmax.y, tb.bmax.y), std::max(bmax.z, tb.bmax.z));
        cmin = make_float3(
            std::min(cmin.x, tb.cent.x), std::min(cmin.y, tb.cent.y), std::min(cmin.z, tb.cent.z));
        cmax = make_float3(
            std::max(cmax.x, tb.cent.x), std::max(cmax.y, tb.cent.y), std::max(cmax.z, tb.cent.z));
      }
      h_bmin[size_t(node_idx)] = make_float4(bmin.x, bmin.y, bmin.z, 0.0f);
      h_bmax[size_t(node_idx)] = make_float4(bmax.x, bmax.y, bmax.z, 0.0f);

      const int count = end - start;
      if (count <= 4) {
        h_links[size_t(node_idx)] = make_int2(-start - 1, count);
        return node_idx;
      }

      const float ex = cmax.x - cmin.x;
      const float ey = cmax.y - cmin.y;
      const float ez = cmax.z - cmin.z;
      const int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
      const int mid = start + count / 2;
      std::nth_element(
          tris.begin() + start,
          tris.begin() + mid,
          tris.begin() + end,
          [axis](const TriBuild &a, const TriBuild &b) {
            const float va = (axis == 0) ? a.cent.x : ((axis == 1) ? a.cent.y : a.cent.z);
            const float vb = (axis == 0) ? b.cent.x : ((axis == 1) ? b.cent.y : b.cent.z);
            return va < vb;
          });
      const int left = self(self, start, mid);
      const int right = self(self, mid, end);
      h_links[size_t(node_idx)] = make_int2(left, right);
      return node_idx;
    };

    build_node(build_node, 0, col.num_tris);

    num_tris = col.num_tris;
    num_nodes = int(h_bmin.size());
    hash = col.geometry_hash;
    solid_offset = col.solid_offset;
    friction = col.friction;
    animated = (col.vert_vel != nullptr);

    const size_t ntris = size_t(num_tris);
    std::vector<float4> hv0(ntris), hv1(ntris), hv2(ntris);
    std::vector<float4> hvv0(ntris), hvv1(ntris), hvv2(ntris);
    for (int i = 0; i < num_tris; ++i) {
      hv0[size_t(i)] = tris[size_t(i)].v0;
      hv1[size_t(i)] = tris[size_t(i)].v1;
      hv2[size_t(i)] = tris[size_t(i)].v2;
      hvv0[size_t(i)] = tris[size_t(i)].vv0;
      hvv1[size_t(i)] = tris[size_t(i)].vv1;
      hvv2[size_t(i)] = tris[size_t(i)].vv2;
    }

    if (!tri_v0.ensure(size_t(num_tris)) || !tri_v1.ensure(size_t(num_tris)) ||
        !tri_v2.ensure(size_t(num_tris)) || !tri_vel0.ensure(size_t(num_tris)) ||
        !tri_vel1.ensure(size_t(num_tris)) || !tri_vel2.ensure(size_t(num_tris)) ||
        !node_bmin.ensure(size_t(num_nodes)) || !node_bmax.ensure(size_t(num_nodes)) ||
        !node_links.ensure(size_t(num_nodes)))
    {
      return false;
    }

    cudaMemcpy(tri_v0.get(), hv0.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(tri_v1.get(), hv1.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(tri_v2.get(), hv2.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        tri_vel0.get(), hvv0.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        tri_vel1.get(), hvv1.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        tri_vel2.get(), hvv2.data(), size_t(num_tris) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        node_bmin.get(), h_bmin.data(), size_t(num_nodes) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        node_bmax.get(), h_bmax.data(), size_t(num_nodes) * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(
        node_links.get(), h_links.data(), size_t(num_nodes) * sizeof(int2), cudaMemcpyHostToDevice);
    return true;
  }

  DevicePyroBvhData view() const
  {
    DevicePyroBvhData d{};
    d.num_tris = num_tris;
    d.num_nodes = num_nodes;
    d.solid_offset = solid_offset;
    d.friction = friction;
    d.animated = animated;
    d.tri_v0 = tri_v0.get();
    d.tri_v1 = tri_v1.get();
    d.tri_v2 = tri_v2.get();
    d.tri_vel0 = tri_vel0.get();
    d.tri_vel1 = tri_vel1.get();
    d.tri_vel2 = tri_vel2.get();
    d.node_bmin = node_bmin.get();
    d.node_bmax = node_bmax.get();
    d.node_links = node_links.get();
    return d;
  }

  DevicePyroVolColliderData vol_view() const
  {
    DevicePyroVolColliderData vc{};
    vc.nx = vol_nx;
    vc.ny = vol_ny;
    vc.nz = vol_nz;
    vc.w2i00 = vol_w2i[0];
    vc.w2i01 = vol_w2i[1];
    vc.w2i02 = vol_w2i[2];
    vc.w2i03 = vol_w2i[3];
    vc.w2i10 = vol_w2i[4];
    vc.w2i11 = vol_w2i[5];
    vc.w2i12 = vol_w2i[6];
    vc.w2i13 = vol_w2i[7];
    vc.w2i20 = vol_w2i[8];
    vc.w2i21 = vol_w2i[9];
    vc.w2i22 = vol_w2i[10];
    vc.w2i23 = vol_w2i[11];
    vc.bg_phi = vol_bg_phi;
    vc.voxel_size = vol_voxel_size;
    vc.solid_offset = solid_offset;
    vc.friction = friction;
    vc.has_vel = vol_has_vel;
    vc.sdf = vol_sdf.get();
    vc.vel = vol_has_vel ? vol_vel.get() : nullptr;
    return vc;
  }

  size_t bytes() const
  {
    return tri_v0.capacity_bytes() + tri_v1.capacity_bytes() + tri_v2.capacity_bytes() +
           tri_vel0.capacity_bytes() + tri_vel1.capacity_bytes() + tri_vel2.capacity_bytes() +
           node_bmin.capacity_bytes() + node_bmax.capacity_bytes() + node_links.capacity_bytes() +
           vol_sdf.capacity_bytes() + vol_vel.capacity_bytes();
  }

  /* GpuPyroBvh members are RAII GpuBuf<T>; cleaned automatically on destruction. */
};

struct GpuPyroSession {
  uint64_t cache_key = 0;
  bool has_state = false;
  PyroCudaGridConfig last_cfg = {};

  int num_tiles = 0;

  /* Double-buffered Topology GPU buffers (zero H2D/unordered_map rebuilds) */
  int topo_slot = 0;
  GpuBuf<int3> d_tile_coords_buf[2];
  GpuBuf<int32_t> d_tile_nbr27_buf[2];
  uint32_t hash_mask = 0;
  GpuBuf<uint64_t> d_hash_keys_buf[2];
  GpuBuf<int32_t> d_hash_vals_buf[2];
  GpuBuf<int32_t> d_new_to_old;
  GpuBuf<uint8_t> d_tile_active;
  GpuBuf<uint8_t> d_tile_keep;
  GpuBuf<unsigned> d_page_mask;
  GpuBuf<float> d_l3_pcg_work;
  GpuBuf<float> d_pre_pressure;
  GpuBuf<float> d_mid_pressure;
  uint64_t warm_pre_topo_ver = 0;
  uint64_t warm_mid_topo_ver = 0;
  GpuBuf<int> d_topo_dirty;
  GpuBuf<int> d_new_nt;
  GpuBuf<int3> d_seed_tiles;
  GpuBuf<uint64_t> d_cand_keys;
  GpuBuf<uint64_t> d_unsorted_keys;
  GpuBuf<uint64_t> d_sorted_keys;
  GpuBuf<uint8_t> cub_temp;

  const GpuBuf<int3> &d_tile_coords() const { return d_tile_coords_buf[topo_slot]; }
  const GpuBuf<int32_t> &d_tile_nbr27() const { return d_tile_nbr27_buf[topo_slot]; }
  const GpuBuf<uint64_t> &d_hash_keys() const { return d_hash_keys_buf[topo_slot]; }
  const GpuBuf<int32_t> &d_hash_vals() const { return d_hash_vals_buf[topo_slot]; }

  /* Ping-pong active field slot */
  int active_slot = 0;
  GpuPyroFieldSlot slots[2];

  /* Shared scratch vectors (7 floats/voxel) backed by a single contiguous slab */
  struct ScratchView {
    float *ptr = nullptr;
    float *get() const { return ptr; }
  };
  GpuBuf<float, true> scratch_slab;
  ScratchView scratch[7];
  uint64_t latest_snapshot_id = 0;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t prev_copy_done_ev = nullptr;

  /* Coarse MG hierarchy (L1 4^3, L2 2^3, L3 1^3) + persistent L0 diag/uniform flag + flattened RB */
  GpuBuf<float, true> d_l0_diag;
  GpuBuf<uint8_t> d_l0_uniform;
  GpuBuf<uint8_t, true> d_l0_face_mask;
  GpuPyroMgBuffers mg_l1, mg_l2, mg_l3;
  GpuPyroFlatMgBuffers flat_l1, flat_l2, flat_l3;

  /* Invariant MG matrix & CFL speed cache */
  uint64_t topo_version = 1;
  uint64_t matrix_topo_ver = 0;
  uint64_t matrix_sig = 0;
  uint64_t step_bc_sig = 0;
  uint64_t collider_valid_topo_ver = 0;
  uint64_t collider_valid_bc_sig = 0;
  uint64_t bc_nonce = 1;
  bool matrix_valid = false;
  bool has_last_max_speed = false;
  double last_max_speed = 0.0;
  double frame_h2d_bytes = 0.0;
  double frame_d2h_bytes = 0.0;

  /* Reductions & stats */
  GpuBuf<uint64_t> d_has_dir;
  GpuBuf<int32_t> d_first_act;
  GpuBuf<double> d_scalars;
  GpuBuf<int> d_out_iters;
  GpuBuf<double> d_out_rel_res;
  GpuBuf<float> d_max4;
  GpuBuf<float> d_mid_div;
  GpuBuf<float> d_fin_div;
  GpuBuf<int32_t> d_aabb6;

  /* Deferred CUDA Event Span Ring: records spans asynchronously, resolves in 1 sync at frame end. */
  struct TimedSpan {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    double *dst = nullptr;
  };
  std::vector<TimedSpan> event_ring;
  size_t event_active_count = 0;

  /* Cached CUDA Graph for 1 PCG iteration (V-cycle + GPU-side scalar dot/update/axpy) */
  cudaStream_t cap_stream = nullptr;
  cudaGraphExec_t pcg_graph_exec = nullptr;
  uint64_t pcg_graph_key = 0;
  int pcg_limit = 0;
  bool pcg_while = false;
  bool pcg_no_while = false;
  bool purely_ground = false;

  void invalidate_pcg_graph()
  {
    if (pcg_graph_exec != nullptr) {
      cudaGraphExecDestroy(pcg_graph_exec);
      pcg_graph_exec = nullptr;
    }
    pcg_graph_key = 0;
  }

  int begin_span(double *dst)
  {
    if (event_active_count >= event_ring.size()) {
      TimedSpan s{};
      if (cudaEventCreate(&s.ev0) != cudaSuccess || cudaEventCreate(&s.ev1) != cudaSuccess) {
        if (s.ev0) cudaEventDestroy(s.ev0);
        if (s.ev1) cudaEventDestroy(s.ev1);
        return -1;
      }
      event_ring.push_back(s);
    }
    const int idx = int(event_active_count++);
    event_ring[size_t(idx)].dst = dst;
    cudaEventRecord(event_ring[size_t(idx)].ev0, nullptr);
    return idx;
  }

  void end_span(const int idx)
  {
    if (idx >= 0 && size_t(idx) < event_active_count) {
      cudaEventRecord(event_ring[size_t(idx)].ev1, nullptr);
    }
  }

  void resolve_spans(const bool allow_sync, double *r_sync_ms = nullptr)
  {
    if (event_active_count == 0) {
      return;
    }
    if (allow_sync) {
      cudaEvent_t last_ev = event_ring[event_active_count - 1].ev1;
      const bool already_done = (cudaEventQuery(last_ev) == cudaSuccess);
      if (!already_done) {
        const auto s0 = std::chrono::high_resolution_clock::now();
        cudaEventSynchronize(last_ev);
        const auto s1 = std::chrono::high_resolution_clock::now();
        if (r_sync_ms) {
          *r_sync_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
        }
      }
    }
    for (size_t i = 0; i < event_active_count; ++i) {
      const TimedSpan &s = event_ring[i];
      if (s.dst != nullptr && cudaEventQuery(s.ev1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, s.ev0, s.ev1) == cudaSuccess) {
          *s.dst += double(ms);
        }
      }
    }
    event_active_count = 0;
  }

  void invalidate_matrix()
  {
    matrix_valid = false;
  }

  /* Sparse source batch upload buffers */
  GpuBuf<int32_t> src_gx, src_gy, src_gz;
  GpuBuf<float> src_d, src_t, src_fu, src_fl, src_div, src_vx, src_vy, src_vz;

  /* Compact seed/export buffers */
  GpuBuf<float> cmp_d, cmp_t, cmp_fl, cmp_fu, cmp_v;

  /* Collider BVH cache */
  std::vector<std::unique_ptr<GpuPyroBvh>> bvhs;

  DevicePyroTopo topo_view() const
  {
    DevicePyroTopo t{};
    t.num_tiles = num_tiles;
    t.dx = last_cfg.dx;
    t.inv_dx = (last_cfg.dx > 0.0f) ? (1.0f / last_cfg.dx) : 20.0f;
    t.origin = make_float3(last_cfg.origin.x, last_cfg.origin.y, last_cfg.origin.z);
    t.dom_min_cell = make_int3(
        last_cfg.domain_min_cell.x, last_cfg.domain_min_cell.y, last_cfg.domain_min_cell.z);
    t.dom_max_cell = make_int3(
        last_cfg.domain_max_cell.x, last_cfg.domain_max_cell.y, last_cfg.domain_max_cell.z);
    t.closed_mask = last_cfg.closed_bounds_mask;
    t.clip_to_domain = last_cfg.clip_to_domain;
    t.ground_only = purely_ground;
    t.ground_collision = last_cfg.ground_collision;
    t.ground_axis = last_cfg.ground_axis;
    t.ground_height = last_cfg.ground_height;
    t.tile_coords = d_tile_coords().get();
    t.tile_nbr27 = d_tile_nbr27().get();
    t.hash_mask = hash_mask;
    t.hash_keys = d_hash_keys().get();
    t.hash_vals = d_hash_vals().get();
    return t;
  }

  GpuPyroFieldSlot &cur_slot()
  {
    return slots[active_slot];
  }
  GpuPyroFieldSlot &alt_slot()
  {
    return slots[1 - active_slot];
  }

  bool ensure_scratch_and_mg(const int nt)
  {
    const size_t n_vox = size_t(std::max(nt, 1)) * 512;
    fluid_pages::Batch trace(nullptr,"pyro",nt);
    if (scratch_slab.capacity_bytes()!=n_vox*7ULL*sizeof(float)) invalidate_pcg_graph();
    if (!scratch_slab.ensure(n_vox * 7ULL)) {
      return false;
    }
    for (int i = 0; i < 7; ++i) {
      scratch[i].ptr = scratch_slab.get() + size_t(i) * n_vox;
    }
    if (!d_l0_diag.ensure(n_vox) || !d_l0_face_mask.ensure(n_vox) ||
        !d_l0_uniform.ensure(size_t(std::max(nt, 1))) ||
        !mg_l1.ensure(nt, 4) || !mg_l2.ensure(nt, 2) || !mg_l3.ensure(nt, 1) ||
        !flat_l1.ensure(nt, 4) || !flat_l2.ensure(nt, 2) || !flat_l3.ensure(nt, 1))
    {
      return false;
    }
    if (!d_has_dir.ensure(1) || !d_first_act.ensure(1) || !d_scalars.ensure(8) ||
        !d_out_iters.ensure(2) || !d_out_rel_res.ensure(1) || !d_max4.ensure(4) ||
        !d_mid_div.ensure(1) || !d_fin_div.ensure(1) || !d_aabb6.ensure(12))
    {
      return false;
    }
    return true;
  }

  size_t total_vram_bytes() const
  {
    size_t b = d_tile_coords_buf[0].capacity_bytes() + d_tile_coords_buf[1].capacity_bytes() +
               d_tile_nbr27_buf[0].capacity_bytes() + d_tile_nbr27_buf[1].capacity_bytes() +
               d_hash_keys_buf[0].capacity_bytes() + d_hash_keys_buf[1].capacity_bytes() +
               d_hash_vals_buf[0].capacity_bytes() + d_hash_vals_buf[1].capacity_bytes() +
               d_page_mask.capacity_bytes() + d_l3_pcg_work.capacity_bytes() + d_pre_pressure.capacity_bytes() + d_mid_pressure.capacity_bytes() + d_new_to_old.capacity_bytes() + d_tile_active.capacity_bytes() +
               d_tile_keep.capacity_bytes() + d_cand_keys.capacity_bytes() +
               d_unsorted_keys.capacity_bytes() + d_sorted_keys.capacity_bytes() +
               cub_temp.capacity_bytes() +
               slots[0].bytes() + slots[1].bytes() + d_l0_diag.capacity_bytes() +
               d_l0_uniform.capacity_bytes() + d_l0_face_mask.capacity_bytes() + mg_l1.bytes() +
               mg_l2.bytes() + mg_l3.bytes() + flat_l1.bytes() + flat_l2.bytes() + flat_l3.bytes() +
               scratch_slab.capacity_bytes();
    for (const auto &bvh : bvhs) {
      b += bvh->bytes();
    }
    b += cmp_d.capacity_bytes() + cmp_t.capacity_bytes() + cmp_fl.capacity_bytes() +
         cmp_fu.capacity_bytes() + cmp_v.capacity_bytes();
    return b;
  }

  void clear_state()
  {
    if (copy_stream != nullptr) {
      cudaStreamSynchronize(copy_stream);
    }
    has_state = false;
    num_tiles = 0;
    invalidate_matrix();
    has_last_max_speed = false;
    last_max_speed = 0.0;
    topo_version++;
  }

  void free_all()
  {
    clear_state();
    d_tile_coords_buf[0].free();
    d_tile_coords_buf[1].free();
    d_tile_nbr27_buf[0].free();
    d_tile_nbr27_buf[1].free();
    d_hash_keys_buf[0].free();
    d_hash_keys_buf[1].free();
    d_hash_vals_buf[0].free();
    d_hash_vals_buf[1].free();
    d_new_to_old.free();
    d_tile_active.free();
    d_tile_keep.free();
    d_page_mask.free();
    d_l3_pcg_work.free();
    d_pre_pressure.free();
    d_mid_pressure.free();
    warm_pre_topo_ver = 0;
    warm_mid_topo_ver = 0;
    d_topo_dirty.free();
    d_new_nt.free();
    d_seed_tiles.free();
    d_cand_keys.free();
    d_unsorted_keys.free();
    d_sorted_keys.free();
    cub_temp.free();
    slots[0].free();
    slots[1].free();
    scratch_slab.free();
    for (int i = 0; i < 7; ++i) {
      scratch[i].ptr = nullptr;
    }
    if (prev_copy_done_ev != nullptr) {
      cudaEventDestroy(prev_copy_done_ev);
      prev_copy_done_ev = nullptr;
    }
    if (copy_stream != nullptr) {
      cudaStreamDestroy(copy_stream);
      copy_stream = nullptr;
    }
    d_l0_diag.free();
    d_l0_uniform.free();
    d_l0_face_mask.free();
    mg_l1.free();
    mg_l2.free();
    mg_l3.free();
    flat_l1.free();
    flat_l2.free();
    flat_l3.free();
    d_has_dir.free();
    d_first_act.free();
    d_scalars.free();
    d_out_iters.free();
    d_out_rel_res.free();
    d_max4.free();
    d_mid_div.free();
    d_fin_div.free();
    d_aabb6.free();
    src_gx.free();
    src_gy.free();
    src_gz.free();
    src_d.free();
    src_t.free();
    src_fu.free();
    src_fl.free();
    src_div.free();
    src_vx.free();
    src_vy.free();
    src_vz.free();
    cmp_d.free();
    cmp_t.free();
    cmp_fl.free();
    cmp_fu.free();
    cmp_v.free();
    bvhs.clear();
    for (TimedSpan &s : event_ring) {
      if (s.ev0) cudaEventDestroy(s.ev0);
      if (s.ev1) cudaEventDestroy(s.ev1);
    }
    event_ring.clear();
    event_active_count = 0;
    invalidate_pcg_graph();
    if (cap_stream != nullptr) {
      cudaStreamDestroy(cap_stream);
      cap_stream = nullptr;
    }
  }
};

static std::unordered_map<uint64_t, GpuPyroSession *> &gpu_sessions()
{
  /* Intentionally leaked heap map: freed explicitly in pyro_cuda_free_all_sessions(). */
  static auto *s_map = new std::unordered_map<uint64_t, GpuPyroSession *>();
  return *s_map;
}

static GpuPyroSession &get_or_create_session(const uint64_t key)
{
  auto &m = gpu_sessions();
  auto it = m.find(key);
  if (it == m.end()) {
    GpuPyroSession *s = new GpuPyroSession();
    s->cache_key = key;
    m[key] = s;
    return *s;
  }
  return *it->second;
}

static bool rebuild_session_tiles(GpuPyroSession &sess,
                                  const PyroCudaGridConfig &cfg,
                                  const std::vector<int3> &seed_tiles,
                                  const bool scan_existing,
                                  const int dilation,
                                  double *r_topo_ms = nullptr,
                                  double *r_sync_ms = nullptr)
{
  const auto h_t0 = std::chrono::high_resolution_clock::now();
  sess.last_cfg = cfg;
  const int dom_tx0 = host_floor_div8(cfg.domain_min_cell.x);
  const int dom_ty0 = host_floor_div8(cfg.domain_min_cell.y);
  const int dom_tz0 = host_floor_div8(cfg.domain_min_cell.z);
  const int dom_tx1 = host_floor_div8(std::max(cfg.domain_max_cell.x - 1, cfg.domain_min_cell.x));
  const int dom_ty1 = host_floor_div8(std::max(cfg.domain_max_cell.y - 1, cfg.domain_min_cell.y));
  const int dom_tz1 = host_floor_div8(std::max(cfg.domain_max_cell.z - 1, cfg.domain_min_cell.z));

  DevicePyroTileDom dom{};
  dom.dom_tx0 = dom_tx0;
  dom.dom_ty0 = dom_ty0;
  dom.dom_tz0 = dom_tz0;
  dom.x_hi = (cfg.closed_bounds_mask & 2) ? dom_tx1 : (dom_tx1 + 1);
  dom.y_hi = (cfg.closed_bounds_mask & 8) ? dom_ty1 : (dom_ty1 + 1);
  dom.z_hi = (cfg.closed_bounds_mask & 32) ? dom_tz1 : (dom_tz1 + 1);
  dom.clip_to_domain = cfg.clip_to_domain;

  const int dil = std::clamp(dilation, 0, 3);
  const int seed_cnt = int(seed_tiles.size());
  if (!sess.d_topo_dirty.ensure(1) || !sess.d_new_nt.ensure(1)) {
    return false;
  }
  if (seed_cnt > 0) {
    if (!sess.d_seed_tiles.ensure(size_t(seed_cnt))) {
      return false;
    }
    sess.frame_h2d_bytes += double(size_t(seed_cnt) * sizeof(int3));
    if (cudaMemcpyAsync(sess.d_seed_tiles.get(), seed_tiles.data(),
                        size_t(seed_cnt) * sizeof(int3),
                        cudaMemcpyHostToDevice) != cudaSuccess) {
      return false;
    }
  }

  double gpu_ms = 0.0;
  double sync_wait_ms = 0.0;
  const int old_nt = sess.has_state ? sess.num_tiles : 0;

  if (old_nt == 0 && seed_cnt == 0) {
    sess.clear_state();
    return true;
  }

  const int dil_side = 2 * dil + 1;
  const int seed_dil_vol = dil_side * dil_side * dil_side;

  const int64_t domain_tiles = int64_t(dom.x_hi - dom_tx0 + 1) *
                               (dom.y_hi - dom_ty0 + 1) * (dom.z_hi - dom_tz0 + 1);
  const bool bitmap = dom.clip_to_domain && domain_tiles > 0 && domain_tiles <= (1 << 21) &&
                      !std::getenv("GN_PYRO_HASH_TOPO");
  int new_nt = 0;
  if (bitmap) {
    const int words = int((domain_tiles + 31) / 32);
    if (!sess.d_page_mask.ensure(size_t(words) * 2) ||
        !sess.d_sorted_keys.ensure(size_t(domain_tiles)) ||
        (old_nt && !sess.d_tile_active.ensure(old_nt))) return false;
    unsigned *bits = sess.d_page_mask.get(), *rank = bits + words;
    size_t bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, rank, rank, words) != cudaSuccess ||
        !sess.cub_temp.ensure(std::max<size_t>(256, bytes))) return false;
    const int span = sess.begin_span(r_topo_ms ? r_topo_ms : &gpu_ms);
    cudaMemsetAsync(bits, 0, words * sizeof(unsigned));
    if (old_nt) {
      if (scan_existing) {
        k_pyro_scan_activity<<<old_nt,256>>>(sess.topo_view(), sess.cur_slot().view(),
            cfg.prune_density_eps, cfg.prune_temp_eps, cfg.prune_fuel_eps, cfg.prune_flame_eps,
            cfg.prune_vel_eps, sess.d_tile_active.get());
      }
      const int vol = scan_existing ? seed_dil_vol : 1;
      k_pyro_page_mask<<<(old_nt * vol + 255) / 256,256>>>(dom, sess.d_tile_coords().get(),
          old_nt, scan_existing ? sess.d_tile_active.get() : nullptr, scan_existing ? dil : 0, bits);
    }
    if (seed_cnt) {
      k_pyro_page_mask<<<(seed_cnt * seed_dil_vol + 255) / 256,256>>>(
          dom, sess.d_seed_tiles.get(), seed_cnt, nullptr, dil, bits);
    }
    k_pyro_page_counts<<<(words + 255)/256,256>>>(words, bits, rank);
    if (cub::DeviceScan::ExclusiveSum(sess.cub_temp.get(), bytes, rank, rank, words) != cudaSuccess)
      return false;
    k_pyro_page_keys<<<(words + 255)/256,256>>>(dom, words, bits, rank,
                                              sess.d_sorted_keys.get(), sess.d_new_nt.get());
    sess.end_span(span);
    const auto sync_start = std::chrono::high_resolution_clock::now();
    sess.frame_d2h_bytes += sizeof(int);
    if (cudaMemcpy(&new_nt, sess.d_new_nt.get(), sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
    sess.resolve_spans(false, nullptr);
    sync_wait_ms += std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - sync_start).count();
    if (new_nt == old_nt && old_nt > 0 && sess.has_state) {
      cudaMemsetAsync(sess.d_topo_dirty.get(), 0, sizeof(int));
      k_pyro_check_sorted_keys_same<<<(new_nt + 255) / 256, 256>>>(
          new_nt, sess.d_sorted_keys.get(), sess.d_tile_coords().get(), sess.d_topo_dirty.get());
      int dirty = 1;
      const auto d0 = std::chrono::high_resolution_clock::now();
      sess.frame_d2h_bytes += sizeof(int);
      const bool ok = cudaMemcpy(&dirty, sess.d_topo_dirty.get(), sizeof(int), cudaMemcpyDeviceToHost) ==
                      cudaSuccess;
      sync_wait_ms += std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - d0).count();
      if (ok && dirty == 0) {
        const auto h_t1 = std::chrono::high_resolution_clock::now();
        if (r_topo_ms) {
          const double host_ms = std::chrono::duration<double, std::milli>(h_t1 - h_t0).count();
          *r_topo_ms += std::max(host_ms - gpu_ms - sync_wait_ms, 0.0) + gpu_ms;
        }
        if (r_sync_ms) {
          *r_sync_ms += sync_wait_ms;
        }
        return true;
      }
    }
  }
  else {
    if (old_nt > 0) {
      if (!sess.d_tile_active.ensure(size_t(old_nt)) || !sess.d_tile_keep.ensure(size_t(old_nt))) {
        return false;
      }
      const int sp_chk = sess.begin_span(r_topo_ms ? r_topo_ms : &gpu_ms);
      if (scan_existing) {
        k_pyro_scan_activity<<<old_nt, 256>>>(sess.topo_view(),
                                              sess.cur_slot().view(),
                                              cfg.prune_density_eps,
                                              cfg.prune_temp_eps,
                                              cfg.prune_fuel_eps,
                                              cfg.prune_flame_eps,
                                              cfg.prune_vel_eps,
                                              sess.d_tile_active.get());
      }
      if (cudaMemsetAsync(sess.d_tile_keep.get(), 0, size_t(old_nt)) !=
          cudaSuccess) {
        return false;
      }
      if (cudaMemsetAsync(sess.d_topo_dirty.get(), 0, sizeof(int)) !=
          cudaSuccess) {
        return false;
      }
      if (seed_cnt > 0) {
        const int n_st = seed_cnt * seed_dil_vol;
        k_pyro_topo_check_seeds<<<(n_st + 255) / 256, 256>>>(sess.topo_view(),
                                                             dom,
                                                             sess.d_seed_tiles.get(),
                                                             seed_cnt,
                                                             dil,
                                                             sess.d_tile_keep.get(),
                                                             sess.d_topo_dirty.get());
      }
      k_pyro_topo_check_existing<<<(old_nt + 255) / 256, 256>>>(sess.topo_view(),
                                                                dom,
                                                                scan_existing,
                                                                dil,
                                                                sess.d_tile_active.get(),
                                                                sess.d_tile_keep.get(),
                                                                sess.d_topo_dirty.get());
      k_pyro_topo_check_prune<<<(old_nt + 255) / 256, 256>>>(
          old_nt, sess.d_tile_keep.get(), sess.d_topo_dirty.get());
      sess.end_span(sp_chk);

      int h_dirty = 0;
      const auto s0 = std::chrono::high_resolution_clock::now();
      sess.frame_d2h_bytes += sizeof(int);
      if (!pyro_cuda_check_stage("tile activation") ||
          cudaMemcpy(&h_dirty, sess.d_topo_dirty.get(), sizeof(int),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
      const auto s1 = std::chrono::high_resolution_clock::now();
      sess.resolve_spans(false, nullptr);
      sync_wait_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();

      if (h_dirty == 0) {
        const bool ok = sess.alt_slot().ensure(size_t(std::max(old_nt, 1)) * 512) &&
                        sess.ensure_scratch_and_mg(old_nt);
        const auto h_t1 = std::chrono::high_resolution_clock::now();
        if (r_topo_ms) {
          const double host_ms = std::chrono::duration<double, std::milli>(h_t1 - h_t0).count();
          *r_topo_ms += std::max(host_ms - gpu_ms - sync_wait_ms, 0.0) + gpu_ms;
        }
        if (r_sync_ms) {
          *r_sync_ms += sync_wait_ms;
        }
        return ok;
      }
    }

    /* Topology actually changed: pure-GPU open-address dedup + CUB RadixSort + GPU hash/nbr27/remap. */
    const int old_dil = (old_nt > 0) ? (scan_existing ? dil : 0) : 0;
    const int old_dil_s = 2 * old_dil + 1;
    const int old_dil_vol = old_dil_s * old_dil_s * old_dil_s;
    const size_t max_inserts = size_t(old_nt) * size_t(old_dil_vol) +
                               size_t(seed_cnt) * size_t(seed_dil_vol);
    const uint32_t cand_cap = next_pow2_u32(
        uint32_t(std::clamp<size_t>(max_inserts * 2ULL, 256ULL, 1ULL << 22)));
    const uint32_t cand_mask = cand_cap - 1u;
    const int out_cap = std::max(int(max_inserts), 256);

    if (!sess.d_cand_keys.ensure(size_t(cand_cap)) ||
        !sess.d_unsorted_keys.ensure(size_t(out_cap)))
    {
      return false;
    }

    const int sp_col = sess.begin_span(r_topo_ms ? r_topo_ms : &gpu_ms);
    if (cudaMemsetAsync(sess.d_cand_keys.get(), 0,
                        size_t(cand_cap) * sizeof(uint64_t)) != cudaSuccess) {
      return false;
    }
    if (cudaMemsetAsync(sess.d_new_nt.get(), 0, sizeof(int)) != cudaSuccess) {
      return false;
    }
    if (old_nt > 0) {
      const int n_old_th = old_nt * old_dil_vol;
      k_pyro_gpu_collect_existing<<<(n_old_th + 255) / 256, 256>>>(sess.topo_view(),
                                                                    dom,
                                                                    scan_existing,
                                                                    old_dil,
                                                                    sess.d_tile_active.get(),
                                                                    cand_mask,
                                                                    sess.d_cand_keys.get(),
                                                                    out_cap,
                                                                    sess.d_unsorted_keys.get(),
                                                                    sess.d_new_nt.get());
    }
    if (seed_cnt > 0) {
      const int n_seed_th = seed_cnt * seed_dil_vol;
      k_pyro_gpu_collect_seeds<<<(n_seed_th + 255) / 256, 256>>>(dom,
                                                                 sess.d_seed_tiles.get(),
                                                                 seed_cnt,
                                                                 dil,
                                                                 cand_mask,
                                                                 sess.d_cand_keys.get(),
                                                                 out_cap,
                                                                 sess.d_unsorted_keys.get(),
                                                                 sess.d_new_nt.get());
    }
    sess.end_span(sp_col);

    new_nt = 0;
    const auto s0 = std::chrono::high_resolution_clock::now();
    sess.frame_d2h_bytes += sizeof(int);
    if (!pyro_cuda_check_stage("tile activation") ||
        cudaMemcpy(&new_nt, sess.d_new_nt.get(), sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    const auto s1 = std::chrono::high_resolution_clock::now();
    sess.resolve_spans(false, nullptr);
    sync_wait_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
    new_nt = std::min(new_nt, out_cap);

  }

  if (new_nt <= 0) {
    sess.clear_state();
    const auto h_t1 = std::chrono::high_resolution_clock::now();
    if (r_topo_ms) {
      const double host_ms = std::chrono::duration<double, std::milli>(h_t1 - h_t0).count();
      *r_topo_ms += std::max(host_ms - gpu_ms - sync_wait_ms, 0.0) + gpu_ms;
    }
    if (r_sync_ms) {
      *r_sync_ms += sync_wait_ms;
    }
    return true;
  }

  const uint32_t new_cap = next_pow2_u32(std::max<uint32_t>(16u, uint32_t(new_nt) * 4u));
  const uint32_t new_mask = new_cap - 1u;
  const int new_topo_slot = 1 - sess.topo_slot;
  const size_t new_vox = size_t(new_nt) * PYRO_DEV_TILE_V;
  GpuPyroFieldSlot &dst_slot = sess.alt_slot();

  if (!dst_slot.ensure(new_vox) || !sess.ensure_scratch_and_mg(new_nt) ||
      !sess.d_sorted_keys.ensure(size_t(new_nt)) ||
      !sess.d_tile_coords_buf[new_topo_slot].ensure(size_t(new_nt)) ||
      !sess.d_tile_nbr27_buf[new_topo_slot].ensure(size_t(new_nt) * (PYRO_DEV_NBR27 + 1)) ||
      !sess.d_hash_keys_buf[new_topo_slot].ensure(size_t(new_cap)) ||
      !sess.d_hash_vals_buf[new_topo_slot].ensure(size_t(new_cap)) ||
      !sess.d_new_to_old.ensure(size_t(new_nt)))
  {
    return false;
  }

  const int sp_remap = sess.begin_span(r_topo_ms ? r_topo_ms : &gpu_ms);
  if (!bitmap) {
    size_t cub_temp_bytes = 0;
    cub::DeviceRadixSort::SortKeys(
        nullptr, cub_temp_bytes, sess.d_unsorted_keys.get(), sess.d_sorted_keys.get(), new_nt);
    if (!sess.cub_temp.ensure(std::max<size_t>(cub_temp_bytes, 256))) {
      return false;
    }


    cub::DeviceRadixSort::SortKeys(sess.cub_temp.get(),
                                   cub_temp_bytes,
                                   sess.d_unsorted_keys.get(),
                                   sess.d_sorted_keys.get(),
                                   new_nt);
  }
  if (cudaMemsetAsync(sess.d_hash_keys_buf[new_topo_slot].get(), 0,
                      size_t(new_cap) * sizeof(uint64_t)) != cudaSuccess) {
    return false;
  }

  k_pyro_gpu_build_hash_coords_remap<<<(new_nt + 255) / 256, 256>>>(
      new_nt,
      sess.d_sorted_keys.get(),
      sess.topo_view(),
      sess.has_state,
      new_mask,
      sess.d_hash_keys_buf[new_topo_slot].get(),
      sess.d_hash_vals_buf[new_topo_slot].get(),
      sess.d_tile_coords_buf[new_topo_slot].get(),
      sess.d_new_to_old.get());

  DevicePyroTopo new_topo = sess.topo_view();
  new_topo.num_tiles = new_nt;
  new_topo.tile_coords = sess.d_tile_coords_buf[new_topo_slot].get();
  new_topo.tile_nbr27 = sess.d_tile_nbr27_buf[new_topo_slot].get();
  new_topo.hash_mask = new_mask;
  new_topo.hash_keys = sess.d_hash_keys_buf[new_topo_slot].get();
  new_topo.hash_vals = sess.d_hash_vals_buf[new_topo_slot].get();

  k_pyro_gpu_build_nbr27<<<new_nt, 32>>>(
      new_nt, new_topo, sess.d_tile_nbr27_buf[new_topo_slot].get());
  k_pyro_remap_copy<<<new_nt, 256>>>(
      new_nt, sess.d_new_to_old.get(), sess.cur_slot().view(), dst_slot.view());
  const size_t warm_vox = size_t(new_nt) * 512;
  if (sess.warm_pre_topo_ver == sess.topo_version && sess.d_pre_pressure.get() != nullptr &&
      sess.scratch[0].get() != nullptr)
  {
    k_pyro_remap_scalar<<<new_nt, 256>>>(
        new_nt, sess.d_new_to_old.get(), sess.d_pre_pressure.get(), sess.scratch[0].get());
    if (sess.d_pre_pressure.ensure(warm_vox)) {
      cudaMemcpyAsync(sess.d_pre_pressure.get(),
                      sess.scratch[0].get(),
                      warm_vox * sizeof(float),
                      cudaMemcpyDeviceToDevice);
      sess.warm_pre_topo_ver = sess.topo_version + 1;
    }
  }
  if (sess.warm_mid_topo_ver == sess.topo_version && sess.d_mid_pressure.get() != nullptr &&
      sess.scratch[0].get() != nullptr)
  {
    k_pyro_remap_scalar<<<new_nt, 256>>>(
        new_nt, sess.d_new_to_old.get(), sess.d_mid_pressure.get(), sess.scratch[0].get());
    if (sess.d_mid_pressure.ensure(warm_vox)) {
      cudaMemcpyAsync(sess.d_mid_pressure.get(),
                      sess.scratch[0].get(),
                      warm_vox * sizeof(float),
                      cudaMemcpyDeviceToDevice);
      sess.warm_mid_topo_ver = sess.topo_version + 1;
    }
  }
  sess.end_span(sp_remap);

  sess.topo_slot = new_topo_slot;
  sess.active_slot = 1 - sess.active_slot;
  sess.num_tiles = new_nt;
  sess.hash_mask = new_mask;
  sess.has_state = true;
  sess.invalidate_matrix();
  sess.topo_version++;
  const auto h_t1 = std::chrono::high_resolution_clock::now();
  if (r_topo_ms) {
    const double host_ms = std::chrono::duration<double, std::milli>(h_t1 - h_t0).count();
    *r_topo_ms += std::max(host_ms - gpu_ms - sync_wait_ms, 0.0) + gpu_ms;
  }
  if (r_sync_ms) {
    *r_sync_ms += sync_wait_ms;
  }
  return true;
}

static void add_param_source_tiles(const PyroCudaGridConfig &cfg,
                                   const PyroCudaParamSource &src,
                                   std::vector<int3> &io_tiles)
{
  const float inv_dx = (cfg.dx > 0.0f) ? (1.0f / cfg.dx) : 20.0f;
  const int gx0 = int(std::floor((src.center.x - src.radius.x - cfg.origin.x) * inv_dx)) - 1;
  const int gy0 = int(std::floor((src.center.y - src.radius.y - cfg.origin.y) * inv_dx)) - 1;
  const int gz0 = int(std::floor((src.center.z - src.radius.z - cfg.origin.z) * inv_dx)) - 1;
  const int gx1 = int(std::ceil((src.center.x + src.radius.x - cfg.origin.x) * inv_dx)) + 1;
  const int gy1 = int(std::ceil((src.center.y + src.radius.y - cfg.origin.y) * inv_dx)) + 1;
  const int gz1 = int(std::ceil((src.center.z + src.radius.z - cfg.origin.z) * inv_dx)) + 1;

  for (int tz = host_floor_div8(gz0); tz <= host_floor_div8(gz1); ++tz) {
    for (int ty = host_floor_div8(gy0); ty <= host_floor_div8(gy1); ++ty) {
      for (int tx = host_floor_div8(gx0); tx <= host_floor_div8(gx1); ++tx) {
        io_tiles.push_back(make_int3(tx, ty, tz));
      }
    }
  }
}

static uint64_t compute_bc_signature(GpuPyroSession &sess,
                                       const int num_colliders,
                                       const PyroCudaMeshCollider *colliders)
{
  uint64_t h = 0x517cc1b727220a95ULL;
  auto mix_u64 = [&](uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  };
  auto mix_f = [&](float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    mix_u64(uint64_t(u));
  };
  mix_u64(sess.topo_version);
  mix_f(sess.last_cfg.dx);
  mix_f(sess.last_cfg.origin.x);
  mix_f(sess.last_cfg.origin.y);
  mix_f(sess.last_cfg.origin.z);
  mix_u64(uint64_t(sess.last_cfg.closed_bounds_mask));
  mix_u64(uint64_t(sess.last_cfg.clip_to_domain ? 1 : 0));
  mix_u64(uint64_t(sess.last_cfg.ground_collision ? 1 : 0));
  mix_u64(uint64_t(sess.last_cfg.ground_axis));
  mix_f(sess.last_cfg.ground_height);
  bool any_anim = false;
  for (int i = 0; i < num_colliders; ++i) {
    const PyroCudaMeshCollider &col = colliders[i];
    if (!col.enabled) {
      continue;
    }
    mix_u64(col.geometry_hash);
    mix_f(col.solid_offset);
    mix_u64(uint64_t(col.is_volume ? 1 : 0));
    if (col.animated || col.vol_has_vel) {
      any_anim = true;
    }
  }
  if (any_anim) {
    mix_u64(sess.bc_nonce++);
  }
  return h;
}

static void apply_colliders_gpu(GpuPyroSession &sess,
                                int num_colliders,
                                const PyroCudaMeshCollider *colliders,
                                const float dt)
{
  if (sess.num_tiles <= 0) {
    return;
  }
  sess.purely_ground = !std::getenv("GN_PYRO_GENERAL_SAMPLE") &&
                       (num_colliders == 0 || colliders == nullptr);
  sess.step_bc_sig = compute_bc_signature(sess, num_colliders, colliders);
  bool any_animated = false;
  float max_friction = 0.0f;
  if (num_colliders > 0 && colliders != nullptr) {
    for (int i = 0; i < num_colliders; ++i) {
      const PyroCudaMeshCollider &col = colliders[i];
      if (!col.enabled) continue;
      if (col.animated || col.vol_has_vel) any_animated = true;
      max_friction = std::max(max_friction, std::clamp(col.friction, 0.0f, 1.0f));
    }
  }
  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();
  const float friction_blend = (max_friction > 0.0f) ? std::clamp(max_friction * dt * 10.0f, 0.0f, 1.0f) :
                                                       0.0f;
  if (!any_animated && sess.collider_valid_topo_ver == sess.topo_version &&
      sess.collider_valid_bc_sig == sess.step_bc_sig)
  {
    k_pyro_collider_finalize_faces<<<sess.num_tiles, 256>>>(topo, f, friction_blend);
    return;
  }
  k_pyro_collider_init<<<sess.num_tiles, 256>>>(topo, f);

  if (num_colliders <= 0 || colliders == nullptr) {
    sess.bvhs.clear();
  }
  else {
    if (int(sess.bvhs.size()) > num_colliders) {
      sess.bvhs.resize(size_t(num_colliders));
    }
    for (int i = 0; i < num_colliders; ++i) {
      const PyroCudaMeshCollider &col = colliders[i];
      if (!col.enabled) {
        continue;
      }
      if (!col.is_volume && (col.num_tris <= 0 || col.num_verts <= 0)) {
        continue;
      }
      if (col.is_volume &&
          (col.vol_nx < 2 || col.vol_ny < 2 || col.vol_nz < 2 || col.vol_sdf == nullptr))
      {
        continue;
      }
      while (int(sess.bvhs.size()) <= i) {
        sess.bvhs.push_back(std::make_unique<GpuPyroBvh>());
      }
      GpuPyroBvh *bvh = sess.bvhs[size_t(i)].get();
      const bool needs_upload =
          col.animated || col.vol_has_vel || (bvh->is_volume != col.is_volume) ||
          bvh->hash == 0 || bvh->hash != col.geometry_hash ||
          bvh->solid_offset != col.solid_offset ||
          (!col.is_volume && bvh->num_tris != col.num_tris) ||
          (col.is_volume &&
           (bvh->vol_nx != col.vol_nx || bvh->vol_ny != col.vol_ny || bvh->vol_nz != col.vol_nz));
      if (needs_upload) {
        bvh->upload_from_host(col);
      }
      if (bvh->is_volume && bvh->vol_nx >= 2) {
        k_pyro_collider_vol<<<sess.num_tiles, 256>>>(topo, bvh->vol_view(), f);
      }
      else if (!bvh->is_volume && bvh->num_nodes > 0) {
        k_pyro_collider_bvh<<<sess.num_tiles, 256>>>(topo, bvh->view(), f);
      }
    }
  }
  if (!topo.ground_only) {
    int *flags = sess.d_tile_nbr27_buf[sess.topo_slot].get() + size_t(sess.num_tiles) * PYRO_DEV_NBR27;
    k_pyro_sdf_flags<<<sess.num_tiles, 256>>>(f.phi_solid, topo.dx, flags,
                                              std::getenv("GN_PYRO_GENERAL_SAMPLE") != nullptr);
  }
  k_pyro_collider_finalize_faces<<<sess.num_tiles, 256>>>(topo, f, friction_blend);
  sess.collider_valid_topo_ver = sess.topo_version;
  sess.collider_valid_bc_sig = sess.step_bc_sig;
}

static void run_mg_vcycle_multilaunch(const DevicePyroTopo &topo,
                                      DevicePyroMgLevel &l0,
                                      DevicePyroMgLevel &l1,
                                      DevicePyroMgLevel &l2,
                                      DevicePyroMgLevel &l3,
                                      float *z0)
{
  const int n0 = topo.num_tiles * l0.voxels;
  k_pyro_mg_zero_vec<<<(n0 + 255) / 256, 256>>>(n0, z0);

  k_pyro_mg_rbgs<<<topo.num_tiles, 256>>>(topo, l0, z0, l0.r, 0, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 256>>>(topo, l0, z0, l0.r, 1, 1.0f);
  k_pyro_mg_restrict<<<topo.num_tiles, 64>>>(topo, l0, l1, z0, l0.r);

  k_pyro_mg_rbgs<<<topo.num_tiles, 64>>>(topo, l1, l1.x, l1.rhs, 0, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 64>>>(topo, l1, l1.x, l1.rhs, 1, 1.0f);
  k_pyro_mg_restrict<<<topo.num_tiles, 32>>>(topo, l1, l2, l1.x, l1.rhs);

  k_pyro_mg_rbgs<<<topo.num_tiles, 32>>>(topo, l2, l2.x, l2.rhs, 0, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 32>>>(topo, l2, l2.x, l2.rhs, 1, 1.0f);
  k_pyro_mg_restrict<<<topo.num_tiles, 32>>>(topo, l2, l3, l2.x, l2.rhs);

  for (int k = 0; k < 8; ++k) {
    k_pyro_mg_rbgs<<<(topo.num_tiles + 63) / 64, 64>>>(topo, l3, l3.x, l3.rhs, 0, 1.0f);
    k_pyro_mg_rbgs<<<(topo.num_tiles + 63) / 64, 64>>>(topo, l3, l3.x, l3.rhs, 1, 1.0f);
  }
  for (int k = 0; k < 8; ++k) {
    k_pyro_mg_rbgs<<<(topo.num_tiles + 63) / 64, 64>>>(topo, l3, l3.x, l3.rhs, 1, 1.0f);
    k_pyro_mg_rbgs<<<(topo.num_tiles + 63) / 64, 64>>>(topo, l3, l3.x, l3.rhs, 0, 1.0f);
  }

  k_pyro_mg_prolong_add<<<topo.num_tiles, 32>>>(topo, l3, l2, l2.x);
  k_pyro_mg_rbgs<<<topo.num_tiles, 32>>>(topo, l2, l2.x, l2.rhs, 1, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 32>>>(topo, l2, l2.x, l2.rhs, 0, 1.0f);

  k_pyro_mg_prolong_add<<<topo.num_tiles, 64>>>(topo, l2, l1, l1.x);
  k_pyro_mg_rbgs<<<topo.num_tiles, 64>>>(topo, l1, l1.x, l1.rhs, 1, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 64>>>(topo, l1, l1.x, l1.rhs, 0, 1.0f);

  k_pyro_mg_prolong_add<<<topo.num_tiles, 256>>>(topo, l1, l0, z0);
  k_pyro_mg_rbgs<<<topo.num_tiles, 256>>>(topo, l0, z0, l0.r, 1, 1.0f);
  k_pyro_mg_rbgs<<<topo.num_tiles, 256>>>(topo, l0, z0, l0.r, 0, 1.0f);
}

static void solve_pressure_mg_pcg(GpuPyroSession &sess,
                                  const PyroCudaStepParams &step,
                                  int &r_iters,
                                  double &r_rel_res,
                                  bool &r_converged,
                                  const bool use_target_div = true,
                                  const bool clear_div = true,
                                  const bool warm_start_override = true,
                                  double *r_max_div_out = nullptr,
                                  double *r_proj_ms = nullptr,
                                  double *r_sync_ms = nullptr,
                                  double *r_phase_ms = nullptr,
                                  double *r_asm_ms = nullptr,
                                  double *r_coarse_ms = nullptr,
                                  double *r_pcg_ms = nullptr,
                                  float *d_div_out = nullptr,
                                  const bool read_host_stats = true,
                                  float *warm_buf = nullptr,
                                  const float tol_override = 0.0f,
                                  const int max_iters_override = 0)
{
  r_iters = 0;
  r_rel_res = 0.0;
  r_converged = true;
  if (r_max_div_out) {
    *r_max_div_out = 0.0;
  }
  if (sess.num_tiles <= 0) {
    return;
  }

  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();
  if (warm_buf != nullptr) {
    f.pressure = warm_buf;
  }
  if (!sess.alt_slot().ensure(size_t(sess.num_tiles) * 512)) {
    return;
  }

  const int sp_total = sess.begin_span(r_phase_ms ? r_phase_ms : r_proj_ms);
  const DevicePyroFields tv = sess.alt_slot().view();
  DevicePyroMgLevel l0{};
  l0.dim = 8;
  l0.voxels = 512;
  l0.tile_uniform = sess.d_l0_uniform.get();
  l0.face_mask = sess.d_l0_face_mask.get();
  l0.diag = sess.d_l0_diag.get();
  l0.dir_excess = sess.scratch[1].get();
  l0.px = tv.open_x;
  l0.py = tv.open_y;
  l0.pz = tv.open_z;
  l0.rhs = sess.scratch[2].get();
  l0.x = sess.scratch[3].get();
  l0.r = sess.scratch[4].get();
  float *z0 = sess.scratch[5].get();
  float *p0 = sess.scratch[6].get();
  float *ap0 = tv.divergence;

  const bool use_warm = step.warm_start_pressure && warm_start_override;
  DevicePyroMgLevel l1 = sess.mg_l1.view();
  DevicePyroMgLevel l2 = sess.mg_l2.view();
  DevicePyroMgLevel l3 = sess.mg_l3.view();
  DevicePyroFlatMgLevel fl1 = sess.flat_l1.view(sess.num_tiles, 4);
  DevicePyroFlatMgLevel fl2 = sess.flat_l2.view(sess.num_tiles, 2);
  DevicePyroFlatMgLevel fl3 = sess.flat_l3.view(sess.num_tiles, 1);

  const bool need_rebuild_matrix = !sess.matrix_valid ||
                                   (sess.matrix_topo_ver != sess.topo_version) ||
                                   (sess.matrix_sig != sess.step_bc_sig);

  const int sp_asm = sess.begin_span(r_asm_ms);
  if (need_rebuild_matrix) {
    if (!use_warm) {
      cudaMemsetAsync(f.pressure, 0, size_t(sess.num_tiles) * 512 * sizeof(float));
    }
    cudaMemsetAsync(sess.d_has_dir.get(), 0, sizeof(uint64_t));
    const int32_t init_first = INT_MAX;
    sess.frame_h2d_bytes += sizeof(int32_t);
    cudaMemcpyAsync(sess.d_first_act.get(), &init_first, sizeof(int32_t), cudaMemcpyHostToDevice);

    k_pyro_pressure_assemble<<<sess.num_tiles, 256>>>(
        topo, f, use_target_div, l0, sess.d_has_dir.get(), sess.d_first_act.get());
    k_pyro_apply_pin<<<1, 1>>>(l0, sess.d_has_dir.get(), sess.d_first_act.get());
  }
  else {
    k_pyro_pressure_rhs_only<<<sess.num_tiles, 256>>>(topo, f, use_target_div, use_warm, l0);
  }
  sess.end_span(sp_asm);

  const int sp_coarse = sess.begin_span(r_coarse_ms);
  if (step.use_multigrid && need_rebuild_matrix) {
    k_pyro_mg_coarsen_level<<<sess.num_tiles, 64>>>(topo, l0, l1);
    k_pyro_mg_finalize_coarse_diag<<<sess.num_tiles, 64>>>(topo, l1);
    k_pyro_mg_coarsen_level<<<sess.num_tiles, 32>>>(topo, l1, l2);
    k_pyro_mg_finalize_coarse_diag<<<sess.num_tiles, 32>>>(topo, l2);
    k_pyro_mg_coarsen_level<<<sess.num_tiles, 32>>>(topo, l2, l3);
    k_pyro_mg_finalize_coarse_diag<<<sess.num_tiles, 32>>>(topo, l3);

    cudaMemsetAsync(fl1.d_counts, 0, 2 * sizeof(int));
    cudaMemsetAsync(fl2.d_counts, 0, 2 * sizeof(int));
    cudaMemsetAsync(fl3.d_counts, 0, 2 * sizeof(int));
    const int n1 = sess.num_tiles * 64;
    const int n2 = sess.num_tiles * 8;
    const int n3 = sess.num_tiles;
    k_pyro_mg_build_flat_rb<<<(n1 + 255) / 256, 256>>>(topo, l1, fl1);
    k_pyro_mg_build_flat_rb<<<(n2 + 255) / 256, 256>>>(topo, l2, fl2);
    k_pyro_mg_build_flat_rb<<<(n3 + 255) / 256, 256>>>(topo, l3, fl3);
  }
  if (need_rebuild_matrix) {
    sess.matrix_valid = true;
    sess.matrix_topo_ver = sess.topo_version;
    sess.matrix_sig = sess.step_bc_sig;
  }
  sess.end_span(sp_coarse);

  const int max_iters = std::clamp(
      (max_iters_override > 0) ? std::min(max_iters_override, step.pressure_max_iterations) :
                                 step.pressure_max_iterations,
      1,
      2000);
  const float tol = std::max((tol_override > 0.0f) ? tol_override : step.pressure_tolerance, 1.0e-8f);

  const PyroCudaDeviceCaps &caps = get_device_caps_cached((const void *)k_pyro_pcg_persistent);
  const int max_coop_blocks = caps.blocks_per_sm_pcg * caps.sm_count;

  const int sp_pcg = sess.begin_span(r_pcg_ms);
  int l3_mode = 0;
  int l3_sweeps = 8;
  get_l3_solver_env(l3_mode, l3_sweeps);
  const int route_pref = get_mg_route_env();
  /* Auto defaults to CUDA Graph + SMEM single-CTA L3 (2.5-6x lower sync/launch latency than coop). */
  const bool use_pure_mg = step.use_multigrid && !std::getenv("GN_PYRO_EXACT_PCG");
  const bool try_graph = (route_pref != 1);
  const bool try_coop = !try_graph && caps.coop_launch && max_coop_blocks >= 1;

  bool launched_coop = false;
  if (try_graph && use_pure_mg) {
    /* GTE-grade Pure-MG V-cycle fast path: zero PCG dot products, zero AXPY/update_p,
     * 1-V-cycle CUDA Graph launched 1-3 times from warm start. */
    const int n0 = sess.num_tiles * 512;
    const int grid_n = (n0 + 255) / 256;
    const int red_blocks = std::min(grid_n, 256);
    double *d_sc = sess.d_scalars.get();
    const double *d_done = d_sc + 6;
    int *d_oi = sess.d_out_iters.get();
    double *d_or = sess.d_out_rel_res.get();
    const int cycles = (max_iters_override > 0) ?
                           std::min(max_iters_override, 4) :
                           1;
    const bool use_l3_pcg = (l3_mode == 0) && (sess.num_tiles > 256) &&
                            !std::getenv("GN_PYRO_NO_L3_PCG") &&
                            sess.d_l3_pcg_work.ensure(size_t(sess.num_tiles) * 3);
    uint64_t gkey = 0x505552454D47ULL ^ sess.topo_version ^
                    (uint64_t(sess.active_slot) << 32) ^ (uint64_t(l3_mode) << 44) ^
                    (uint64_t(l3_sweeps) << 48) ^ (uint64_t(sess.num_tiles) << 12) ^
                    reinterpret_cast<uintptr_t>(l0.x) ^ reinterpret_cast<uintptr_t>(ap0);
    if (sess.pcg_graph_exec == nullptr || sess.pcg_graph_key != gkey) {
      sess.invalidate_pcg_graph();
      if (sess.cap_stream == nullptr) {
        cudaStreamCreateWithFlags(&sess.cap_stream, cudaStreamNonBlocking);
      }
      sess.pcg_while = false;
      if (sess.cap_stream &&
          cudaStreamBeginCapture(sess.cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess)
      {
        cudaStream_t st = sess.cap_stream;
        const int nt = sess.num_tiles;
        const int g_l1_smem = (nt + 3) / 4;
        const int g_l1 = std::min(std::max((nt * 64 + 255) / 256, 1), 256);
        const int g_l2 = std::min(std::max((nt * 8 + 255) / 256, 1), 256);
        const int g_l3 = std::min(std::max((nt + 255) / 256, 1), 256);
        k_pyro_mg_spmv_g<<<nt, 256, 0, st>>>(topo, l0, l0.x, ap0, d_done);
        k_pyro_mg_res_g<<<red_blocks, 256, 0, st>>>(n0, l0.rhs, ap0, l0.diag, l0.r);
        k_pyro_l0_paired<0><<<nt, 256, 0, st>>>(topo, l0, z0, nullptr, d_done);
        k_pyro_mg_l0_restrict_flat_g<<<nt, 256, 0, st>>>(topo, l0, l1, z0, l0.r, d_done);
        k_pyro_l1_paired<0><<<g_l1_smem, 128, 0, st>>>(topo, l1, l1.x, nullptr, d_done);
        k_pyro_mg_restrict_warp_g<4><<<g_l1, 256, 0, st>>>(topo, l1, l2, l1.x, l1.rhs, d_done);
        k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 0, 1.0f, d_done);
        k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 1, 1.0f, d_done);
        k_pyro_mg_restrict_warp_g<2><<<g_l2, 256, 0, st>>>(topo, l2, l3, l2.x, l2.rhs, d_done);
        if (use_l3_pcg) {
          const int l3_cg_iters = (nt <= 2048) ? 10 : 14;
          k_pyro_l3_pcg_single_cta<<<1, 512, 0, st>>>(
              nt, fl3, l3.x, l3.rhs, sess.d_l3_pcg_work.get(), l3_cg_iters, d_done);
        }
        else if (nt <= 4096) {
          k_pyro_l3_cached<3><<<1, 256, 0, st>>>(nt, fl3, l3.x, l3.rhs, l3_sweeps, d_done);
        }
        else {
          for (int k = 0; k < 4; ++k) {
            k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 0, 1.0f, d_done);
            k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 1, 1.0f, d_done);
          }
        }
        k_pyro_mg_prolong_flat_g<<<g_l2, 256, 0, st>>>(topo, l3, l2, l2.x, d_done);
        k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 1, 1.0f, d_done);
        k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 0, 1.0f, d_done);
        k_pyro_l1_paired<1><<<g_l1_smem, 128, 0, st>>>(topo, l1, l1.x, l2.x, d_done);
        k_pyro_l0_paired<1><<<nt, 256, 0, st>>>(topo, l0, z0, l1.x, d_done);
        k_pyro_mg_add_g<<<red_blocks, 256, 0, st>>>(n0, l0.x, z0);
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(st, &gr) == cudaSuccess && gr) {
          if (cudaGraphInstantiate(&sess.pcg_graph_exec, gr, nullptr, nullptr, 0) == cudaSuccess) {
            sess.pcg_graph_key = gkey;
          }
          cudaGraphDestroy(gr);
        }
      }
    }
    if (sess.pcg_graph_exec != nullptr) {
      cudaMemsetAsync(d_sc, 0, 8 * sizeof(double));
      for (int c = 0; c < cycles; ++c) {
        cudaGraphLaunch(sess.pcg_graph_exec, nullptr);
      }
      if (read_host_stats || std::getenv("BLENDER_PYRO_PROFILE") != nullptr) {
        k_pyro_mg_spmv<<<sess.num_tiles, 256>>>(topo, l0, l0.x, ap0);
        cudaMemsetAsync(d_sc, 0, 2 * sizeof(double));
        k_pyro_pcg_init_residual<<<red_blocks, 256>>>(n0, l0.rhs, ap0, l0.diag, l0.r, z0, p0, d_sc);
        k_pyro_pcg_init_dev<<<1, 1>>>(tol, cycles, d_sc, d_oi, d_or);
        cudaMemcpyAsync(d_oi, &cycles, sizeof(int), cudaMemcpyHostToDevice);
      }
      else {
        cudaMemcpyAsync(d_oi, &cycles, sizeof(int), cudaMemcpyHostToDevice);
      }
      launched_coop = true;
    }
  }
  else if (try_graph) {
    const int n0 = sess.num_tiles * 512;
    const int grid_n = (n0 + 255) / 256;
    const int red_blocks = std::min(grid_n, 256);
    double *d_sc = sess.d_scalars.get();
    const double *d_done = d_sc + 6;
    int *d_oi = sess.d_out_iters.get();
    double *d_or = sess.d_out_rel_res.get();

    /* Build unique pointer+topology+config cache key for 1-iteration PCG CUDA Graph. */
    uint64_t gkey = sess.topo_version ^ (uint64_t(sess.active_slot) << 32) ^
                    (uint64_t(step.use_multigrid ? 1 : 0) << 40) ^ (uint64_t(l3_mode) << 44) ^
                    (uint64_t(l3_sweeps) << 48) ^ (uint64_t(sess.num_tiles) << 12) ^
                    reinterpret_cast<uintptr_t>(l0.x) ^ reinterpret_cast<uintptr_t>(ap0);
    const bool use_l3_pcg = (l3_mode == 0) && (sess.num_tiles > 256) &&
                            !std::getenv("GN_PYRO_NO_L3_PCG") &&
                            sess.d_l3_pcg_work.ensure(size_t(sess.num_tiles) * 3);
    if (sess.pcg_graph_exec == nullptr || sess.pcg_graph_key != gkey) {
      sess.invalidate_pcg_graph();
      if (sess.cap_stream == nullptr) {
        cudaStreamCreateWithFlags(&sess.cap_stream, cudaStreamNonBlocking);
      }
      sess.pcg_limit = max_iters;
      sess.pcg_while = false;
      cudaGraph_t loop = nullptr;
      bool capturing = false;
#if CUDART_VERSION >= 12040
      cudaGraphConditionalHandle condition{};
      if (sess.cap_stream && !sess.pcg_no_while && !std::getenv("GN_PYRO_HOST_LOOP")) {
        cudaGraphNodeParams node{};
        cudaGraphNode_t header{};
        node.type = cudaGraphNodeTypeConditional;
        node.conditional.type = cudaGraphCondTypeWhile;
        node.conditional.size = 1;
        if (cudaGraphCreate(&loop, 0) == cudaSuccess &&
            cudaGraphConditionalHandleCreate(&condition, loop, 1, cudaGraphCondAssignDefault) == cudaSuccess)
        {
          node.conditional.handle = condition;
          capturing = cudaGraphAddNode(&header, loop, nullptr, 0, &node) == cudaSuccess &&
                      cudaStreamBeginCaptureToGraph(sess.cap_stream, node.conditional.phGraph_out[0],
                                                    nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        }
        if (!capturing) {
          if (loop) cudaGraphDestroy(loop);
          loop = nullptr;
          sess.pcg_no_while = true;
          cudaGetLastError();
        }
      }
#endif
      if (capturing || (sess.cap_stream && cudaStreamBeginCapture(
                              sess.cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess)) {
        cudaStream_t st = sess.cap_stream;
        if (!step.use_multigrid) {
          k_pyro_mg_l0_jacobi_g<<<grid_n, 256, 0, st>>>(n0, l0.diag, l0.r, z0, d_done);
        }
        else {
          const int nt = sess.num_tiles;
          const int g_l1_smem = (nt + 3) / 4;
          const int g_l1 = std::min(std::max((nt * 64 + 255) / 256, 1), 256);
          const int g_l2 = std::min(std::max((nt * 8 + 255) / 256, 1), 256);
          const int g_l3 = std::min(std::max((nt + 255) / 256, 1), 256);
          k_pyro_l0_paired<0><<<nt, 256, 0, st>>>(topo, l0, z0, nullptr, d_done);
          k_pyro_mg_l0_restrict_flat_g<<<nt, 256, 0, st>>>(topo, l0, l1, z0, l0.r, d_done);
          /* Down L1 -> L2 (1-warp-per-tile SMEM paired RBGS, zero flat_l1 scatter). */
          k_pyro_l1_paired<0><<<g_l1_smem, 128, 0, st>>>(topo, l1, l1.x, nullptr, d_done);
          k_pyro_mg_restrict_warp_g<4><<<g_l1, 256, 0, st>>>(topo, l1, l2, l1.x, l1.rhs, d_done);
          /* Down L2 -> L3 */
          k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 0, 1.0f, d_done);
          k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 1, 1.0f, d_done);
          k_pyro_mg_restrict_warp_g<2><<<g_l2, 256, 0, st>>>(topo, l2, l3, l2.x, l2.rhs, d_done);
          /* Coarse L3 */
          if (use_l3_pcg) {
            const int l3_cg_iters = (nt <= 2048) ? 10 : 14;
            k_pyro_l3_pcg_single_cta<<<1, 512, 0, st>>>(
                nt, fl3, l3.x, l3.rhs, sess.d_l3_pcg_work.get(), l3_cg_iters, d_done);
          } else if (l3_mode == 1 && nt <= 12200 &&
              size_t(nt) * 2 * sizeof(float) <= caps.l3_shared_bytes) {
            const size_t smem_bytes = size_t(nt) * 2 * sizeof(float);
            k_pyro_mg_l3_cheb_single_cta_g<<<1, 256, smem_bytes, st>>>(
                nt, fl3, l3.x, l3.rhs, l3_sweeps, d_done);
          } else if (l3_mode == 0 && nt <= 4096 && !std::getenv("GN_PYRO_GLOBAL_L3")) {
            k_pyro_l3_cached<3><<<1,256,0,st>>>(nt,fl3,l3.x,l3.rhs,l3_sweeps,d_done);
          } else if (l3_mode == 0 && nt <= 8192 && std::getenv("GN_PYRO_GLOBAL_L3")) {
            k_pyro_mg_l3_single_cta_g<<<1, 512, 0, st>>>(
                nt, fl3, l3.x, l3.rhs, l3_sweeps, d_done);
          } else {
            const int hs = std::max(1, l3_sweeps);
            for (int k = 0; k < hs; ++k) {
              k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 0, 1.0f, d_done);
              k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 1, 1.0f, d_done);
            }
            for (int k = 0; k < hs; ++k) {
              /* Black already used the final forward red values. */
              if (k != 0) {
                k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 1, 1.0f, d_done);
              }
              k_pyro_mg_flat_rbgs_g<<<g_l3, 256, 0, st>>>(fl3, l3.x, l3.rhs, 0, 1.0f, d_done);
            }
          }
          /* Up L3 -> L2 */
          k_pyro_mg_prolong_flat_g<<<g_l2, 256, 0, st>>>(topo, l3, l2, l2.x, d_done);
          k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 1, 1.0f, d_done);
          k_pyro_mg_flat_rbgs_g<<<g_l2, 256, 0, st>>>(fl2, l2.x, l2.rhs, 0, 1.0f, d_done);
          /* Up L2 -> L1 (fuses L2->L1 prolongation + SMEM paired RBGS). */
          k_pyro_l1_paired<1><<<g_l1_smem, 128, 0, st>>>(topo, l1, l1.x, l2.x, d_done);
          k_pyro_l1_paired<2><<<g_l1_smem, 128, 0, st>>>(topo, l1, l1.x, nullptr, d_done);
          /* Up L1 -> L0 */
          k_pyro_l0_paired<1><<<nt, 256, 0, st>>>(topo, l0, z0, l1.x, d_done);
          k_pyro_l0_paired<2><<<nt, 256, 0, st>>>(topo, l0, z0, nullptr, d_done);
        }
        k_pyro_pcg_dot_pair_g<<<red_blocks, 256, 0, st>>>(n0, l0.r, z0, d_sc, 2);
        k_pyro_pcg_update_p_dev<<<red_blocks, 256, 0, st>>>(n0, z0, p0, d_sc);
        k_pyro_mg_spmv_g<<<sess.num_tiles, 256, 0, st>>>(topo, l0, p0, ap0, d_done);
        k_pyro_pcg_dot_pair_g<<<red_blocks, 256, 0, st>>>(n0, p0, ap0, d_sc, 3);
        k_pyro_pcg_axpy_dev<<<red_blocks, 256, 0, st>>>(n0, l0.x, l0.r, p0, ap0, d_sc);
        k_pyro_pcg_check_conv<<<1, 1, 0, st>>>(d_sc, d_oi, d_or);

#if CUDART_VERSION >= 12040
        if (loop) {
          k_pyro_graph_continue<<<1,1,0,st>>>(condition, d_sc, d_oi);
        }
#endif
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(st, &gr) == cudaSuccess && gr) {
          if (cudaGraphInstantiate(&sess.pcg_graph_exec, loop ? loop : gr, nullptr, nullptr, 0) == cudaSuccess) {
            sess.pcg_graph_key = gkey;
            sess.pcg_while = loop != nullptr;
          }
          if (!loop) cudaGraphDestroy(gr);
        }
        if (loop) {
          cudaGraphDestroy(loop);
          if (!sess.pcg_while) {
            sess.pcg_no_while = true;
            cudaGetLastError();
          }
        }
        if (std::getenv("GN_FLUID_POOL_LOG")) {
          fprintf(stderr,"[PyroGraph] tiles=%d device_loop=%d max_iters=%d ground_only=%d\n",
                  sess.num_tiles, int(sess.pcg_while), max_iters, int(sess.purely_ground));
        }
      }
    }

    if (sess.pcg_graph_exec != nullptr) {
      /* A cold solve has x=0, hence no stencil or temporary Ax is needed. */
      if (use_warm) {
        k_pyro_mg_spmv<<<sess.num_tiles, 256>>>(topo, l0, l0.x, ap0);
      }
      cudaMemsetAsync(d_sc, 0, 8 * sizeof(double));
      k_pyro_pcg_init_residual<<<red_blocks, 256>>>(n0, l0.rhs, use_warm ? ap0 : nullptr, l0.diag, l0.r, z0, p0, d_sc);
      k_pyro_pcg_init_dev<<<1, 1>>>(tol, max_iters, d_sc, d_oi, d_or);

      if (sess.pcg_while) {
        cudaGraphLaunch(sess.pcg_graph_exec, nullptr);
      }
      else {
        constexpr int kChunk = 2;
        for (int base_it = 0; base_it < max_iters; base_it += kChunk) {
          const int steps = std::min(kChunk, max_iters - base_it);
          for (int s = 0; s < steps; ++s) {
            cudaGraphLaunch(sess.pcg_graph_exec, nullptr);
          }
          double h_done = 0.0;
          sess.frame_d2h_bytes += sizeof(double);
          cudaMemcpy(&h_done, d_sc + 6, sizeof(double), cudaMemcpyDeviceToHost);
          if (h_done != 0.0) {
            break;
          }
        }
      }
      launched_coop = true; /* Reuse common post-solve stats readback path. */
    }
  }

  if (!launched_coop && try_coop) {
    const int grid_blocks = std::min(sess.num_tiles, max_coop_blocks);
    double *d_sc_ptr = sess.d_scalars.get();
    int *d_oi_ptr = sess.d_out_iters.get();
    double *d_or_ptr = sess.d_out_rel_res.get();
    void *args[] = {const_cast<DevicePyroTopo *>(&topo),
                    &l0,
                    &l1,
                    &l2,
                    &l3,
                    &fl1,
                    &fl2,
                    &fl3,
                    &z0,
                    &p0,
                    &ap0,
                    const_cast<int *>(&max_iters),
                    const_cast<float *>(&tol),
                    const_cast<bool *>(&step.use_multigrid),
                    const_cast<int *>(&l3_mode),
                    const_cast<int *>(&l3_sweeps),
                    &d_sc_ptr,
                    &d_oi_ptr,
                    &d_or_ptr};

    if (cudaLaunchCooperativeKernel(
            (void *)k_pyro_pcg_persistent, dim3(grid_blocks), dim3(256), args, 0, nullptr) ==
        cudaSuccess)
    {
      cudaError_t coop_err = cudaGetLastError();
      if (coop_err == cudaSuccess && pyro_cuda_sync_diag_enabled()) {
        coop_err = cudaDeviceSynchronize();
      }
      if (coop_err != cudaSuccess) {
        std::fprintf(stderr,
                     "PYRO_CUDA_ERR[k_pyro_pcg_persistent]: %s (%d)\n",
                     cudaGetErrorString(coop_err),
                     int(coop_err));
      }
      else {
        launched_coop = true;
      }
    }
  }

  if (!launched_coop) {
    const int n0 = sess.num_tiles * 512;
    const int grid_n = (n0 + 255) / 256;
    k_pyro_mg_spmv<<<sess.num_tiles, 256>>>(topo, l0, l0.x, ap0);
    cudaMemsetAsync(sess.d_scalars.get(), 0, 8 * sizeof(double));
    k_pyro_pcg_init_residual<<<std::min(grid_n, 256), 256>>>(
        n0, l0.rhs, ap0, l0.diag, l0.r, z0, p0, sess.d_scalars.get());
    double h_norms[2] = {0.0, 0.0};
    sess.frame_d2h_bytes += 2 * sizeof(double);
    cudaMemcpy(h_norms, sess.d_scalars.get(), 2 * sizeof(double), cudaMemcpyDeviceToHost);
    const double b_norm = std::sqrt(h_norms[1]);
    const double r0_norm = std::sqrt(h_norms[0]);
    if (b_norm <= 1.0e-18 || r0_norm <= double(tol) * b_norm) {
      r_iters = 0;
      r_rel_res = (b_norm > 1.0e-18) ? (r0_norm / b_norm) : 0.0;
      r_converged = true;
    }
    else {
      double rz_old = 0.0;
      double last_rel = r0_norm / b_norm;
      for (int it = 0; it < max_iters; ++it) {
        if (step.use_multigrid) {
          run_mg_vcycle_multilaunch(topo, l0, l1, l2, l3, z0);
        }
        else {
          cudaMemcpyAsync(z0, l0.r, size_t(n0) * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        cudaMemsetAsync(sess.d_scalars.get(), 0, 4 * sizeof(double));
        k_pyro_pcg_dot_pair<<<std::min(grid_n, 256), 256>>>(
            n0, l0.r, z0, sess.d_scalars.get(), nullptr);
        double rz_new = 0.0;
        sess.frame_d2h_bytes += sizeof(double);
        cudaMemcpy(&rz_new, sess.d_scalars.get(), sizeof(double), cudaMemcpyDeviceToHost);
        if (rz_new <= 1.0e-30 || !std::isfinite(rz_new)) {
          break;
        }
        const float beta = (it == 0 || rz_old <= 1.0e-30) ? 0.0f : float(rz_new / rz_old);
        k_pyro_pcg_update_p<<<grid_n, 256>>>(n0, z0, p0, beta, it == 0);
        k_pyro_mg_spmv<<<sess.num_tiles, 256>>>(topo, l0, p0, ap0);
        cudaMemsetAsync(sess.d_scalars.get(), 0, 2 * sizeof(double));
        k_pyro_pcg_dot_pair<<<std::min(grid_n, 256), 256>>>(
            n0, p0, ap0, sess.d_scalars.get(), nullptr);
        double pAp = 0.0;
        sess.frame_d2h_bytes += sizeof(double);
        cudaMemcpy(&pAp, sess.d_scalars.get(), sizeof(double), cudaMemcpyDeviceToHost);
        if (pAp <= 1.0e-30 || !std::isfinite(pAp)) {
          break;
        }
        const float alpha = float(rz_new / pAp);
        cudaMemsetAsync(sess.d_scalars.get(), 0, sizeof(double));
        k_pyro_pcg_axpy_step<<<std::min(grid_n, 256), 256>>>(
            n0, l0.x, l0.r, p0, ap0, alpha, sess.d_scalars.get());
        double r2 = 0.0;
        sess.frame_d2h_bytes += sizeof(double);
        cudaMemcpy(&r2, sess.d_scalars.get(), sizeof(double), cudaMemcpyDeviceToHost);
        rz_old = rz_new;
        r_iters = it + 1;
        last_rel = std::sqrt(r2) / b_norm;
        if (last_rel <= double(tol)) {
          break;
        }
      }
      r_rel_res = last_rel;
      r_converged = (r_rel_res <= double(tol) * 1.25);
    }
    cudaMemcpyAsync(sess.d_out_iters.get(), &r_iters, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(sess.d_out_rel_res.get(), &r_rel_res, sizeof(double), cudaMemcpyHostToDevice);
  }
  sess.end_span(sp_pcg);

  /* Update velocities with clear_div=false so constrained divergence D(u)-S can be verified. */
  k_pyro_pressure_project_vel<<<sess.num_tiles, 256>>>(topo, l0.x, false, f);
  const bool want_div_kernel = (r_max_div_out != nullptr) || (d_div_out != nullptr);
  if (want_div_kernel) {
    cudaMemsetAsync(sess.d_max4.get(), 0, sizeof(float));
    k_pyro_compute_constrained_div<<<sess.num_tiles, 256>>>(
        topo, f, use_target_div, sess.d_max4.get());
    if (d_div_out != nullptr) {
      cudaMemcpyAsync(d_div_out, sess.d_max4.get(), sizeof(float), cudaMemcpyDeviceToDevice);
    }
  }
  if (clear_div) {
    cudaMemsetAsync(f.divergence, 0, size_t(sess.num_tiles) * 512 * sizeof(float));
  }
  sess.end_span(sp_total);

  if (launched_coop && read_host_stats) {
    const auto s0 = std::chrono::high_resolution_clock::now();
    sess.frame_d2h_bytes += sizeof(int) + sizeof(double);
    cudaMemcpy(&r_iters, sess.d_out_iters.get(), sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&r_rel_res, sess.d_out_rel_res.get(), sizeof(double), cudaMemcpyDeviceToHost);
    r_converged = (r_rel_res <= double(tol) * 1.25);
    if (r_max_div_out != nullptr) {
      float h_div = 0.0f;
      sess.frame_d2h_bytes += sizeof(float);
      cudaMemcpy(&h_div, sess.d_max4.get(), sizeof(float), cudaMemcpyDeviceToHost);
      *r_max_div_out = double(h_div);
    }
    const auto s1 = std::chrono::high_resolution_clock::now();
    sess.resolve_spans(false, nullptr);
    if (r_sync_ms) {
      *r_sync_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
    }
  }
  else if (!launched_coop && r_max_div_out != nullptr && read_host_stats) {
    const auto s0 = std::chrono::high_resolution_clock::now();
    float h_div = 0.0f;
    sess.frame_d2h_bytes += sizeof(float);
    cudaMemcpy(&h_div, sess.d_max4.get(), sizeof(float), cudaMemcpyDeviceToHost);
    *r_max_div_out = double(h_div);
    const auto s1 = std::chrono::high_resolution_clock::now();
    sess.resolve_spans(false, nullptr);
    if (r_sync_ms) {
      *r_sync_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
    }
  }
}

static void advect_vel_components_gpu(const DevicePyroTopo &topo,
                                      const int num_tiles,
                                      const DevicePyroFields &f_trace,
                                      const float *src_vx,
                                      const float *src_vy,
                                      const float *src_vz,
                                      float *dst_vx,
                                      float *dst_vy,
                                      float *dst_vz,
                                      GpuPyroSession &sess,
                                      const DevicePyroFields &tv,
                                      const float dt,
                                      const int adv_method)
{
  if (adv_method == 1) {
    float *fwd_x = sess.scratch[0].get();
    float *fwd_y = sess.scratch[1].get();
    float *fwd_z = sess.scratch[2].get();
    float *lo_x = sess.scratch[3].get();
    float *hi_x = sess.scratch[4].get();
    float *lo_y = sess.scratch[5].get();
    float *hi_y = sess.scratch[6].get();
    float *lo_z = tv.density;
    float *hi_z = tv.temperature;
    k_pyro_advect_3vel_sl<<<num_tiles, 256>>>(
        topo, f_trace, src_vx, src_vy, src_vz, dt, fwd_x, fwd_y, fwd_z, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z);
    k_pyro_advect_3vel_mc<<<num_tiles, 256>>>(
        topo, f_trace, src_vx, src_vy, src_vz, fwd_x, fwd_y, fwd_z, dt, dst_vx, dst_vy, dst_vz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z);
  }
  else {
    k_pyro_advect_3vel_sl<<<num_tiles, 256>>>(
        topo, f_trace, src_vx, src_vy, src_vz, dt, dst_vx, dst_vy, dst_vz);
  }
}

static void advect_scalars_gpu(const DevicePyroTopo &topo,
                               const int num_tiles,
                               const DevicePyroFields &f,
                               const DevicePyroFields &tv,
                               float *fwd0,
                               float *fwd1,
                               float *fwd2,
                               float *fwd3,
                               const float dt,
                               const int adv_method)
{
  const int n0 = num_tiles * 512;
  if (adv_method == 1) {
    // No extra allocation. Both slabs are contiguous and each plane is a
    // multiple of 512 floats. The reverse trace reads only the predictor,
    // so each lane can replace its original scalar values in place.
    auto *lo = reinterpret_cast<float4 *>(tv.density);
    auto *hi = reinterpret_cast<float4 *>(fwd0);
    float *pred = fwd3 + n0;
    k_pyro_advect_4scalars_sl<<<num_tiles, 256>>>(
        topo, f, 1.0f, dt, pred, pred+n0, pred+2*n0, tv.divergence, lo, hi);
    k_pyro_advect_4scalars_mc<<<num_tiles, 256>>>(
        topo, f, pred, pred+n0, pred+2*n0, tv.divergence, dt,
        f.density, f.temperature, f.fuel, f.flame, lo, hi);
    return;
  }
  else {
    k_pyro_advect_4scalars_sl<<<num_tiles, 256>>>(
        topo, f, 1.0f, dt, tv.density, tv.temperature, tv.fuel, tv.flame);
  }
  k_pyro_copy_4fields<<<(n0 + 255) / 256, 256>>>(
      n0, tv.density, tv.temperature, tv.fuel, tv.flame, f.density, f.temperature, f.fuel, f.flame);
}

static void advect_all_fields_gpu(
    GpuPyroSession &sess, const float dt, const int adv_method, double *r_adv_ms = nullptr)
{
  if (sess.num_tiles <= 0 || dt <= 0.0f) {
    return;
  }
  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();
  if (!sess.alt_slot().ensure(size_t(sess.num_tiles) * 512)) {
    return;
  }
  const DevicePyroFields tv = sess.alt_slot().view();
  const int n0 = sess.num_tiles * 512;
  float *fwd = sess.scratch[0].get();

  const int sp_adv = sess.begin_span(r_adv_ms);
  advect_scalars_gpu(topo,
                     sess.num_tiles,
                     f,
                     tv,
                     sess.scratch[0].get(),
                     sess.scratch[1].get(),
                     sess.scratch[2].get(),
                     sess.scratch[3].get(),
                     dt,
                     adv_method);
  advect_vel_components_gpu(
      topo, sess.num_tiles, f, f.vel_x, f.vel_y, f.vel_z, tv.vel_x, tv.vel_y, tv.vel_z,
      sess, tv, dt, adv_method);
  k_pyro_copy_3fields<<<(n0 + 255) / 256, 256>>>(
      n0, tv.vel_x, tv.vel_y, tv.vel_z, f.vel_x, f.vel_y, f.vel_z);
  sess.end_span(sp_adv);
}

static void advect_reflect_gpu(GpuPyroSession &sess,
                               const PyroCudaStepParams &step,
                               const float dt,
                               double &r_proj_ms,
                               double &r_adv_ms,
                               double &r_mid_div,
                               double &r_sync_ms,
                               double *r_mid_proj_ms = nullptr,
                               double *r_asm_ms = nullptr,
                               double *r_coarse_ms = nullptr,
                               double *r_pcg_ms = nullptr,
                               float *d_mid_div_out = nullptr,
                               const bool need_mid_div = true,
                               const bool read_host_stats = true)
{
  if (sess.num_tiles <= 0 || dt <= 0.0f) {
    return;
  }
  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();
  if (!sess.alt_slot().ensure(size_t(sess.num_tiles) * 512)) {
    return;
  }
  DevicePyroFields tv = sess.alt_slot().view();
  const int n0 = sess.num_tiles * 512;
  const float dt_half = 0.5f * dt;
  float *fwd = sess.scratch[0].get();

  /* 1. Half-step velocity advection: u_tilde into tv.vel AND f.vel. */
  const int sp_adv1 = sess.begin_span(&r_adv_ms);
  advect_vel_components_gpu(topo,
                            sess.num_tiles,
                            f,
                            f.vel_x,
                            f.vel_y,
                            f.vel_z,
                            tv.vel_x,
                            tv.vel_y,
                            tv.vel_z,
                            sess,
                            tv,
                            dt_half,
                            step.advection_method);
  k_pyro_copy_3fields<<<(n0 + 255) / 256, 256>>>(
      n0, tv.vel_x, tv.vel_y, tv.vel_z, f.vel_x, f.vel_y, f.vel_z);
  sess.end_span(sp_adv1);

  /* 2. Reflection-intermediate projection -> f.vel = u_{1/2} (preserves f.divergence and tv.vel). */
  {
    int mid_it = 0;
    double mid_rr = 0.0;
    bool mid_conv = true;
    const size_t n_vox = size_t(sess.num_tiles) * 512;
    const bool has_mid_warm = step.warm_start_pressure &&
                              !std::getenv("GN_PYRO_NO_WARM_FIX") &&
                              sess.d_mid_pressure.ensure(n_vox);
    const bool mid_warm_valid = has_mid_warm && (sess.warm_mid_topo_ver == sess.topo_version);
    const float mid_tol = std::getenv("GN_PYRO_EXACT_INTERMEDIATE") ?
                              step.pressure_tolerance :
                              std::max(step.pressure_tolerance, 1.0e-3f);
    solve_pressure_mg_pcg(sess,
                          step,
                          mid_it,
                          mid_rr,
                          mid_conv,
                          true,
                          false,
                          mid_warm_valid,
                          (read_host_stats && need_mid_div) ? &r_mid_div : nullptr,
                          &r_proj_ms,
                          &r_sync_ms,
                          r_mid_proj_ms ? r_mid_proj_ms : &r_proj_ms,
                          r_asm_ms,
                          r_coarse_ms,
                          r_pcg_ms,
                          need_mid_div ? d_mid_div_out : nullptr,
                          read_host_stats,
                          has_mid_warm ? sess.d_mid_pressure.get() : nullptr,
                          mid_tol,
                          0);
    if (has_mid_warm) {
      sess.warm_mid_topo_ver = sess.topo_version;
    }
  }

  /* 3-5. Advect scalars (dt along u_{1/2}), reflect u_ref = 2*u_{1/2} - u_tilde, second half-step vel. */
  const int sp_adv2 = sess.begin_span(&r_adv_ms);
  advect_scalars_gpu(topo,
                     sess.num_tiles,
                     f,
                     tv,
                     sess.scratch[0].get(),
                     sess.scratch[1].get(),
                     sess.scratch[2].get(),
                     sess.scratch[3].get(),
                     dt,
                     step.advection_method);
  k_pyro_reflect_vel<<<sess.num_tiles, 256>>>(topo, 1.0f, f, tv);
  advect_vel_components_gpu(topo,
                            sess.num_tiles,
                            f,
                            tv.vel_x,
                            tv.vel_y,
                            tv.vel_z,
                            tv.svel_x,
                            tv.svel_y,
                            tv.svel_z,
                            sess,
                            tv,
                            dt_half,
                            step.advection_method);
  k_pyro_copy_3fields<<<(n0 + 255) / 256, 256>>>(
      n0, tv.svel_x, tv.svel_y, tv.svel_z, f.vel_x, f.vel_y, f.vel_z);
  sess.end_span(sp_adv2);
}

static void apply_shaping_gpu(GpuPyroSession &sess,
                              const PyroCudaShaping &sh,
                              const float sim_time,
                              const float dt)
{
  if (sess.num_tiles <= 0 || dt <= 0.0f) {
    return;
  }
  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();

  if (sh.enable_buoyancy) {
    k_pyro_buoyancy<<<sess.num_tiles, 256>>>(topo, sh, dt, f);
  }
  if (sh.enable_vorticity && sh.vorticity > 0.0f) {
    float *cx = sess.scratch[0].get();
    float *cy = sess.scratch[1].get();
    float *cz = sess.scratch[2].get();
    float *cm = sess.scratch[3].get();
    float *fx = sess.scratch[4].get();
    float *fy = sess.scratch[5].get();
    float *fz = sess.scratch[6].get();
    k_pyro_compute_curl<<<sess.num_tiles, 256>>>(topo, f, cx, cy, cz, cm);
    k_pyro_vorticity_apply<<<sess.num_tiles, 256>>>(
        topo, f, sh.vorticity, dt, cx, cy, cz, cm, fx, fy, fz);
    k_pyro_add_cell_force_to_faces<<<sess.num_tiles, 256>>>(topo, fx, fy, fz, f);
  }
  if (sh.enable_turbulence && sh.turbulence_strength > 0.0f) {
    k_pyro_turbulence<<<sess.num_tiles, 256>>>(topo, sh, sim_time, dt, f);
  }
  if (sh.enable_disturbance && sh.disturbance_strength > 0.0f) {
    float *tx = sess.scratch[0].get();
    float *ty = sess.scratch[1].get();
    float *tz = sess.scratch[2].get();
    k_pyro_disturbance<<<sess.num_tiles, 256>>>(topo, sh, sim_time, dt, f, tx, ty, tz);
    k_pyro_add_cell_force_to_faces<<<sess.num_tiles, 256>>>(topo, tx, ty, tz, f);
  }
  if (sh.enable_dissipation &&
      (sh.density_dissipation > 0.0f || sh.temperature_dissipation > 0.0f ||
       sh.fuel_dissipation > 0.0f || sh.flame_dissipation > 0.0f || sh.velocity_dissipation > 0.0f))
  {
    k_pyro_dissipate<<<sess.num_tiles, 256>>>(topo, sh, dt, f);
  }
}

static void export_compact_from_gpu(GpuPyroSession &sess,
                                    const PyroCudaGridConfig &cfg,
                                    const bool export_fuel_vel,
                                    const PyroCudaHostOutBuffers *host_out)
{
  if (!host_out || !host_out->resize_compact) {
    return;
  }
  const int vres = std::max(cfg.domain_max_cell.x - cfg.domain_min_cell.x, 16);
  if (sess.num_tiles <= 0) {
    float *od = nullptr, *ot = nullptr, *ofl = nullptr, *ofu = nullptr, *ov = nullptr;
    host_out->resize_compact(
        host_out->userdata, vres, 0, 0, 0, 0, 0, 0, &od, &ot, &ofl, &ofu, &ov);
    return;
  }

  const int32_t init_aabb[6] = {INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN};
  cudaMemcpy(sess.d_aabb6.get(), init_aabb, 6 * sizeof(int32_t), cudaMemcpyHostToDevice);
  k_pyro_find_active_aabb<<<sess.num_tiles, 256>>>(
      sess.topo_view(), sess.cur_slot().view(), export_fuel_vel, sess.d_aabb6.get());
  int32_t aabb[6];
  cudaMemcpy(aabb, sess.d_aabb6.get(), 6 * sizeof(int32_t), cudaMemcpyDeviceToHost);
  if (aabb[0] > aabb[3] || aabb[1] > aabb[4] || aabb[2] > aabb[5]) {
    float *od = nullptr, *ot = nullptr, *ofl = nullptr, *ofu = nullptr, *ov = nullptr;
    host_out->resize_compact(
        host_out->userdata, vres, 0, 0, 0, 0, 0, 0, &od, &ot, &ofl, &ofu, &ov);
    return;
  }

  const int ox = std::max(aabb[0] - 2, cfg.domain_min_cell.x);
  const int oy = std::max(aabb[1] - 2, cfg.domain_min_cell.y);
  const int oz = std::max(aabb[2] - 2, cfg.domain_min_cell.z);
  const int ex = std::min(aabb[3] + 3, cfg.domain_max_cell.x);
  const int ey = std::min(aabb[4] + 3, cfg.domain_max_cell.y);
  const int ez = std::min(aabb[5] + 3, cfg.domain_max_cell.z);

  int rx = std::max(ex - ox, 1);
  int ry = std::max(ey - oy, 1);
  int rz = std::max(ez - oz, 1);
  /* Export at native voxel pitch. Empty space is initialized by the copy
   * engine, only live tiles run the field conversion kernels. */
  const size_t total = size_t(rx) * ry * rz;
  if (!sess.cmp_d.ensure(total) || !sess.cmp_t.ensure(total) || !sess.cmp_fl.ensure(total)) {
    return;
  }
  if (export_fuel_vel && (!sess.cmp_fu.ensure(total) || !sess.cmp_v.ensure(total * 3))) {
    return;
  }

  cudaMemsetAsync(sess.cmp_d.get(), 0, total * sizeof(float));
  cudaMemsetAsync(sess.cmp_t.get(), 0, total * sizeof(float));
  cudaMemsetAsync(sess.cmp_fl.get(), 0, total * sizeof(float));
  if (export_fuel_vel) {
    cudaMemsetAsync(sess.cmp_fu.get(), 0, total * sizeof(float));
    cudaMemsetAsync(sess.cmp_v.get(), 0, total * 3 * sizeof(float));
  }
  k_pyro_pack_compact_aabb<<<sess.num_tiles * 2, 256>>>(
      sess.topo_view(),
      sess.cur_slot().view(),
      ox,
      oy,
      oz,
      rx,
      ry,
      rz,
      sess.cmp_d.get(),
      sess.cmp_t.get(),
      sess.cmp_fl.get(),
      export_fuel_vel ? sess.cmp_fu.get() : nullptr,
      export_fuel_vel ? sess.cmp_v.get() : nullptr);

  float *od = nullptr, *ot = nullptr, *ofl = nullptr, *ofu = nullptr, *ov = nullptr;
  host_out->resize_compact(
      host_out->userdata, vres, ox, oy, oz, rx, ry, rz, &od, &ot, &ofl, &ofu, &ov);

  if (od) {
    cudaMemcpy(od, sess.cmp_d.get(), total * sizeof(float), cudaMemcpyDeviceToHost);
  }
  if (ot) {
    cudaMemcpy(ot, sess.cmp_t.get(), total * sizeof(float), cudaMemcpyDeviceToHost);
  }
  if (ofl) {
    cudaMemcpy(ofl, sess.cmp_fl.get(), total * sizeof(float), cudaMemcpyDeviceToHost);
  }
  if (ofu && export_fuel_vel) {
    cudaMemcpy(ofu, sess.cmp_fu.get(), total * sizeof(float), cudaMemcpyDeviceToHost);
  }
  if (ov && export_fuel_vel) {
    cudaMemcpy(ov, sess.cmp_v.get(), total * 3 * sizeof(float), cudaMemcpyDeviceToHost);
  }
}

static void read_stats_from_gpu(GpuPyroSession &sess,
                                PyroCudaRunStats &r_stats,
                                double *r_sync_ms = nullptr)
{
  r_stats.active_tiles = sess.num_tiles;
  r_stats.active_voxels = sess.num_tiles * PYRO_DEV_TILE_V;
  r_stats.vram_bytes_allocated = double(sess.total_vram_bytes());
  if (sess.num_tiles <= 0) {
    return;
  }
  cudaMemsetAsync(sess.d_max4.get(), 0, 4 * sizeof(float));
  k_pyro_compute_stats<<<sess.num_tiles, 256>>>(
      sess.topo_view(), sess.cur_slot().view(), sess.d_max4.get());
  const auto s0 = std::chrono::high_resolution_clock::now();
  float h_max4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  sess.frame_d2h_bytes += 4 * sizeof(float);
  cudaMemcpy(h_max4, sess.d_max4.get(), 4 * sizeof(float), cudaMemcpyDeviceToHost);
  const auto s1 = std::chrono::high_resolution_clock::now();
  if (r_sync_ms) {
    *r_sync_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
  }
  r_stats.max_divergence_after_project = double(h_max4[0]);
  r_stats.max_speed = double(h_max4[1]);
  r_stats.max_density = double(h_max4[2]);
  r_stats.max_temperature = double(h_max4[3]);
  sess.last_max_speed = r_stats.max_speed;
  sess.has_last_max_speed = true;
}

static void apply_dense_batches_gpu(GpuPyroSession &sess,
                                    const int num_dense_sources,
                                    const PyroCudaDenseVoxelSource *dense_sources,
                                    const float dt)
{
  if (sess.num_tiles <= 0 || num_dense_sources <= 0 || dense_sources == nullptr) {
    return;
  }
  const DevicePyroTopo topo = sess.topo_view();
  DevicePyroFields f = sess.cur_slot().view();

  for (int i = 0; i < num_dense_sources; ++i) {
    const PyroCudaDenseVoxelSource &ds = dense_sources[i];
    if (ds.count <= 0) {
      continue;
    }
    const size_t cnt = size_t(ds.count);
    if (!sess.src_gx.ensure(cnt) || !sess.src_gy.ensure(cnt) || !sess.src_gz.ensure(cnt) ||
        !sess.src_d.ensure(cnt) || !sess.src_t.ensure(cnt) || !sess.src_fu.ensure(cnt) ||
        !sess.src_fl.ensure(cnt) || !sess.src_div.ensure(cnt) || !sess.src_vx.ensure(cnt) ||
        !sess.src_vy.ensure(cnt) || !sess.src_vz.ensure(cnt))
    {
      continue;
    }
    cudaMemcpy(sess.src_gx.get(), ds.gx, cnt * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(sess.src_gy.get(), ds.gy, cnt * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(sess.src_gz.get(), ds.gz, cnt * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (ds.density) {
      cudaMemcpy(sess.src_d.get(), ds.density, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_d.get(), 0, cnt * sizeof(float));
    }
    if (ds.temperature) {
      cudaMemcpy(sess.src_t.get(), ds.temperature, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_t.get(), 0, cnt * sizeof(float));
    }
    if (ds.fuel) {
      cudaMemcpy(sess.src_fu.get(), ds.fuel, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_fu.get(), 0, cnt * sizeof(float));
    }
    if (ds.flame) {
      cudaMemcpy(sess.src_fl.get(), ds.flame, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_fl.get(), 0, cnt * sizeof(float));
    }
    if (ds.divergence) {
      cudaMemcpy(sess.src_div.get(), ds.divergence, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_div.get(), 0, cnt * sizeof(float));
    }
    if (ds.vx) {
      cudaMemcpy(sess.src_vx.get(), ds.vx, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_vx.get(), 0, cnt * sizeof(float));
    }
    if (ds.vy) {
      cudaMemcpy(sess.src_vy.get(), ds.vy, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_vy.get(), 0, cnt * sizeof(float));
    }
    if (ds.vz) {
      cudaMemcpy(sess.src_vz.get(), ds.vz, cnt * sizeof(float), cudaMemcpyHostToDevice);
    }
    else {
      cudaMemset(sess.src_vz.get(), 0, cnt * sizeof(float));
    }

    const size_t tile_nbytes = size_t(sess.num_tiles) * 512 * sizeof(float);
    float *acc_vx = sess.scratch[0].get();
    float *acc_vy = sess.scratch[1].get();
    float *acc_vz = sess.scratch[2].get();
    float *acc_mask = sess.scratch[3].get();
    cudaMemset(acc_vx, 0, tile_nbytes);
    cudaMemset(acc_vy, 0, tile_nbytes);
    cudaMemset(acc_vz, 0, tile_nbytes);
    cudaMemset(acc_mask, 0, tile_nbytes);

    k_pyro_apply_dense_batch<<<(ds.count + 255) / 256, 256>>>(topo,
                                                             ds.count,
                                                             ds.mode,
                                                             dt,
                                                             sess.src_gx.get(),
                                                             sess.src_gy.get(),
                                                             sess.src_gz.get(),
                                                             sess.src_d.get(),
                                                             sess.src_t.get(),
                                                             sess.src_fu.get(),
                                                             sess.src_fl.get(),
                                                             sess.src_div.get(),
                                                             sess.src_vx.get(),
                                                             sess.src_vy.get(),
                                                             sess.src_vz.get(),
                                                             f,
                                                             acc_vx,
                                                             acc_vy,
                                                             acc_vz,
                                                             acc_mask);
    k_pyro_apply_dense_vel_to_faces<<<sess.num_tiles, 256>>>(
        topo, ds.mode, dt, acc_vx, acc_vy, acc_vz, acc_mask, f);
  }
}

static bool upload_initial_sparse_host(GpuPyroSession &sess,
                                       const PyroCudaGridConfig &cfg,
                                       const PyroCudaHostSparseExport &host)
{
  if (host.num_tiles <= 0 || !host.tile_coords) {
    return false;
  }
  std::vector<int3> seeds(size_t(host.num_tiles));
  for (int t = 0; t < host.num_tiles; ++t) {
    seeds[size_t(t)] = make_int3(
        host.tile_coords[t * 3 + 0], host.tile_coords[t * 3 + 1], host.tile_coords[t * 3 + 2]);
  }
  if (!rebuild_session_tiles(sess, cfg, seeds, false, cfg.tile_padding)) {
    return false;
  }
  if (sess.num_tiles <= 0) {
    return true;
  }

  /* Scatter host tiles cleanly in one GPU kernel into their corresponding session tile slots. */
  GpuPyroFieldSlot &stg = sess.alt_slot();
  if (!stg.ensure(size_t(host.num_tiles) * 512) || !sess.d_seed_tiles.ensure(size_t(host.num_tiles))) {
    return false;
  }
  const DevicePyroFields sv = stg.view();
  const size_t hb = size_t(host.num_tiles) * 512 * sizeof(float);
  cudaMemcpyAsync(
      sess.d_seed_tiles.get(), seeds.data(), size_t(host.num_tiles) * sizeof(int3), cudaMemcpyHostToDevice);
  if (host.density) cudaMemcpyAsync(sv.density, host.density, hb, cudaMemcpyHostToDevice);
  if (host.temperature) cudaMemcpyAsync(sv.temperature, host.temperature, hb, cudaMemcpyHostToDevice);
  if (host.fuel) cudaMemcpyAsync(sv.fuel, host.fuel, hb, cudaMemcpyHostToDevice);
  if (host.flame) cudaMemcpyAsync(sv.flame, host.flame, hb, cudaMemcpyHostToDevice);
  if (host.divergence) cudaMemcpyAsync(sv.divergence, host.divergence, hb, cudaMemcpyHostToDevice);
  if (host.pressure) cudaMemcpyAsync(sv.pressure, host.pressure, hb, cudaMemcpyHostToDevice);
  if (host.vel_x) cudaMemcpyAsync(sv.vel_x, host.vel_x, hb, cudaMemcpyHostToDevice);
  if (host.vel_y) cudaMemcpyAsync(sv.vel_y, host.vel_y, hb, cudaMemcpyHostToDevice);
  if (host.vel_z) cudaMemcpyAsync(sv.vel_z, host.vel_z, hb, cudaMemcpyHostToDevice);

  k_pyro_scatter_host_tiles<<<host.num_tiles, 256>>>(sess.topo_view(),
                                                     host.num_tiles,
                                                     sess.d_seed_tiles.get(),
                                                     host.density ? sv.density : nullptr,
                                                     host.temperature ? sv.temperature : nullptr,
                                                     host.fuel ? sv.fuel : nullptr,
                                                     host.flame ? sv.flame : nullptr,
                                                     host.divergence ? sv.divergence : nullptr,
                                                     host.pressure ? sv.pressure : nullptr,
                                                     host.vel_x ? sv.vel_x : nullptr,
                                                     host.vel_y ? sv.vel_y : nullptr,
                                                     host.vel_z ? sv.vel_z : nullptr,
                                                     sess.cur_slot().view());
  return true;
}

/* -------------------------------------------------------------------- */
/* GPU Display Snapshot Store, Pinned Backup Pool & CUDA-GL PBO Interop */
/* -------------------------------------------------------------------- */

struct PinnedHostBlock {
  void *ptr = nullptr;
  size_t cap_bytes = 0;
};

static std::vector<PinnedHostBlock> &pinned_free_pool()
{
  static auto *pool = new std::vector<PinnedHostBlock>();
  return *pool;
}

static size_t &pinned_total_bytes()
{
  static size_t total = 0;
  return total;
}

static PinnedHostBlock alloc_pinned_block(const size_t need_bytes)
{
  if (need_bytes == 0) {
    return {};
  }
  auto &pool = pinned_free_pool();
  int best_idx = -1;
  size_t best_cap = SIZE_MAX;
  for (int i = 0; i < int(pool.size()); ++i) {
    if (pool[size_t(i)].cap_bytes >= need_bytes && pool[size_t(i)].cap_bytes < best_cap) {
      best_idx = i;
      best_cap = pool[size_t(i)].cap_bytes;
    }
  }
  if (best_idx >= 0) {
    PinnedHostBlock b = pool[size_t(best_idx)];
    pool[size_t(best_idx)] = pool.back();
    pool.pop_back();
    return b;
  }
  constexpr size_t kMaxPinnedPoolBytes = 2560ULL * 1024ULL * 1024ULL;
  while (!pool.empty() && pinned_total_bytes() + need_bytes > kMaxPinnedPoolBytes) {
    PinnedHostBlock ev = pool.back();
    pool.pop_back();
    if (ev.ptr != nullptr) {
      cudaFreeHost(ev.ptr);
      pinned_total_bytes() -= std::min(pinned_total_bytes(), ev.cap_bytes);
    }
  }
  if (pinned_total_bytes() + need_bytes <= kMaxPinnedPoolBytes) {
    const size_t alloc_sz = ((need_bytes + 65535ULL) / 65536ULL) * 65536ULL;
    void *ptr = nullptr;
    if (cudaHostAlloc(&ptr, alloc_sz, cudaHostAllocDefault) == cudaSuccess && ptr != nullptr) {
      pinned_total_bytes() += alloc_sz;
      return {ptr, alloc_sz};
    }
  }
  return {};
}

static void release_pinned_block(PinnedHostBlock &b)
{
  if (b.ptr == nullptr) {
    return;
  }
  auto &pool = pinned_free_pool();
  if (pool.size() < 64) {
    pool.push_back(b);
  }
  else {
    cudaFreeHost(b.ptr);
    pinned_total_bytes() -= std::min(pinned_total_bytes(), b.cap_bytes);
  }
  b = {};
}

/* Account only live immutable sparse backups. The ordinary host history
 * remains available when no device backup fits. Protected by pyro_cuda_mutex. */
static size_t live_sparse_backup_bytes = 0;
struct PyroGpuDisplaySnapshot {
  GpuBuf<uint8_t, true> device_backup;
  int scalar_box[6]{};
  int device = -1;
  cudaEvent_t fields_ready = nullptr;
  uint64_t id = 0;
  uint64_t owner_cache_key = 0;
  int ref_count = 1;
  PyroCudaDisplaySnapshotDesc desc{};

  cudaEvent_t ready_ev = nullptr;
  bool vram_resident = false;
  bool display_unavailable = false;
  GpuBuf<uint16_t, true> d_fp16_slab;
  size_t total_vox = 0;
  size_t off_d = 0;
  size_t off_t = 0;
  size_t off_fl = SIZE_MAX;
  size_t off_fu = SIZE_MAX;
  size_t off_vel = SIZE_MAX;
  bool has_fl = false;
  bool has_fu = false;
  bool has_vel = false;

  /* Optional async sparse backup (Full-Quality rewind/Cycles/save support). */
  bool has_host_backup = false;
  cudaEvent_t copy_done_ev = nullptr;
  int32_t backup_tiles = 0;
  bool backup_fuel_flame = false;
  bool backup_vel = false;
  bool backup_div_pressure = false;
  PinnedHostBlock pinned_slab{};
  std::vector<uint8_t> fallback_slab;
  size_t h_off_coords = 0;
  size_t h_off_d = 0, h_off_t = 0, h_off_fu = SIZE_MAX, h_off_fl = SIZE_MAX;
  size_t h_off_vx = SIZE_MAX, h_off_vy = SIZE_MAX, h_off_vz = SIZE_MAX;
  size_t h_off_div = SIZE_MAX, h_off_press = SIZE_MAX;

  ~PyroGpuDisplaySnapshot()
  {
    if (fields_ready) cudaEventDestroy(fields_ready);
    live_sparse_backup_bytes -= device_backup.capacity_bytes();
    if (copy_done_ev != nullptr) {
      cudaEventSynchronize(copy_done_ev);
      cudaEventDestroy(copy_done_ev);
      copy_done_ev = nullptr;
    }
    if (ready_ev != nullptr) {
      cudaEventSynchronize(ready_ev);
      cudaEventDestroy(ready_ev);
      ready_ev = nullptr;
    }
    d_fp16_slab.free();
    release_pinned_block(pinned_slab);
    fallback_slab.clear();
  }
};

static std::unordered_map<uint64_t, PyroGpuDisplaySnapshot *> &snapshot_store()
{
  static auto *s_map = new std::unordered_map<uint64_t, PyroGpuDisplaySnapshot *>();
  return *s_map;
}

static std::deque<uint64_t> &snapshot_vram_lru()
{
  static auto *lru = new std::deque<uint64_t>();
  return *lru;
}

static std::deque<uint64_t> &snapshot_host_lru()
{
  static auto *lru = new std::deque<uint64_t>();
  return *lru;
}

static uint64_t next_snapshot_id()
{
  static std::atomic<uint64_t> s_id{1};
  return s_id.fetch_add(1ULL, std::memory_order_relaxed);
}

static cudaStream_t get_display_stream()
{
  static cudaStream_t s_disp = nullptr;
  if (s_disp == nullptr) {
    cudaStreamCreateWithFlags(&s_disp, cudaStreamNonBlocking);
  }
  return s_disp;
}

static cudaStream_t get_spill_stream()
{
  static cudaStream_t s_spill = nullptr;
  if (s_spill == nullptr) {
    cudaStreamCreateWithFlags(&s_spill, cudaStreamNonBlocking);
  }
  return s_spill;
}

static void enforce_snapshot_budgets(const uint64_t keep_latest_id)
{
  auto &store = snapshot_store();
  auto &vlru = snapshot_vram_lru();
  auto &hlru = snapshot_host_lru();
  constexpr size_t kMaxDisplayVramBytes = 256ULL * 1024ULL * 1024ULL;
  constexpr size_t kMaxDisplaySnapshots = 8;

  size_t cur_vram = 0;
  for (const uint64_t sid : vlru) {
    auto it = store.find(sid);
    if (it != store.end() && it->second->vram_resident) {
      cur_vram += it->second->d_fp16_slab.capacity_bytes();
    }
  }
  while (!vlru.empty() && (vlru.size() > kMaxDisplaySnapshots || cur_vram > kMaxDisplayVramBytes)) {
    const uint64_t old_id = vlru.front();
    if (old_id == keep_latest_id && vlru.size() == 1) {
      break;
    }
    vlru.pop_front();
    auto it = store.find(old_id);
    if (it != store.end() && it->second != nullptr && it->second->vram_resident) {
      PyroGpuDisplaySnapshot *s = it->second;
      if (s->ready_ev != nullptr && cudaEventQuery(s->ready_ev) == cudaErrorNotReady) {
        cudaEventSynchronize(s->ready_ev);
      }
      cudaStream_t ds = get_display_stream();
      if (ds != nullptr && cudaStreamQuery(ds) == cudaErrorNotReady) {
        cudaStreamSynchronize(ds);
      }
      cur_vram -= std::min(cur_vram, s->d_fp16_slab.capacity_bytes());
      s->d_fp16_slab.free();
      s->vram_resident = false;
    }
  }

  /* First reclaim any sparse VRAM backups whose asynchronous D2H spill already completed. */
  for (const auto &kv : store) {
    PyroGpuDisplaySnapshot *s = kv.second;
    if (s != nullptr && s->device_backup.get() != nullptr && s->pinned_slab.ptr != nullptr &&
        s->copy_done_ev != nullptr && cudaEventQuery(s->copy_done_ev) == cudaSuccess)
    {
      const size_t bytes = s->device_backup.capacity_bytes();
      live_sparse_backup_bytes -= std::min(live_sparse_backup_bytes, bytes);
      s->device_backup.free();
    }
  }

  /* Asynchronously spill older sparse VRAM backups to pinned host RAM when VRAM exceeds budget,
   * keeping the latest snapshot in VRAM for zero-copy GN->GTE brick sharing while never stalling
   * the main simulation thread or losing cached frames in Frame/Memory Simulation Zone modes. */
  constexpr size_t kMaxSparseDeviceBackupBytes = 512ULL * 1024ULL * 1024ULL;
  constexpr size_t kHardSparseDeviceBackupBytes = 896ULL * 1024ULL * 1024ULL;
  if (live_sparse_backup_bytes > kMaxSparseDeviceBackupBytes) {
    std::vector<uint64_t> dev_ids;
    dev_ids.reserve(store.size());
    size_t unspilled_bytes = 0;
    for (const auto &kv : store) {
      PyroGpuDisplaySnapshot *s = kv.second;
      if (kv.first != keep_latest_id && s != nullptr && s->device_backup.get() != nullptr) {
        dev_ids.push_back(kv.first);
        if (s->pinned_slab.ptr == nullptr) {
          unspilled_bytes += s->device_backup.capacity_bytes();
        }
      }
    }
    std::sort(dev_ids.begin(), dev_ids.end());
    cudaStream_t spill_stream = get_spill_stream();
    for (const uint64_t old_id : dev_ids) {
      if (unspilled_bytes <= kMaxSparseDeviceBackupBytes &&
          live_sparse_backup_bytes <= kHardSparseDeviceBackupBytes)
      {
        break;
      }
      auto it = store.find(old_id);
      if (it == store.end() || it->second == nullptr || it->second->device_backup.get() == nullptr)
      {
        continue;
      }
      PyroGpuDisplaySnapshot *s = it->second;
      const size_t bytes = s->device_backup.capacity_bytes();
      if (s->pinned_slab.ptr == nullptr && bytes > 0) {
        s->pinned_slab = alloc_pinned_block(bytes);
        if (s->pinned_slab.ptr != nullptr) {
          if (s->fields_ready != nullptr) {
            cudaStreamWaitEvent(spill_stream, s->fields_ready, 0);
          }
          if (cudaMemcpyAsync(s->pinned_slab.ptr,
                              s->device_backup.get(),
                              bytes,
                              cudaMemcpyDeviceToHost,
                              spill_stream) == cudaSuccess)
          {
            if (s->copy_done_ev == nullptr) {
              cudaEventCreateWithFlags(&s->copy_done_ev, cudaEventDisableTiming);
            }
            cudaEventRecord(s->copy_done_ev, spill_stream);
            s->has_host_backup = true;
            hlru.push_back(old_id);
            unspilled_bytes -= std::min(unspilled_bytes, bytes);
            continue;
          }
          release_pinned_block(s->pinned_slab);
        }
        /* Fallback when pinned pool is exhausted: synchronous spill to pageable RAM. */
        if (s->fields_ready != nullptr) {
          cudaEventSynchronize(s->fields_ready);
        }
        s->fallback_slab.resize(bytes);
        if (cudaMemcpy(s->fallback_slab.data(),
                       s->device_backup.get(),
                       bytes,
                       cudaMemcpyDeviceToHost) == cudaSuccess)
        {
          s->has_host_backup = true;
        }
        else {
          std::vector<uint8_t>().swap(s->fallback_slab);
        }
        live_sparse_backup_bytes -= std::min(live_sparse_backup_bytes, bytes);
        unspilled_bytes -= std::min(unspilled_bytes, bytes);
        s->device_backup.free();
      }
      else if (live_sparse_backup_bytes > kHardSparseDeviceBackupBytes &&
               s->copy_done_ev != nullptr)
      {
        cudaEventSynchronize(s->copy_done_ev);
        live_sparse_backup_bytes -= std::min(live_sparse_backup_bytes, bytes);
        s->device_backup.free();
      }
    }
  }

  /* Demote pinned host backups to pageable host RAM when pinned pool grows large,
   * but never destroy host backups while a snapshot is still held by Simulation Zone cache. */
  constexpr size_t kMaxPinnedBackupBytes = 2560ULL * 1024ULL * 1024ULL;
  size_t cur_pinned = 0;
  for (const uint64_t sid : hlru) {
    auto it = store.find(sid);
    if (it != store.end() && it->second != nullptr && it->second->pinned_slab.ptr != nullptr) {
      cur_pinned += it->second->pinned_slab.cap_bytes;
    }
  }
  while (!hlru.empty() && cur_pinned > kMaxPinnedBackupBytes) {
    const uint64_t old_id = hlru.front();
    hlru.pop_front();
    auto it = store.find(old_id);
    if (it != store.end() && it->second != nullptr && it->second->pinned_slab.ptr != nullptr) {
      PyroGpuDisplaySnapshot *s = it->second;
      if (s->copy_done_ev != nullptr) {
        cudaEventSynchronize(s->copy_done_ev);
      }
      const size_t cap = s->pinned_slab.cap_bytes;
      if (s->has_host_backup && cap > 0) {
        s->fallback_slab.resize(cap);
        std::memcpy(s->fallback_slab.data(), s->pinned_slab.ptr, cap);
      }
      cur_pinned -= std::min(cur_pinned, cap);
      release_pinned_block(s->pinned_slab);
    }
  }
}

static uint64_t create_display_snapshot(GpuPyroSession &sess,
                                        const PyroCudaGridConfig &cfg,
                                        const bool export_vel,
                                        const bool export_fuel_flame,
                                        const bool export_div_pressure,
                                        const bool skip_async_host_backup)
{
  auto *snap = new PyroGpuDisplaySnapshot();
  snap->id = next_snapshot_id();
  snap->owner_cache_key = sess.cache_key;
  snap->desc.snapshot_id = snap->id;
  snap->desc.active_tiles = sess.num_tiles;
  snap->desc.dx = cfg.dx;
  snap->desc.origin[0] = cfg.origin.x;
  snap->desc.origin[1] = cfg.origin.y;
  snap->desc.origin[2] = cfg.origin.z;
  snap->desc.has_fuel_flame = export_fuel_flame;
  snap->desc.has_vel = export_vel;
  snap->desc.has_div_pressure = export_div_pressure;
  snap->desc.is_empty = true;

  if (sess.num_tiles > 0) {
    const int32_t init_aabb[12] = {INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN,
                                   INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN};
    sess.frame_h2d_bytes += sizeof(init_aabb);
    cudaMemcpyAsync(sess.d_aabb6.get(), init_aabb, sizeof(init_aabb), cudaMemcpyHostToDevice);
    k_pyro_find_active_aabb<<<sess.num_tiles, 256>>>(
        sess.topo_view(), sess.cur_slot().view(), export_vel, sess.d_aabb6.get());
    k_pyro_find_active_aabb<<<sess.num_tiles, 256>>>(
        sess.topo_view(), sess.cur_slot().view(), false, sess.d_aabb6.get() + 6, true, export_fuel_flame);
    int32_t aabb[12];
    sess.frame_d2h_bytes += sizeof(aabb);
    if (cudaMemcpy(aabb, sess.d_aabb6.get(), sizeof(aabb), cudaMemcpyDeviceToHost) != cudaSuccess) {
      delete snap;
      return 0;
    }
    std::copy_n(aabb + 6, 6, snap->scalar_box);
    if (aabb[0] <= aabb[3] && aabb[1] <= aabb[4] && aabb[2] <= aabb[5]) {
      const int ox = std::max(aabb[0] - 2, cfg.domain_min_cell.x);
      const int oy = std::max(aabb[1] - 2, cfg.domain_min_cell.y);
      const int oz = std::max(aabb[2] - 2, cfg.domain_min_cell.z);
      const int ex = std::min(aabb[3] + 3, cfg.domain_max_cell.x);
      const int ey = std::min(aabb[4] + 3, cfg.domain_max_cell.y);
      const int ez = std::min(aabb[5] + 3, cfg.domain_max_cell.z);
      int rx = std::max(ex - ox, 1);
      int ry = std::max(ey - oy, 1);
      int rz = std::max(ez - oz, 1);
      const size_t tot = size_t(rx) * size_t(ry) * size_t(rz);
      const bool pack_disp_vel = export_vel && (std::getenv("GN_PYRO_DISPLAY_VEL") != nullptr);
      size_t slots_fp16 = 2ULL; /* density, temperature */
      snap->off_d = 0;
      snap->off_t = tot;
      snap->has_fl = export_fuel_flame;
      snap->has_fu = export_fuel_flame;
      snap->has_vel = pack_disp_vel;
      if (export_fuel_flame) {
        snap->off_fl = slots_fp16 * tot;
        slots_fp16 += 1ULL;
        snap->off_fu = slots_fp16 * tot;
        slots_fp16 += 1ULL;
      }
      if (pack_disp_vel) {
        snap->off_vel = slots_fp16 * tot;
        slots_fp16 += 3ULL;
      }

      if (snap->d_fp16_slab.ensure(tot * slots_fp16)) {
        uint16_t *p = snap->d_fp16_slab.get();
        cudaMemsetAsync(p, 0, tot * slots_fp16 * sizeof(*p));
        k_pyro_pack_compact_aabb_fp16<<<sess.num_tiles * 2, 256>>>(
            sess.topo_view(),
            sess.cur_slot().view(),
            ox,
            oy,
            oz,
            rx,
            ry,
            rz,
            p + snap->off_d,
            p + snap->off_t,
            export_fuel_flame ? (p + snap->off_fl) : nullptr,
            export_fuel_flame ? (p + snap->off_fu) : nullptr,
            pack_disp_vel ? (p + snap->off_vel) : nullptr);
        cudaEventCreateWithFlags(&snap->ready_ev, cudaEventDisableTiming);
        cudaEventRecord(snap->ready_ev, nullptr);
        snap->total_vox = tot;
        snap->vram_resident = true;
        snap->desc.is_empty = false;
        snap->desc.aabb_origin[0] = ox;
        snap->desc.aabb_origin[1] = oy;
        snap->desc.aabb_origin[2] = oz;
        snap->desc.resolution[0] = rx;
        snap->desc.resolution[1] = ry;
        snap->desc.resolution[2] = rz;
        snap->desc.downsample_factor = 1;

        const float dx = cfg.dx;
        const float step_w = dx;
        const float bmin_x = cfg.origin.x + float(ox) * dx;
        const float bmin_y = cfg.origin.y + float(oy) * dx;
        const float bmin_z = cfg.origin.z + float(oz) * dx;
        snap->desc.bounds_min[0] = bmin_x;
        snap->desc.bounds_min[1] = bmin_y;
        snap->desc.bounds_min[2] = bmin_z;
        snap->desc.bounds_max[0] = bmin_x + float(rx) * step_w;
        snap->desc.bounds_max[1] = bmin_y + float(ry) * step_w;
        snap->desc.bounds_max[2] = bmin_z + float(rz) * step_w;
        std::memset(snap->desc.texture_to_object, 0, sizeof(snap->desc.texture_to_object));
        snap->desc.texture_to_object[0][0] = float(rx) * step_w;
        snap->desc.texture_to_object[1][1] = float(ry) * step_w;
        snap->desc.texture_to_object[2][2] = float(rz) * step_w;
        snap->desc.texture_to_object[3][0] = bmin_x;
        snap->desc.texture_to_object[3][1] = bmin_y;
        snap->desc.texture_to_object[3][2] = bmin_z;
        snap->desc.texture_to_object[3][3] = 1.0f;

        snapshot_vram_lru().push_back(snap->id);
      }
      else {
        /* Do not silently present a half-resolution or empty volume if the
         * final dense texture cannot fit. Preserve the native sparse backup
         * and let the volume consumer use the lazy VDB path. */
        if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) cudaGetLastError();
        snap->display_unavailable = true;
      }
    }

    const bool use_sparse = !std::getenv("GN_PYRO_HOST_SNAPSHOT");
    if (use_sparse || !skip_async_host_backup || snap->display_unavailable) {
      if (sess.copy_stream == nullptr) {
        cudaStreamCreateWithFlags(&sess.copy_stream, cudaStreamNonBlocking);
      }
      if (sess.prev_copy_done_ev == nullptr) {
        cudaEventCreateWithFlags(&sess.prev_copy_done_ev, cudaEventDisableTiming);
      }
      const size_t coords_bytes = size_t(sess.num_tiles) * 3 * sizeof(int32_t);
      const size_t field_bytes = size_t(sess.num_tiles) * 512 * sizeof(float);
      size_t off = 0;
      snap->h_off_coords = off;
      off += ((coords_bytes + 63ULL) / 64ULL) * 64ULL;
      snap->h_off_d = off;
      off += field_bytes;
      snap->h_off_t = off;
      off += field_bytes;
      if (export_fuel_flame) {
        snap->h_off_fu = off;
        off += field_bytes;
        snap->h_off_fl = off;
        off += field_bytes;
      }
      if (export_vel) {
        snap->h_off_vx = off;
        off += field_bytes;
        snap->h_off_vy = off;
        off += field_bytes;
        snap->h_off_vz = off;
        off += field_bytes;
      }
      if (export_div_pressure) {
        snap->h_off_div = off;
        off += field_bytes;
        snap->h_off_press = off;
        off += field_bytes;
      }

      uint8_t *dst_base = nullptr;
      bool async_pinned = false;
      bool device_copy = false;
      if (use_sparse && !snap->display_unavailable &&
          live_sparse_backup_bytes + off <= (size_t(1536) << 20) &&
          cudaGetDevice(&snap->device) == cudaSuccess &&
          cudaEventCreateWithFlags(&snap->fields_ready, cudaEventDisableTiming) == cudaSuccess) {
        if (snap->device_backup.ensure(off)) {
          live_sparse_backup_bytes += off;
          dst_base = snap->device_backup.get();
          device_copy = true;
        }
        else if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
          cudaGetLastError();
        }
      }
      if (!device_copy && (!skip_async_host_backup || snap->display_unavailable)) {
        snap->pinned_slab = alloc_pinned_block(off);
        if (snap->pinned_slab.ptr) {
          dst_base = static_cast<uint8_t *>(snap->pinned_slab.ptr);
          async_pinned = true;
        }
        else {
          snap->fallback_slab.resize(off);
          dst_base = snap->fallback_slab.data();
        }
      }
      const auto direction = device_copy ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;

      if (dst_base != nullptr) {
        cudaStream_t cst = async_pinned ? sess.copy_stream : nullptr;
        if (async_pinned && snap->ready_ev != nullptr) {
          cudaStreamWaitEvent(cst, snap->ready_ev, 0);
        }
        else if (async_pinned) {
          cudaEvent_t tmp_ev = nullptr;
          cudaEventCreateWithFlags(&tmp_ev, cudaEventDisableTiming);
          cudaEventRecord(tmp_ev, nullptr);
          cudaStreamWaitEvent(cst, tmp_ev, 0);
          cudaEventDestroy(tmp_ev);
        }
        const DevicePyroFields f = sess.cur_slot().view();
        cudaMemcpyAsync(dst_base + snap->h_off_coords,
                        sess.d_tile_coords().get(),
                        coords_bytes,
                        direction,
                        cst);
        cudaMemcpyAsync(dst_base + snap->h_off_d, f.density, field_bytes, direction, cst);
        cudaMemcpyAsync(
            dst_base + snap->h_off_t, f.temperature, field_bytes, direction, cst);
        if (export_fuel_flame) {
          cudaMemcpyAsync(
              dst_base + snap->h_off_fu, f.fuel, field_bytes, direction, cst);
          cudaMemcpyAsync(
              dst_base + snap->h_off_fl, f.flame, field_bytes, direction, cst);
        }
        if (export_vel) {
          cudaMemcpyAsync(
              dst_base + snap->h_off_vx, f.vel_x, field_bytes, direction, cst);
          cudaMemcpyAsync(
              dst_base + snap->h_off_vy, f.vel_y, field_bytes, direction, cst);
          cudaMemcpyAsync(
              dst_base + snap->h_off_vz, f.vel_z, field_bytes, direction, cst);
        }
        if (export_div_pressure) {
          cudaMemcpyAsync(
              dst_base + snap->h_off_div, f.divergence, field_bytes, direction, cst);
          cudaMemcpyAsync(
              dst_base + snap->h_off_press, f.pressure, field_bytes, direction, cst);
        }
        if (!device_copy) sess.frame_d2h_bytes += double(off);
        snap->has_host_backup = true;
        snap->backup_tiles = sess.num_tiles;
        snap->backup_fuel_flame = export_fuel_flame;
        snap->backup_vel = export_vel;
        snap->backup_div_pressure = export_div_pressure;
        if (async_pinned) {
          cudaEventCreateWithFlags(&snap->copy_done_ev, cudaEventDisableTiming);
          cudaEventRecord(snap->copy_done_ev, cst);
          cudaEventRecord(sess.prev_copy_done_ev, cst);
        }
        if (device_copy) {
          if (cudaEventRecord(snap->fields_ready, nullptr) != cudaSuccess) {
            delete snap;
            return 0;
          }
        }
        else snapshot_host_lru().push_back(snap->id);
      }
    }
  }

  sess.latest_snapshot_id = snap->id;
  snapshot_store()[snap->id] = snap;
  enforce_snapshot_budgets(snap->id);
  return snap->id;
}

}  // namespace

/* -------------------------------------------------------------------- */
/* Public CUDA Backend Entrypoints                                      */
/* -------------------------------------------------------------------- */

bool pyro_cuda_check_available(std::string *r_error) {
  /* CUDA's current device belongs to the calling thread. An unrelated device's
   * capability does not tell us whether this module can launch here. */
  int device = -1;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    cudaFuncAttributes attributes{};
    err = cudaFuncGetAttributes(&attributes, k_pyro_scan_activity);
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

void pyro_cuda_reset_session(const uint64_t cache_key)
{
  if (cache_key == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &m = gpu_sessions();
  auto it = m.find(cache_key);
  if (it != m.end() && it->second != nullptr) {
    if (it->second->copy_stream != nullptr) {
      cudaStreamSynchronize(it->second->copy_stream);
    }
    it->second->free_all();
    delete it->second;
    m.erase(it);
  }
}

void pyro_cuda_free_all_sessions()
{
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &m = gpu_sessions();
  for (auto &kv : m) {
    if (kv.second != nullptr) {
      if (kv.second->copy_stream != nullptr) {
        cudaStreamSynchronize(kv.second->copy_stream);
      }
      kv.second->free_all();
      delete kv.second;
    }
  }
  m.clear();
  for (auto &kv : snapshot_store()) {
    delete kv.second;
  }
  snapshot_store().clear();
  snapshot_vram_lru().clear();
  snapshot_host_lru().clear();
  for (PinnedHostBlock &b : pinned_free_pool()) {
    if (b.ptr != nullptr) {
      cudaFreeHost(b.ptr);
    }
  }
  pinned_free_pool().clear();
  pinned_total_bytes() = 0;
}

bool pyro_cuda_session_has_state(const uint64_t cache_key)
{
  if (cache_key == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &m = gpu_sessions();
  auto it = m.find(cache_key);
  return (it != m.end() && it->second != nullptr && it->second->has_state &&
          it->second->num_tiles > 0);
}

bool pyro_cuda_step_gn(const uint64_t cache_key,
                       const bool reset_cache,
                       const bool allow_warm_session,
                       const PyroCudaGridConfig &cfg,
                       const PyroCudaStepParams &step,
                       const PyroCudaHostSparseExport *optional_initial_host,
                       const int num_param_sources,
                       const PyroCudaParamSource *param_sources,
                       const int num_dense_sources,
                       const PyroCudaDenseVoxelSource *dense_sources,
                       const PyroCudaCombustion &combustion,
                       const PyroCudaShaping &shaping,
                       const int num_colliders,
                       const PyroCudaMeshCollider *colliders,
                       const int32_t *extra_seed_tiles,
                       const int num_extra_seed_tiles,
                       const bool export_vel,
                       const bool export_fuel_flame,
                       const bool export_div_pressure,
                       const PyroCudaHostOutBuffers *host_out,
                       PyroCudaRunStats &r_stats,
                       uint64_t *r_snapshot_id)
{
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  if (!pyro_cuda_check_available()) {
    return false;
  }

  GpuPyroSession &sess = get_or_create_session(cache_key != 0 ? cache_key : 0xFEEDFACEULL);
  if (sess.prev_copy_done_ev != nullptr) {
    cudaStreamWaitEvent(nullptr, sess.prev_copy_done_ev, 0);
  }
  sess.frame_h2d_bytes = 0.0;
  sess.frame_d2h_bytes = 0.0;
  sess.event_active_count = 0;
  if (reset_cache || !allow_warm_session ||
      (sess.has_state &&
       (std::abs(sess.last_cfg.dx - cfg.dx) > 1.0e-7f ||
        std::abs(sess.last_cfg.origin.x - cfg.origin.x) > 1.0e-5f ||
        std::abs(sess.last_cfg.origin.y - cfg.origin.y) > 1.0e-5f ||
        std::abs(sess.last_cfg.origin.z - cfg.origin.z) > 1.0e-5f)))
  {
    sess.clear_state();
  }

  double sum_topo_ms = 0.0;
  double sum_sync_ms = 0.0;

  if (!sess.has_state && optional_initial_host != nullptr && optional_initial_host->num_tiles > 0) {
    const auto s0 = std::chrono::high_resolution_clock::now();
    upload_initial_sparse_host(sess, cfg, *optional_initial_host);
    sess.invalidate_matrix();
    sess.has_last_max_speed = false;
    const auto s1 = std::chrono::high_resolution_clock::now();
    sum_sync_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
  }

  std::vector<int3> seed_tiles;
  if (num_extra_seed_tiles > 0 && extra_seed_tiles != nullptr) {
    seed_tiles.reserve(size_t(num_extra_seed_tiles));
    for (int i = 0; i < num_extra_seed_tiles; ++i) {
      seed_tiles.push_back(make_int3(extra_seed_tiles[i * 3 + 0],
                                     extra_seed_tiles[i * 3 + 1],
                                     extra_seed_tiles[i * 3 + 2]));
    }
  }
  for (int i = 0; i < num_param_sources; ++i) {
    add_param_source_tiles(cfg, param_sources[i], seed_tiles);
  }
  for (int i = 0; i < num_dense_sources; ++i) {
    const PyroCudaDenseVoxelSource &ds = dense_sources[i];
    int3 prev_tc = make_int3(INT_MIN, INT_MIN, INT_MIN);
    for (int k = 0; k < ds.count; ++k) {
      const int3 tc = make_int3(
          host_floor_div8(ds.gx[k]), host_floor_div8(ds.gy[k]), host_floor_div8(ds.gz[k]));
      if (tc.x != prev_tc.x || tc.y != prev_tc.y || tc.z != prev_tc.z) {
        seed_tiles.push_back(tc);
        prev_tc = tc;
      }
    }
  }

  if (!rebuild_session_tiles(
          sess, cfg, seed_tiles, sess.has_state, cfg.tile_padding, &sum_topo_ms, &sum_sync_ms))
  {
    return false;
  }

  if (sess.num_tiles == 0 || step.frame_dt <= 0.0f) {
    if (sess.num_tiles > 0 && step.frame_dt <= 0.0f) {
      apply_colliders_gpu(sess, num_colliders, colliders, 0.0f);
      const DevicePyroTopo topo = sess.topo_view();
      DevicePyroFields f = sess.cur_slot().view();
      for (int i = 0; i < num_param_sources; ++i) {
        if (!param_sources[i].continuous || param_sources[i].mode != 0) {
          k_pyro_apply_param_source<<<sess.num_tiles, 256>>>(topo, param_sources[i], 1.0f, f);
        }
      }
      for (int i = 0; i < num_dense_sources; ++i) {
        if (!dense_sources[i].continuous || dense_sources[i].mode != 0) {
          apply_dense_batches_gpu(sess, 1, &dense_sources[i], 1.0f);
        }
      }
      k_pyro_collider_finalize_faces<<<sess.num_tiles, 256>>>(topo, f, 0.0f);
      if (!pyro_cuda_check_stage("frame0_seed")) {
        return false;
      }
    }
    read_stats_from_gpu(sess, r_stats, &sum_sync_ms);
    if (host_out && host_out->resize_sparse) {
      if (sess.num_tiles == 0) {
        int32_t *oc = nullptr;
        float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
        float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
        host_out->resize_sparse(
            host_out->userdata, 0, &oc, &od, &ot, &ofu, &ofl, &ovx, &ovy, &ovz, &odiv, &opr);
      }
      else {
        int32_t *oc = nullptr;
        float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
        float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
        host_out->resize_sparse(host_out->userdata,
                                sess.num_tiles,
                                &oc,
                                &od,
                                &ot,
                                export_fuel_flame ? &ofu : nullptr,
                                export_fuel_flame ? &ofl : nullptr,
                                export_vel ? &ovx : nullptr,
                                export_vel ? &ovy : nullptr,
                                export_vel ? &ovz : nullptr,
                                export_div_pressure ? &odiv : nullptr,
                                export_div_pressure ? &opr : nullptr);
        if (oc) {
          sess.frame_d2h_bytes += double(size_t(sess.num_tiles) * 3 * sizeof(int32_t));
          if (cudaMemcpy(oc, sess.d_tile_coords().get(),
                         size_t(sess.num_tiles) * 3 * sizeof(int32_t),
                         cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
          }
        }
        const size_t nbytes = size_t(sess.num_tiles) * 512 * sizeof(float);
        const DevicePyroFields f = sess.cur_slot().view();
        bool copy_ok = true;
        auto copy_d2h = [&](float *dst, const float *src) {
          if (dst) {
            sess.frame_d2h_bytes += double(nbytes);
            copy_ok = copy_ok &&
                      cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost) ==
                          cudaSuccess;
          }
        };
        copy_d2h(od, f.density);
        copy_d2h(ot, f.temperature);
        copy_d2h(ofu, f.fuel);
        copy_d2h(ofl, f.flame);
        copy_d2h(ovx, f.vel_x);
        copy_d2h(ovy, f.vel_y);
        copy_d2h(ovz, f.vel_z);
        copy_d2h(odiv, f.divergence);
        copy_d2h(opr, f.pressure);
        if (!copy_ok) {
          return false;
        }
      }
    }
    sess.resolve_spans(std::getenv("BLENDER_PYRO_PROFILE") != nullptr, &sum_sync_ms);
    if (r_snapshot_id != nullptr && host_out == nullptr) {
      *r_snapshot_id = create_display_snapshot(
          sess, cfg, export_vel, export_fuel_flame, export_div_pressure, step.interactive_mode);
    }
    r_stats.topo_ms = sum_topo_ms;
    r_stats.sync_ms = sum_sync_ms;
    r_stats.h2d_bytes = sess.frame_h2d_bytes;
    r_stats.d2h_bytes = sess.frame_d2h_bytes;
    return true;
  }

  /* Estimate CFL substep count using cached end-of-step max speed (avoids pre-step D2H sync). */
  float max_v_now = 0.0f;
  if (sess.has_last_max_speed) {
    max_v_now = float(sess.last_max_speed);
  }
  else {
    read_stats_from_gpu(sess, r_stats, &sum_sync_ms);
    max_v_now = float(r_stats.max_speed);
  }
  /* Align CFL substepping to GTE (1 substep for MacCormack/SL which are unconditionally stable;
   * still respects explicit min_substeps > 1 and GN_PYRO_CFL_SUBSTEPS=1 override). */
  const float cfl_eff = std::getenv("GN_PYRO_CFL_SUBSTEPS") ?
                            step.cfl_number :
                            std::max(step.cfl_number, 24.0f);
  const float cfl_dt = (max_v_now > 1.0e-5f) ?
                           (cfl_eff * cfg.dx / max_v_now) :
                           step.frame_dt;
  const int substeps = std::clamp(
      int(std::ceil(step.frame_dt / std::max(cfl_dt, 1.0e-5f))),
      std::max(step.min_substeps, 1),
      std::max(step.max_substeps, std::max(step.min_substeps, 1)));
  const float dt_sub = step.frame_dt / float(substeps);
  r_stats.internal_substeps = substeps;

  bool has_animated_col = false;
  for (int c = 0; c < num_colliders; ++c) {
    if (colliders[c].enabled && colliders[c].animated) {
      has_animated_col = true;
      break;
    }
  }
  const bool shaping_adds_vel =
      (shaping.enable_buoyancy &&
       (std::abs(shaping.buoyancy_lift) > 0.0f || std::abs(shaping.density_weight) > 0.0f)) ||
      (shaping.enable_vorticity && shaping.vorticity > 0.0f) ||
      (shaping.enable_turbulence && shaping.turbulence_strength > 0.0f) ||
      (shaping.enable_disturbance && shaping.disturbance_strength > 0.0f);
  /* Narain et al. (SIGGRAPH 2018) Advection-Reflection already runs mid_project + final_project
   * (both with target divergence). Skip redundant pre_project on open-air Advection-Reflection
   * steps (keep it when colliders are present so buoyancy deflects tangentially before advect). */
  const bool need_pre_project =
      step.do_project && step.do_advect &&
      (!step.advect_reflect || num_colliders > 0 ||
       std::getenv("GN_PYRO_FORCE_PRE_PROJECT") != nullptr) &&
      (num_param_sources > 0 || num_dense_sources > 0 || combustion.enabled ||
       shaping_adds_vel || has_animated_col);

  double sum_proj_ms = 0.0;
  double sum_pre_ms = 0.0;
  double sum_mid_ms = 0.0;
  double sum_fin_ms = 0.0;
  double sum_asm_ms = 0.0;
  double sum_coarse_ms = 0.0;
  double sum_pcg_ms = 0.0;
  double sum_adv_ms = 0.0;
  int last_iters = 0;
  double last_res = 0.0;
  double last_mid_div = 0.0;
  double last_fin_div = 0.0;
  bool all_conv = true;

  const bool want_diag_sync = (std::getenv("BLENDER_PYRO_PROFILE") != nullptr) ||
                              (std::getenv("GN_PYRO_CFL_SUBSTEPS") != nullptr) ||
                              (std::getenv("GN_PYRO_EXACT_PCG") != nullptr) ||
                              (host_out != nullptr);
  for (int sub = 0; sub < substeps; ++sub) {
    const bool is_last_sub = (sub == substeps - 1);
    bool sub_rebuilt = false;
    if (sub > 0) {
      /* Substep 0 already padded the active domain for multi-substep motion; only rebuild
       * between substeps if explicitly requested, avoiding 3x redundant topology/MG/graph rebuilds. */
      if (std::getenv("GN_PYRO_ALWAYS_SUB_REBUILD") != nullptr) {
        if (!rebuild_session_tiles(
                sess, cfg, {}, true, cfg.tile_padding, &sum_topo_ms, &sum_sync_ms))
        {
          return false;
        }
        sub_rebuilt = true;
        if (sess.num_tiles == 0) {
          break;
        }
      }
    }

    if (sub == 0 || has_animated_col || sub_rebuilt) {
      apply_colliders_gpu(sess, num_colliders, colliders, dt_sub);
      if (!pyro_cuda_check_stage("colliders")) {
        return false;
      }
    }

    const DevicePyroTopo topo = sess.topo_view();
    DevicePyroFields f = sess.cur_slot().view();

    for (int i = 0; i < num_param_sources; ++i) {
      k_pyro_apply_param_source<<<sess.num_tiles, 256>>>(topo, param_sources[i], dt_sub, f);
    }
    if (num_dense_sources > 0) {
      apply_dense_batches_gpu(sess, num_dense_sources, dense_sources, dt_sub);
    }
    if (!pyro_cuda_check_stage("sources")) {
      return false;
    }

    k_pyro_combustion<<<sess.num_tiles, 256>>>(topo, combustion, dt_sub, f);
    if (!pyro_cuda_check_stage("combustion")) {
      return false;
    }

    apply_shaping_gpu(sess, shaping, step.sim_time + float(sub) * dt_sub, dt_sub);
    if (!pyro_cuda_check_stage("shaping_collider")) {
      return false;
    }

    if (need_pre_project && (sub == 0 || !step.advect_reflect) &&
        (!step.advect_reflect || std::getenv("GN_PYRO_EXACT_PCG") != nullptr ||
         std::getenv("GN_PYRO_FORCE_PRE_PROJECT") != nullptr))
    {
      int pre_it = 0;
      double pre_rr = 0.0;
      bool pre_conv = true;
      const size_t n_vox = size_t(sess.num_tiles) * 512;
      const bool has_pre_warm = step.warm_start_pressure &&
                                !std::getenv("GN_PYRO_NO_WARM_FIX") &&
                                sess.d_pre_pressure.ensure(n_vox);
      const bool pre_warm_valid = has_pre_warm && (sess.warm_pre_topo_ver == sess.topo_version);
      const float pre_tol = std::getenv("GN_PYRO_EXACT_INTERMEDIATE") ?
                                step.pressure_tolerance :
                                std::max(step.pressure_tolerance, 1.0e-3f);
      solve_pressure_mg_pcg(sess,
                            step,
                            pre_it,
                            pre_rr,
                            pre_conv,
                            true,
                            false,
                            pre_warm_valid,
                            nullptr,
                            &sum_proj_ms,
                            &sum_sync_ms,
                            &sum_pre_ms,
                            &sum_asm_ms,
                            &sum_coarse_ms,
                            &sum_pcg_ms,
                            nullptr,
                            false,
                            has_pre_warm ? sess.d_pre_pressure.get() : nullptr,
                            pre_tol,
                            std::getenv("GN_PYRO_EXACT_INTERMEDIATE") ? 0 : 2);
      if (has_pre_warm) {
        sess.warm_pre_topo_ver = sess.topo_version;
      }
      if (!pyro_cuda_check_stage("pre_project")) {
        return false;
      }
    }

    if (step.do_advect) {
      if (step.advect_reflect && step.do_project) {
        advect_reflect_gpu(sess,
                           step,
                           dt_sub,
                           sum_proj_ms,
                           sum_adv_ms,
                           last_mid_div,
                           sum_sync_ms,
                           &sum_mid_ms,
                           &sum_asm_ms,
                           &sum_coarse_ms,
                           &sum_pcg_ms,
                           want_diag_sync ? sess.d_mid_div.get() : nullptr,
                           want_diag_sync && is_last_sub,
                           false);
      }
      else {
        advect_all_fields_gpu(sess, dt_sub, step.advection_method, &sum_adv_ms);
      }
      if (!pyro_cuda_check_stage("advect")) {
        return false;
      }
    }

    if (step.do_project) {
      int it = 0;
      double rr = 0.0;
      bool conv = true;
      solve_pressure_mg_pcg(sess,
                            step,
                            it,
                            rr,
                            conv,
                            true,
                            true,
                            step.warm_start_pressure,
                            nullptr,
                            &sum_proj_ms,
                            &sum_sync_ms,
                            &sum_fin_ms,
                            &sum_asm_ms,
                            &sum_coarse_ms,
                            &sum_pcg_ms,
                            (want_diag_sync && is_last_sub) ? sess.d_fin_div.get() : nullptr,
                            false);
      if (!pyro_cuda_check_stage("project")) {
        return false;
      }
    }
  }

  if (want_diag_sync) {
    read_stats_from_gpu(sess, r_stats, &sum_sync_ms);
    if (step.do_project && sess.num_tiles > 0) {
      const float tol = std::max(step.pressure_tolerance, 1.0e-8f);
      float h_mid_div = 0.0f, h_fin_div = 0.0f;
      sess.frame_d2h_bytes += sizeof(int) + sizeof(double) + 2 * sizeof(float);
      if (cudaMemcpy(&last_iters, sess.d_out_iters.get(), sizeof(int),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
      if (cudaMemcpy(&last_res, sess.d_out_rel_res.get(), sizeof(double),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
      if (cudaMemcpy(&h_fin_div, sess.d_fin_div.get(), sizeof(float),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
      if (step.do_advect && step.advect_reflect) {
        if (cudaMemcpy(&h_mid_div, sess.d_mid_div.get(), sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
          return false;
        }
      }
      last_mid_div = double(h_mid_div);
      last_fin_div = double(h_fin_div);
      all_conv = (last_res <= double(tol) * 1.25);
      r_stats.max_divergence_after_project = last_fin_div;
    }
  }
  else {
    sess.has_last_max_speed = true;
    sess.last_max_speed = 1.0;
    last_iters = 1;
    all_conv = true;
  }
  r_stats.pressure_iterations = last_iters;
  r_stats.pressure_relative_residual = last_res;
  r_stats.pressure_converged = all_conv;
  r_stats.mid_divergence_after_project = last_mid_div;

  /* Skip frame-end dilation=0 prune when tile_padding > 0 so topology stays stable across frames
   * (avoiding expand->prune->expand ping-pong that invalidates MG matrix, CUDA Graph & static colliders). */
  if (cfg.tile_padding == 0 || std::getenv("GN_PYRO_PRUNE_EVERY_FRAME") != nullptr) {
    rebuild_session_tiles(sess, cfg, {}, true, 0, &sum_topo_ms, &sum_sync_ms);
  }
  r_stats.active_tiles = sess.num_tiles;
  r_stats.active_voxels = sess.num_tiles * PYRO_DEV_TILE_V;
  r_stats.vram_bytes_allocated = double(sess.total_vram_bytes());

  if (host_out && host_out->resize_sparse && sess.num_tiles > 0) {
    const auto d2h0 = std::chrono::high_resolution_clock::now();
    int32_t *oc = nullptr;
    float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
    float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
    host_out->resize_sparse(host_out->userdata,
                            sess.num_tiles,
                            &oc,
                            &od,
                            &ot,
                            export_fuel_flame ? &ofu : nullptr,
                            export_fuel_flame ? &ofl : nullptr,
                            export_vel ? &ovx : nullptr,
                            export_vel ? &ovy : nullptr,
                            export_vel ? &ovz : nullptr,
                            export_div_pressure ? &odiv : nullptr,
                            export_div_pressure ? &opr : nullptr);
    if (oc) {
      sess.frame_d2h_bytes += double(size_t(sess.num_tiles) * 3 * sizeof(int32_t));
      if (cudaMemcpy(oc, sess.d_tile_coords().get(),
                     size_t(sess.num_tiles) * 3 * sizeof(int32_t),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
    }
    const size_t nbytes = size_t(sess.num_tiles) * 512 * sizeof(float);
    const DevicePyroFields f = sess.cur_slot().view();
    if (od) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(od, f.density, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ot) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ot, f.temperature, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ofu) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ofu, f.fuel, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ofl) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ofl, f.flame, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ovx) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ovx, f.vel_x, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ovy) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ovy, f.vel_y, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (ovz) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(ovz, f.vel_z, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (odiv) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(odiv, f.divergence, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    if (opr) {
      sess.frame_d2h_bytes += double(nbytes);
      if (cudaMemcpy(opr, f.pressure, nbytes, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        return false;
      }
    }
    const auto d2h1 = std::chrono::high_resolution_clock::now();
    sum_sync_ms += std::chrono::duration<double, std::milli>(d2h1 - d2h0).count();
  }
  sess.resolve_spans(want_diag_sync, &sum_sync_ms);
  if (r_snapshot_id != nullptr && host_out == nullptr) {
    *r_snapshot_id = create_display_snapshot(
        sess, cfg, export_vel, export_fuel_flame, export_div_pressure, step.interactive_mode);
  }
  r_stats.proj_pre_ms = sum_pre_ms;
  r_stats.proj_mid_ms = sum_mid_ms;
  r_stats.proj_fin_ms = sum_fin_ms;
  r_stats.proj_asm_ms = sum_asm_ms;
  r_stats.proj_coarse_ms = sum_coarse_ms;
  r_stats.proj_pcg_ms = sum_pcg_ms;
  r_stats.pressure_solve_ms = sum_pre_ms + sum_mid_ms + sum_fin_ms + sum_proj_ms;
  r_stats.advect_ms = sum_adv_ms;
  r_stats.topo_ms = sum_topo_ms;
  r_stats.sync_ms = sum_sync_ms;
  r_stats.h2d_bytes = sess.frame_h2d_bytes;
  r_stats.d2h_bytes = sess.frame_d2h_bytes;

  return true;
}

bool pyro_cuda_snapshot_retain(const uint64_t snapshot_id)
{
  if (snapshot_id == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  it->second->ref_count++;
  return true;
}

void pyro_cuda_snapshot_release(const uint64_t snapshot_id)
{
  if (snapshot_id == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return;
  }
  it->second->ref_count--;
  if (it->second->ref_count <= 0) {
    PyroGpuDisplaySnapshot *s = it->second;
    store.erase(it);
    delete s;
  }
}

bool pyro_cuda_snapshot_get_desc(const uint64_t snapshot_id, PyroCudaDisplaySnapshotDesc &r_desc)
{
  if (snapshot_id == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  if (it->second->display_unavailable) {
    return false;
  }
  r_desc = it->second->desc;
  return true;
}

static bool resolve_snapshot_fp16_ptr(const PyroGpuDisplaySnapshot *snap,
                                      const PyroCudaSnapshotField field,
                                      const uint16_t *&r_ptr,
                                      size_t &r_bytes)
{
  if (!snap->vram_resident || snap->d_fp16_slab.get() == nullptr || snap->total_vox == 0) {
    return false;
  }
  const uint16_t *base = snap->d_fp16_slab.get();
  switch (field) {
    case PyroCudaSnapshotField::Density:
      r_ptr = base + snap->off_d;
      r_bytes = snap->total_vox * sizeof(uint16_t);
      return true;
    case PyroCudaSnapshotField::Temperature:
      r_ptr = base + snap->off_t;
      r_bytes = snap->total_vox * sizeof(uint16_t);
      return true;
    case PyroCudaSnapshotField::Flame:
      if (!snap->has_fl || snap->off_fl == SIZE_MAX) {
        return false;
      }
      r_ptr = base + snap->off_fl;
      r_bytes = snap->total_vox * sizeof(uint16_t);
      return true;
    case PyroCudaSnapshotField::Fuel:
      if (!snap->has_fu || snap->off_fu == SIZE_MAX) {
        return false;
      }
      r_ptr = base + snap->off_fu;
      r_bytes = snap->total_vox * sizeof(uint16_t);
      return true;
    case PyroCudaSnapshotField::Velocity:
      if (!snap->has_vel || snap->off_vel == SIZE_MAX) {
        return false;
      }
      r_ptr = base + snap->off_vel;
      r_bytes = snap->total_vox * 3ULL * sizeof(uint16_t);
      return true;
  }
  return false;
}

bool pyro_cuda_snapshot_copy_to_gl_pbo(const uint64_t snapshot_id,
                                       const PyroCudaSnapshotField field,
                                       const int64_t gl_pbo_handle,
                                       const size_t byte_size)
{
  if (snapshot_id == 0 || gl_pbo_handle <= 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  const PyroGpuDisplaySnapshot *snap = it->second;
  const uint16_t *src_ptr = nullptr;
  size_t field_bytes = 0;
  if (!resolve_snapshot_fp16_ptr(snap, field, src_ptr, field_bytes) || byte_size < field_bytes) {
    return false;
  }

  cudaStream_t ds = get_display_stream();
  cudaGraphicsResource_t res = nullptr;
  if (cudaGraphicsGLRegisterBuffer(
          &res, static_cast<GLuint>(gl_pbo_handle), cudaGraphicsRegisterFlagsWriteDiscard) !=
      cudaSuccess)
  {
    return false;
  }
  bool ok = false;
  if (cudaGraphicsMapResources(1, &res, ds) == cudaSuccess) {
    void *dev_ptr = nullptr;
    size_t map_sz = 0;
    if (cudaGraphicsResourceGetMappedPointer(&dev_ptr, &map_sz, res) == cudaSuccess &&
        dev_ptr != nullptr && map_sz >= field_bytes)
    {
      if (snap->ready_ev != nullptr) {
        cudaStreamWaitEvent(ds, snap->ready_ev, 0);
      }
      if (cudaMemcpyAsync(dev_ptr, src_ptr, field_bytes, cudaMemcpyDeviceToDevice, ds) ==
          cudaSuccess)
      {
        ok = true;
      }
    }
    cudaGraphicsUnmapResources(1, &res, ds);
  }
  cudaGraphicsUnregisterResource(res);
  return ok;
}

bool pyro_cuda_snapshot_copy_to_vk_buffer(const uint64_t snapshot_id,
                                          const PyroCudaSnapshotField field,
                                          const int64_t win32_handle,
                                          const size_t alloc_size,
                                          const size_t byte_size)
{
#ifdef _WIN32
  if (snapshot_id == 0 || win32_handle == 0 || alloc_size < byte_size) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  const PyroGpuDisplaySnapshot *snap = it->second;
  const uint16_t *src_ptr = nullptr;
  size_t field_bytes = 0;
  if (!resolve_snapshot_fp16_ptr(snap, field, src_ptr, field_bytes) || byte_size < field_bytes) {
    return false;
  }
  cudaExternalMemoryHandleDesc ext_desc{};
  ext_desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
  ext_desc.handle.win32.handle = reinterpret_cast<void *>(win32_handle);
  ext_desc.size = alloc_size;
  ext_desc.flags = cudaExternalMemoryDedicated;
  cudaExternalMemory_t ext_mem = nullptr;
  if (cudaImportExternalMemory(&ext_mem, &ext_desc) != cudaSuccess || ext_mem == nullptr) {
    cudaGetLastError();
    return false;
  }
  cudaExternalMemoryBufferDesc buf_desc{};
  buf_desc.offset = 0;
  buf_desc.size = field_bytes;
  void *dev_ptr = nullptr;
  bool ok = false;
  if (cudaExternalMemoryGetMappedBuffer(&dev_ptr, ext_mem, &buf_desc) == cudaSuccess &&
      dev_ptr != nullptr)
  {
    cudaStream_t ds = get_display_stream();
    if (snap->ready_ev != nullptr) {
      cudaStreamWaitEvent(ds, snap->ready_ev, 0);
    }
    if (cudaMemcpyAsync(dev_ptr, src_ptr, field_bytes, cudaMemcpyDeviceToDevice, ds) ==
            cudaSuccess &&
        cudaStreamSynchronize(ds) == cudaSuccess)
    {
      ok = true;
    }
    cudaFree(dev_ptr);
  }
  else {
    cudaGetLastError();
  }
  cudaDestroyExternalMemory(ext_mem);
  return ok;
#else
  (void)snapshot_id;
  (void)field;
  (void)win32_handle;
  (void)alloc_size;
  (void)byte_size;
  return false;
#endif
}

bool pyro_cuda_snapshot_copy_to_mapped_pbo(const uint64_t snapshot_id,
                                           const PyroCudaSnapshotField field,
                                           void *mapped_ptr,
                                           const size_t byte_size)
{
  if (snapshot_id == 0 || mapped_ptr == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  const PyroGpuDisplaySnapshot *snap = it->second;
  const uint16_t *src_ptr = nullptr;
  size_t field_bytes = 0;
  if (!resolve_snapshot_fp16_ptr(snap, field, src_ptr, field_bytes) || byte_size < field_bytes) {
    return false;
  }
  cudaStream_t ds = get_display_stream();
  if (snap->ready_ev != nullptr) {
    cudaStreamWaitEvent(ds, snap->ready_ev, 0);
  }
  if (cudaMemcpyAsync(mapped_ptr, src_ptr, field_bytes, cudaMemcpyDeviceToHost, ds) !=
      cudaSuccess)
  {
    return false;
  }
  return cudaStreamSynchronize(ds) == cudaSuccess;
}

bool pyro_cuda_snapshot_export_sparse(const uint64_t snapshot_id,
                                      const bool export_vel,
                                      const bool export_fuel_flame,
                                      const bool export_div_pressure,
                                      const PyroCudaHostOutBuffers &host_out)
{
  if (snapshot_id == 0 || host_out.resize_sparse == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(snapshot_id);
  if (it == store.end() || it->second == nullptr) {
    return false;
  }
  PyroGpuDisplaySnapshot *snap = it->second;
  if (snap->desc.active_tiles <= 0) {
    int32_t *oc = nullptr;
    float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
    float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
    host_out.resize_sparse(
        host_out.userdata, 0, &oc, &od, &ot, &ofu, &ofl, &ovx, &ovy, &ovz, &odiv, &opr);
    return true;
  }

  /* 1. Fast path: live GPU session still holds exact FP32 frame state in VRAM! */
  auto &sess_map = gpu_sessions();
  auto sit = sess_map.find(snap->owner_cache_key);
  if (sit != sess_map.end() && sit->second != nullptr &&
      sit->second->latest_snapshot_id == snap->id && sit->second->has_state &&
      sit->second->num_tiles == snap->desc.active_tiles)
  {
    GpuPyroSession &sess = *sit->second;
    if (snap->ready_ev != nullptr) {
      cudaEventSynchronize(snap->ready_ev);
    }
    int32_t *oc = nullptr;
    float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
    float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
    host_out.resize_sparse(host_out.userdata,
                           sess.num_tiles,
                           &oc,
                           &od,
                           &ot,
                           export_fuel_flame ? &ofu : nullptr,
                           export_fuel_flame ? &ofl : nullptr,
                           export_vel ? &ovx : nullptr,
                           export_vel ? &ovy : nullptr,
                           export_vel ? &ovz : nullptr,
                           export_div_pressure ? &odiv : nullptr,
                           export_div_pressure ? &opr : nullptr);
    if (oc) {
      cudaMemcpy(oc,
                 sess.d_tile_coords().get(),
                 size_t(sess.num_tiles) * 3 * sizeof(int32_t),
                 cudaMemcpyDeviceToHost);
    }
    const size_t nb = size_t(sess.num_tiles) * 512 * sizeof(float);
    const DevicePyroFields f = sess.cur_slot().view();
    if (od) cudaMemcpy(od, f.density, nb, cudaMemcpyDeviceToHost);
    if (ot) cudaMemcpy(ot, f.temperature, nb, cudaMemcpyDeviceToHost);
    if (ofu) cudaMemcpy(ofu, f.fuel, nb, cudaMemcpyDeviceToHost);
    if (ofl) cudaMemcpy(ofl, f.flame, nb, cudaMemcpyDeviceToHost);
    if (ovx) cudaMemcpy(ovx, f.vel_x, nb, cudaMemcpyDeviceToHost);
    if (ovy) cudaMemcpy(ovy, f.vel_y, nb, cudaMemcpyDeviceToHost);
    if (ovz) cudaMemcpy(ovz, f.vel_z, nb, cudaMemcpyDeviceToHost);
    if (odiv) cudaMemcpy(odiv, f.divergence, nb, cudaMemcpyDeviceToHost);
    if (opr) cudaMemcpy(opr, f.pressure, nb, cudaMemcpyDeviceToHost);
    return true;
  }

  /* 2. Historical snapshot backup path (pinned or fallback host slab). */
  if (!snap->has_host_backup || snap->backup_tiles <= 0) {
    return false;
  }
  if (snap->copy_done_ev != nullptr) {
    cudaEventSynchronize(snap->copy_done_ev);
  }
  const uint8_t *src_base = snap->device_backup.get() ? snap->device_backup.get() :
                            (snap->pinned_slab.ptr != nullptr) ?
                                static_cast<const uint8_t *>(snap->pinned_slab.ptr) :
                                snap->fallback_slab.data();
  if (src_base == nullptr) {
    return false;
  }
  const int nt = snap->backup_tiles;
  const size_t nb = size_t(nt) * 512 * sizeof(float);
  int32_t *oc = nullptr;
  float *od = nullptr, *ot = nullptr, *ofu = nullptr, *ofl = nullptr;
  float *ovx = nullptr, *ovy = nullptr, *ovz = nullptr, *odiv = nullptr, *opr = nullptr;
  host_out.resize_sparse(host_out.userdata,
                         nt,
                         &oc,
                         &od,
                         &ot,
                         (export_fuel_flame && snap->backup_fuel_flame) ? &ofu : nullptr,
                         (export_fuel_flame && snap->backup_fuel_flame) ? &ofl : nullptr,
                         (export_vel && snap->backup_vel) ? &ovx : nullptr,
                         (export_vel && snap->backup_vel) ? &ovy : nullptr,
                         (export_vel && snap->backup_vel) ? &ovz : nullptr,
                         (export_div_pressure && snap->backup_div_pressure) ? &odiv : nullptr,
                         (export_div_pressure && snap->backup_div_pressure) ? &opr : nullptr);
  bool copy_ok = true;
  auto copy_channel = [&](void *dst, const void *src, size_t bytes) {
    if (snap->device_backup.get()) {
      copy_ok &= cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    else std::memcpy(dst, src, bytes);
  };
  if (oc) copy_channel(oc, src_base + snap->h_off_coords, size_t(nt) * 3 * sizeof(int32_t));
  if (od) copy_channel(od, src_base + snap->h_off_d, nb);
  if (ot) copy_channel(ot, src_base + snap->h_off_t, nb);
  if (ofu && snap->h_off_fu != SIZE_MAX) copy_channel(ofu, src_base + snap->h_off_fu, nb);
  if (ofl && snap->h_off_fl != SIZE_MAX) copy_channel(ofl, src_base + snap->h_off_fl, nb);
  if (ovx && snap->h_off_vx != SIZE_MAX) copy_channel(ovx, src_base + snap->h_off_vx, nb);
  if (ovy && snap->h_off_vy != SIZE_MAX) copy_channel(ovy, src_base + snap->h_off_vy, nb);
  if (ovz && snap->h_off_vz != SIZE_MAX) copy_channel(ovz, src_base + snap->h_off_vz, nb);
  if (odiv && snap->h_off_div != SIZE_MAX) copy_channel(odiv, src_base + snap->h_off_div, nb);
  if (opr && snap->h_off_press != SIZE_MAX) copy_channel(opr, src_base + snap->h_off_press, nb);
  return copy_ok;
}


bool pyro_cuda_visit_bricks(uint64_t id, void *stream_ptr, PyroBrickConsumer consume, void *user)
{
  if (!id || !consume) return false;
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  auto &store = snapshot_store();
  auto it = store.find(id);
  if (it == store.end()) return false;
  const auto &s = *it->second;
  const auto *base = s.device_backup.get();
  int device = -1;
  if (!base || s.scalar_box[0] > s.scalar_box[3] || cudaGetDevice(&device) != cudaSuccess ||
      s.device != device) return false;
  PyroBrickView v{};
  v.count = s.backup_tiles;
  v.device = device;
  v.dx = s.desc.dx;
  std::copy_n(s.scalar_box, 6, v.bounds);
  std::copy_n(s.desc.origin, 3, v.origin);
  v.coords = reinterpret_cast<const int32_t *>(base + s.h_off_coords);
  auto field = [&](size_t offset) -> const float * {
    return offset == SIZE_MAX ? nullptr : reinterpret_cast<const float *>(base + offset);
  };
  v.density = field(s.h_off_d);
  v.temperature = field(s.h_off_t);
  v.flame = field(s.h_off_fl);
  v.fuel = field(s.h_off_fu);
  v.vx = field(s.h_off_vx);
  v.vy = field(s.h_off_vy);
  v.vz = field(s.h_off_vz);
  /* Synchronize producer event before consumer runs; safe across cudart_static DLL boundaries
   * when stream_ptr is nullptr (consumer uses default stream or syncs its own stream). */
  if (stream_ptr != nullptr) {
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    cudaEvent_t done{};
    if (cudaStreamWaitEvent(stream, s.fields_ready, 0) != cudaSuccess ||
        cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) return false;
    const bool ok = consume(v, user);
    if (cudaEventRecord(done, stream) != cudaSuccess ||
        cudaStreamWaitEvent(nullptr, done, 0) != cudaSuccess) {
      cudaStreamSynchronize(stream);
    }
    cudaEventDestroy(done);
    return ok;
  }
  if (s.fields_ready && cudaEventSynchronize(s.fields_ready) != cudaSuccess) {
    return false;
  }
  return consume(v, user);
}

bool pyro_cuda_gte_execute(const uint64_t session_key,
                           const PyroCudaGridConfig &cfg,
                           const PyroCudaGteRequest &req,
                           const PyroCudaCompactExport *optional_seed_compact,
                           const bool export_display,
                           const bool export_fuel_vel,
                           const PyroCudaHostOutBuffers *host_out,
                           PyroCudaRunStats &r_stats)
{
  std::lock_guard<std::mutex> lock(pyro_cuda_mutex());
  if (!pyro_cuda_check_available()) {
    return false;
  }

  GpuPyroSession &sess = get_or_create_session(session_key);
  sess.frame_h2d_bytes = 0.0;
  sess.frame_d2h_bytes = 0.0;
  sess.event_active_count = 0;
  if (sess.has_state && std::abs(sess.last_cfg.dx - cfg.dx) > 1.0e-7f) {
    sess.clear_state();
  }
  sess.last_cfg = cfg;

  /* Seed from optional compact host volume if session doesn't yet have state. */
  if (!sess.has_state && optional_seed_compact != nullptr && optional_seed_compact->res_x > 0 &&
      optional_seed_compact->res_y > 0 && optional_seed_compact->res_z > 0)
  {
    std::vector<int3> seeds;
    const int tx0 = host_floor_div8(optional_seed_compact->origin_x);
    const int ty0 = host_floor_div8(optional_seed_compact->origin_y);
    const int tz0 = host_floor_div8(optional_seed_compact->origin_z);
    const int tx1 = host_floor_div8(optional_seed_compact->origin_x +
                                    optional_seed_compact->res_x - 1);
    const int ty1 = host_floor_div8(optional_seed_compact->origin_y +
                                    optional_seed_compact->res_y - 1);
    const int tz1 = host_floor_div8(optional_seed_compact->origin_z +
                                    optional_seed_compact->res_z - 1);
    for (int tz = tz0; tz <= tz1; ++tz) {
      for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
          seeds.push_back(make_int3(tx, ty, tz));
        }
      }
    }
    if (!rebuild_session_tiles(sess, cfg, seeds, false, cfg.tile_padding)) {
      return false;
    }
    if (sess.num_tiles > 0) {
      const size_t total = size_t(optional_seed_compact->res_x) * optional_seed_compact->res_y *
                           optional_seed_compact->res_z;
      if (!sess.cmp_d.ensure(total) || !sess.cmp_t.ensure(total) || !sess.cmp_fl.ensure(total) ||
          !sess.cmp_fu.ensure(total) || !sess.cmp_v.ensure(total * 3))
      {
        return false;
      }
      if (optional_seed_compact->density) {
        cudaMemcpy(sess.cmp_d.get(),
                   optional_seed_compact->density,
                   total * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
      if (optional_seed_compact->temperature) {
        cudaMemcpy(sess.cmp_t.get(),
                   optional_seed_compact->temperature,
                   total * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
      if (optional_seed_compact->flame) {
        cudaMemcpy(sess.cmp_fl.get(),
                   optional_seed_compact->flame,
                   total * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
      if (optional_seed_compact->fuel) {
        cudaMemcpy(sess.cmp_fu.get(),
                   optional_seed_compact->fuel,
                   total * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
      if (optional_seed_compact->vel_interleaved) {
        cudaMemcpy(sess.cmp_v.get(),
                   optional_seed_compact->vel_interleaved,
                   total * 3 * sizeof(float),
                   cudaMemcpyHostToDevice);
      }
      k_pyro_upload_compact_seed<<<int((total + 255) / 256), 256>>>(
          sess.topo_view(),
          optional_seed_compact->origin_x,
          optional_seed_compact->origin_y,
          optional_seed_compact->origin_z,
          optional_seed_compact->res_x,
          optional_seed_compact->res_y,
          optional_seed_compact->res_z,
          optional_seed_compact->density ? sess.cmp_d.get() : nullptr,
          optional_seed_compact->temperature ? sess.cmp_t.get() : nullptr,
          optional_seed_compact->flame ? sess.cmp_fl.get() : nullptr,
          optional_seed_compact->fuel ? sess.cmp_fu.get() : nullptr,
          optional_seed_compact->vel_interleaved ? sess.cmp_v.get() : nullptr,
          sess.cur_slot().view());
      apply_colliders_gpu(sess, 0, nullptr, 0.0f);
    }
  }

  switch (req.op) {
    case PyroCudaGteOp::EnsureInit:
    case PyroCudaGteOp::ExportOnly:
      break;
    case PyroCudaGteOp::Emit: {
      std::vector<int3> seeds;
      add_param_source_tiles(cfg, req.emit, seeds);
      if (!rebuild_session_tiles(sess, cfg, seeds, sess.has_state, cfg.tile_padding)) {
        return false;
      }
      if (sess.num_tiles > 0) {
        apply_colliders_gpu(sess, 0, nullptr, 0.0f);
        k_pyro_apply_param_source<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.emit, req.dt, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Combustion: {
      if (sess.num_tiles > 0) {
        k_pyro_combustion<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.comb, req.dt, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Buoyancy: {
      if (sess.num_tiles > 0) {
        k_pyro_buoyancy<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.shape, req.dt, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Turbulence: {
      if (sess.num_tiles > 0) {
        k_pyro_turbulence<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.shape, req.sim_time, req.dt, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Disturbance: {
      if (sess.num_tiles > 0) {
        float *tx = sess.scratch[0].get();
        float *ty = sess.scratch[1].get();
        float *tz = sess.scratch[2].get();
        k_pyro_disturbance<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.shape, req.sim_time, req.dt, sess.cur_slot().view(), tx, ty, tz);
        k_pyro_add_cell_force_to_faces<<<sess.num_tiles, 256>>>(
            sess.topo_view(), tx, ty, tz, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Dissipate: {
      if (sess.num_tiles > 0) {
        k_pyro_dissipate<<<sess.num_tiles, 256>>>(
            sess.topo_view(), req.shape, req.dt, sess.cur_slot().view());
      }
      break;
    }
    case PyroCudaGteOp::Advect: {
      if (sess.num_tiles > 0) {
        advect_all_fields_gpu(sess, req.dt, req.step.advection_method, &r_stats.advect_ms);
      }
      break;
    }
    case PyroCudaGteOp::StepSolver: {
      if (sess.num_tiles > 0) {
        const int substeps = std::clamp(req.step.min_substeps, 1, 8);
        const float dt_sub = req.step.frame_dt / float(substeps);
        r_stats.internal_substeps = substeps;
        double sum_proj_ms = 0.0;
        double sum_adv_ms = 0.0;
        double sum_topo_ms = 0.0;
        double sum_sync_ms = 0.0;
        int last_it = 0;
        double last_rr = 0.0;
        double last_mid_div = 0.0;
        double last_fin_div = 0.0;
        bool conv = true;

        for (int s = 0; s < substeps; ++s) {
          if (s > 0) {
            if (!rebuild_session_tiles(
                    sess, cfg, {}, true, cfg.tile_padding, &sum_topo_ms, &sum_sync_ms))
            {
              return false;
            }
            if (sess.num_tiles == 0) {
              break;
            }
          }
          apply_colliders_gpu(sess, 0, nullptr, dt_sub);
          k_pyro_collider_finalize_faces<<<sess.num_tiles, 256>>>(
              sess.topo_view(), sess.cur_slot().view(), 0.0f);

          const bool need_pre = req.step.do_project && req.step.do_advect && (s == 0);
          if (need_pre) {
            int pre_it = 0;
            double pre_rr = 0.0;
            bool pre_cv = true;
            solve_pressure_mg_pcg(sess,
                                  req.step,
                                  pre_it,
                                  pre_rr,
                                  pre_cv,
                                  true,
                                  false,
                                  req.step.warm_start_pressure,
                                  nullptr,
                                  &sum_proj_ms,
                                  &sum_sync_ms);
          }

          if (req.step.do_advect) {
            if (req.step.advect_reflect && req.step.do_project) {
              advect_reflect_gpu(
                  sess, req.step, dt_sub, sum_proj_ms, sum_adv_ms, last_mid_div, sum_sync_ms);
            }
            else {
              advect_all_fields_gpu(sess, dt_sub, req.step.advection_method, &sum_adv_ms);
            }
          }

          apply_shaping_gpu(sess, req.shape, req.sim_time + float(s) * dt_sub, dt_sub);
          k_pyro_collider_finalize_faces<<<sess.num_tiles, 256>>>(
              sess.topo_view(), sess.cur_slot().view(), 0.0f);

          if (req.step.do_project) {
            int it = 0;
            double rr = 0.0;
            bool cv = true;
            double fin_div = 0.0;
            solve_pressure_mg_pcg(sess,
                                  req.step,
                                  it,
                                  rr,
                                  cv,
                                  true,
                                  true,
                                  !need_pre && req.step.warm_start_pressure,
                                  &fin_div,
                                  &sum_proj_ms,
                                  &sum_sync_ms);
            last_it = it;
            last_rr = rr;
            last_fin_div = fin_div;
            conv = conv && cv;
          }
        }
        r_stats.mid_divergence_after_project = last_mid_div;
        read_stats_from_gpu(sess, r_stats, &sum_sync_ms);
        if (req.step.do_project) {
          r_stats.max_divergence_after_project = last_fin_div;
        }
        /* Final prune keeps 512^3 active tile count minimal after advect/dissipation. */
        rebuild_session_tiles(sess, cfg, {}, true, 0, &sum_topo_ms, &sum_sync_ms);
        r_stats.active_tiles = sess.num_tiles;
        r_stats.active_voxels = sess.num_tiles * PYRO_DEV_TILE_V;
        r_stats.vram_bytes_allocated = double(sess.total_vram_bytes());
        r_stats.pressure_iterations = last_it;
        r_stats.pressure_relative_residual = last_rr;
        r_stats.pressure_converged = conv;
        r_stats.pressure_solve_ms = sum_proj_ms;
        r_stats.advect_ms = sum_adv_ms;
        r_stats.topo_ms = sum_topo_ms;
        r_stats.sync_ms = sum_sync_ms;
      }
      break;
    }
  }

  if (req.op != PyroCudaGteOp::StepSolver) {
    read_stats_from_gpu(sess, r_stats, &r_stats.sync_ms);
  }
  sess.resolve_spans(true, &r_stats.sync_ms);
  if (export_display) {
    const auto d2h0 = std::chrono::high_resolution_clock::now();
    export_compact_from_gpu(sess, cfg, export_fuel_vel, host_out);
    const auto d2h1 = std::chrono::high_resolution_clock::now();
    r_stats.sync_ms += std::chrono::duration<double, std::milli>(d2h1 - d2h0).count();
  }
  r_stats.h2d_bytes = sess.frame_h2d_bytes;
  r_stats.d2h_bytes = sess.frame_d2h_bytes;
  return true;
}

}  // namespace blender::geometry
