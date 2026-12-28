/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * CUDA 12.8 device math helpers, 8x8x8 block-sparse MAC tile indexing, O(1) 27-neighbor LUT,
 * Quadratic B-Spline / Trilinear APIC & FLIP kernels, GPU BVH collider queries, FIM Eikonal
 * reinitialization, 4-level Tile Galerkin MG-PCG pressure kernels, coupled full-tensor
 * variational viscosity kernels, single-pass dynamic reseeding, dual-velocity RK3 advection,
 * and MacCormack Narrow-Band Eulerian advection kernels.
 *
 * Standalone `nvcc.exe` compatible: zero Blender (`BLI_*`/`BKE_*`/`DNA_*`) headers.
 */

#pragma once

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "flip_cuda.hh"

namespace blender::geometry::cuda::detail {

/* -------------------------------------------------------------------- */
/** \name Constants & Tile Coordinate Math
 * \{ */

constexpr int TILE_SHIFT = 3;
constexpr int TILE_DIM = 8;
constexpr int TILE_MASK = 7;
constexpr int TILE_VOXELS = 512;
constexpr int NBR_COUNT = 27;
constexpr int NBR_CENTER = 13;
constexpr int TILE_KEY_BIAS = (1 << 20);
constexpr uint64_t EMPTY_TILE_KEY = ~uint64_t(0);

constexpr uint8_t BOUND_X_NEG = (1u << 0);
constexpr uint8_t BOUND_X_POS = (1u << 1);
constexpr uint8_t BOUND_Y_NEG = (1u << 2);
constexpr uint8_t BOUND_Y_POS = (1u << 3);
constexpr uint8_t BOUND_Z_NEG = (1u << 4);
constexpr uint8_t BOUND_Z_POS = (1u << 5);

__host__ __device__ __forceinline__ int floor_div8(const int x)
{
  return (x >= 0) ? (x >> TILE_SHIFT) : -(((~x) >> TILE_SHIFT) + 1);
}

__host__ __device__ __forceinline__ int mod8(const int x)
{
  return int(uint32_t(x) & uint32_t(TILE_MASK));
}

__host__ __device__ __forceinline__ int local_linear_index(const int lx,
                                                           const int ly,
                                                           const int lz)
{
  return lx | (ly << 3) | (lz << 6);
}

__host__ __device__ __forceinline__ void unpack_local_index(const int local_idx,
                                                            int &lx,
                                                            int &ly,
                                                            int &lz)
{
  lx = local_idx & 7;
  ly = (local_idx >> 3) & 7;
  lz = (local_idx >> 6) & 7;
}

__host__ __device__ __forceinline__ int nbr27_index(const int dtx, const int dty, const int dtz)
{
  return (dtz + 1) * 9 + (dty + 1) * 3 + (dtx + 1);
}

__host__ __device__ __forceinline__ uint64_t pack_tile_key(const int tx,
                                                           const int ty,
                                                           const int tz)
{
  const uint64_t ux = uint64_t(uint32_t(tx + TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uy = uint64_t(uint32_t(ty + TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uz = uint64_t(uint32_t(tz + TILE_KEY_BIAS) & 0x1FFFFFu);
  return (uz << 42) | (uy << 21) | ux;
}

__host__ __device__ __forceinline__ int3 unpack_tile_key(const uint64_t key)
{
  const int tx = int(uint32_t(key & 0x1FFFFFu)) - TILE_KEY_BIAS;
  const int ty = int(uint32_t((key >> 21) & 0x1FFFFFu)) - TILE_KEY_BIAS;
  const int tz = int(uint32_t((key >> 42) & 0x1FFFFFu)) - TILE_KEY_BIAS;
  return make_int3(tx, ty, tz);
}

__host__ __device__ __forceinline__ uint64_t hash_tile_key(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

__host__ __device__ __forceinline__ uint32_t hash_u32(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__host__ __device__ __forceinline__ float rand_float01(const uint32_t seed)
{
  return float(hash_u32(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

/* -------------------------------------------------------------------- */
/** \name Vector & Scalar Math Helpers
 * \{ */

__host__ __device__ __forceinline__ float3 to_f3(const FlipCudaVec3 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__host__ __device__ __forceinline__ int3 to_i3(const FlipCudaInt3 &v)
{
  return make_int3(v.x, v.y, v.z);
}

__host__ __device__ __forceinline__ float3 vadd(const float3 a, const float3 b)
{
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ __forceinline__ float3 vsub(const float3 a, const float3 b)
{
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ __forceinline__ float3 vmul(const float3 a, const float s)
{
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__host__ __device__ __forceinline__ float3 vmad(const float3 a, const float s, const float3 b)
{
  return make_float3(a.x * s + b.x, a.y * s + b.y, a.z * s + b.z);
}

__host__ __device__ __forceinline__ float vdot(const float3 a, const float3 b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ __forceinline__ float3 vcross(const float3 a, const float3 b)
{
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__host__ __device__ __forceinline__ float vlen_sq(const float3 a)
{
  return vdot(a, a);
}

__host__ __device__ __forceinline__ float vlen(const float3 a)
{
  return sqrtf(vlen_sq(a));
}

__host__ __device__ __forceinline__ float3 vnorm_safe(const float3 a,
                                                      const float3 fallback = make_float3(0, 0, 1))
{
  const float ls = vlen_sq(a);
  if (ls > 1.0e-18f) {
    const float inv = rsqrtf(ls);
    return vmul(a, inv);
  }
  return fallback;
}

__host__ __device__ __forceinline__ float fclamp(const float x, const float lo, const float hi)
{
  return fminf(fmaxf(x, lo), hi);
}

__host__ __device__ __forceinline__ float fmix(const float a, const float b, const float t)
{
  return a + (b - a) * t;
}

__host__ __device__ __forceinline__ float3 vmix(const float3 a, const float3 b, const float t)
{
  return make_float3(fmix(a.x, b.x, t), fmix(a.y, b.y, t), fmix(a.z, b.z, t));
}

__host__ __device__ __forceinline__ float fsmoothstep(const float edge0,
                                                      const float edge1,
                                                      const float x)
{
  const float denom = edge1 - edge0;
  if (fabsf(denom) < 1.0e-12f) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = fclamp((x - edge0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

__host__ __device__ __forceinline__ float houdini_bias(const float t, const float b)
{
  if (t <= 0.0f) {
    return 0.0f;
  }
  if (t >= 1.0f) {
    return 1.0f;
  }
  const float cb = fclamp(b, 1.0e-4f, 1.0f - 1.0e-4f);
  return cb / (((1.0f / t) - 2.0f) * (1.0f - cb) + 1.0f);
}

__host__ __device__ __forceinline__ float heaviside_smooth(const float phi, const float inv_dx)
{
  return fclamp(phi * inv_dx + 0.5f, 0.0f, 1.0f);
}

__host__ __device__ __forceinline__ float vcomp(const float3 v, const int axis)
{
  return (axis == 0) ? v.x : ((axis == 1) ? v.y : v.z);
}

__host__ __device__ __forceinline__ void set_vcomp(float3 &v, const int axis, const float val)
{
  if (axis == 0) {
    v.x = val;
  }
  else if (axis == 1) {
    v.y = val;
  }
  else {
    v.z = val;
  }
}

__host__ __device__ __forceinline__ float bspline_n2(const float r)
{
  const float ar = fabsf(r);
  if (ar < 0.5f) {
    return 0.75f - ar * ar;
  }
  if (ar < 1.5f) {
    const float t = 1.5f - ar;
    return 0.5f * t * t;
  }
  return 0.0f;
}

__host__ __device__ __forceinline__ float hat_n1(const float r)
{
  return fmaxf(0.0f, 1.0f - fabsf(r));
}

__host__ __device__ __forceinline__ int floor_to_int(const float x)
{
  return int(floorf(x));
}

__device__ __forceinline__ float atomicMaxFloat(float *addr, const float val)
{
  int *addr_as_int = reinterpret_cast<int *>(addr);
  int old = *addr_as_int;
  int assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= val) {
      break;
    }
    old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
  } while (assumed != old);
  return __int_as_float(old);
}

/* -------------------------------------------------------------------- */
/** \name Device Grid View & O(1) Stencil / Interpolation Accessors
 * \{ */

struct DeviceGridTopo {
  float dx = 0.1f;
  float inv_dx = 10.0f;
  float3 origin = {0.0f, 0.0f, 0.0f};
  float3 domain_min = {-1.0f, -1.0f, -1.0f};
  float3 domain_max = {1.0f, 1.0f, 1.0f};
  int3 domain_min_cell = {-10, -10, -10};
  int3 domain_max_cell = {10, 10, 10};
  uint8_t closed_bounds_mask = 0x3Fu;
  bool implicit_box_domain = true;
  float sdf_background = 0.4f;

  int num_tiles = 0;
  uint32_t hash_mask = 0;
  const int3 *tile_coords = nullptr;
  const uint64_t *hash_keys = nullptr;
  const int32_t *hash_tile_ids = nullptr;
  const int32_t *tile_neighbors = nullptr;

  __device__ __forceinline__ int find_tile(const int tx, const int ty, const int tz) const
  {
    if (num_tiles <= 0 || hash_keys == nullptr) {
      return -1;
    }
    const uint64_t key = pack_tile_key(tx, ty, tz);
    uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
    for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
      const uint64_t k = hash_keys[slot];
      if (k == key) {
        return hash_tile_ids[slot];
      }
      if (k == EMPTY_TILE_KEY) {
        return -1;
      }
      slot = (slot + 1u) & hash_mask;
    }
    return -1;
  }

  __device__ __forceinline__ int find_voxel(const int i, const int j, const int k) const
  {
    const int tid = find_tile(floor_div8(i), floor_div8(j), floor_div8(k));
    if (tid < 0) {
      return -1;
    }
    return (tid << 9) | local_linear_index(mod8(i), mod8(j), mod8(k));
  }

  __device__ __forceinline__ int neighbor_voxel(
      const int tid, const int local_idx, const int di, const int dj, const int dk) const
  {
    const int ni = (local_idx & 7) + di;
    const int nj = ((local_idx >> 3) & 7) + dj;
    const int nk = ((local_idx >> 6) & 7) + dk;
    if (((ni | nj | nk) & ~7) == 0) {
      return (tid << 9) | ni | (nj << 3) | (nk << 6);
    }
    const int dtx = floor_div8(ni);
    const int dty = floor_div8(nj);
    const int dtz = floor_div8(nk);
    if (dtx < -1 || dtx > 1 || dty < -1 || dty > 1 || dtz < -1 || dtz > 1) {
      const int3 tc = tile_coords[tid];
      return find_voxel((tc.x << 3) + ni, (tc.y << 3) + nj, (tc.z << 3) + nk);
    }
    const int ntid = tile_neighbors[tid * NBR_COUNT + nbr27_index(dtx, dty, dtz)];
    if (ntid < 0) {
      return -1;
    }
    return (ntid << 9) | mod8(ni) | (mod8(nj) << 3) | (mod8(nk) << 6);
  }

  __device__ __forceinline__ int upper_face(const int axis, const int tid, const int local_idx) const
  {
    return neighbor_voxel(tid, local_idx, int(axis == 0), int(axis == 1), int(axis == 2));
  }

  __device__ __forceinline__ int lower_cell_across_face(const int axis,
                                                        const int tid,
                                                        const int local_idx) const
  {
    return neighbor_voxel(tid, local_idx, -int(axis == 0), -int(axis == 1), -int(axis == 2));
  }

  __device__ __forceinline__ void global_coord(const int tid,
                                               const int local_idx,
                                               int &gi,
                                               int &gj,
                                               int &gk) const
  {
    int lx, ly, lz;
    unpack_local_index(local_idx, lx, ly, lz);
    const int3 tc = tile_coords[tid];
    gi = (tc.x << 3) + lx;
    gj = (tc.y << 3) + ly;
    gk = (tc.z << 3) + lz;
  }

  __device__ __forceinline__ float3 cell_center_world(const int tid, const int local_idx) const
  {
    int gi, gj, gk;
    global_coord(tid, local_idx, gi, gj, gk);
    return make_float3(origin.x + (float(gi) + 0.5f) * dx,
                       origin.y + (float(gj) + 0.5f) * dx,
                       origin.z + (float(gk) + 0.5f) * dx);
  }

  __device__ __forceinline__ float3 face_pos_world(const int axis,
                                                   const int tid,
                                                   const int local_idx) const
  {
    int gi, gj, gk;
    global_coord(tid, local_idx, gi, gj, gk);
    const float fx = float(gi) + ((axis == 0) ? 0.0f : 0.5f);
    const float fy = float(gj) + ((axis == 1) ? 0.0f : 0.5f);
    const float fz = float(gk) + ((axis == 2) ? 0.0f : 0.5f);
    return make_float3(origin.x + fx * dx, origin.y + fy * dx, origin.z + fz * dx);
  }

  __device__ __forceinline__ float box_domain_sdf(const float3 p) const
  {
    const float dx_lo = domain_min.x - p.x;
    const float dx_hi = p.x - domain_max.x;
    const float dy_lo = domain_min.y - p.y;
    const float dy_hi = p.y - domain_max.y;
    const float dz_lo = domain_min.z - p.z;
    const float dz_hi = p.z - domain_max.z;
    return fmaxf(fmaxf(fmaxf(dx_lo, dx_hi), fmaxf(dy_lo, dy_hi)), fmaxf(dz_lo, dz_hi));
  }

  __device__ __forceinline__ bool is_closed_domain_face(const int axis,
                                                        const int gi,
                                                        const int gj,
                                                        const int gk) const
  {
    if (!implicit_box_domain) {
      return false;
    }
    if (axis == 0) {
      if ((closed_bounds_mask & BOUND_X_NEG) && gi <= domain_min_cell.x) {
        return true;
      }
      if ((closed_bounds_mask & BOUND_X_POS) && gi >= domain_max_cell.x) {
        return true;
      }
    }
    else if (axis == 1) {
      if ((closed_bounds_mask & BOUND_Y_NEG) && gj <= domain_min_cell.y) {
        return true;
      }
      if ((closed_bounds_mask & BOUND_Y_POS) && gj >= domain_max_cell.y) {
        return true;
      }
    }
    else {
      if ((closed_bounds_mask & BOUND_Z_NEG) && gk <= domain_min_cell.z) {
        return true;
      }
      if ((closed_bounds_mask & BOUND_Z_POS) && gk >= domain_max_cell.z) {
        return true;
      }
    }
    return false;
  }

  __device__ __forceinline__ bool cell_in_box(const int gi, const int gj, const int gk) const
  {
    return gi >= domain_min_cell.x && gi < domain_max_cell.x && gj >= domain_min_cell.y &&
           gj < domain_max_cell.y && gk >= domain_min_cell.z && gk < domain_max_cell.z;
  }

  __device__ __forceinline__ bool is_outside_closed_domain_cell(const int gi,
                                                                const int gj,
                                                                const int gk) const
  {
    if (!implicit_box_domain) {
      return false;
    }
    if ((closed_bounds_mask & BOUND_X_NEG) && gi < domain_min_cell.x) {
      return true;
    }
    if ((closed_bounds_mask & BOUND_X_POS) && gi >= domain_max_cell.x) {
      return true;
    }
    if ((closed_bounds_mask & BOUND_Y_NEG) && gj < domain_min_cell.y) {
      return true;
    }
    if ((closed_bounds_mask & BOUND_Y_POS) && gj >= domain_max_cell.y) {
      return true;
    }
    if ((closed_bounds_mask & BOUND_Z_NEG) && gk < domain_min_cell.z) {
      return true;
    }
    if ((closed_bounds_mask & BOUND_Z_POS) && gk >= domain_max_cell.z) {
      return true;
    }
    return false;
  }

  __device__ __forceinline__ bool is_face_outside_closed_domain(const int axis,
                                                                const int gi,
                                                                const int gj,
                                                                const int gk) const
  {
    if (!implicit_box_domain) {
      return false;
    }
    const int gi_m = gi - int(axis == 0);
    const int gj_m = gj - int(axis == 1);
    const int gk_m = gk - int(axis == 2);
    return is_outside_closed_domain_cell(gi, gj, gk) &&
           is_outside_closed_domain_cell(gi_m, gj_m, gk_m);
  }

  __device__ __forceinline__ float sample_cell_scalar(const float *field,
                                                      const float3 world_pos,
                                                      const float background) const
  {
    if (field == nullptr) {
      return background;
    }
    const float fx = (world_pos.x - origin.x) * inv_dx - 0.5f;
    const float fy = (world_pos.y - origin.y) * inv_dx - 0.5f;
    const float fz = (world_pos.z - origin.z) * inv_dx - 0.5f;
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);

    float sum = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = dk ? tz : (1.0f - tz);
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = wz * (dj ? ty : (1.0f - ty));
        for (int di = 0; di <= 1; ++di) {
          const float w = wyz * (di ? tx : (1.0f - tx));
          const int v = find_voxel(i0 + di, j0 + dj, k0 + dk);
          sum += w * ((v >= 0) ? field[v] : background);
        }
      }
    }
    return sum;
  }

  __device__ __forceinline__ void sample_cell_scalar_minmax(const float *field,
                                                            const float3 world_pos,
                                                            const float background,
                                                            float &out_val,
                                                            float &out_min,
                                                            float &out_max) const
  {
    if (field == nullptr) {
      out_val = out_min = out_max = background;
      return;
    }
    const float fx = (world_pos.x - origin.x) * inv_dx - 0.5f;
    const float fy = (world_pos.y - origin.y) * inv_dx - 0.5f;
    const float fz = (world_pos.z - origin.z) * inv_dx - 0.5f;
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);

    float sum = 0.0f;
    float vmin = 1.0e30f;
    float vmax = -1.0e30f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = dk ? tz : (1.0f - tz);
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = wz * (dj ? ty : (1.0f - ty));
        for (int di = 0; di <= 1; ++di) {
          const float w = wyz * (di ? tx : (1.0f - tx));
          const int v = find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float val = (v >= 0) ? field[v] : background;
          sum += w * val;
          vmin = fminf(vmin, val);
          vmax = fmaxf(vmax, val);
        }
      }
    }
    out_val = sum;
    out_min = vmin;
    out_max = vmax;
  }

  __device__ __forceinline__ float3 sample_cell_vec3(const float3 *field,
                                                     const float3 world_pos,
                                                     const float3 background) const
  {
    if (field == nullptr) {
      return background;
    }
    const float fx = (world_pos.x - origin.x) * inv_dx - 0.5f;
    const float fy = (world_pos.y - origin.y) * inv_dx - 0.5f;
    const float fz = (world_pos.z - origin.z) * inv_dx - 0.5f;
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);

    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = dk ? tz : (1.0f - tz);
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = wz * (dj ? ty : (1.0f - ty));
        for (int di = 0; di <= 1; ++di) {
          const float w = wyz * (di ? tx : (1.0f - tx));
          const int v = find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float3 val = (v >= 0) ? field[v] : background;
          sum.x += w * val.x;
          sum.y += w * val.y;
          sum.z += w * val.z;
        }
      }
    }
    return sum;
  }

  __device__ __forceinline__ float3 sample_cell_gradient(const float *field,
                                                         const float3 world_pos,
                                                         const float background) const
  {
    const float h = 0.5f * dx;
    const float gx = (sample_cell_scalar(field, vadd(world_pos, make_float3(h, 0, 0)), background) -
                      sample_cell_scalar(field, vsub(world_pos, make_float3(h, 0, 0)), background)) *
                     inv_dx;
    const float gy = (sample_cell_scalar(field, vadd(world_pos, make_float3(0, h, 0)), background) -
                      sample_cell_scalar(field, vsub(world_pos, make_float3(0, h, 0)), background)) *
                     inv_dx;
    const float gz = (sample_cell_scalar(field, vadd(world_pos, make_float3(0, 0, h)), background) -
                      sample_cell_scalar(field, vsub(world_pos, make_float3(0, 0, h)), background)) *
                     inv_dx;
    return make_float3(gx, gy, gz);
  }

  __device__ __forceinline__ float sample_mac_axis(const int axis,
                                                   const float *axis_field,
                                                   const float3 world_pos) const
  {
    if (axis_field == nullptr) {
      return 0.0f;
    }
    const float fx = (world_pos.x - origin.x) * inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (world_pos.y - origin.y) * inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (world_pos.z - origin.z) * inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);

    float sum = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = dk ? tz : (1.0f - tz);
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = wz * (dj ? ty : (1.0f - ty));
        for (int di = 0; di <= 1; ++di) {
          const float w = wyz * (di ? tx : (1.0f - tx));
          const int v = find_voxel(i0 + di, j0 + dj, k0 + dk);
          sum += w * ((v >= 0) ? axis_field[v] : 0.0f);
        }
      }
    }
    return sum;
  }

  __device__ __forceinline__ void sample_mac_axis_minmax(const int axis,
                                                         const float *axis_field,
                                                         const float3 world_pos,
                                                         float &out_val,
                                                         float &out_min,
                                                         float &out_max) const
  {
    if (axis_field == nullptr) {
      out_val = out_min = out_max = 0.0f;
      return;
    }
    const float fx = (world_pos.x - origin.x) * inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (world_pos.y - origin.y) * inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (world_pos.z - origin.z) * inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);

    float sum = 0.0f;
    float vmin = 1.0e30f;
    float vmax = -1.0e30f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = dk ? tz : (1.0f - tz);
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = wz * (dj ? ty : (1.0f - ty));
        for (int di = 0; di <= 1; ++di) {
          const float w = wyz * (di ? tx : (1.0f - tx));
          const int v = find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float val = (v >= 0) ? axis_field[v] : 0.0f;
          sum += w * val;
          vmin = fminf(vmin, val);
          vmax = fmaxf(vmax, val);
        }
      }
    }
    out_val = sum;
    out_min = vmin;
    out_max = vmax;
  }

  __device__ __forceinline__ float3 sample_mac_vel(const float *vel_u,
                                                   const float *vel_v,
                                                   const float *vel_w,
                                                   const float3 world_pos) const
  {
    return make_float3(sample_mac_axis(0, vel_u, world_pos),
                       sample_mac_axis(1, vel_v, world_pos),
                       sample_mac_axis(2, vel_w, world_pos));
  }

  __device__ __forceinline__ float domain_sdf_at_world(const float *phi_domain,
                                                       const float3 world_pos) const
  {
    if (implicit_box_domain || phi_domain == nullptr) {
      return box_domain_sdf(world_pos);
    }
    return sample_cell_scalar(phi_domain, world_pos, sdf_background);
  }

  __device__ __forceinline__ float domain_sdf_at_cell(const float *phi_domain,
                                                      const int tid,
                                                      const int local_idx) const
  {
    if (implicit_box_domain || phi_domain == nullptr) {
      /* Evaluate box SDF against snapped cell-grid bounds `[domain_min_cell, domain_max_cell)`
       * so non-integer `extent / dx` never leaves a half-cell `p=0` vacuum behind a closed wall. */
      const float3 p = cell_center_world(tid, local_idx);
      const float3 bmin = make_float3(origin.x + float(domain_min_cell.x) * dx,
                                      origin.y + float(domain_min_cell.y) * dx,
                                      origin.z + float(domain_min_cell.z) * dx);
      const float3 bmax = make_float3(origin.x + float(domain_max_cell.x) * dx,
                                      origin.y + float(domain_max_cell.y) * dx,
                                      origin.z + float(domain_max_cell.z) * dx);
      return fmaxf(fmaxf(fmaxf(bmin.x - p.x, p.x - bmax.x),
                         fmaxf(bmin.y - p.y, p.y - bmax.y)),
                   fmaxf(bmin.z - p.z, p.z - bmax.z));
    }
    return phi_domain[(tid << 9) | local_idx];
  }
};

/* -------------------------------------------------------------------- */
/** \name GPU Binary BVH & Swept Mesh Collider Primitives
 * \{ */

struct DeviceTileCache27 {
  int32_t tc_x;
  int32_t tc_y;
  int32_t tc_z;
  int32_t t_center;
  const int32_t *nb27;

  __device__ __forceinline__ void init(const DeviceGridTopo &topo, const float3 &xp)
  {
    const int cx = floor_to_int((xp.x - topo.origin.x) * topo.inv_dx);
    const int cy = floor_to_int((xp.y - topo.origin.y) * topo.inv_dx);
    const int cz = floor_to_int((xp.z - topo.origin.z) * topo.inv_dx);
    tc_x = floor_div8(cx);
    tc_y = floor_div8(cy);
    tc_z = floor_div8(cz);
    t_center = topo.find_tile(tc_x, tc_y, tc_z);
    nb27 = (t_center >= 0 && topo.tile_neighbors != nullptr) ?
               &topo.tile_neighbors[t_center * NBR_COUNT] :
               nullptr;
  }

  __device__ __forceinline__ void init_from_tile(const DeviceGridTopo &topo, const int tid_in)
  {
    t_center = tid_in;
    if (tid_in >= 0 && tid_in < topo.num_tiles) {
      const int3 tc = topo.tile_coords[tid_in];
      tc_x = tc.x;
      tc_y = tc.y;
      tc_z = tc.z;
      nb27 = (topo.tile_neighbors != nullptr) ? &topo.tile_neighbors[tid_in * NBR_COUNT] : nullptr;
    }
    else {
      tc_x = 0;
      tc_y = 0;
      tc_z = 0;
      nb27 = nullptr;
    }
  }

  __device__ __forceinline__ int find_voxel(const DeviceGridTopo &topo,
                                            const int i,
                                            const int j,
                                            const int k) const
  {
    const int tx = floor_div8(i);
    const int ty = floor_div8(j);
    const int tz = floor_div8(k);
    const int dtx = tx - tc_x;
    const int dty = ty - tc_y;
    const int dtz = tz - tc_z;
    if ((dtx | dty | dtz) == 0 && t_center >= 0) {
      return (t_center << 9) | local_linear_index(mod8(i), mod8(j), mod8(k));
    }
    if (nb27 != nullptr) {
      if (dtx >= -1 && dtx <= 1 && dty >= -1 && dty <= 1 && dtz >= -1 && dtz <= 1) {
        const int ntid = nb27[nbr27_index(dtx, dty, dtz)];
        if (ntid < 0) {
          return -1;
        }
        return (ntid << 9) | local_linear_index(mod8(i), mod8(j), mod8(k));
      }
    }
    return topo.find_voxel(i, j, k);
  }

  __device__ __forceinline__ float sample_mac_axis(const DeviceGridTopo &topo,
                                                   const int axis,
                                                   const float *field,
                                                   const float3 &world_pos) const
  {
    const float fx = (world_pos.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (world_pos.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (world_pos.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);
    const float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;

    if (t_center >= 0) {
      const int lx0 = i0 - (tc_x << 3);
      const int ly0 = j0 - (tc_y << 3);
      const int lz0 = k0 - (tc_z << 3);
      if (uint32_t(lx0) < 7u && uint32_t(ly0) < 7u && uint32_t(lz0) < 7u) {
        const int base = (t_center << 9) | lx0 | (ly0 << 3) | (lz0 << 6);
        const float c000 = field[base];
        const float c100 = field[base + 1];
        const float c010 = field[base + 8];
        const float c110 = field[base + 9];
        const float c001 = field[base + 64];
        const float c101 = field[base + 65];
        const float c011 = field[base + 72];
        const float c111 = field[base + 73];
        const float c00 = c000 * wx0 + c100 * tx;
        const float c10 = c010 * wx0 + c110 * tx;
        const float c01 = c001 * wx0 + c101 * tx;
        const float c11 = c011 * wx0 + c111 * tx;
        return (c00 * wy0 + c10 * ty) * wz0 + (c01 * wy0 + c11 * ty) * tz;
      }
    }

    float num = 0.0f;
    float wsum = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = (dk == 0) ? wz0 : tz;
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = ((dj == 0) ? wy0 : ty) * wz;
        for (int di = 0; di <= 1; ++di) {
          const float w = ((di == 0) ? wx0 : tx) * wyz;
          const int v = find_voxel(topo, i0 + di, j0 + dj, k0 + dk);
          if (v >= 0) {
            num += w * field[v];
            wsum += w;
          }
        }
      }
    }
    return (wsum > 1.0e-7f) ? (num / wsum) : 0.0f;
  }

  __device__ __forceinline__ float sample_mac_axis_or_fallback(const DeviceGridTopo &topo,
                                                               const int axis,
                                                               const float *field,
                                                               const float3 &world_pos,
                                                               const float fallback) const
  {
    const float fx = (world_pos.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (world_pos.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (world_pos.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const int i0 = floor_to_int(fx);
    const int j0 = floor_to_int(fy);
    const int k0 = floor_to_int(fz);
    const float tx = fx - float(i0);
    const float ty = fy - float(j0);
    const float tz = fz - float(k0);
    const float wx0 = 1.0f - tx;
    const float wy0 = 1.0f - ty;
    const float wz0 = 1.0f - tz;

    if (t_center >= 0) {
      const int lx0 = i0 - (tc_x << 3);
      const int ly0 = j0 - (tc_y << 3);
      const int lz0 = k0 - (tc_z << 3);
      if ((uint32_t(lx0) <= 6u) && (uint32_t(ly0) <= 6u) && (uint32_t(lz0) <= 6u)) {
        const int base = (t_center << 9) | lx0 | (ly0 << 3) | (lz0 << 6);
        const float c000 = field[base];
        const float c100 = field[base + 1];
        const float c010 = field[base + 8];
        const float c110 = field[base + 9];
        const float c001 = field[base + 64];
        const float c101 = field[base + 65];
        const float c011 = field[base + 72];
        const float c111 = field[base + 73];
        const float c00 = c000 * wx0 + c100 * tx;
        const float c10 = c010 * wx0 + c110 * tx;
        const float c01 = c001 * wx0 + c101 * tx;
        const float c11 = c011 * wx0 + c111 * tx;
        return (c00 * wy0 + c10 * ty) * wz0 + (c01 * wy0 + c11 * ty) * tz;
      }
    }

    float num = 0.0f;
    float wsum = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
      const float wz = (dk == 0) ? wz0 : tz;
      for (int dj = 0; dj <= 1; ++dj) {
        const float wyz = ((dj == 0) ? wy0 : ty) * wz;
        for (int di = 0; di <= 1; ++di) {
          const float w = ((di == 0) ? wx0 : tx) * wyz;
          const int v = find_voxel(topo, i0 + di, j0 + dj, k0 + dk);
          if (v >= 0) {
            num += w * field[v];
            wsum += w;
          }
        }
      }
    }
    return (wsum > 1.0e-7f) ? (num / wsum) : fallback;
  }

  __device__ __forceinline__ float3 sample_mac_vel(const DeviceGridTopo &topo,
                                                   const float *u,
                                                   const float *v,
                                                   const float *w,
                                                   const float3 &world_pos) const
  {
    return make_float3(sample_mac_axis(topo, 0, u, world_pos),
                       sample_mac_axis(topo, 1, v, world_pos),
                       sample_mac_axis(topo, 2, w, world_pos));
  }

  __device__ __forceinline__ float3 sample_mac_vel_or_fallback(const DeviceGridTopo &topo,
                                                               const float *u,
                                                               const float *v,
                                                               const float *w,
                                                               const float3 &world_pos,
                                                               const float3 &fallback) const
  {
    return make_float3(sample_mac_axis_or_fallback(topo, 0, u, world_pos, fallback.x),
                       sample_mac_axis_or_fallback(topo, 1, v, world_pos, fallback.y),
                       sample_mac_axis_or_fallback(topo, 2, w, world_pos, fallback.z));
  }
};

struct GpuBvhNode {
  float3 bmin;
  float3 bmax;
  int32_t left;     /* Left child node index, or triangle index if leaf (`right < 0`). */
  int32_t right;    /* Right child node index, or `-1` for leaf. */
  int32_t parent;   /* Parent node index (`-1` for root). */
  int32_t tri_idx;  /* Valid triangle index when leaf (`right < 0`), else `-1`. */
};

struct GpuMeshColliderView {
  bool enabled = false;
  bool has_thin_tris = false;
  bool has_solid_tris = false;
  int num_nodes = 0;
  int num_tris = 0;
  int num_verts = 0;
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

  const GpuBvhNode *nodes = nullptr;
  const float3 *verts = nullptr;
  const float3 *vert_vels = nullptr;
  const int3 *tris = nullptr;

  const float *tri_friction = nullptr;
  const float *tri_bounce = nullptr;
  const float *tri_stick = nullptr;
  const float *tri_thickness = nullptr;
  const uint8_t *tri_kill = nullptr;
  const int32_t *tri_collider_id = nullptr;

  __device__ __forceinline__ void root_bounds(float3 &out_min, float3 &out_max) const
  {
    if (nodes != nullptr && num_nodes > 0) {
      const float pad = default_thickness + 1.0e-3f;
      const float3 rmin = nodes[0].bmin;
      const float3 rmax = nodes[0].bmax;
      out_min = make_float3(rmin.x - pad, rmin.y - pad, rmin.z - pad);
      out_max = make_float3(rmax.x + pad, rmax.y + pad, rmax.z + pad);
    }
    else {
      out_min = bounds_min;
      out_max = bounds_max;
    }
  }
};

__device__ __forceinline__ float point_aabb_dist_sq(const float3 p,
                                                    const float3 bmin,
                                                    const float3 bmax)
{
  const float dx = fmaxf(fmaxf(bmin.x - p.x, 0.0f), p.x - bmax.x);
  const float dy = fmaxf(fmaxf(bmin.y - p.y, 0.0f), p.y - bmax.y);
  const float dz = fmaxf(fmaxf(bmin.z - p.z, 0.0f), p.z - bmax.z);
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ bool ray_aabb_hit(const float3 ro,
                                             const float3 inv_rd,
                                             const float t_max,
                                             const float3 bmin,
                                             const float3 bmax)
{
  const float tx1 = (bmin.x - ro.x) * inv_rd.x;
  const float tx2 = (bmax.x - ro.x) * inv_rd.x;
  float tmin = fminf(tx1, tx2);
  float tmax = fmaxf(tx1, tx2);

  const float ty1 = (bmin.y - ro.y) * inv_rd.y;
  const float ty2 = (bmax.y - ro.y) * inv_rd.y;
  tmin = fmaxf(tmin, fminf(ty1, ty2));
  tmax = fminf(tmax, fmaxf(ty1, ty2));

  const float tz1 = (bmin.z - ro.z) * inv_rd.z;
  const float tz2 = (bmax.z - ro.z) * inv_rd.z;
  tmin = fmaxf(tmin, fminf(tz1, tz2));
  tmax = fminf(tmax, fmaxf(tz1, tz2));

  return tmax >= fmaxf(tmin, 0.0f) && tmin <= t_max;
}

/** Ericson Real-Time Collision Detection exact closest point on triangle + barycentric coords. */
__device__ __forceinline__ float3 closest_point_on_tri(const float3 p,
                                                       const float3 a,
                                                       const float3 b,
                                                       const float3 c,
                                                       float3 &bary)
{
  const float3 ab = vsub(b, a);
  const float3 ac = vsub(c, a);
  const float3 ap = vsub(p, a);
  const float d1 = vdot(ab, ap);
  const float d2 = vdot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    bary = make_float3(1.0f, 0.0f, 0.0f);
    return a;
  }

  const float3 bp = vsub(p, b);
  const float d3 = vdot(ab, bp);
  const float d4 = vdot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    bary = make_float3(0.0f, 1.0f, 0.0f);
    return b;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / (d1 - d3);
    bary = make_float3(1.0f - v, v, 0.0f);
    return vmad(ab, v, a);
  }

  const float3 cp = vsub(p, c);
  const float d5 = vdot(ab, cp);
  const float d6 = vdot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    bary = make_float3(0.0f, 0.0f, 1.0f);
    return c;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / (d2 - d6);
    bary = make_float3(1.0f - w, 0.0f, w);
    return vmad(ac, w, a);
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    bary = make_float3(0.0f, 1.0f - w, w);
    return vmad(vsub(c, b), w, b);
  }

  const float denom = 1.0f / (va + vb + vc);
  const float v = vb * denom;
  const float w = vc * denom;
  bary = make_float3(1.0f - v - w, v, w);
  return vadd(a, vadd(vmul(ab, v), vmul(ac, w)));
}

/** Moller-Trumbore ray-triangle intersection. */
__device__ __forceinline__ bool ray_triangle_hit(const float3 ro,
                                                 const float3 rd,
                                                 const float3 v0,
                                                 const float3 v1,
                                                 const float3 v2,
                                                 float &t_hit,
                                                 float &u_hit,
                                                 float &v_hit)
{
  const float3 e1 = vsub(v1, v0);
  const float3 e2 = vsub(v2, v0);
  const float3 pvec = vcross(rd, e2);
  const float det = vdot(e1, pvec);
  if (fabsf(det) < 1.0e-8f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  const float3 tvec = vsub(ro, v0);
  const float u = vdot(tvec, pvec) * inv_det;
  if (u < -1.0e-5f || u > 1.0f + 1.0e-5f) {
    return false;
  }
  const float3 qvec = vcross(tvec, e1);
  const float v = vdot(rd, qvec) * inv_det;
  if (v < -1.0e-5f || (u + v) > 1.0f + 1.0e-5f) {
    return false;
  }
  const float t = vdot(e2, qvec) * inv_det;
  if (t > 1.0e-6f) {
    t_hit = t;
    u_hit = fclamp(u, 0.0f, 1.0f);
    v_hit = fclamp(v, 0.0f, 1.0f - u_hit);
    return true;
  }
  return false;
}

struct DeviceColliderHit {
  bool valid = false;
  float phi = 1.0e30f;
  float thickness = 0.0f;
  float3 normal = {0.0f, 0.0f, 1.0f};
  float3 velocity = {0.0f, 0.0f, 0.0f};
  float3 closest = {0.0f, 0.0f, 0.0f};
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill = false;
  int32_t collider_id = -1;
};

struct DeviceWrenchAccum {
  float fx;
  float fy;
  float fz;
  float tx;
  float ty;
  float tz;
  int32_t contacts;
};

__device__ __forceinline__ bool bvh_is_thin_deformable_tri(const GpuMeshColliderView &col,
                                                           const int ti)
{
  const float th = (col.tri_thickness != nullptr) ? col.tri_thickness[ti] : col.default_thickness;
  const int32_t cid = (col.tri_collider_id != nullptr) ? col.tri_collider_id[ti] : -1;
  return (th > 1.0e-6f) && (cid < 0);
}

__device__ __forceinline__ DeviceColliderHit bvh_build_hit_from_tri(
    const GpuMeshColliderView &col,
    const float3 pos,
    const int best_tri,
    const float best_dist_sq,
    const float3 best_closest,
    const float3 best_bary,
    const bool allow_inside,
    const bool skip_thin_in_parity)
{
  DeviceColliderHit res;
  if (best_tri < 0) {
    return res;
  }

  float3 col_bmin, col_bmax;
  col.root_bounds(col_bmin, col_bmax);
  const bool outside_bounds = pos.x < col_bmin.x || pos.x > col_bmax.x ||
                              pos.y < col_bmin.y || pos.y > col_bmax.y ||
                              pos.z < col_bmin.z || pos.z > col_bmax.z;
  bool inside = false;
  if (allow_inside && !outside_bounds) {
    /* 3-axis antipodal ray-pair majority parity test: robust against open holes/non-manifold
     * seams (e.g. Suzanne eye sockets) while rejecting open thin-shell planes/ramps. */
    const float3 axes[3] = {
        vnorm_safe(make_float3(1.0f, 0.0137f, 0.0079f)),
        vnorm_safe(make_float3(0.0113f, 1.0f, 0.0173f)),
        vnorm_safe(make_float3(0.0089f, 0.0141f, 1.0f)),
    };
    int inside_pairs = 0;
    int stack[64];
    for (int a = 0; a < 3; ++a) {
      const float3 dirs[2] = {axes[a], vmul(axes[a], -1.0f)};
      int odd_count = 0;
      for (int r = 0; r < 2; ++r) {
        const float3 rd = dirs[r];
        const float3 inv_rd = make_float3(1.0f / rd.x, 1.0f / rd.y, 1.0f / rd.z);
        int hits = 0;
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
          const int ni = stack[--sp];
          const GpuBvhNode node = col.nodes[ni];
          if (!ray_aabb_hit(pos, inv_rd, 1.0e20f, node.bmin, node.bmax)) {
            continue;
          }
          if (node.right < 0) {
            if (skip_thin_in_parity && bvh_is_thin_deformable_tri(col, node.tri_idx)) {
              continue;
            }
            const int3 tri = col.tris[node.tri_idx];
            float th, uh, vh;
            if (ray_triangle_hit(
                    pos, rd, col.verts[tri.x], col.verts[tri.y], col.verts[tri.z], th, uh, vh))
            {
              hits++;
            }
          }
          else {
            if (sp < 62) {
              stack[sp++] = node.left;
              stack[sp++] = node.right;
            }
          }
        }
        if ((hits & 1) != 0) {
          odd_count++;
        }
        else {
          break;
        }
      }
      if (odd_count == 2) {
        inside_pairs++;
      }
      if (inside_pairs >= 2 || (a == 1 && inside_pairs == 0)) {
        break;
      }
    }
    inside = (inside_pairs >= 2);
    if (!inside && inside_pairs >= 1 && col.tri_collider_id != nullptr &&
        col.tri_collider_id[best_tri] >= 0)
    {
      const int3 btri = col.tris[best_tri];
      const float3 bfn = vnorm_safe(vcross(vsub(col.verts[btri.y], col.verts[btri.x]),
                                           vsub(col.verts[btri.z], col.verts[btri.x])));
      const float udist_pre = sqrtf(fmaxf(best_dist_sq, 0.0f));
      if (vdot(vsub(pos, best_closest), bfn) < -0.15f * udist_pre - 1.0e-5f) {
        inside = true;
      }
    }
  }

  const int3 tri = col.tris[best_tri];
  const float thickness = (col.tri_thickness != nullptr) ? col.tri_thickness[best_tri] :
                                                           col.default_thickness;
  const float udist = sqrtf(fmaxf(best_dist_sq, 0.0f));
  res.phi = (inside ? -udist : udist) - thickness;
  res.thickness = thickness;
  res.closest = best_closest;

  const float3 delta = inside ? vsub(best_closest, pos) : vsub(pos, best_closest);
  const float3 face_n = vnorm_safe(
      vcross(vsub(col.verts[tri.y], col.verts[tri.x]), vsub(col.verts[tri.z], col.verts[tri.x])));
  res.normal = (vlen_sq(delta) > 1.0e-18f) ? vnorm_safe(delta, face_n) : face_n;

  res.velocity = vadd(vadd(vmul(col.vert_vels[tri.x], best_bary.x),
                           vmul(col.vert_vels[tri.y], best_bary.y)),
                      vmul(col.vert_vels[tri.z], best_bary.z));
  res.friction = (col.tri_friction != nullptr) ? col.tri_friction[best_tri] : col.default_friction;
  res.bounce = (col.tri_bounce != nullptr) ? col.tri_bounce[best_tri] : col.default_bounce;
  res.stick = (col.tri_stick != nullptr) ? col.tri_stick[best_tri] : col.default_stick;
  res.kill = (col.tri_kill != nullptr) ? (col.tri_kill[best_tri] != 0) : col.default_kill;
  res.collider_id = (col.tri_collider_id != nullptr) ? col.tri_collider_id[best_tri] : -1;
  res.valid = true;
  return res;
}

__device__ __forceinline__ DeviceColliderHit bvh_sample_mesh(const GpuMeshColliderView &col,
                                                             const float3 pos,
                                                             const float max_dist_sq)
{
  DeviceColliderHit res;
  if (!col.enabled || col.num_nodes <= 0 || col.num_tris <= 0) {
    return res;
  }

  const float pad_dist = sqrtf(fmaxf(max_dist_sq, 0.0f));
  const bool near_thin_box =
      col.has_thin_tris &&
      !(pos.x < col.thin_bmin.x - pad_dist || pos.x > col.thin_bmax.x + pad_dist ||
        pos.y < col.thin_bmin.y - pad_dist || pos.y > col.thin_bmax.y + pad_dist ||
        pos.z < col.thin_bmin.z - pad_dist || pos.z > col.thin_bmax.z + pad_dist);
  const bool dual_solid_thin = col.has_thin_tris && col.has_solid_tris && near_thin_box;

  if (!dual_solid_thin) {
    float best_dist_sq = max_dist_sq;
    int best_tri = -1;
    float3 best_closest = pos;
    float3 best_bary = make_float3(1.0f, 0.0f, 0.0f);

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const int ni = stack[--sp];
      const GpuBvhNode node = col.nodes[ni];
      if (point_aabb_dist_sq(pos, node.bmin, node.bmax) >= best_dist_sq) {
        continue;
      }
      if (node.right < 0) {
        const int ti = node.tri_idx;
        const int3 tri = col.tris[ti];
        float3 bary;
        const float3 cp = closest_point_on_tri(
            pos, col.verts[tri.x], col.verts[tri.y], col.verts[tri.z], bary);
        const float dsq = vlen_sq(vsub(cp, pos));
        if (dsq < best_dist_sq) {
          best_dist_sq = dsq;
          best_tri = ti;
          best_closest = cp;
          best_bary = bary;
        }
      }
      else {
        const float dl = point_aabb_dist_sq(pos, col.nodes[node.left].bmin, col.nodes[node.left].bmax);
        const float dr = point_aabb_dist_sq(pos, col.nodes[node.right].bmin, col.nodes[node.right].bmax);
        if (dl < dr) {
          if (dr < best_dist_sq && sp < 63) {
            stack[sp++] = node.right;
          }
          if (dl < best_dist_sq && sp < 63) {
            stack[sp++] = node.left;
          }
        }
        else {
          if (dl < best_dist_sq && sp < 63) {
            stack[sp++] = node.left;
          }
          if (dr < best_dist_sq && sp < 63) {
            stack[sp++] = node.right;
          }
        }
      }
    }

    if (best_tri < 0) {
      return res;
    }
    const bool thin_def = col.has_thin_tris && bvh_is_thin_deformable_tri(col, best_tri);
    return bvh_build_hit_from_tri(
        col, pos, best_tri, best_dist_sq, best_closest, best_bary, !thin_def, col.has_thin_tris);
  }

  /* Dual solid + thin-deformable lookup: keeps solid RBD inside/outside parity and
   * solid_collider_id accurate even inside sagging cloth bowls without allowing water leaks. */
  float best_solid_dsq = max_dist_sq;
  int best_solid_tri = -1;
  float3 best_solid_cp = pos;
  float3 best_solid_bary = make_float3(1.0f, 0.0f, 0.0f);

  float best_thin_dsq = max_dist_sq;
  int best_thin_tri = -1;
  float3 best_thin_cp = pos;
  float3 best_thin_bary = make_float3(1.0f, 0.0f, 0.0f);

  const float thin_cap_dsq =
      fminf(max_dist_sq, (2.0f * col.max_thin_thickness) * (2.0f * col.max_thin_thickness));

  int stack[64];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const int ni = stack[--sp];
    const GpuBvhNode node = col.nodes[ni];
    const float dual_thin = fminf(best_thin_dsq, thin_cap_dsq);
    const float prune_dsq = (best_solid_tri >= 0) ? fmaxf(best_solid_dsq, dual_thin) :
                                                    fminf(best_solid_dsq, best_thin_dsq);
    if (point_aabb_dist_sq(pos, node.bmin, node.bmax) >= prune_dsq) {
      continue;
    }
    if (node.right < 0) {
      const int ti = node.tri_idx;
      const int3 tri = col.tris[ti];
      float3 bary;
      const float3 cp = closest_point_on_tri(
          pos, col.verts[tri.x], col.verts[tri.y], col.verts[tri.z], bary);
      const float dsq = vlen_sq(vsub(cp, pos));
      if (bvh_is_thin_deformable_tri(col, ti)) {
        if (dsq < best_thin_dsq) {
          best_thin_dsq = dsq;
          best_thin_tri = ti;
          best_thin_cp = cp;
          best_thin_bary = bary;
        }
      }
      else if (dsq < best_solid_dsq) {
        best_solid_dsq = dsq;
        best_solid_tri = ti;
        best_solid_cp = cp;
        best_solid_bary = bary;
      }
    }
    else {
      const float dl = point_aabb_dist_sq(pos, col.nodes[node.left].bmin, col.nodes[node.left].bmax);
      const float dr = point_aabb_dist_sq(pos, col.nodes[node.right].bmin, col.nodes[node.right].bmax);
      const float dual_thin2 = fminf(best_thin_dsq, thin_cap_dsq);
      const float p2 = (best_solid_tri >= 0) ? fmaxf(best_solid_dsq, dual_thin2) :
                                               fminf(best_solid_dsq, best_thin_dsq);
      if (dl < dr) {
        if (dr < p2 && sp < 63) {
          stack[sp++] = node.right;
        }
        if (dl < p2 && sp < 63) {
          stack[sp++] = node.left;
        }
      }
      else {
        if (dl < p2 && sp < 63) {
          stack[sp++] = node.left;
        }
        if (dr < p2 && sp < 63) {
          stack[sp++] = node.right;
        }
      }
    }
  }

  if (best_solid_tri < 0 && best_thin_tri < 0) {
    return res;
  }
  if (best_solid_tri < 0) {
    return bvh_build_hit_from_tri(
        col, pos, best_thin_tri, best_thin_dsq, best_thin_cp, best_thin_bary, false, true);
  }
  if (best_thin_tri < 0) {
    return bvh_build_hit_from_tri(
        col, pos, best_solid_tri, best_solid_dsq, best_solid_cp, best_solid_bary, true, true);
  }

  DeviceColliderHit r_solid = bvh_build_hit_from_tri(
      col, pos, best_solid_tri, best_solid_dsq, best_solid_cp, best_solid_bary, true, true);
  const DeviceColliderHit r_thin = bvh_build_hit_from_tri(
      col, pos, best_thin_tri, best_thin_dsq, best_thin_cp, best_thin_bary, false, true);
  if (r_solid.phi <= 0.0f && r_solid.collider_id >= 0) {
    r_solid.phi = fminf(r_solid.phi, r_thin.phi);
    return r_solid;
  }
  return (r_thin.phi < r_solid.phi) ? r_thin : r_solid;
}

__device__ __forceinline__ bool bvh_swept_segment_hit(const GpuMeshColliderView &col,
                                                      const float3 p0,
                                                      const float3 p1,
                                                      float &out_t,
                                                      float3 &out_normal,
                                                      float3 &out_vel,
                                                      float &out_friction,
                                                      float &out_bounce,
                                                      float &out_stick,
                                                      bool &out_kill,
                                                      float *out_thickness = nullptr,
                                                      int32_t *out_collider_id = nullptr)
{
  if (!col.enabled || col.num_nodes <= 0 || col.num_tris <= 0) {
    return false;
  }
  const float3 seg = vsub(p1, p0);
  const float seg_len = vlen(seg);
  if (seg_len < 1.0e-8f) {
    return false;
  }
  const float3 rd = vmul(seg, 1.0f / seg_len);
  const float3 inv_rd = make_float3((fabsf(rd.x) > 1e-12f) ? 1.0f / rd.x : 1.0e12f,
                                    (fabsf(rd.y) > 1e-12f) ? 1.0f / rd.y : 1.0e12f,
                                    (fabsf(rd.z) > 1e-12f) ? 1.0f / rd.z : 1.0e12f);

  float best_t = seg_len;
  int best_tri = -1;
  float best_u = 0.0f;
  float best_v = 0.0f;

  int stack[64];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const int ni = stack[--sp];
    const GpuBvhNode node = col.nodes[ni];
    if (!ray_aabb_hit(p0, inv_rd, best_t, node.bmin, node.bmax)) {
      continue;
    }
    if (node.right < 0) {
      const int ti = node.tri_idx;
      const int3 tri = col.tris[ti];
      float th, uh, vh;
      if (ray_triangle_hit(
              p0, rd, col.verts[tri.x], col.verts[tri.y], col.verts[tri.z], th, uh, vh) &&
          th <= best_t)
      {
        best_t = th;
        best_tri = ti;
        best_u = uh;
        best_v = vh;
      }
    }
    else {
      if (sp < 62) {
        stack[sp++] = node.left;
        stack[sp++] = node.right;
      }
    }
  }

  if (best_tri < 0) {
    return false;
  }

  const int3 tri = col.tris[best_tri];
  float3 n = vnorm_safe(
      vcross(vsub(col.verts[tri.y], col.verts[tri.x]), vsub(col.verts[tri.z], col.verts[tri.x])));
  if (vdot(n, rd) > 0.0f) {
    n = vmul(n, -1.0f);
  }
  const float w0 = 1.0f - best_u - best_v;
  out_t = best_t / seg_len;
  out_normal = n;
  out_vel = vadd(vadd(vmul(col.vert_vels[tri.x], w0), vmul(col.vert_vels[tri.y], best_u)),
                 vmul(col.vert_vels[tri.z], best_v));
  out_friction = (col.tri_friction != nullptr) ? col.tri_friction[best_tri] : col.default_friction;
  out_bounce = (col.tri_bounce != nullptr) ? col.tri_bounce[best_tri] : col.default_bounce;
  out_stick = (col.tri_stick != nullptr) ? col.tri_stick[best_tri] : col.default_stick;
  out_kill = (col.tri_kill != nullptr) ? (col.tri_kill[best_tri] != 0) : col.default_kill;
  if (out_thickness != nullptr) {
    *out_thickness = (col.tri_thickness != nullptr) ? col.tri_thickness[best_tri] :
                                                      col.default_thickness;
  }
  if (out_collider_id != nullptr) {
    *out_collider_id = (col.tri_collider_id != nullptr) ? col.tri_collider_id[best_tri] : -1;
  }
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Particle SoA View & Sparse Tile Hash-Table Kernels
 * \{ */

struct __align__(2) Half3 {
  __half x;
  __half y;
  __half z;
};

__device__ __forceinline__ float3 load_half3(const Half3 *ptr, const int idx)
{
  const Half3 h = ptr[idx];
  return make_float3(__half2float(h.x), __half2float(h.y), __half2float(h.z));
}

__device__ __forceinline__ void store_half3(Half3 *ptr, const int idx, const float3 v)
{
  ptr[idx] = Half3{__float2half_rn(fclamp(v.x, -65000.0f, 65000.0f)),
                   __float2half_rn(fclamp(v.y, -65000.0f, 65000.0f)),
                   __float2half_rn(fclamp(v.z, -65000.0f, 65000.0f))};
}

__global__ void k_pack_float3_to_half3(const float3 *src, Half3 *dst, const int count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    store_half3(dst, i, src[i]);
  }
}

__global__ void k_unpack_half3_to_float3(const Half3 *src, float3 *dst, const int count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = load_half3(src, i);
  }
}

struct DeviceParticlesView {
  int count = 0;
  const int32_t *d_count = nullptr;
  float3 *pos = nullptr;
  float3 *vel = nullptr;
  float3 *vel_ballistic = nullptr;
  int64_t *id = nullptr;
  int32_t *source_index = nullptr;

  Half3 *apic_cx = nullptr;
  Half3 *apic_cy = nullptr;
  Half3 *apic_cz = nullptr;

  float *radius = nullptr;
  float *age = nullptr;
  float *life = nullptr;
  float *vorticity = nullptr;
  float *viscosity = nullptr;
  float *density = nullptr;
  float *divergence = nullptr;
  float *droplet = nullptr;
  float *underresolved = nullptr;
  float *ballistic = nullptr;
  float3 *rest = nullptr;
  float3 *rest2 = nullptr;

  uint8_t *sourced = nullptr;
  uint8_t *alive = nullptr;

  __device__ __forceinline__ int active_count() const
  {
    return (d_count != nullptr) ? *d_count : count;
  }
};

__device__ __forceinline__ void insert_tile_key_atomic(uint64_t *hash_keys,
                                                       const uint32_t hash_mask,
                                                       const uint64_t key,
                                                       int32_t *overflow_flag = nullptr)
{
  uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
  const uint32_t max_probe = (hash_mask < 4096u) ? hash_mask : 4096u;
  for (uint32_t probe = 0; probe <= max_probe; ++probe) {
    const uint64_t existing = hash_keys[slot];
    if (existing == key) {
      return;
    }
    if (existing == EMPTY_TILE_KEY) {
      const unsigned long long prev = atomicCAS(
          reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
          static_cast<unsigned long long>(EMPTY_TILE_KEY),
          static_cast<unsigned long long>(key));
      if (prev == EMPTY_TILE_KEY || prev == key) {
        return;
      }
    }
    slot = (slot + 1u) & hash_mask;
  }
  if (overflow_flag != nullptr) {
    atomicExch(overflow_flag, 1);
  }
}

__global__ void k_fill_empty_hash(uint64_t *hash_keys, int32_t *hash_ids, const uint32_t cap)
{
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < cap) {
    hash_keys[idx] = EMPTY_TILE_KEY;
    hash_ids[idx] = -1;
  }
}

__global__ void k_insert_particle_tiles(const float3 *pos,
                                        const float3 *vel,
                                        const uint8_t *alive,
                                        const int count,
                                        const float3 origin,
                                        const float inv_dx,
                                        const float dt_sub,
                                        const int halo_cells,
                                        const bool clamp_to_box,
                                        const int3 min_tile,
                                        const int3 max_tile,
                                        uint64_t *hash_keys,
                                        const uint32_t hash_mask,
                                        const float3 gravity = make_float3(0.0f, 0.0f, 0.0f),
                                        int32_t *overflow_flag = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if ((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >= count) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const bool valid = (p < count) && (alive == nullptr || alive[p] != 0u);
  int tx0 = 0, tx1 = -1, ty0 = 0, ty1 = -1, tz0 = 0, tz1 = -1;
  if (valid) {
    const float3 x0 = pos[p];
    const float half_dt2 = 0.5f * dt_sub * dt_sub;
    const float3 x1 = vmad(gravity, half_dt2, vmad(vel[p], dt_sub, x0));
    const int c0x = floor_to_int((x0.x - origin.x) * inv_dx);
    const int c0y = floor_to_int((x0.y - origin.y) * inv_dx);
    const int c0z = floor_to_int((x0.z - origin.z) * inv_dx);
    const int c1x = floor_to_int((x1.x - origin.x) * inv_dx);
    const int c1y = floor_to_int((x1.y - origin.y) * inv_dx);
    const int c1z = floor_to_int((x1.z - origin.z) * inv_dx);

    tx0 = floor_div8(min(c0x, c1x) - halo_cells);
    tx1 = floor_div8(max(c0x, c1x) + halo_cells);
    ty0 = floor_div8(min(c0y, c1y) - halo_cells);
    ty1 = floor_div8(max(c0y, c1y) + halo_cells);
    tz0 = floor_div8(min(c0z, c1z) - halo_cells);
    tz1 = floor_div8(max(c0z, c1z) + halo_cells);

    if (clamp_to_box) {
      tx0 = max(tx0, min_tile.x);
      tx1 = min(tx1, max_tile.x);
      ty0 = max(ty0, min_tile.y);
      ty1 = min(ty1, max_tile.y);
      tz0 = max(tz0, min_tile.z);
      tz1 = min(tz1, max_tile.z);
    }
  }
  const bool all_valid = (__ballot_sync(0xFFFFFFFFu, !valid) == 0u);
  if (all_valid) {
    const int ref_tx0 = __shfl_sync(0xFFFFFFFFu, tx0, 0);
    const int ref_tx1 = __shfl_sync(0xFFFFFFFFu, tx1, 0);
    const int ref_ty0 = __shfl_sync(0xFFFFFFFFu, ty0, 0);
    const int ref_ty1 = __shfl_sync(0xFFFFFFFFu, ty1, 0);
    const int ref_tz0 = __shfl_sync(0xFFFFFFFFu, tz0, 0);
    const int ref_tz1 = __shfl_sync(0xFFFFFFFFu, tz1, 0);
    if (__all_sync(0xFFFFFFFFu,
                   tx0 == ref_tx0 && tx1 == ref_tx1 && ty0 == ref_ty0 && ty1 == ref_ty1 &&
                       tz0 == ref_tz0 && tz1 == ref_tz1))
    {
      if (lane == 0) {
        for (int tz = tz0; tz <= tz1; ++tz) {
          for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
              insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz), overflow_flag);
            }
          }
        }
      }
      return;
    }
  }
  if (!valid) {
    return;
  }
  for (int tz = tz0; tz <= tz1; ++tz) {
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz), overflow_flag);
      }
    }
  }
}

__global__ void k_check_particles_covered_by_topo(const DeviceGridTopo topo,
                                                  const float3 *pos,
                                                  const float3 *vel,
                                                  const uint8_t *alive,
                                                  const int count,
                                                  const float dt_sub,
                                                  const int halo_cells,
                                                  const bool clamp_to_box,
                                                  const int3 min_tile,
                                                  const int3 max_tile,
                                                  int32_t *missing_flag,
                                                  const int32_t *d_count = nullptr,
                                                  unsigned *misses = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (d_count != nullptr) ? *d_count : count;
  if ((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >= n) {
    return;
  }

  const int lane = threadIdx.x & 31;
  const bool valid = (p < n) && (alive == nullptr || alive[p] != 0u);
  int base_tx = 0, base_ty = 0, base_tz = 0;
  int tx0 = 0, tx1 = -1, ty0 = 0, ty1 = -1, tz0 = 0, tz1 = -1;
  if (valid) {
    const float3 x0 = pos[p];
    const float3 x1 = vmad(vel[p], dt_sub, x0);
    const int c0x = floor_to_int((x0.x - topo.origin.x) * topo.inv_dx);
    const int c0y = floor_to_int((x0.y - topo.origin.y) * topo.inv_dx);
    const int c0z = floor_to_int((x0.z - topo.origin.z) * topo.inv_dx);
    const int c1x = floor_to_int((x1.x - topo.origin.x) * topo.inv_dx);
    const int c1y = floor_to_int((x1.y - topo.origin.y) * topo.inv_dx);
    const int c1z = floor_to_int((x1.z - topo.origin.z) * topo.inv_dx);

    base_tx = floor_div8(c0x);
    base_ty = floor_div8(c0y);
    base_tz = floor_div8(c0z);
    tx0 = floor_div8(min(c0x, c1x) - halo_cells);
    tx1 = floor_div8(max(c0x, c1x) + halo_cells);
    ty0 = floor_div8(min(c0y, c1y) - halo_cells);
    ty1 = floor_div8(max(c0y, c1y) + halo_cells);
    tz0 = floor_div8(min(c0z, c1z) - halo_cells);
    tz1 = floor_div8(max(c0z, c1z) + halo_cells);

    if (clamp_to_box) {
      tx0 = max(tx0, min_tile.x);
      tx1 = min(tx1, max_tile.x);
      ty0 = max(ty0, min_tile.y);
      ty1 = min(ty1, max_tile.y);
      tz0 = max(tz0, min_tile.z);
      tz1 = min(tz1, max_tile.z);
    }
  }
  const bool all_valid = (__ballot_sync(0xFFFFFFFFu, !valid) == 0u);
  bool do_check = valid;
  if (all_valid) {
    const int ref_tx0 = __shfl_sync(0xFFFFFFFFu, tx0, 0);
    const int ref_tx1 = __shfl_sync(0xFFFFFFFFu, tx1, 0);
    const int ref_ty0 = __shfl_sync(0xFFFFFFFFu, ty0, 0);
    const int ref_ty1 = __shfl_sync(0xFFFFFFFFu, ty1, 0);
    const int ref_tz0 = __shfl_sync(0xFFFFFFFFu, tz0, 0);
    const int ref_tz1 = __shfl_sync(0xFFFFFFFFu, tz1, 0);
    const int ref_btx = __shfl_sync(0xFFFFFFFFu, base_tx, 0);
    const int ref_bty = __shfl_sync(0xFFFFFFFFu, base_ty, 0);
    const int ref_btz = __shfl_sync(0xFFFFFFFFu, base_tz, 0);
    if (__all_sync(0xFFFFFFFFu,
                   tx0 == ref_tx0 && tx1 == ref_tx1 && ty0 == ref_ty0 && ty1 == ref_ty1 &&
                       tz0 == ref_tz0 && tz1 == ref_tz1 && base_tx == ref_btx &&
                       base_ty == ref_bty && base_tz == ref_btz))
    {
      do_check = (lane == 0);
    }
  }
  if (!do_check) {
    return;
  }

  const int base_tid = topo.find_tile(base_tx, base_ty, base_tz);
  const int32_t *nbrs = (base_tid >= 0 && topo.tile_neighbors != nullptr) ?
                            &topo.tile_neighbors[base_tid * NBR_COUNT] :
                            nullptr;
  for (int tz = tz0; tz <= tz1; ++tz) {
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        int tid = -1;
        if (nbrs != nullptr) {
          const int dtx = tx - base_tx;
          const int dty = ty - base_ty;
          const int dtz = tz - base_tz;
          if (dtx >= -1 && dtx <= 1 && dty >= -1 && dty <= 1 && dtz >= -1 && dtz <= 1) {
            tid = nbrs[nbr27_index(dtx, dty, dtz)];
          }
          else {
            tid = topo.find_tile(tx, ty, tz);
          }
        }
        else {
          tid = topo.find_tile(tx, ty, tz);
        }
        if (tid < 0) {
          if (!misses) {
            atomicExch(missing_flag, 1);
            return;
          }
          const int w = max_tile.x - min_tile.x + 1, h = max_tile.y - min_tile.y + 1;
          const int j = tx - min_tile.x + w * (ty - min_tile.y + h * (tz - min_tile.z));
          const unsigned bit = 1u << (j & 31);
          atomicOr(misses + (j >> 5), bit);
          atomicExch(missing_flag, 1);
        }
      }
    }
  }
}

__global__ void k_replay_missed_pages(const unsigned *misses, int words,
                                      int3 lo, int3 hi, uint64_t *keys, unsigned mask,
                                      int32_t *overflow_flag = nullptr)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= words) return;
  const int w = hi.x - lo.x + 1, h = hi.y - lo.y + 1;
  unsigned word = misses[t];
  while (word) {
    const int j = 32 * t + __ffs(word) - 1;
    insert_tile_key_atomic(keys, mask, pack_tile_key(lo.x + j % w, lo.y + j / w % h,
                                                    lo.z + j / (w * h)), overflow_flag);
    word &= word - 1;
  }
}

__global__ void k_insert_tile_coords(const int3 *coords,
                                     const int num_coords,
                                     const bool clamp_to_box,
                                     const int3 min_tile,
                                     const int3 max_tile,
                                     uint64_t *hash_keys,
                                     const uint32_t hash_mask,
                                     int32_t *overflow_flag = nullptr)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_coords) {
    return;
  }
  const int3 tc = coords[idx];
  if (clamp_to_box) {
    if (tc.x < min_tile.x || tc.x > max_tile.x || tc.y < min_tile.y || tc.y > max_tile.y ||
        tc.z < min_tile.z || tc.z > max_tile.z)
    {
      return;
    }
  }
  insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tc.x, tc.y, tc.z), overflow_flag);
}

__global__ void k_insert_active_fluid_tiles(const int3 *prev_coords,
                                            const float *prev_phi_surface,
                                            const int prev_num_tiles,
                                            const float keep_threshold,
                                            const bool implicit_box,
                                            const int3 dom_min_cell,
                                            const int3 dom_max_cell,
                                            uint64_t *hash_keys,
                                            const uint32_t hash_mask,
                                            int32_t *overflow_flag = nullptr)
{
  const int tid = blockIdx.x;
  if (tid >= prev_num_tiles) {
    return;
  }
  __shared__ int s_any;
  if (threadIdx.x == 0) {
    s_any = 0;
  }
  __syncthreads();
  const int3 tc = prev_coords[tid];
  bool check_vox = true;
  if (implicit_box) {
    int lx, ly, lz;
    unpack_local_index(threadIdx.x, lx, ly, lz);
    const int gi = (tc.x << 3) + lx;
    const int gj = (tc.y << 3) + ly;
    const int gk = (tc.z << 3) + lz;
    check_vox = (gi >= dom_min_cell.x && gi < dom_max_cell.x && gj >= dom_min_cell.y &&
                 gj < dom_max_cell.y && gk >= dom_min_cell.z && gk < dom_max_cell.z);
  }
  const int v = (tid << 9) | threadIdx.x;
  if (check_vox && prev_phi_surface[v] < keep_threshold) {
    s_any = 1;
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_any != 0) {
    insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tc.x, tc.y, tc.z), overflow_flag);
  }
}

__global__ void k_insert_box_tiles(const int3 min_tile,
                                   const int3 max_tile,
                                   uint64_t *hash_keys,
                                   const uint32_t hash_mask,
                                   int32_t *overflow_flag = nullptr)
{
  const int nx = max_tile.x - min_tile.x + 1;
  const int ny = max_tile.y - min_tile.y + 1;
  const int nz = max_tile.z - min_tile.z + 1;
  const int total = nx * ny * nz;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int tx = min_tile.x + (idx % nx);
  const int ty = min_tile.y + ((idx / nx) % ny);
  const int tz = min_tile.z + (idx / (nx * ny));
  insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz), overflow_flag);
}

__global__ void k_dilate_hash_tiles(const uint64_t *src_keys,
                                    const uint32_t src_cap,
                                    const int radius,
                                    const bool clamp_to_box,
                                    const int3 min_tile,
                                    const int3 max_tile,
                                    uint64_t *dst_keys,
                                    const uint32_t dst_mask,
                                    int32_t *overflow_flag = nullptr)
{
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= src_cap) {
    return;
  }
  const uint64_t key = src_keys[idx];
  if (key == EMPTY_TILE_KEY) {
    return;
  }
  const int3 tc = unpack_tile_key(key);
  for (int dz = -radius; dz <= radius; ++dz) {
    for (int dy = -radius; dy <= radius; ++dy) {
      for (int dx = -radius; dx <= radius; ++dx) {
        const int nx = tc.x + dx;
        const int ny = tc.y + dy;
        const int nz = tc.z + dz;
        if (clamp_to_box) {
          if (nx < min_tile.x || nx > max_tile.x || ny < min_tile.y || ny > max_tile.y ||
              nz < min_tile.z || nz > max_tile.z)
          {
            continue;
          }
        }
        insert_tile_key_atomic(dst_keys, dst_mask, pack_tile_key(nx, ny, nz), overflow_flag);
      }
    }
  }
}

__global__ void k_mark_valid_hash_slots(const uint64_t *keys,
                                        uint8_t *flags,
                                        const uint32_t cap)
{
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < cap) {
    flags[idx] = (keys[idx] != EMPTY_TILE_KEY) ? 1u : 0u;
  }
}

__global__ void k_populate_tile_table(const uint64_t *sorted_keys,
                                      const int num_tiles,
                                      int3 *tile_coords,
                                      uint64_t *hash_keys,
                                      int32_t *hash_ids,
                                      const uint32_t hash_mask)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const uint64_t key = sorted_keys[tid];
  tile_coords[tid] = unpack_tile_key(key);
  uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const unsigned long long prev = atomicCAS(
        reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
        static_cast<unsigned long long>(EMPTY_TILE_KEY),
        static_cast<unsigned long long>(key));
    if (prev == EMPTY_TILE_KEY || prev == key) {
      hash_ids[slot] = tid;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

__global__ void k_build_tile_neighbors27(const DeviceGridTopo topo, int32_t *tile_neighbors)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  int32_t *dst = tile_neighbors + tid * NBR_COUNT;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        dst[nbr27_index(dx, dy, dz)] = topo.find_tile(tc.x + dx, tc.y + dy, tc.z + dz);
      }
    }
  }
}

__global__ void k_transfer_float_tiles(const DeviceGridTopo dst_topo,
                                       const DeviceGridTopo src_topo,
                                       const float *src_data,
                                       float *dst_data,
                                       const float background)
{
  const int tid = blockIdx.x;
  if (tid >= dst_topo.num_tiles) {
    return;
  }
  __shared__ int s_src_tid;
  if (threadIdx.x == 0) {
    const int3 tc = dst_topo.tile_coords[tid];
    s_src_tid = (src_data != nullptr) ? src_topo.find_tile(tc.x, tc.y, tc.z) : -1;
  }
  __syncthreads();
  const int dst_v = (tid << 9) | threadIdx.x;
  dst_data[dst_v] = (s_src_tid >= 0) ? src_data[(s_src_tid << 9) | threadIdx.x] : background;
}

__global__ void k_transfer_vec3_tiles(const DeviceGridTopo dst_topo,
                                      const DeviceGridTopo src_topo,
                                      const float3 *src_data,
                                      float3 *dst_data,
                                      const float3 background)
{
  const int tid = blockIdx.x;
  if (tid >= dst_topo.num_tiles) {
    return;
  }
  __shared__ int s_src_tid;
  if (threadIdx.x == 0) {
    const int3 tc = dst_topo.tile_coords[tid];
    s_src_tid = (src_data != nullptr) ? src_topo.find_tile(tc.x, tc.y, tc.z) : -1;
  }
  __syncthreads();
  const int dst_v = (tid << 9) | threadIdx.x;
  dst_data[dst_v] = (s_src_tid >= 0) ? src_data[(s_src_tid << 9) | threadIdx.x] : background;
}

__global__ void k_init_waterline_boundary(const DeviceGridTopo topo,
                                          const float *phi_domain,
                                          const float3 gravity,
                                          const float density,
                                          const float waterline_height,
                                          const float3 waterline_origin,
                                          const int8_t waterline_mode,
                                          const float waterline_band,
                                          float *phi_source,
                                          float *phi_velsurface,
                                          float *phi_guidingsurface,
                                          float *phi_pressuresurface,
                                          float *boundary_pressure)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  const float3 pos = topo.cell_center_world(tid, threadIdx.x);
  const float g_mag = vlen(gravity);
  const float3 up = (g_mag > 1.0e-6f) ? vmul(gravity, -1.0f / g_mag) : make_float3(0, 0, 1);
  const float phi_wl = vdot(vsub(pos, waterline_origin), up) - waterline_height;
  const float phi_dom = topo.domain_sdf_at_cell(phi_domain, tid, threadIdx.x);
  const float band_w = fmaxf(waterline_band, 0.5f) * topo.dx;
  /* Populate hydrostatic boundary_pressure 2 cells past waterline_band for theta-interpolation. */
  if (waterline_mode != 0 && phi_dom <= 0.0f && phi_dom >= -(band_w + 2.0f * topo.dx) &&
      phi_wl < 0.0f)
  {
    const float p_hydro = fmaxf(0.0f, -phi_wl * density * g_mag);
    boundary_pressure[v] = fmaxf(boundary_pressure[v], p_hydro);
  }
  /* Active in the perimeter strip `[-band_w, 0]` inside container walls. */
  if (phi_dom <= 0.0f && phi_dom >= -band_w) {
    phi_source[v] = fminf(phi_source[v], phi_wl);
    if (waterline_mode == 0) {
      phi_velsurface[v] = fminf(phi_velsurface[v], phi_wl);
      phi_guidingsurface[v] = fminf(phi_guidingsurface[v], phi_wl);
    }
    else {
      phi_pressuresurface[v] = fminf(phi_pressuresurface[v], phi_wl);
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Particle Binning, Spatial Hash Separation, Rest & Forces (Stages 00-02a)
 * \{ */

__global__ void k_update_rest_attributes(float3 *rest,
                                         float3 *rest2,
                                         const float3 *pos,
                                         const int count,
                                         const bool reset_rest1,
                                         const bool reset_rest2,
                                         const bool dual_rest,
                                         const int32_t *d_count = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (d_count != nullptr) ? *d_count : count;
  if (p >= n) {
    return;
  }
  if (reset_rest1) {
    rest[p] = pos[p];
  }
  if (dual_rest && reset_rest2) {
    rest2[p] = pos[p];
  }
}

__global__ void k_compute_particle_cell_keys(const DeviceGridTopo topo,
                                             const float3 *pos,
                                             const uint8_t *alive,
                                             const int count,
                                             int32_t *keys,
                                             int32_t *indices,
                                             int32_t *particle_voxel,
                                             const int32_t *d_count = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const int n = (d_count != nullptr) ? *d_count : count;
  if (p >= n || (alive != nullptr && alive[p] == 0u)) {
    keys[p] = topo.num_tiles * 512 + 1;
    indices[p] = p;
    if (particle_voxel != nullptr) {
      particle_voxel[p] = -1;
    }
    return;
  }
  const float3 x = pos[p];
  const int ci = floor_to_int((x.x - topo.origin.x) * topo.inv_dx);
  const int cj = floor_to_int((x.y - topo.origin.y) * topo.inv_dx);
  const int ck = floor_to_int((x.z - topo.origin.z) * topo.inv_dx);
  const int v = topo.find_voxel(ci, cj, ck);
  const int total_voxels = topo.num_tiles * TILE_VOXELS;
  keys[p] = (v >= 0) ? v : total_voxels;
  indices[p] = p;
  if (particle_voxel != nullptr) {
    particle_voxel[p] = v;
  }
}

__global__ void k_build_cell_ranges(const int32_t *sorted_keys,
                                    const int count,
                                    const int total_voxels,
                                    int32_t *cell_start,
                                    int32_t *cell_end)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int key = sorted_keys[idx];
  if (key >= total_voxels) {
    return;
  }
  const int prev = (idx > 0) ? sorted_keys[idx - 1] : -1;
  const int next = (idx + 1 < count) ? sorted_keys[idx + 1] : total_voxels;
  if (key != prev) {
    cell_start[key] = idx;
  }
  if (key != next) {
    cell_end[key] = idx + 1;
  }
}

__global__ void k_build_cell_and_tile_ranges(const int32_t *sorted_keys,
                                             const int count,
                                             const int nt,
                                             const int total_voxels,
                                             int32_t *cell_start,
                                             int32_t *cell_end,
                                             int32_t *tile_pt_start,
                                             int32_t *tile_pt_end)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int cur_key = sorted_keys[idx];
  if (cur_key > total_voxels) {
    return;
  }
  const int prev_key = (idx > 0) ? sorted_keys[idx - 1] : -1;
  const int next_key = (idx + 1 < count) ? sorted_keys[idx + 1] : (total_voxels + 1);
  if (cur_key < total_voxels) {
    if (cur_key != prev_key) {
      cell_start[cur_key] = idx;
    }
    if (cur_key != next_key) {
      cell_end[cur_key] = idx + 1;
    }
  }
  const int cur_tid = (cur_key < total_voxels) ? (cur_key >> 9) : nt;
  const int prev_tid = (prev_key >= 0 && prev_key < total_voxels) ?
                           (prev_key >> 9) :
                           ((prev_key == total_voxels) ? nt : -1);
  const int next_tid = (next_key < total_voxels) ? (next_key >> 9) :
                                                   ((next_key == total_voxels) ? nt : -1);
  if (cur_tid != prev_tid) {
    tile_pt_start[cur_tid] = idx;
  }
  if (cur_tid != next_tid) {
    tile_pt_end[cur_tid] = idx + 1;
  }
}

// Keep the radix-sort order and the exact chunk boundaries. Small
// active grids need only one block and no intermediate scan allocation.
__global__ void k_compact_tile_chunks(const int n, const int32_t *starts, const int32_t *ends,
                                      int chunk, int cap, int32_t *tiles, int32_t *begin,
                                      int32_t *end, int32_t *total)
{
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage storage;
  int base = 0;
  for (int t = 0; t < n; t += 256) {
    int b = t + threadIdx.x;
    int s = b < n ? starts[b] : -1;
    int e = b < n ? ends[b] : 0;
    int count = s < 0 || e <= s ? 0 : 1 + (e - s - 1) / chunk;
    int offset, aggregate;
    Scan(storage).ExclusiveSum(count, offset, aggregate);
    for (int j = 0; j < count && base + offset + j < cap; ++j) {
      int slot = base + offset + j;
      tiles[slot] = b;
      begin[slot] = s + j * chunk;
      end[slot] = min(e, s + (j + 1) * chunk);
    }
    base += aggregate;
    __syncthreads();
  }
  if (threadIdx.x == 0) *total = min(base,cap);
}

__global__ void k_reset_bin_ranges(int n, int *start, int *end, int buckets, int *first, int *last)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    start[i] = -1;
    end[i] = 0;
  }
  if (i < buckets) {
    first[i] = -1;
    last[i] = 0;
  }
}

__global__ void k_count_tile_chunks(const int nbuckets,
                                    const int32_t *tile_pt_start,
                                    const int32_t *tile_pt_end,
                                    const int chunk_size,
                                    int32_t *chunk_counts)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nbuckets) {
    return;
  }
  const int s = tile_pt_start[b];
  const int e = tile_pt_end[b];
  const int cnt = (s >= 0 && e > s) ? (e - s) : 0;
  chunk_counts[b] = (cnt > 0) ? ((cnt + chunk_size - 1) / chunk_size) : 0;
}

__global__ void k_fill_tile_chunks(const int nbuckets,
                                   const int32_t *tile_pt_start,
                                   const int32_t *tile_pt_end,
                                   const int32_t *chunk_counts,
                                   const int32_t *chunk_offsets,
                                   const int chunk_size,
                                   const int chunk_cap,
                                   int32_t *chunk_tile_id,
                                   int32_t *chunk_begin,
                                   int32_t *chunk_end,
                                   int32_t *total_chunks_out)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nbuckets) {
    return;
  }
  const int s = tile_pt_start[b];
  const int e = tile_pt_end[b];
  const int nch = chunk_counts[b];
  const int off = chunk_offsets[b];
  if (b == nbuckets - 1 && total_chunks_out != nullptr) {
    *total_chunks_out = min(chunk_cap, off + nch);
  }
  for (int c = 0; c < nch; ++c) {
    const int slot = off + c;
    if (slot >= chunk_cap) {
      break;
    }
    const int beg = s + c * chunk_size;
    chunk_tile_id[slot] = b;
    chunk_begin[slot] = beg;
    chunk_end[slot] = min(e, beg + chunk_size);
  }
}

/* Adjacent x cells map to adjacent buckets. The 27 stencil offsets are
 * distinct even at the minimum table size of 1024. Remote hash aliases
 * still undergo the exact same squared-distance test. */
__device__ __forceinline__ uint32_t separation_bucket(int x, int y, int z, uint32_t mask)
{
  return (uint32_t(x) + uint32_t(y) * 157u + uint32_t(z) * 22813u) & mask;
}

__global__ void k_compute_sep_hash_keys(const float3 *pos,
                                        const int count,
                                        const float inv_h,
                                        const uint32_t table_mask,
                                        uint32_t *bucket_keys,
                                        int32_t *indices)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const int cx = floor_to_int(pos[p].x * inv_h);
  const int cy = floor_to_int(pos[p].y * inv_h);
  const int cz = floor_to_int(pos[p].z * inv_h);
  bucket_keys[p] = separation_bucket(cx, cy, cz, table_mask);
  indices[p] = p;
}

__global__ void k_build_sep_bucket_ranges(const uint32_t *sorted_keys,
                                          const int count,
                                          int32_t *bucket_start,
                                          int32_t *bucket_end,
                                          const float3 *positions,
                                          const int32_t *indices,
                                          float4 *sorted_pos)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int original = indices[idx];
  const float3 p = positions[original];
  sorted_pos[idx] = make_float4(p.x, p.y, p.z, __int_as_float(original));
  const uint32_t key = sorted_keys[idx];
  const bool is_start = (idx == 0) || (sorted_keys[idx - 1] != key);
  const bool is_end = (idx + 1 == count) || (sorted_keys[idx + 1] != key);
  if (is_start) {
    bucket_start[key] = idx;
  }
  if (is_end) {
    bucket_end[key] = idx + 1;
  }
}

__global__ void k_separate_particles_jacobi(const float4 *sorted_pos,
                                            float3 *pos_out,
                                            const int count,
                                            const int32_t *bucket_start,
                                            const int32_t *bucket_end,
                                            const uint32_t table_mask,
                                            const float d_min,
                                            const float inv_h,
                                            const float amount,
                                            const float max_disp,
                                            const DeviceGridTopo topo,
                                            const float *phi_solid,
                                            const float *phi_domain,
                                            const float padding)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  const float4 packed = sorted_pos[index];
  const int p = __float_as_int(packed.w);
  const float3 xp = make_float3(packed.x, packed.y, packed.z);
  const int cx = floor_to_int(xp.x * inv_h);
  const int cy = floor_to_int(xp.y * inv_h);
  const int cz = floor_to_int(xp.z * inv_h);
  const float d_min_sq = d_min * d_min;

  float3 disp = make_float3(0.0f, 0.0f, 0.0f);
  int nbr_count = 0;

  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const uint32_t b =
            separation_bucket(cx + dx, cy + dy, cz + dz, table_mask);
        const int s = bucket_start[b];
        if (s < 0) {
          continue;
        }
        const int limit = min(bucket_end[b], s + 64);
        for (int k = s; k < limit; ++k) {
          if (k == index) {
            continue;
          }
          const float4 other = sorted_pos[k];
          const float3 diff = vsub(xp, make_float3(other.x, other.y, other.z));
          const float dist_sq = vlen_sq(diff);
          if (dist_sq > 1.0e-14f && dist_sq < d_min_sq) {
            const float dist = sqrtf(dist_sq);
            const float push = (d_min - dist) / dist;
            disp.x += diff.x * push;
            disp.y += diff.y * push;
            disp.z += diff.z * push;
            nbr_count++;
          }
        }
      }
    }
  }

  float3 x_new = xp;
  if (nbr_count > 0) {
    const float scale = 0.5f * amount / float(nbr_count);
    disp = vmul(disp, scale);
    const float dlen = vlen(disp);
    if (dlen > max_disp && dlen > 1.0e-12f) {
      disp = vmul(disp, max_disp / dlen);
    }
    x_new = vadd(xp, disp);

    /* Solid SDF push-out guard (leaves velocity strictly untouched). */
    if (phi_solid != nullptr) {
      const float phi_s = topo.sample_cell_scalar(phi_solid, x_new, topo.sdf_background);
      const float margin = 0.02f * topo.dx;
      if (phi_s < margin) {
        const float3 n = vnorm_safe(topo.sample_cell_gradient(phi_solid, x_new, topo.sdf_background));
        x_new = vmad(n, margin - phi_s, x_new);
      }
    }
    /* Closed domain clamp. */
    if (topo.implicit_box_domain) {
      if (topo.closed_bounds_mask & BOUND_X_NEG) {
        x_new.x = fmaxf(x_new.x, topo.domain_min.x + padding);
      }
      if (topo.closed_bounds_mask & BOUND_X_POS) {
        x_new.x = fminf(x_new.x, topo.domain_max.x - padding);
      }
      if (topo.closed_bounds_mask & BOUND_Y_NEG) {
        x_new.y = fmaxf(x_new.y, topo.domain_min.y + padding);
      }
      if (topo.closed_bounds_mask & BOUND_Y_POS) {
        x_new.y = fminf(x_new.y, topo.domain_max.y - padding);
      }
      if (topo.closed_bounds_mask & BOUND_Z_NEG) {
        x_new.z = fmaxf(x_new.z, topo.domain_min.z + padding);
      }
      if (topo.closed_bounds_mask & BOUND_Z_POS) {
        x_new.z = fminf(x_new.z, topo.domain_max.z - padding);
      }
    }
    else if (phi_domain != nullptr) {
      const float pd = topo.domain_sdf_at_world(phi_domain, x_new);
      if (pd > -padding) {
        const float3 g = vnorm_safe(topo.sample_cell_gradient(phi_domain, x_new, topo.sdf_background));
        x_new = vmad(g, -(pd + padding), x_new);
      }
    }
  }
  pos_out[p] = x_new;
}

__global__ void k_apply_particle_forces_and_aging(DeviceParticlesView pt,
                                                  const DeviceGridTopo topo,
                                                  const float3 *force_cell,
                                                  const float3 gravity,
                                                  const float drag,
                                                  const float default_density,
                                                  const bool varying_density,
                                                  const bool enable_age,
                                                  const bool reap_expired,
                                                  const float dt_sub,
                                                  int32_t *has_dead_out = nullptr,
                                                  const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = pt.active_count();
  if (p >= n || (pt.alive != nullptr && pt.alive[p] == 0u)) {
    return;
  }
  if (enable_age && pt.age != nullptr) {
    const float new_age = pt.age[p] + dt_eff;
    pt.age[p] = new_age;
    if (reap_expired && pt.life != nullptr && new_age >= pt.life[p]) {
      pt.alive[p] = 0u;
      pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
      if (has_dead_out != nullptr) {
        *has_dead_out = 1;
      }
      return;
    }
  }
  float3 acc = gravity;
  if (force_cell != nullptr) {
    const float3 fvol = topo.sample_cell_vec3(force_cell, pt.pos[p], make_float3(0, 0, 0));
    const float rho = (varying_density && pt.density != nullptr) ?
                          fmaxf(pt.density[p], 1.0e-3f) :
                          fmaxf(default_density, 1.0e-3f);
    acc = vmad(fvol, 1.0f / rho, acc);
  }
  const float damp = 1.0f / (1.0f + fmaxf(drag, 0.0f) * dt_eff);
  pt.vel[p] = vmul(vmad(acc, dt_eff, pt.vel[p]), damp);
}

__global__ void k_apply_narrowband_volume_forces(const DeviceGridTopo topo,
                                                 const float *phi_surface,
                                                 const float3 *force_cell,
                                                 const float *density_cell,
                                                 float *vel_u,
                                                 float *vel_v,
                                                 float *vel_w,
                                                 const float3 gravity,
                                                 const float drag,
                                                 const float default_density,
                                                 const bool varying_density,
                                                 const float dt_sub,
                                                 const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float damp = 1.0f / (1.0f + fmaxf(drag, 0.0f) * dt_eff);

  int gi = 0, gj = 0, gk = 0;
  const bool check_closed = topo.implicit_box_domain && (topo.closed_bounds_mask != 0);
  if (check_closed) {
    topo.global_coord(tid, local, gi, gj, gk);
  }
  const int3 dmin = topo.domain_min_cell;
  const int3 dmax = topo.domain_max_cell;
  const uint8_t mask = topo.closed_bounds_mask;

  float *vels[3] = {vel_u, vel_v, vel_w};
  const float g_comp[3] = {gravity.x, gravity.y, gravity.z};

  for (int axis = 0; axis < 3; ++axis) {
    if (check_closed) {
      const bool out_x = ((mask & BOUND_X_NEG) && (axis == 0 ? gi <= dmin.x : gi < dmin.x)) ||
                         ((mask & BOUND_X_POS) && gi >= dmax.x);
      const bool out_y = ((mask & BOUND_Y_NEG) && (axis == 1 ? gj <= dmin.y : gj < dmin.y)) ||
                         ((mask & BOUND_Y_POS) && gj >= dmax.y);
      const bool out_z = ((mask & BOUND_Z_NEG) && (axis == 2 ? gk <= dmin.z : gk < dmin.z)) ||
                         ((mask & BOUND_Z_POS) && gk >= dmax.z);
      if (out_x || out_y || out_z) {
        continue;
      }
    }
    const int nbr = topo.lower_cell_across_face(axis, tid, local);
    const float phi_hi = phi_surface[v];
    const float phi_lo = (nbr >= 0) ? phi_surface[nbr] : topo.sdf_background;
    if (fminf(phi_hi, phi_lo) < 0.0f) {
      float acc = g_comp[axis];
      if (force_cell != nullptr) {
        const float3 f0 = force_cell[v];
        const float3 f1 = (nbr >= 0) ? force_cell[nbr] : f0;
        const float f_ax = 0.5f * (vcomp(f0, axis) + vcomp(f1, axis));
        float rho = fmaxf(default_density, 1.0e-3f);
        if (varying_density && density_cell != nullptr) {
          const float r0 = density_cell[v];
          const float r1 = (nbr >= 0) ? density_cell[nbr] : r0;
          rho = fmaxf(0.5f * (r0 + r1), 1.0e-3f);
        }
        acc += f_ax / rho;
      }
      vels[axis][v] = (vels[axis][v] + acc * dt_eff) * damp;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Surface SDF, Narrow-Band Blend & Shared-Memory FIM Reinit (Stage 02c)
 * \{ */

__global__ void k_particles_to_sdf(const DeviceGridTopo topo,
                                   const float3 *pos,
                                   const float *radii,
                                   const int32_t *sorted_indices,
                                   const int32_t *cell_start,
                                   const int32_t *cell_end,
                                   const float uniform_r_eff,
                                   const float min_sdf_radius,
                                   const float max_r_eff,
                                   float *phi_particles)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ int32_t s_cstart[10][10][10];
  __shared__ int32_t s_cend[10][10][10];
  __shared__ int s_has_pts;

  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  if (local == 0) {
    s_has_pts = 0;
  }
  __syncthreads();

  for (int idx = local; idx < 1000; idx += TILE_VOXELS) {
    const int sx = idx % 10;
    const int sy = (idx / 10) % 10;
    const int sz = idx / 100;
    const int ox = sx - 1;
    const int oy = sy - 1;
    const int oz = sz - 1;
    const int ntx = (ox < 0) ? -1 : ((ox >= 8) ? 1 : 0);
    const int nty = (oy < 0) ? -1 : ((oy >= 8) ? 1 : 0);
    const int ntz = (oz < 0) ? -1 : ((oz >= 8) ? 1 : 0);
    const int ntid = s_nbrs[nbr27_index(ntx, nty, ntz)];
    const int nv =
        (ntid >= 0) ? ((ntid << 9) | (ox & 7) | ((oy & 7) << 3) | ((oz & 7) << 6)) : -1;
    if (nv >= 0) {
      const int cs = cell_start[nv];
      s_cstart[sz][sy][sx] = cs;
      s_cend[sz][sy][sx] = (cs >= 0) ? cell_end[nv] : cs;
      if (cs >= 0) {
        s_has_pts = 1;
      }
    }
    else {
      s_cstart[sz][sy][sx] = -1;
      s_cend[sz][sy][sx] = -1;
    }
  }
  __syncthreads();

  if (s_has_pts == 0) {
    phi_particles[v] = topo.sdf_background;
    return;
  }

  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;
  const float3 xc = topo.cell_center_world(tid, local);
  float best_phi = topo.sdf_background;

  /* Search center cell first, then 6 face neighbors, then 20 edge/corner neighbors with
   * exact conservative box-min-distance early skip using max_r_eff! */
  const float box_unit_dsq = 0.249f * topo.dx * topo.dx;
  const float deep_interior_phi = -0.5f * topo.dx;
  {
    const int s = s_cstart[lz + 1][ly + 1][lx + 1];
    if (s >= 0) {
      const int e = min(s_cend[lz + 1][ly + 1][lx + 1], s + 24);
      for (int k = s; k < e; ++k) {
        const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
        const float3 dvec = vsub(xc, pos[p]);
        const float dsq = vlen_sq(dvec);
        const float r_eff = (radii != nullptr) ? fmaxf(radii[p], min_sdf_radius) : uniform_r_eff;
        const float thresh = best_phi + r_eff;
        if (thresh > 0.0f && dsq < thresh * thresh) {
          best_phi = fminf(best_phi, sqrtf(dsq) - r_eff);
        }
      }
    }
  }
  constexpr int face_offs[6][3] = {
      {0, 1, 1}, {2, 1, 1}, {1, 0, 1}, {1, 2, 1}, {1, 1, 0}, {1, 1, 2}};
  if (best_phi > deep_interior_phi && (best_phi + max_r_eff) > 0.0f &&
      box_unit_dsq < (best_phi + max_r_eff) * (best_phi + max_r_eff))
  {
#pragma unroll
    for (int f = 0; f < 6; ++f) {
      if (best_phi <= deep_interior_phi) {
        break;
      }
      const int di = face_offs[f][0];
      const int dj = face_offs[f][1];
      const int dk = face_offs[f][2];
      const int s = s_cstart[lz + dk][ly + dj][lx + di];
      if (s < 0) {
        continue;
      }
      const float thresh = best_phi + max_r_eff;
      if (thresh <= 0.0f || box_unit_dsq >= thresh * thresh) {
        continue;
      }
      const int e = min(s_cend[lz + dk][ly + dj][lx + di], s + 24);
      for (int k = s; k < e; ++k) {
        const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
        const float3 dvec = vsub(xc, pos[p]);
        const float dsq = vlen_sq(dvec);
        const float r_eff = (radii != nullptr) ? fmaxf(radii[p], min_sdf_radius) : uniform_r_eff;
        const float p_thresh = best_phi + r_eff;
        if (p_thresh > 0.0f && dsq < p_thresh * p_thresh) {
          best_phi = fminf(best_phi, sqrtf(dsq) - r_eff);
        }
      }
    }
  }
  const float edge_thresh = best_phi + max_r_eff;
  if (best_phi > deep_interior_phi && edge_thresh > 0.0f &&
      2.0f * box_unit_dsq < edge_thresh * edge_thresh)
  {
    for (int dk = 0; dk <= 2; ++dk) {
      for (int dj = 0; dj <= 2; ++dj) {
        for (int di = 0; di <= 2; ++di) {
          const int axes_away = int(di != 1) + int(dj != 1) + int(dk != 1);
          if (axes_away < 2) {
            continue;
          }
          const int s = s_cstart[lz + dk][ly + dj][lx + di];
          if (s < 0) {
            continue;
          }
          const float thresh = best_phi + max_r_eff;
          if (thresh <= 0.0f || float(axes_away) * box_unit_dsq >= thresh * thresh) {
            continue;
          }
          const int e = min(s_cend[lz + dk][ly + dj][lx + di], s + 24);
          for (int k = s; k < e; ++k) {
            const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
            const float3 dvec = vsub(xc, pos[p]);
            const float dsq = vlen_sq(dvec);
            const float r_eff =
                (radii != nullptr) ? fmaxf(radii[p], min_sdf_radius) : uniform_r_eff;
            const float p_thresh = best_phi + r_eff;
            if (p_thresh > 0.0f && dsq < p_thresh * p_thresh) {
              best_phi = fminf(best_phi, sqrtf(dsq) - r_eff);
            }
          }
        }
      }
    }
  }
  phi_particles[v] = best_phi;
}

__global__ void k_nb_blend_surface(const DeviceGridTopo topo,
                                   const float *phi_particles,
                                   const float *phi_sink,
                                   const bool enable_narrow_band,
                                   const bool has_prev_surface,
                                   float *phi_surface)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  float phi = phi_particles[v];
  if (enable_narrow_band && has_prev_surface) {
    const float eroded_prev = phi_surface[v] + 1.0f * topo.dx;
    phi = fminf(eroded_prev, phi);
  }
  if (phi_sink != nullptr) {
    phi = fmaxf(phi, -phi_sink[v]);
  }
  phi_surface[v] = phi;
}

__global__ void k_mirror_closed_wall_phi(const DeviceGridTopo topo, float *phi)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  const bool x_out = ((topo.closed_bounds_mask & BOUND_X_NEG) && tx0 < topo.domain_min_cell.x) ||
                     ((topo.closed_bounds_mask & BOUND_X_POS) && tx0 + 7 >= topo.domain_max_cell.x);
  const bool y_out = ((topo.closed_bounds_mask & BOUND_Y_NEG) && ty0 < topo.domain_min_cell.y) ||
                     ((topo.closed_bounds_mask & BOUND_Y_POS) && ty0 + 7 >= topo.domain_max_cell.y);
  const bool z_out = ((topo.closed_bounds_mask & BOUND_Z_NEG) && tz0 < topo.domain_min_cell.z) ||
                     ((topo.closed_bounds_mask & BOUND_Z_POS) && tz0 + 7 >= topo.domain_max_cell.z);
  if (!x_out && !y_out && !z_out) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  int ci = gi;
  int cj = gj;
  int ck = gk;
  bool mirrored = false;
  if ((topo.closed_bounds_mask & BOUND_X_NEG) && gi < topo.domain_min_cell.x) {
    ci = topo.domain_min_cell.x;
    mirrored = true;
  }
  if ((topo.closed_bounds_mask & BOUND_X_POS) && gi >= topo.domain_max_cell.x) {
    ci = topo.domain_max_cell.x - 1;
    mirrored = true;
  }
  if ((topo.closed_bounds_mask & BOUND_Y_NEG) && gj < topo.domain_min_cell.y) {
    cj = topo.domain_min_cell.y;
    mirrored = true;
  }
  if ((topo.closed_bounds_mask & BOUND_Y_POS) && gj >= topo.domain_max_cell.y) {
    cj = topo.domain_max_cell.y - 1;
    mirrored = true;
  }
  if ((topo.closed_bounds_mask & BOUND_Z_NEG) && gk < topo.domain_min_cell.z) {
    ck = topo.domain_min_cell.z;
    mirrored = true;
  }
  if ((topo.closed_bounds_mask & BOUND_Z_POS) && gk >= topo.domain_max_cell.z) {
    ck = topo.domain_max_cell.z - 1;
    mirrored = true;
  }
  if (mirrored) {
    const int cv = topo.find_voxel(ci, cj, ck);
    if (cv >= 0) {
      phi[v] = phi[cv];
    }
  }
}

__global__ void k_fim_init_interface(const DeviceGridTopo topo,
                                     const float *phi_in,
                                     float *phi_out,
                                     uint8_t *is_anchor,
                                     const float band_dist)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ float s_phi[10][10][10];
  __shared__ uint8_t s_valid[10][10][10];
  __shared__ int s_has_neg;
  __shared__ int s_has_pos;

  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  if (local == 0) {
    s_has_neg = 0;
    s_has_pos = 0;
  }
  __syncthreads();

  for (int idx = local; idx < 1000; idx += TILE_VOXELS) {
    const int sx = idx % 10;
    const int sy = (idx / 10) % 10;
    const int sz = idx / 100;
    const int ox = sx - 1;
    const int oy = sy - 1;
    const int oz = sz - 1;
    const int ntx = (ox < 0) ? -1 : ((ox >= 8) ? 1 : 0);
    const int nty = (oy < 0) ? -1 : ((oy >= 8) ? 1 : 0);
    const int ntz = (oz < 0) ? -1 : ((oz >= 8) ? 1 : 0);
    const int ntid = s_nbrs[nbr27_index(ntx, nty, ntz)];
    const int nv =
        (ntid >= 0) ? ((ntid << 9) | (ox & 7) | ((oy & 7) << 3) | ((oz & 7) << 6)) : -1;
    if (nv >= 0) {
      const float pv = phi_in[nv];
      s_phi[sz][sy][sx] = pv;
      s_valid[sz][sy][sx] = 1u;
      if (pv < 0.0f) {
        s_has_neg = 1;
      }
      else {
        s_has_pos = 1;
      }
    }
    else {
      s_phi[sz][sy][sx] = 0.0f;
      s_valid[sz][sy][sx] = 0u;
    }
  }
  __syncthreads();

  if (s_has_neg == 0 || s_has_pos == 0) {
    phi_out[v] = (s_has_neg != 0) ? -band_dist : band_dist;
    is_anchor[v] = 0u;
    return;
  }

  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;
  const int sx = lx + 1;
  const int sy = ly + 1;
  const int sz = lz + 1;
  const float p0 = s_phi[sz][sy][sx];
  const bool p0_neg = (p0 < 0.0f);
  const float sgn = p0_neg ? -1.0f : 1.0f;

  constexpr int axis_dirs[3][2][3] = {
      {{-1, 0, 0}, {1, 0, 0}},
      {{0, -1, 0}, {0, 1, 0}},
      {{0, 0, -1}, {0, 0, 1}},
  };
  float inv_d2 = 0.0f;
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    bool axis_cross = false;
    float axis_dist = topo.dx;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int nx = sx + axis_dirs[axis][side][0];
      const int ny = sy + axis_dirs[axis][side][1];
      const int nz = sz + axis_dirs[axis][side][2];
      if (s_valid[nz][ny][nx] == 0u) {
        continue;
      }
      const float pn = s_phi[nz][ny][nx];
      if ((pn < 0.0f) != p0_neg) {
        axis_cross = true;
        const float denom = fabsf(p0) + fabsf(pn);
        const float root_d = (denom > 1.0e-12f) ? (fabsf(p0) * topo.dx / denom) : (0.5f * topo.dx);
        axis_dist = fminf(axis_dist, root_d);
      }
    }
    if (axis_cross) {
      const float clamped = fmaxf(axis_dist, 1.0e-5f * topo.dx);
      inv_d2 += 1.0f / (clamped * clamped);
    }
  }
  if (inv_d2 > 0.0f) {
    const float anchor_d = fclamp(rsqrtf(inv_d2), 1.0e-5f * topo.dx, topo.dx);
    phi_out[v] = sgn * anchor_d;
    is_anchor[v] = 1u;
  }
  else {
    phi_out[v] = sgn * band_dist;
    is_anchor[v] = 0u;
  }
}

__global__ void k_erode_surface_sdf(const int total_voxels,
                                    const float delta_erode,
                                    const float max_bg,
                                    const float *phi_sink,
                                    float *phi_surface)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  float phi = fminf(phi_surface[v] + delta_erode, max_bg);
  if (phi_sink != nullptr) {
    phi = fmaxf(phi, -phi_sink[v]);
  }
  phi_surface[v] = phi;
}

__global__ void k_reset_out_of_domain_phi(const DeviceGridTopo topo,
                                          const float bg,
                                          float *phi_surface)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  if (tx0 >= topo.domain_min_cell.x && tx0 + 7 < topo.domain_max_cell.x &&
      ty0 >= topo.domain_min_cell.y && ty0 + 7 < topo.domain_max_cell.y &&
      tz0 >= topo.domain_min_cell.z && tz0 + 7 < topo.domain_max_cell.z)
  {
    return;
  }
  const int local = threadIdx.x;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  if (!topo.cell_in_box(gi, gj, gk)) {
    phi_surface[(tid << 9) | local] = bg;
  }
}

__global__ void k_finalize_closed_wall_phi_halo(const DeviceGridTopo topo,
                                                const float bg,
                                                float *phi_surface)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles || !topo.implicit_box_domain || topo.closed_bounds_mask == 0) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  if (tx0 >= topo.domain_min_cell.x && tx0 + 7 < topo.domain_max_cell.x &&
      ty0 >= topo.domain_min_cell.y && ty0 + 7 < topo.domain_max_cell.y &&
      tz0 >= topo.domain_min_cell.z && tz0 + 7 < topo.domain_max_cell.z)
  {
    return;
  }
  const int local = threadIdx.x;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  const int3 dmin = topo.domain_min_cell;
  const int3 dmax = topo.domain_max_cell;
  const uint8_t mask = topo.closed_bounds_mask;
  const int v = (tid << 9) | local;

  const bool beyond_one_closed = ((mask & BOUND_X_NEG) && gi < dmin.x - 1) ||
                                 ((mask & BOUND_X_POS) && gi > dmax.x) ||
                                 ((mask & BOUND_Y_NEG) && gj < dmin.y - 1) ||
                                 ((mask & BOUND_Y_POS) && gj > dmax.y) ||
                                 ((mask & BOUND_Z_NEG) && gk < dmin.z - 1) ||
                                 ((mask & BOUND_Z_POS) && gk > dmax.z);
  if (beyond_one_closed) {
    phi_surface[v] = bg;
    return;
  }

  int ci = gi, cj = gj, ck = gk;
  bool in_one_cell_halo = false;
  if ((mask & BOUND_X_NEG) && gi < dmin.x) {
    ci = dmin.x;
    in_one_cell_halo = true;
  }
  else if ((mask & BOUND_X_POS) && gi >= dmax.x) {
    ci = dmax.x - 1;
    in_one_cell_halo = true;
  }
  if ((mask & BOUND_Y_NEG) && gj < dmin.y) {
    cj = dmin.y;
    in_one_cell_halo = true;
  }
  else if ((mask & BOUND_Y_POS) && gj >= dmax.y) {
    cj = dmax.y - 1;
    in_one_cell_halo = true;
  }
  if ((mask & BOUND_Z_NEG) && gk < dmin.z) {
    ck = dmin.z;
    in_one_cell_halo = true;
  }
  else if ((mask & BOUND_Z_POS) && gk >= dmax.z) {
    ck = dmax.z - 1;
    in_one_cell_halo = true;
  }
  if (in_one_cell_halo) {
    const int cv = topo.find_voxel(ci, cj, ck);
    phi_surface[v] = (cv >= 0) ? phi_surface[cv] : bg;
  }
}

__global__ void k_zero_closed_outer_mac_vel(
    const DeviceGridTopo topo, float *vel_u, float *vel_v, float *vel_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles || !topo.implicit_box_domain || topo.closed_bounds_mask == 0) {
    return;
  }
  const int local = threadIdx.x;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  const int3 dmin = topo.domain_min_cell;
  const int3 dmax = topo.domain_max_cell;
  const uint8_t mask = topo.closed_bounds_mask;
  const int v = (tid << 9) | local;

  if (((mask & BOUND_X_NEG) && gi <= dmin.x) || ((mask & BOUND_X_POS) && gi >= dmax.x) ||
      ((mask & BOUND_Y_NEG) && gj < dmin.y) || ((mask & BOUND_Y_POS) && gj >= dmax.y) ||
      ((mask & BOUND_Z_NEG) && gk < dmin.z) || ((mask & BOUND_Z_POS) && gk >= dmax.z))
  {
    vel_u[v] = 0.0f;
  }
  if (((mask & BOUND_X_NEG) && gi < dmin.x) || ((mask & BOUND_X_POS) && gi >= dmax.x) ||
      ((mask & BOUND_Y_NEG) && gj <= dmin.y) || ((mask & BOUND_Y_POS) && gj >= dmax.y) ||
      ((mask & BOUND_Z_NEG) && gk < dmin.z) || ((mask & BOUND_Z_POS) && gk >= dmax.z))
  {
    vel_v[v] = 0.0f;
  }
  if (((mask & BOUND_X_NEG) && gi < dmin.x) || ((mask & BOUND_X_POS) && gi >= dmax.x) ||
      ((mask & BOUND_Y_NEG) && gj < dmin.y) || ((mask & BOUND_Y_POS) && gj >= dmax.y) ||
      ((mask & BOUND_Z_NEG) && gk <= dmin.z) || ((mask & BOUND_Z_POS) && gk >= dmax.z))
  {
    vel_w[v] = 0.0f;
  }
}

/** Single-pass fast local interface SDF finalizer for `!enable_narrow_band && surface_tension <= 0`:
 * extrapolates 1 axial air ring around `phi < 0` for GFM `theta`, applies erosion + sink + domain clip. */
__global__ void k_finalize_local_surface_sdf(const DeviceGridTopo topo,
                                             const float *phi_particles,
                                             const float *phi_sink,
                                             const float delta_erode,
                                             const float max_bg,
                                             float *phi_surface)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ float s_phi[10][10][10];
  __shared__ int s_has_fluid;

  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  if (local == 0) {
    s_has_fluid = 0;
  }
  __syncthreads();

  for (int idx = local; idx < 1000; idx += TILE_VOXELS) {
    const int sx = idx % 10;
    const int sy = (idx / 10) % 10;
    const int sz = idx / 100;
    const int ox = sx - 1;
    const int oy = sy - 1;
    const int oz = sz - 1;
    const int ntx = (ox < 0) ? -1 : ((ox >= 8) ? 1 : 0);
    const int nty = (oy < 0) ? -1 : ((oy >= 8) ? 1 : 0);
    const int ntz = (oz < 0) ? -1 : ((oz >= 8) ? 1 : 0);
    const int ntid = s_nbrs[nbr27_index(ntx, nty, ntz)];
    const int nv =
        (ntid >= 0) ? ((ntid << 9) | (ox & 7) | ((oy & 7) << 3) | ((oz & 7) << 6)) : -1;
    const float pv = (nv >= 0) ? phi_particles[nv] : topo.sdf_background;
    s_phi[sz][sy][sx] = pv;
    if (pv < 0.0f) {
      s_has_fluid = 1;
    }
  }
  __syncthreads();

  if (s_has_fluid == 0 && phi_sink == nullptr) {
    phi_surface[v] = topo.sdf_background;
    return;
  }

  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;
  float p0 = s_phi[lz + 1][ly + 1][lx + 1];
  if (p0 >= 0.0f && s_has_fluid != 0) {
    const float nmin = fminf(fminf(s_phi[lz + 1][ly + 1][lx], s_phi[lz + 1][ly + 1][lx + 2]),
                             fminf(fminf(s_phi[lz + 1][ly][lx + 1], s_phi[lz + 1][ly + 2][lx + 1]),
                                   fminf(s_phi[lz][ly + 1][lx + 1], s_phi[lz + 2][ly + 1][lx + 1])));
    if (nmin < 0.0f) {
      p0 = fminf(p0, nmin + topo.dx);
    }
  }
  p0 = fminf(p0 + delta_erode, max_bg);
  if (phi_sink != nullptr) {
    p0 = fmaxf(p0, -phi_sink[v]);
  }
  if (topo.implicit_box_domain) {
    int gi, gj, gk;
    topo.global_coord(tid, local, gi, gj, gk);
    if (!topo.cell_in_box(gi, gj, gk)) {
      p0 = topo.sdf_background;
    }
  }
  phi_surface[v] = p0;
}

__device__ __forceinline__ float solve_eikonal_3d(float a, float b, float c, const float dx)
{
  /* Sort so a <= b <= c. */
  if (a > b) {
    const float t = a;
    a = b;
    b = t;
  }
  if (b > c) {
    const float t = b;
    b = c;
    c = t;
  }
  if (a > b) {
    const float t = a;
    a = b;
    b = t;
  }
  float u = a + dx;
  if (u <= b) {
    return u;
  }
  const float d2 = 2.0f * dx * dx - (a - b) * (a - b);
  if (d2 >= 0.0f) {
    u = 0.5f * (a + b + sqrtf(d2));
    if (u <= c) {
      return u;
    }
  }
  const float s = a + b + c;
  const float d3 = s * s - 3.0f * (a * a + b * b + c * c - dx * dx);
  if (d3 >= 0.0f) {
    return (s + sqrtf(d3)) * (1.0f / 3.0f);
  }
  return u;
}

/** 10x10x10 shared-memory halo FIM Eikonal sweep (512 threads = 8x8x8 tile) with constant-tile skip. */
__global__ void k_fim_eikonal_sweep(const DeviceGridTopo topo,
                                    const float *phi_in,
                                    const uint8_t *is_anchor,
                                    float *phi_out,
                                    const float band_dist)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ float s_phi[10 * 10 * 10];
  __shared__ int s_has_near_band;

  const int local = threadIdx.x;
  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  if (local == 0) {
    s_has_near_band = 0;
  }
  __syncthreads();

  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;
  const int v = (tid << 9) | local;
  const float p0 = phi_in[v];
  s_phi[(lz + 1) * 100 + (ly + 1) * 10 + (lx + 1)] = p0;
  bool local_near = (fabsf(p0) < band_dist);

  /* Load 6 halo faces via s_nbrs (0 global tile_neighbors lookups). */
  if (lx == 0) {
    const int ntid = s_nbrs[nbr27_index(-1, 0, 0)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | 7 | (ly << 3) | (lz << 6)] : band_dist;
    s_phi[(lz + 1) * 100 + (ly + 1) * 10 + 0] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (lx == 7) {
    const int ntid = s_nbrs[nbr27_index(1, 0, 0)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | 0 | (ly << 3) | (lz << 6)] : band_dist;
    s_phi[(lz + 1) * 100 + (ly + 1) * 10 + 9] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (ly == 0) {
    const int ntid = s_nbrs[nbr27_index(0, -1, 0)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | lx | (7 << 3) | (lz << 6)] : band_dist;
    s_phi[(lz + 1) * 100 + 0 * 10 + (lx + 1)] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (ly == 7) {
    const int ntid = s_nbrs[nbr27_index(0, 1, 0)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | lx | (0 << 3) | (lz << 6)] : band_dist;
    s_phi[(lz + 1) * 100 + 9 * 10 + (lx + 1)] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (lz == 0) {
    const int ntid = s_nbrs[nbr27_index(0, 0, -1)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | lx | (ly << 3) | (7 << 6)] : band_dist;
    s_phi[0 * 100 + (ly + 1) * 10 + (lx + 1)] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (lz == 7) {
    const int ntid = s_nbrs[nbr27_index(0, 0, 1)];
    const float pv = (ntid >= 0) ? phi_in[(ntid << 9) | lx | (ly << 3) | (0 << 6)] : band_dist;
    s_phi[9 * 100 + (ly + 1) * 10 + (lx + 1)] = pv;
    local_near = local_near || (fabsf(pv) < band_dist);
  }
  if (local_near) {
    s_has_near_band = 1;
  }
  __syncthreads();

  const bool is_neg = (p0 < 0.0f);
  const float sgn = is_neg ? -1.0f : 1.0f;
  if (s_has_near_band == 0) {
    phi_out[v] = sgn * fminf(fabsf(p0), band_dist);
    return;
  }
  if (is_anchor[v] != 0u) {
    phi_out[v] = p0;
    return;
  }
  auto same_sign_abs = [is_neg, band_dist](const float nval) -> float {
    return ((nval < 0.0f) != is_neg) ? band_dist : fabsf(nval);
  };
  const int sx = lx + 1;
  const int sy = ly + 1;
  const int sz = lz + 1;
  const float ax = fminf(same_sign_abs(s_phi[sz * 100 + sy * 10 + (sx - 1)]),
                         same_sign_abs(s_phi[sz * 100 + sy * 10 + (sx + 1)]));
  const float ay = fminf(same_sign_abs(s_phi[sz * 100 + (sy - 1) * 10 + sx]),
                         same_sign_abs(s_phi[sz * 100 + (sy + 1) * 10 + sx]));
  const float az = fminf(same_sign_abs(s_phi[(sz - 1) * 100 + sy * 10 + sx]),
                         same_sign_abs(s_phi[(sz + 1) * 100 + sy * 10 + sx]));
  const float solved = fminf(band_dist, solve_eikonal_3d(ax, ay, az, topo.dx));
  phi_out[v] = sgn * fminf(fabsf(p0), solved);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU BVH Refit & Multi-Collider Rasterization (Stage 02d)
 * \{ */

__global__ void k_interp_collider_verts(const float3 *prev_pos,
                                        const float3 *curr_pos,
                                        float3 *out_pos,
                                        const int num_verts,
                                        const float alpha,
                                        const float *d_alpha = nullptr)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float a = fclamp((d_alpha != nullptr) ? *d_alpha : alpha, 0.0f, 1.0f);
  out_pos[i] = vmix(prev_pos[i], curr_pos[i], a);
}

__global__ void k_bvh_refit_leaves(GpuBvhNode *nodes,
                                   const float3 *verts,
                                   const int3 *tris,
                                   const int num_nodes,
                                   int32_t *visit_flags)
{
  const int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= num_nodes) {
    return;
  }
  visit_flags[ni] = 0;
  if (nodes[ni].right >= 0) {
    return;
  }
  const int3 tri = tris[nodes[ni].tri_idx];
  const float3 a = verts[tri.x];
  const float3 b = verts[tri.y];
  const float3 c = verts[tri.z];
  nodes[ni].bmin = make_float3(fminf(fminf(a.x, b.x), c.x),
                               fminf(fminf(a.y, b.y), c.y),
                               fminf(fminf(a.z, b.z), c.z));
  nodes[ni].bmax = make_float3(fmaxf(fmaxf(a.x, b.x), c.x),
                               fmaxf(fmaxf(a.y, b.y), c.y),
                               fmaxf(fmaxf(a.z, b.z), c.z));
}

__global__ void k_bvh_refit_bottom_up(GpuBvhNode *nodes,
                                      const int num_nodes,
                                      int32_t *visit_flags)
{
  const int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= num_nodes || nodes[ni].right >= 0) {
    return;
  }
  int cur = nodes[ni].parent;
  while (cur >= 0) {
    __threadfence();
    if (atomicAdd(&visit_flags[cur], 1) == 0) {
      return;
    }
    const int l = nodes[cur].left;
    const int r = nodes[cur].right;
    const float3 lmin = make_float3(__ldcg(&nodes[l].bmin.x),
                                    __ldcg(&nodes[l].bmin.y),
                                    __ldcg(&nodes[l].bmin.z));
    const float3 lmax = make_float3(__ldcg(&nodes[l].bmax.x),
                                    __ldcg(&nodes[l].bmax.y),
                                    __ldcg(&nodes[l].bmax.z));
    const float3 rmin = make_float3(__ldcg(&nodes[r].bmin.x),
                                    __ldcg(&nodes[r].bmin.y),
                                    __ldcg(&nodes[r].bmin.z));
    const float3 rmax = make_float3(__ldcg(&nodes[r].bmax.x),
                                    __ldcg(&nodes[r].bmax.y),
                                    __ldcg(&nodes[r].bmax.z));
    nodes[cur].bmin = make_float3(fminf(lmin.x, rmin.x),
                                  fminf(lmin.y, rmin.y),
                                  fminf(lmin.z, rmin.z));
    nodes[cur].bmax = make_float3(fmaxf(lmax.x, rmax.x),
                                  fmaxf(lmax.y, rmax.y),
                                  fmaxf(lmax.z, rmax.z));
    __threadfence();
    cur = nodes[cur].parent;
  }
}

__global__ void k_rasterize_colliders_tiles(const DeviceGridTopo topo,
                                            const GpuMeshColliderView mesh_col,
                                            const float *phi_solid_vdb,
                                            const float3 *solid_vel_vdb,
                                            const float pad_dist,
                                            float *phi_solid,
                                            float3 *solid_vel_cell,
                                            int32_t *solid_collider_id = nullptr)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  float phi = (phi_solid_vdb != nullptr) ? phi_solid_vdb[v] : topo.sdf_background;
  float3 svel = (solid_vel_vdb != nullptr) ? solid_vel_vdb[v] : make_float3(0.0f, 0.0f, 0.0f);
  int32_t cid = -1;

  if (mesh_col.enabled && mesh_col.num_tris > 0) {
    float3 col_bmin, col_bmax;
    mesh_col.root_bounds(col_bmin, col_bmax);
    const int3 tc = topo.tile_coords[tid];
    const float3 tmin = make_float3(topo.origin.x + float(tc.x << 3) * topo.dx,
                                    topo.origin.y + float(tc.y << 3) * topo.dx,
                                    topo.origin.z + float(tc.z << 3) * topo.dx);
    const float3 tmax = vadd(tmin, make_float3(8.0f * topo.dx, 8.0f * topo.dx, 8.0f * topo.dx));
    const bool tile_overlaps = !(tmax.x < col_bmin.x - pad_dist ||
                                 tmin.x > col_bmax.x + pad_dist ||
                                 tmax.y < col_bmin.y - pad_dist ||
                                 tmin.y > col_bmax.y + pad_dist ||
                                 tmax.z < col_bmin.z - pad_dist ||
                                 tmin.z > col_bmax.z + pad_dist);
    if (tile_overlaps) {
      const float3 pos = topo.cell_center_world(tid, local);
      const DeviceColliderHit hit = bvh_sample_mesh(mesh_col, pos, pad_dist * pad_dist);
      if (hit.valid && hit.phi < phi) {
        phi = hit.phi;
        svel = hit.velocity;
        cid = hit.collider_id;
      }
    }
  }

  phi_solid[v] = phi;
  solid_vel_cell[v] = svel;
  if (solid_collider_id != nullptr) {
    solid_collider_id[v] = cid;
  }
}

__global__ void k_compute_solid_face_vels(const DeviceGridTopo topo,
                                          const float3 *solid_vel_cell,
                                          float *solid_u,
                                          float *solid_v,
                                          float *solid_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float3 vc = solid_vel_cell[v];

  const int nx = topo.neighbor_voxel(tid, local, -1, 0, 0);
  const int ny = topo.neighbor_voxel(tid, local, 0, -1, 0);
  const int nz = topo.neighbor_voxel(tid, local, 0, 0, -1);

  solid_u[v] = 0.5f * (vc.x + ((nx >= 0) ? solid_vel_cell[nx].x : vc.x));
  solid_v[v] = 0.5f * (vc.y + ((ny >= 0) ? solid_vel_cell[ny].y : vc.y));
  solid_w[v] = 0.5f * (vc.z + ((nz >= 0) ? solid_vel_cell[nz].z : vc.z));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name P2G Transfer (MAC APIC / FLIP / PIC), NB Blend & Vorticity (Stage 02e)
 * \{ */

template<bool USE_APIC>
__device__ __forceinline__ void p2g_scatter_mac_segment(
    const int first,
    const int limit,
    const DeviceGridTopo topo,
    const DeviceParticlesView pt,
    const int32_t *sorted_order,
    const int32_t *sorted_keys,
    const int total_voxels,
    const bool varying_density,
    const float default_density,
    float *vel_u,
    float *vel_v,
    float *vel_w,
    float *w_u,
    float *w_v,
    float *w_w)
{
  const int tid = first + threadIdx.x;
  const int act_n = pt.active_count();
  const int loop_n = min(limit, act_n);
  if ((first + (threadIdx.x & ~31)) >= loop_n) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ int32_t s_nb27[8][NBR_COUNT];

  const int p = (tid < loop_n) ? ((sorted_order != nullptr) ? sorted_order[tid] : tid) : 0;
  const bool valid_p =
      (tid < loop_n) && (p >= 0) && (p < act_n) && (pt.alive == nullptr || pt.alive[p] != 0u);
  const float3 xp = valid_p ? pt.pos[p] : make_float3(0.0f, 0.0f, 0.0f);
  const int p_key = (valid_p && sorted_keys != nullptr) ? sorted_keys[tid] : total_voxels;
  const int bt = (valid_p && p_key >= 0 && p_key < total_voxels) ? (p_key >> 9) : -1;

  const uint32_t valid_bt_mask = __ballot_sync(0xFFFFFFFFu, bt >= 0);
  bool uniform_bt = false;
  int gx0 = 0;
  int gy0 = 0;
  int gz0 = 0;
  if (valid_bt_mask != 0u) {
    const int lead_lane = __ffs(valid_bt_mask) - 1;
    const int bt0 = __shfl_sync(0xFFFFFFFFu, bt, lead_lane);
    uniform_bt = __all_sync(0xFFFFFFFFu, (bt < 0) || (bt == bt0));
    if (uniform_bt) {
      __syncwarp(); /* Finish the previous segment before replacing the neighborhood. */
      if (lane < NBR_COUNT) {
        s_nb27[warp][lane] = topo.tile_neighbors[bt0 * NBR_COUNT + lane];
      }
      const int3 tc = topo.tile_coords[bt0];
      gx0 = tc.x << 3;
      gy0 = tc.y << 3;
      gz0 = tc.z << 3;
      __syncwarp();
    }
  }

  const float3 vp = valid_p ? pt.vel[p] : make_float3(0.0f, 0.0f, 0.0f);
  const float mp = valid_p ? ((varying_density && pt.density != nullptr) ?
                                  fmaxf(pt.density[p], 1.0e-3f) :
                                  1.0f) :
                             0.0f;

  const uint32_t lower_inclusive = (lane == 31) ? 0xFFFFFFFFu : ((2u << lane) - 1u);
  float *v_dst[3] = {vel_u, vel_v, vel_w};
  float *w_dst[3] = {w_u, w_v, w_w};

  const float fx_p = (xp.x - topo.origin.x) * topo.inv_dx;
  const float fy_p = (xp.y - topo.origin.y) * topo.inv_dx;
  const float fz_p = (xp.z - topo.origin.z) * topo.inv_dx;

#pragma unroll 1
  for (int axis = 0; axis < 3; ++axis) {
    const float fx = (axis == 0) ? fx_p : (fx_p - 0.5f);
    const float fy = (axis == 1) ? fy_p : (fy_p - 0.5f);
    const float fz = (axis == 2) ? fz_p : (fz_p - 0.5f);
    const int bx = valid_p ? (floor_to_int(fx + 0.5f) - 1) : 0;
    const int by = valid_p ? (floor_to_int(fy + 0.5f) - 1) : 0;
    const int bz = valid_p ? (floor_to_int(fz + 0.5f) - 1) : 0;
    float wx[3], wy[3], wz[3];
#pragma unroll
    for (int o = 0; o < 3; ++o) {
      wx[o] = valid_p ? bspline_n2(fx - float(bx + o)) : 0.0f;
      wy[o] = valid_p ? bspline_n2(fy - float(by + o)) : 0.0f;
      wz[o] = valid_p ? bspline_n2(fz - float(bz + o)) : 0.0f;
    }
    const float v_axis = vcomp(vp, axis);
    const Half3 *c_ptr = (axis == 0) ? pt.apic_cx : ((axis == 1) ? pt.apic_cy : pt.apic_cz);
    const float3 c_row = (valid_p && USE_APIC && c_ptr != nullptr) ? load_half3(c_ptr, p) :
                                                                     make_float3(0, 0, 0);

    const uint64_t bkey = valid_p ? ((uint64_t(uint32_t(bx + 32768) & 0xFFFFFu) << 40) |
                                     (uint64_t(uint32_t(by + 32768) & 0xFFFFFu) << 20) |
                                     uint64_t(uint32_t(bz + 32768) & 0xFFFFFu)) :
                                    (0x8000000000000000ULL | uint64_t(lane));
    const uint64_t prev_key = __shfl_up_sync(0xFFFFFFFFu, bkey, 1);
    const bool is_head = (lane == 0) || (bkey != prev_key);
    const uint32_t head_bits = __ballot_sync(0xFFFFFFFFu, is_head);
    const uint32_t tail_bits = (head_bits >> 1) | 0x80000000u;
    const bool is_tail = ((tail_bits >> lane) & 1u) != 0u;
    const int seg_head = 31 - __clz(head_bits & lower_inclusive);

    const bool fast_lut = uniform_bt && (bt >= 0) && (uint32_t(bx - gx0 + 8) <= 16u) &&
                          (uint32_t(by - gy0 + 8) <= 16u) && (uint32_t(bz - gz0 + 8) <= 16u);

#pragma unroll
    for (int oz = 0; oz < 3; ++oz) {
      const float dz_w = USE_APIC ? ((float(bz + oz) - fz) * topo.dx) : 0.0f;
      const int rz = (bz + oz) - gz0;
      const int dtz9 = (rz < 0) ? 0 : ((rz >= 8) ? 18 : 9);
      const int lz6 = (rz & 7) << 6;
#pragma unroll
      for (int oy = 0; oy < 3; ++oy) {
        const float wyz = wy[oy] * wz[oz];
        const float dy_w = USE_APIC ? ((float(by + oy) - fy) * topo.dx) : 0.0f;
        const int ry = (by + oy) - gy0;
        const int dty3 = (ry < 0) ? 0 : ((ry >= 8) ? 6 : 3);
        const int l_yz = ((ry & 7) << 3) | lz6;
        const int n_yz = dtz9 + dty3;
#pragma unroll
        for (int ox = 0; ox < 3; ++ox) {
          const float w = wx[ox] * wyz;
          float u_contrib = v_axis;
          if constexpr (USE_APIC) {
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            u_contrib += vdot(c_row, make_float3(dx_w, dy_w, dz_w));
          }
          float sw = valid_p ? (mp * w) : 0.0f;
          float swu = valid_p ? (sw * u_contrib) : 0.0f;
#pragma unroll
          for (int delta = 1; delta <= 16; delta <<= 1) {
            const float ow = __shfl_up_sync(0xFFFFFFFFu, sw, delta);
            const float owu = __shfl_up_sync(0xFFFFFFFFu, swu, delta);
            if (lane >= seg_head + delta) {
              sw += ow;
              swu += owu;
            }
          }
          if (is_tail && valid_p && sw > 0.0f) {
            int v = -1;
            if (fast_lut) {
              const int rx = (bx + ox) - gx0;
              const int dtx = (rx < 0) ? 0 : ((rx >= 8) ? 2 : 1);
              const int ntid = s_nb27[warp][n_yz + dtx];
              if (ntid >= 0) {
                v = (ntid << 9) | (rx & 7) | l_yz;
              }
            }
            else {
              v = topo.find_voxel(bx + ox, by + oy, bz + oz);
            }
            if (v >= 0) {
              atomicAdd(&v_dst[axis][v], swu);
              atomicAdd(&w_dst[axis][v], sw);
            }
          }
        }
      }
    }
  }
  (void)default_density;
}

template<bool USE_APIC>
__launch_bounds__(256, 4) __global__ void k_p2g_scatter_mac_bspline_fast(
    const DeviceGridTopo topo,
    const DeviceParticlesView pt,
    const int32_t *sorted_order,
    const int32_t *sorted_keys,
    const int total_voxels,
    const bool varying_density,
    const float default_density,
    float *vel_u,
    float *vel_v,
    float *vel_w,
    float *w_u,
    float *w_v,
    float *w_w)
{
  p2g_scatter_mac_segment<USE_APIC>(blockIdx.x * blockDim.x,
                                    pt.count,
                                    topo, pt, sorted_order, sorted_keys, total_voxels,
                                    varying_density, default_density, vel_u, vel_v, vel_w, w_u, w_v, w_w);
}

template<bool USE_APIC>
__launch_bounds__(256, 3) __global__ void k_p2g_scatter_mac_bspline_tile_smem(
    const DeviceGridTopo topo,
    const DeviceParticlesView pt,
    const int32_t *sorted_order,
    const int32_t *sorted_keys,
    const int32_t *chunk_tile_id,
    const int32_t *chunk_begin,
    const int32_t *chunk_end,
    const int32_t *total_chunks_ptr,
    const bool varying_density,
    const float default_density,
    float *vel_u,
    float *vel_v,
    float *vel_w,
    float *w_u,
    float *w_v,
    float *w_w)
{
  (void)default_density;
  const int cid = blockIdx.x;
  if (total_chunks_ptr == nullptr || cid >= *total_chunks_ptr) {
    return;
  }
  const int tid_tile = chunk_tile_id[cid];
  const int begin = chunk_begin[cid];
  const int end = chunk_end[cid];
  if (begin >= end) {
    return;
  }

  /* Select the transfer per sorted chunk, without a host readback. Empty
   * and sparse cells benefit from a shared tile. Dense runs of equal keys
   * favor warp aggregation, particularly with APIC affine velocities. */
  if (USE_APIC && sorted_keys != nullptr && tid_tile >= 0 && tid_tile < topo.num_tiles &&
      end - begin >= 128 && end - begin <= 512) {
    int starts = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int idx = begin + threadIdx.x + 256 * j;
      starts += idx < end && (idx == begin || sorted_keys[idx] != sorted_keys[idx - 1]);
    }
    int occupied = __syncthreads_count(starts != 0);
    occupied += __syncthreads_count(starts == 2);
    if (occupied > 0 && end - begin >= occupied * 8) {
      for (int first = begin; first < end; first += 256) {
        p2g_scatter_mac_segment<USE_APIC>(first, end, topo, pt, sorted_order, sorted_keys,
                                          topo.num_tiles * TILE_VOXELS, varying_density,
                                          default_density, vel_u, vel_v, vel_w, w_u, w_v, w_w);
      }
      return;
    }
  }

  float *v_dst[3] = {vel_u, vel_v, vel_w};
  float *w_dst[3] = {w_u, w_v, w_w};
  const int act_n = pt.active_count();

  if (tid_tile < 0 || tid_tile >= topo.num_tiles) {
    for (int idx = begin + threadIdx.x; idx < end; idx += 256) {
      const int p = sorted_order[idx];
      if (p < 0 || p >= act_n || (pt.alive != nullptr && pt.alive[p] == 0u)) {
        continue;
      }
      const float3 xp = pt.pos[p];
      const float3 vp = pt.vel[p];
      const float mp = (varying_density && pt.density != nullptr) ? fmaxf(pt.density[p], 1.0e-3f) :
                                                                    1.0f;
      const float fx_p = (xp.x - topo.origin.x) * topo.inv_dx;
      const float fy_p = (xp.y - topo.origin.y) * topo.inv_dx;
      const float fz_p = (xp.z - topo.origin.z) * topo.inv_dx;
      for (int axis = 0; axis < 3; ++axis) {
        const float fx = (axis == 0) ? fx_p : (fx_p - 0.5f);
        const float fy = (axis == 1) ? fy_p : (fy_p - 0.5f);
        const float fz = (axis == 2) ? fz_p : (fz_p - 0.5f);
        const int bx = floor_to_int(fx + 0.5f) - 1;
        const int by = floor_to_int(fy + 0.5f) - 1;
        const int bz = floor_to_int(fz + 0.5f) - 1;
        float wx[3], wy[3], wz[3];
#pragma unroll
        for (int o = 0; o < 3; ++o) {
          wx[o] = bspline_n2(fx - float(bx + o));
          wy[o] = bspline_n2(fy - float(by + o));
          wz[o] = bspline_n2(fz - float(bz + o));
        }
        const float v_axis = vcomp(vp, axis);
        const Half3 *c_ptr = (axis == 0) ? pt.apic_cx : ((axis == 1) ? pt.apic_cy : pt.apic_cz);
        const float3 c_row = (USE_APIC && c_ptr != nullptr) ? load_half3(c_ptr, p) :
                                                              make_float3(0, 0, 0);
        for (int oz = 0; oz < 3; ++oz) {
          const float dz_w = USE_APIC ? ((float(bz + oz) - fz) * topo.dx) : 0.0f;
          for (int oy = 0; oy < 3; ++oy) {
            const float wyz = wy[oy] * wz[oz];
            const float dy_w = USE_APIC ? ((float(by + oy) - fy) * topo.dx) : 0.0f;
            for (int ox = 0; ox < 3; ++ox) {
              const float sw = mp * wx[ox] * wyz;
              if (sw <= 0.0f) {
                continue;
              }
              const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
              if (v >= 0) {
                float u_contrib = v_axis;
                if constexpr (USE_APIC) {
                  const float dx_w = (float(bx + ox) - fx) * topo.dx;
                  u_contrib += vdot(c_row, make_float3(dx_w, dy_w, dz_w));
                }
                atomicAdd(&v_dst[axis][v], sw * u_contrib);
                atomicAdd(&w_dst[axis][v], sw);
              }
            }
          }
        }
      }
    }
    return;
  }

  constexpr int SMEM_DIM = 11;
  constexpr int SMEM_VOXELS = 1331;
  __shared__ int32_t s_nb27[NBR_COUNT];
  __shared__ float s_vel[SMEM_VOXELS];
  __shared__ float s_w[SMEM_VOXELS];

  if (threadIdx.x < NBR_COUNT) {
    s_nb27[threadIdx.x] = topo.tile_neighbors[tid_tile * NBR_COUNT + threadIdx.x];
  }
  const int3 tc = topo.tile_coords[tid_tile];
  const int gx0 = tc.x << 3;
  const int gy0 = tc.y << 3;
  const int gz0 = tc.z << 3;

  int p_id[2] = {-1, -1};
  float3 xp[2];
  float3 vp[2];
  float mp[2] = {0.0f, 0.0f};
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    const int idx = begin + slot * 256 + threadIdx.x;
    if (idx < end) {
      const int p = sorted_order[idx];
      if (p >= 0 && p < act_n && (pt.alive == nullptr || pt.alive[p] != 0u)) {
        p_id[slot] = p;
        xp[slot] = pt.pos[p];
        vp[slot] = pt.vel[p];
        mp[slot] = (varying_density && pt.density != nullptr) ? fmaxf(pt.density[p], 1.0e-3f) :
                                                                1.0f;
      }
    }
  }

#pragma unroll 1
  for (int axis = 0; axis < 3; ++axis) {
    for (int i = threadIdx.x; i < SMEM_VOXELS; i += 256) {
      s_vel[i] = 0.0f;
      s_w[i] = 0.0f;
    }
    __syncthreads();

    const Half3 *c_ptr = (axis == 0) ? pt.apic_cx : ((axis == 1) ? pt.apic_cy : pt.apic_cz);
#pragma unroll 1
    for (int slot = 0; slot < 2; ++slot) {
      const int p = p_id[slot];
      if (p < 0) {
        continue;
      }
      const float fx = (xp[slot].x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
      const float fy = (xp[slot].y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
      const float fz = (xp[slot].z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);
      const int bx = floor_to_int(fx + 0.5f) - 1;
      const int by = floor_to_int(fy + 0.5f) - 1;
      const int bz = floor_to_int(fz + 0.5f) - 1;
      float wx[3], wy[3], wz[3];
#pragma unroll
      for (int o = 0; o < 3; ++o) {
        wx[o] = bspline_n2(fx - float(bx + o));
        wy[o] = bspline_n2(fy - float(by + o));
        wz[o] = bspline_n2(fz - float(bz + o));
      }
      const float v_axis = vcomp(vp[slot], axis);
      const float m_val = mp[slot];
      const float3 c_row = (USE_APIC && c_ptr != nullptr) ? load_half3(c_ptr, p) :
                                                            make_float3(0, 0, 0);

      const int rx0 = bx - gx0 + 1;
      const int ry0 = by - gy0 + 1;
      const int rz0 = bz - gz0 + 1;
      const bool in_smem = (uint32_t(rx0) <= 8u) && (uint32_t(ry0) <= 8u) &&
                           (uint32_t(rz0) <= 8u);

      if (in_smem) {
#pragma unroll
        for (int oz = 0; oz < 3; ++oz) {
          const float dz_w = USE_APIC ? ((float(bz + oz) - fz) * topo.dx) : 0.0f;
          const int sz_off = (rz0 + oz) * (SMEM_DIM * SMEM_DIM);
#pragma unroll
          for (int oy = 0; oy < 3; ++oy) {
            const float wyz = wy[oy] * wz[oz];
            const float dy_w = USE_APIC ? ((float(by + oy) - fy) * topo.dx) : 0.0f;
            const int syz_off = sz_off + (ry0 + oy) * SMEM_DIM + rx0;
#pragma unroll
            for (int ox = 0; ox < 3; ++ox) {
              const float sw = m_val * (wx[ox] * wyz);
              if (sw > 0.0f) {
                float u_contrib = v_axis;
                if constexpr (USE_APIC) {
                  const float dx_w = (float(bx + ox) - fx) * topo.dx;
                  u_contrib += vdot(c_row, make_float3(dx_w, dy_w, dz_w));
                }
                const int sidx = syz_off + ox;
                atomicAdd(&s_vel[sidx], sw * u_contrib);
                atomicAdd(&s_w[sidx], sw);
              }
            }
          }
        }
      }
      else {
#pragma unroll
        for (int oz = 0; oz < 3; ++oz) {
          const float dz_w = USE_APIC ? ((float(bz + oz) - fz) * topo.dx) : 0.0f;
          for (int oy = 0; oy < 3; ++oy) {
            const float wyz = wy[oy] * wz[oz];
            const float dy_w = USE_APIC ? ((float(by + oy) - fy) * topo.dx) : 0.0f;
            for (int ox = 0; ox < 3; ++ox) {
              const float sw = m_val * (wx[ox] * wyz);
              if (sw > 0.0f) {
                const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
                if (v >= 0) {
                  float u_contrib = v_axis;
                  if constexpr (USE_APIC) {
                    const float dx_w = (float(bx + ox) - fx) * topo.dx;
                    u_contrib += vdot(c_row, make_float3(dx_w, dy_w, dz_w));
                  }
                  atomicAdd(&v_dst[axis][v], sw * u_contrib);
                  atomicAdd(&w_dst[axis][v], sw);
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < SMEM_VOXELS; idx += 256) {
      const float sw = s_w[idx];
      if (sw > 0.0f) {
        const int rx = (idx % SMEM_DIM) - 1;
        const int tmp = idx / SMEM_DIM;
        const int ry = (tmp % SMEM_DIM) - 1;
        const int rz = (tmp / SMEM_DIM) - 1;
        const int dtx = (rx < 0) ? 0 : ((rx >= 8) ? 2 : 1);
        const int dty = (ry < 0) ? 0 : ((ry >= 8) ? 2 : 1);
        const int dtz = (rz < 0) ? 0 : ((rz >= 8) ? 2 : 1);
        const int ntid = s_nb27[dtz * 9 + dty * 3 + dtx];
        if (ntid >= 0) {
          const int v = (ntid << 9) | (rx & 7) | ((ry & 7) << 3) | ((rz & 7) << 6);
          atomicAdd(&v_dst[axis][v], s_vel[idx]);
          atomicAdd(&w_dst[axis][v], sw);
        }
      }
    }
    __syncthreads();
  }
}

__launch_bounds__(256, 3) __global__ void k_p2g_scatter_mac(const DeviceGridTopo topo,
                                                          const DeviceParticlesView pt,
                                                          const int32_t *sorted_order,
                                                          const int32_t *sorted_keys,
                                                          const int total_voxels,
                                                          const bool use_apic,
                                                          const bool use_bspline,
                                                          const bool varying_density,
                                                          const bool varying_viscosity,
                                                          const bool has_divergence,
                                                          const float default_density,
                                                          const float default_viscosity,
                                                          float *vel_u,
                                                          float *vel_v,
                                                          float *vel_w,
                                                          float *w_u,
                                                          float *w_v,
                                                          float *w_w,
                                                          float *density_num,
                                                          float *viscosity_num,
                                                          float *divergence_num,
                                                          float *scalar_weight)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int act_n = pt.active_count();
  const int loop_n = act_n;
  if ((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >= loop_n) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int p = (tid < loop_n) ? ((sorted_order != nullptr) ? sorted_order[tid] : tid) : 0;
  const bool valid_p =
      (tid < loop_n) && (p < act_n) && (pt.alive == nullptr || pt.alive[p] != 0u);
  const float3 xp = valid_p ? pt.pos[p] : make_float3(0.0f, 0.0f, 0.0f);
  DeviceTileCache27 tcache;
  if (valid_p) {
    const int p_key = (sorted_keys != nullptr) ? sorted_keys[tid] : total_voxels;
    if (p_key >= 0 && p_key < total_voxels) {
      tcache.init_from_tile(topo, p_key >> 9);
    }
    else {
      tcache.init(topo, xp);
    }
  }
  const float3 vp = valid_p ? pt.vel[p] : make_float3(0.0f, 0.0f, 0.0f);
  const float mp = valid_p ? ((varying_density && pt.density != nullptr) ?
                                  fmaxf(pt.density[p], 1.0e-3f) :
                                  1.0f) :
                             0.0f;
  const float3 c_rows[3] = {
      (valid_p && use_apic && pt.apic_cx != nullptr) ? load_half3(pt.apic_cx, p) : make_float3(0, 0, 0),
      (valid_p && use_apic && pt.apic_cy != nullptr) ? load_half3(pt.apic_cy, p) : make_float3(0, 0, 0),
      (valid_p && use_apic && pt.apic_cz != nullptr) ? load_half3(pt.apic_cz, p) : make_float3(0, 0, 0),
  };

  float *v_dst[3] = {vel_u, vel_v, vel_w};
  float *w_dst[3] = {w_u, w_v, w_w};
  const uint32_t lower_inclusive = (lane == 31) ? 0xFFFFFFFFu : ((2u << lane) - 1u);

  /* MAC velocity scatter for each axis with warp-segmented atomic aggregation. */
  for (int axis = 0; axis < 3; ++axis) {
    const float fx = (xp.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (xp.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (xp.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const float v_axis = vcomp(vp, axis);

    if (use_bspline) {
      const int bx = valid_p ? (floor_to_int(fx + 0.5f) - 1) : 0;
      const int by = valid_p ? (floor_to_int(fy + 0.5f) - 1) : 0;
      const int bz = valid_p ? (floor_to_int(fz + 0.5f) - 1) : 0;
      const uint64_t bkey = valid_p ? ((uint64_t(uint32_t(bx + 32768) & 0xFFFFFu) << 40) |
                                       (uint64_t(uint32_t(by + 32768) & 0xFFFFFu) << 20) |
                                       uint64_t(uint32_t(bz + 32768) & 0xFFFFFu)) :
                                      (0x8000000000000000ULL | uint64_t(lane));
      const uint64_t prev_key = __shfl_up_sync(0xFFFFFFFFu, bkey, 1);
      const bool is_head = (lane == 0) || (bkey != prev_key);
      const uint32_t head_bits = __ballot_sync(0xFFFFFFFFu, is_head);
      const uint32_t tail_bits = (head_bits >> 1) | 0x80000000u;
      const bool is_tail = ((tail_bits >> lane) & 1u) != 0u;
      const int seg_head = 31 - __clz(head_bits & lower_inclusive);

      float wx[3], wy[3], wz[3];
#pragma unroll
      for (int o = 0; o < 3; ++o) {
        wx[o] = valid_p ? bspline_n2(fx - float(bx + o)) : 0.0f;
        wy[o] = valid_p ? bspline_n2(fy - float(by + o)) : 0.0f;
        wz[o] = valid_p ? bspline_n2(fz - float(bz + o)) : 0.0f;
      }
#pragma unroll
      for (int oz = 0; oz < 3; ++oz) {
        const float dz_w = (float(bz + oz) - fz) * topo.dx;
#pragma unroll
        for (int oy = 0; oy < 3; ++oy) {
          const float wyz = wy[oy] * wz[oz];
          const float dy_w = (float(by + oy) - fy) * topo.dx;
#pragma unroll
          for (int ox = 0; ox < 3; ++ox) {
            const float w = wx[ox] * wyz;
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            float u_contrib = v_axis;
            if (use_apic) {
              u_contrib += vdot(c_rows[axis], make_float3(dx_w, dy_w, dz_w));
            }
            float sw = valid_p ? (mp * w) : 0.0f;
            float swu = valid_p ? (sw * u_contrib) : 0.0f;
#pragma unroll
            for (int delta = 1; delta <= 16; delta <<= 1) {
              const float ow = __shfl_up_sync(0xFFFFFFFFu, sw, delta);
              const float owu = __shfl_up_sync(0xFFFFFFFFu, swu, delta);
              if (lane >= seg_head + delta) {
                sw += ow;
                swu += owu;
              }
            }
            if (is_tail && valid_p && sw > 0.0f) {
              const int v = tcache.find_voxel(topo, bx + ox, by + oy, bz + oz);
              if (v >= 0) {
                atomicAdd(&v_dst[axis][v], swu);
                atomicAdd(&w_dst[axis][v], sw);
              }
            }
          }
        }
      }
    }
    else {
      const int bx = valid_p ? floor_to_int(fx) : 0;
      const int by = valid_p ? floor_to_int(fy) : 0;
      const int bz = valid_p ? floor_to_int(fz) : 0;
      const uint64_t bkey = valid_p ? ((uint64_t(uint32_t(bx + 32768) & 0xFFFFFu) << 40) |
                                       (uint64_t(uint32_t(by + 32768) & 0xFFFFFu) << 20) |
                                       uint64_t(uint32_t(bz + 32768) & 0xFFFFFu)) :
                                      (0x8000000000000000ULL | uint64_t(lane));
      const uint64_t prev_key = __shfl_up_sync(0xFFFFFFFFu, bkey, 1);
      const bool is_head = (lane == 0) || (bkey != prev_key);
      const uint32_t head_bits = __ballot_sync(0xFFFFFFFFu, is_head);
      const uint32_t tail_bits = (head_bits >> 1) | 0x80000000u;
      const bool is_tail = ((tail_bits >> lane) & 1u) != 0u;
      const int seg_head = 31 - __clz(head_bits & lower_inclusive);

      const float tx = fx - float(bx);
      const float ty = fy - float(by);
      const float tz = fz - float(bz);
      const float wx[2] = {valid_p ? (1.0f - tx) : 0.0f, valid_p ? tx : 0.0f};
      const float wy[2] = {valid_p ? (1.0f - ty) : 0.0f, valid_p ? ty : 0.0f};
      const float wz[2] = {valid_p ? (1.0f - tz) : 0.0f, valid_p ? tz : 0.0f};
      for (int oz = 0; oz < 2; ++oz) {
        const float dz_w = (float(bz + oz) - fz) * topo.dx;
        for (int oy = 0; oy < 2; ++oy) {
          const float wyz = wy[oy] * wz[oz];
          const float dy_w = (float(by + oy) - fy) * topo.dx;
          for (int ox = 0; ox < 2; ++ox) {
            const float w = wx[ox] * wyz;
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            float u_contrib = v_axis;
            if (use_apic) {
              u_contrib += vdot(c_rows[axis], make_float3(dx_w, dy_w, dz_w));
            }
            float sw = valid_p ? (mp * w) : 0.0f;
            float swu = valid_p ? (sw * u_contrib) : 0.0f;
#pragma unroll
            for (int delta = 1; delta <= 16; delta <<= 1) {
              const float ow = __shfl_up_sync(0xFFFFFFFFu, sw, delta);
              const float owu = __shfl_up_sync(0xFFFFFFFFu, swu, delta);
              if (lane >= seg_head + delta) {
                sw += ow;
                swu += owu;
              }
            }
            if (is_tail && valid_p && sw > 0.0f) {
              const int v = tcache.find_voxel(topo, bx + ox, by + oy, bz + oz);
              if (v >= 0) {
                atomicAdd(&v_dst[axis][v], swu);
                atomicAdd(&w_dst[axis][v], sw);
              }
            }
          }
        }
      }
    }
  }

  /* Cell-centered scalar transfer (density, viscosity, divergence) when enabled. */
  if (varying_density || varying_viscosity || has_divergence) {
    const float fx = (xp.x - topo.origin.x) * topo.inv_dx - 0.5f;
    const float fy = (xp.y - topo.origin.y) * topo.inv_dx - 0.5f;
    const float fz = (xp.z - topo.origin.z) * topo.inv_dx - 0.5f;
    const int bx = valid_p ? floor_to_int(fx) : 0;
    const int by = valid_p ? floor_to_int(fy) : 0;
    const int bz = valid_p ? floor_to_int(fz) : 0;
    const uint64_t bkey = valid_p ? ((uint64_t(uint32_t(bx + 32768) & 0xFFFFFu) << 40) |
                                     (uint64_t(uint32_t(by + 32768) & 0xFFFFFu) << 20) |
                                     uint64_t(uint32_t(bz + 32768) & 0xFFFFFu)) :
                                    (0x8000000000000000ULL | uint64_t(lane));
    const uint64_t prev_key = __shfl_up_sync(0xFFFFFFFFu, bkey, 1);
    const bool is_head = (lane == 0) || (bkey != prev_key);
    const uint32_t head_bits = __ballot_sync(0xFFFFFFFFu, is_head);
    const uint32_t tail_bits = (head_bits >> 1) | 0x80000000u;
    const bool is_tail = ((tail_bits >> lane) & 1u) != 0u;
    const int seg_head = 31 - __clz(head_bits & lower_inclusive);

    const float tx = fx - float(bx);
    const float ty = fy - float(by);
    const float tz = fz - float(bz);
    const float wx[2] = {valid_p ? (1.0f - tx) : 0.0f, valid_p ? tx : 0.0f};
    const float wy[2] = {valid_p ? (1.0f - ty) : 0.0f, valid_p ? ty : 0.0f};
    const float wz[2] = {valid_p ? (1.0f - tz) : 0.0f, valid_p ? tz : 0.0f};
    const float p_rho = (valid_p && varying_density && pt.density != nullptr) ? pt.density[p] :
                                                                                default_density;
    const float p_visc = (valid_p && varying_viscosity && pt.viscosity != nullptr) ?
                             pt.viscosity[p] :
                             default_viscosity;
    const float p_div = (valid_p && has_divergence && pt.divergence != nullptr) ?
                            pt.divergence[p] :
                            0.0f;

    for (int oz = 0; oz < 2; ++oz) {
      for (int oy = 0; oy < 2; ++oy) {
        const float wyz = wy[oy] * wz[oz];
        for (int ox = 0; ox < 2; ++ox) {
          const float w = wx[ox] * wyz;
          float sw = valid_p ? w : 0.0f;
          float s_rho = (valid_p && varying_density) ? (w * p_rho) : 0.0f;
          float s_visc = (valid_p && varying_viscosity) ? (w * p_visc) : 0.0f;
          float s_div = (valid_p && has_divergence) ? (w * p_div) : 0.0f;
#pragma unroll
          for (int delta = 1; delta <= 16; delta <<= 1) {
            const float ow = __shfl_up_sync(0xFFFFFFFFu, sw, delta);
            const float orho = varying_density ? __shfl_up_sync(0xFFFFFFFFu, s_rho, delta) : 0.0f;
            const float ovisc =
                varying_viscosity ? __shfl_up_sync(0xFFFFFFFFu, s_visc, delta) : 0.0f;
            const float odiv = has_divergence ? __shfl_up_sync(0xFFFFFFFFu, s_div, delta) : 0.0f;
            if (lane >= seg_head + delta) {
              sw += ow;
              if (varying_density) s_rho += orho;
              if (varying_viscosity) s_visc += ovisc;
              if (has_divergence) s_div += odiv;
            }
          }
          if (is_tail && valid_p && sw > 0.0f) {
            const int v = tcache.find_voxel(topo, bx + ox, by + oy, bz + oz);
            if (v >= 0) {
              atomicAdd(&scalar_weight[v], sw);
              if (varying_density && density_num != nullptr) {
                atomicAdd(&density_num[v], s_rho);
              }
              if (varying_viscosity && viscosity_num != nullptr) {
                atomicAdd(&viscosity_num[v], s_visc);
              }
              if (has_divergence && divergence_num != nullptr) {
                atomicAdd(&divergence_num[v], s_div);
              }
            }
          }
        }
      }
    }
  }
}

__global__ void k_p2g_scatter_paired_float(const DeviceGridTopo topo,
                                           const float3 *pos,
                                           const uint8_t *alive,
                                           const float *p_vals,
                                           const int count,
                                           float *grid_num,
                                           float *grid_weight,
                                           const int32_t *d_count = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (d_count != nullptr) ? *d_count : count;
  if (p >= n || (alive != nullptr && alive[p] == 0u)) {
    return;
  }
  const float3 xp = pos[p];
  const float fx = (xp.x - topo.origin.x) * topo.inv_dx - 0.5f;
  const float fy = (xp.y - topo.origin.y) * topo.inv_dx - 0.5f;
  const float fz = (xp.z - topo.origin.z) * topo.inv_dx - 0.5f;
  const int bx = floor_to_int(fx);
  const int by = floor_to_int(fy);
  const int bz = floor_to_int(fz);
  const float tx = fx - float(bx);
  const float ty = fy - float(by);
  const float tz = fz - float(bz);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};
  const float val = p_vals[p];
  for (int oz = 0; oz < 2; ++oz) {
    for (int oy = 0; oy < 2; ++oy) {
      const float wyz = wy[oy] * wz[oz];
      for (int ox = 0; ox < 2; ++ox) {
        const float w = wx[ox] * wyz;
        if (w <= 0.0f) continue;
        const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
        if (v < 0) continue;
        atomicAdd(&grid_num[v], w * val);
        atomicAdd(&grid_weight[v], w);
      }
    }
  }
}

__global__ void k_p2g_scatter_paired_vec3(const DeviceGridTopo topo,
                                          const float3 *pos,
                                          const uint8_t *alive,
                                          const float3 *p_vals,
                                          const int count,
                                          float *grid_num_x,
                                          float *grid_num_y,
                                          float *grid_num_z,
                                          float *grid_weight,
                                          const int32_t *d_count = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (d_count != nullptr) ? *d_count : count;
  if (p >= n || (alive != nullptr && alive[p] == 0u)) {
    return;
  }
  const float3 xp = pos[p];
  const float fx = (xp.x - topo.origin.x) * topo.inv_dx - 0.5f;
  const float fy = (xp.y - topo.origin.y) * topo.inv_dx - 0.5f;
  const float fz = (xp.z - topo.origin.z) * topo.inv_dx - 0.5f;
  const int bx = floor_to_int(fx);
  const int by = floor_to_int(fy);
  const int bz = floor_to_int(fz);
  const float tx = fx - float(bx);
  const float ty = fy - float(by);
  const float tz = fz - float(bz);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};
  const float3 val = p_vals[p];
  for (int oz = 0; oz < 2; ++oz) {
    for (int oy = 0; oy < 2; ++oy) {
      const float wyz = wy[oy] * wz[oz];
      for (int ox = 0; ox < 2; ++ox) {
        const float w = wx[ox] * wyz;
        if (w <= 0.0f) continue;
        const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
        if (v < 0) continue;
        atomicAdd(&grid_num_x[v], w * val.x);
        atomicAdd(&grid_num_y[v], w * val.y);
        atomicAdd(&grid_num_z[v], w * val.z);
        atomicAdd(&grid_weight[v], w);
      }
    }
  }
}

__global__ void k_p2g_normalize_mac(const DeviceGridTopo topo,
                                    float *vel_u,
                                    float *vel_v,
                                    float *vel_w,
                                    const float *w_u,
                                    const float *w_v,
                                    const float *w_w,
                                    uint8_t *valid_u,
                                    uint8_t *valid_v,
                                    uint8_t *valid_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  float *vels[3] = {vel_u, vel_v, vel_w};
  const float *ws[3] = {w_u, w_v, w_w};
  uint8_t *valids[3] = {valid_u, valid_v, valid_w};
  for (int a = 0; a < 3; ++a) {
    if (ws[a][v] > 1.0e-7f) {
      vels[a][v] /= ws[a][v];
      valids[a][v] = 1u;
    }
    else {
      vels[a][v] = 0.0f;
      valids[a][v] = 0u;
    }
  }
}

__global__ void k_p2g_nb_blend_mac(const DeviceGridTopo topo,
                                   const float *phi_surface,
                                   const float nb_width,
                                   const float *temp_u,
                                   const float *temp_v,
                                   const float *temp_w,
                                   float *vel_u,
                                   float *vel_v,
                                   float *vel_w,
                                   uint8_t *valid_u,
                                   uint8_t *valid_v,
                                   uint8_t *valid_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float edge0 = -nb_width * topo.dx;
  const float edge1 = -(nb_width - 1.0f) * topo.dx;

  const float *temps[3] = {temp_u, temp_v, temp_w};
  float *vels[3] = {vel_u, vel_v, vel_w};
  uint8_t *valids[3] = {valid_u, valid_v, valid_w};

  for (int axis = 0; axis < 3; ++axis) {
    const int nbr = topo.lower_cell_across_face(axis, tid, local);
    const float phi_hi = phi_surface[v];
    const float phi_lo = (nbr >= 0) ? phi_surface[nbr] : phi_hi;
    const float phi_f = 0.5f * (phi_hi + phi_lo);
    if (phi_f < edge1) {
      float gamma = fsmoothstep(edge0, edge1, phi_f);
      if (valids[axis][v] == 0u) {
        gamma = 0.0f;
      }
      vels[axis][v] = fmix(temps[axis][v], vels[axis][v], gamma);
      valids[axis][v] = 1u;
    }
  }
}

__global__ void k_p2g_normalize_paired_float(const DeviceGridTopo topo,
                                             const float *phi_surface,
                                             const bool enable_nb,
                                             const float nb_width,
                                             const float *p2g_num,
                                             const float *p2g_weight,
                                             float *grid_data)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  const float w = p2g_weight[v];
  const float p2g_val = (w > 1.0e-7f) ? (p2g_num[v] / w) : grid_data[v];
  if (enable_nb) {
    const float edge0 = -nb_width * topo.dx;
    const float edge1 = -(nb_width - 1.0f) * topo.dx;
    const float pf = phi_surface[v];
    if (pf < edge1) {
      float gamma = fsmoothstep(edge0, edge1, pf);
      if (w <= 1.0e-7f) {
        gamma = 0.0f;
      }
      grid_data[v] = fmix(grid_data[v], p2g_val, gamma);
      return;
    }
  }
  if (w > 1.0e-7f) {
    grid_data[v] = p2g_val;
  }
}

__global__ void k_p2g_normalize_paired_vec3(const DeviceGridTopo topo,
                                            const float *phi_surface,
                                            const bool enable_nb,
                                            const float nb_width,
                                            const float *num_x,
                                            const float *num_y,
                                            const float *num_z,
                                            const float *p2g_weight,
                                            float3 *grid_data)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  const float w = p2g_weight[v];
  const float3 p2g_val = (w > 1.0e-7f) ?
                             make_float3(num_x[v] / w, num_y[v] / w, num_z[v] / w) :
                             grid_data[v];
  if (enable_nb) {
    const float edge0 = -nb_width * topo.dx;
    const float edge1 = -(nb_width - 1.0f) * topo.dx;
    const float pf = phi_surface[v];
    if (pf < edge1) {
      float gamma = fsmoothstep(edge0, edge1, pf);
      if (w <= 1.0e-7f) {
        gamma = 0.0f;
      }
      grid_data[v] = vmix(grid_data[v], p2g_val, gamma);
      return;
    }
  }
  if (w > 1.0e-7f) {
    grid_data[v] = p2g_val;
  }
}

__global__ void k_p2g_normalize_scalars(const DeviceGridTopo topo,
                                        const float *scalar_weight,
                                        const float *phi_surface,
                                        const bool enable_nb,
                                        const float nb_width,
                                        const bool varying_density,
                                        const bool varying_viscosity,
                                        const bool has_divergence,
                                        const float default_density,
                                        const float default_viscosity,
                                        float *density_cell,
                                        float *viscosity_cell,
                                        float *divergence_cell,
                                        uint8_t *scalar_valid)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  const float w = scalar_weight[v];
  if (w > 1.0e-7f) {
    const float inv_w = 1.0f / w;
    if (varying_density) {
      density_cell[v] = fmaxf(density_cell[v] * inv_w, 1.0e-3f);
    }
    else {
      density_cell[v] = default_density;
    }
    if (varying_viscosity) {
      viscosity_cell[v] = fmaxf(viscosity_cell[v] * inv_w, 0.0f);
    }
    else {
      viscosity_cell[v] = default_viscosity;
    }
    if (has_divergence) {
      divergence_cell[v] *= inv_w;
    }
    else {
      divergence_cell[v] = 0.0f;
    }
    scalar_valid[v] = 1u;
  }
  else {
    density_cell[v] = default_density;
    viscosity_cell[v] = default_viscosity;
    divergence_cell[v] = 0.0f;
    scalar_valid[v] = (enable_nb && phi_surface[v] < -(nb_width - 1.0f) * topo.dx) ? 1u : 0u;
  }
}

__global__ void k_extrapolate_scalar_layer(const DeviceGridTopo topo,
                                           const float *src,
                                           const uint8_t *valid_in,
                                           float *dst,
                                           uint8_t *valid_out)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (valid_in[v] != 0u) {
    dst[v] = src[v];
    valid_out[v] = 1u;
    return;
  }
  const int dirs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
  float sum = 0.0f;
  int cnt = 0;
  for (int d = 0; d < 6; ++d) {
    const int nv = topo.neighbor_voxel(tid, local, dirs[d][0], dirs[d][1], dirs[d][2]);
    if (nv >= 0 && valid_in[nv] != 0u) {
      sum += src[nv];
      cnt++;
    }
  }
  if (cnt > 0) {
    dst[v] = sum / float(cnt);
    valid_out[v] = 1u;
  }
  else {
    dst[v] = src[v];
    valid_out[v] = 0u;
  }
}

__global__ void k_vorticity_compute_curl(const DeviceGridTopo topo,
                                         const float *vel_u,
                                         const float *vel_v,
                                         const float *vel_w,
                                         float3 *curl_cell,
                                         float *curl_mag)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  auto cell_vel = [&](const int cv) -> float3 {
    if (cv < 0) {
      return make_float3(0, 0, 0);
    }
    const int ctid = cv >> 9;
    const int cloc = cv & 511;
    const int ux = topo.upper_face(0, ctid, cloc);
    const int vy = topo.upper_face(1, ctid, cloc);
    const int wz = topo.upper_face(2, ctid, cloc);
    return make_float3(0.5f * (vel_u[cv] + ((ux >= 0) ? vel_u[ux] : vel_u[cv])),
                       0.5f * (vel_v[cv] + ((vy >= 0) ? vel_v[vy] : vel_v[cv])),
                       0.5f * (vel_w[cv] + ((wz >= 0) ? vel_w[wz] : vel_w[cv])));
  };

  const float3 vpx = cell_vel(topo.neighbor_voxel(tid, local, 1, 0, 0));
  const float3 vmx = cell_vel(topo.neighbor_voxel(tid, local, -1, 0, 0));
  const float3 vpy = cell_vel(topo.neighbor_voxel(tid, local, 0, 1, 0));
  const float3 vmy = cell_vel(topo.neighbor_voxel(tid, local, 0, -1, 0));
  const float3 vpz = cell_vel(topo.neighbor_voxel(tid, local, 0, 0, 1));
  const float3 vmz = cell_vel(topo.neighbor_voxel(tid, local, 0, 0, -1));
  const float half_inv_dx = 0.5f * topo.inv_dx;
  const float3 omega = make_float3(((vpy.z - vmy.z) - (vpz.y - vmz.y)) * half_inv_dx,
                                   ((vpz.x - vmz.x) - (vpx.z - vmx.z)) * half_inv_dx,
                                   ((vpx.y - vmx.y) - (vpy.x - vmy.x)) * half_inv_dx);
  curl_cell[v] = omega;
  curl_mag[v] = vlen(omega);
}

__global__ void k_vorticity_confinement_apply(const DeviceGridTopo topo,
                                              const float *phi_surface,
                                              const float3 *curl_cell,
                                              const float *curl_mag,
                                              const float strength,
                                              const float dt_sub,
                                              float *vel_u,
                                              float *vel_v,
                                              float *vel_w,
                                              const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  auto cell_force = [&](const int cv) -> float3 {
    if (cv < 0 || phi_surface[cv] >= -topo.dx) {
      return make_float3(0, 0, 0);
    }
    const int ctid = cv >> 9;
    const int cloc = cv & 511;
    const int px = topo.neighbor_voxel(ctid, cloc, 1, 0, 0);
    const int mx = topo.neighbor_voxel(ctid, cloc, -1, 0, 0);
    const int py = topo.neighbor_voxel(ctid, cloc, 0, 1, 0);
    const int my = topo.neighbor_voxel(ctid, cloc, 0, -1, 0);
    const int pz = topo.neighbor_voxel(ctid, cloc, 0, 0, 1);
    const int mz = topo.neighbor_voxel(ctid, cloc, 0, 0, -1);
    const float m0 = curl_mag[cv];
    const float3 grad = make_float3(
        (((px >= 0) ? curl_mag[px] : m0) - ((mx >= 0) ? curl_mag[mx] : m0)) * 0.5f * topo.inv_dx,
        (((py >= 0) ? curl_mag[py] : m0) - ((my >= 0) ? curl_mag[my] : m0)) * 0.5f * topo.inv_dx,
        (((pz >= 0) ? curl_mag[pz] : m0) - ((mz >= 0) ? curl_mag[mz] : m0)) * 0.5f * topo.inv_dx);
    const float g_len = vlen(grad);
    if (g_len < 1.0e-6f) {
      return make_float3(0, 0, 0);
    }
    const float3 N = vmul(grad, 1.0f / g_len);
    return vmul(vcross(N, curl_cell[cv]), strength * topo.dx * dt_eff);
  };

  const float3 fc = cell_force(v);
  const float3 fmx = cell_force(topo.neighbor_voxel(tid, local, -1, 0, 0));
  const float3 fmy = cell_force(topo.neighbor_voxel(tid, local, 0, -1, 0));
  const float3 fmz = cell_force(topo.neighbor_voxel(tid, local, 0, 0, -1));
  vel_u[v] += 0.5f * (fc.x + fmx.x);
  vel_v[v] += 0.5f * (fc.y + fmy.y);
  vel_w[v] += 0.5f * (fc.z + fmz.z);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cut-Cell Weights, Curvature Surface Tension & Stick/Slip (Stages 03a-03c)
 * \{ */

__device__ __forceinline__ float cutcell_sample_smem_10(const DeviceGridTopo &topo,
                                                        const float s_field[10][10][10],
                                                        const float *g_fallback,
                                                        const int gx0,
                                                        const int gy0,
                                                        const int gz0,
                                                        const float3 q,
                                                        const float bg)
{
  const float fx = (q.x - topo.origin.x) * topo.inv_dx - 0.5f;
  const float fy = (q.y - topo.origin.y) * topo.inv_dx - 0.5f;
  const float fz = (q.z - topo.origin.z) * topo.inv_dx - 0.5f;
  const int i0 = floor_to_int(fx);
  const int j0 = floor_to_int(fy);
  const int k0 = floor_to_int(fz);
  const int rx = i0 - gx0 + 1;
  const int ry = j0 - gy0 + 1;
  const int rz = k0 - gz0 + 1;
  if (uint32_t(rx) > 8u || uint32_t(ry) > 8u || uint32_t(rz) > 8u) {
    return (g_fallback != nullptr) ? topo.sample_cell_scalar(g_fallback, q, bg) : bg;
  }
  const float tx = fx - float(i0);
  const float ty = fy - float(j0);
  const float tz = fz - float(k0);
  float sum = 0.0f;
#pragma unroll
  for (int dk = 0; dk <= 1; ++dk) {
    const float wz = dk ? tz : (1.0f - tz);
#pragma unroll
    for (int dj = 0; dj <= 1; ++dj) {
      const float wyz = wz * (dj ? ty : (1.0f - ty));
      const float s0 = s_field[rz + dk][ry + dj][rx];
      const float s1 = s_field[rz + dk][ry + dj][rx + 1];
      sum += wyz * ((1.0f - tx) * s0 + tx * s1);
    }
  }
  return sum;
}

template<bool COMPUTE_SURF>
__global__ void k_compute_cutcell_and_surface_weights(const DeviceGridTopo topo,
                                                      const float *phi_solid,
                                                      const float *phi_surface,
                                                      const float *phi_domain,
                                                      const float surface_extrapolation,
                                                      float *open_u,
                                                      float *open_v,
                                                      float *open_w,
                                                      float *surf_u,
                                                      float *surf_v,
                                                      float *surf_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);

  const int3 tc = topo.tile_coords[tid];
  const int gx0 = tc.x << 3;
  const int gy0 = tc.y << 3;
  const int gz0 = tc.z << 3;

  const bool have_solid = (phi_solid != nullptr);
  const bool have_dom = (!topo.implicit_box_domain && phi_domain != nullptr);

  if constexpr (!COMPUTE_SURF) {
    if (!have_solid && topo.implicit_box_domain &&
        gx0 > topo.domain_min_cell.x + 1 && gx0 + 7 < topo.domain_max_cell.x - 1 &&
        gy0 > topo.domain_min_cell.y + 1 && gy0 + 7 < topo.domain_max_cell.y - 1 &&
        gz0 > topo.domain_min_cell.z + 1 && gz0 + 7 < topo.domain_max_cell.z - 1)
    {
      open_u[v] = 1.0f;
      open_v[v] = 1.0f;
      open_w[v] = 1.0f;
      return;
    }
  }

  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ float s_surf[10][10][10];
  __shared__ float s_solid[10][10][10];
  __shared__ float s_dom[10][10][10];

  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  __syncthreads();

  for (int idx = local; idx < 1000; idx += TILE_VOXELS) {
    const int sx = idx % 10;
    const int sy = (idx / 10) % 10;
    const int sz = idx / 100;
    const int ox = sx - 1;
    const int oy = sy - 1;
    const int oz = sz - 1;
    const int ntx = (ox < 0) ? -1 : ((ox >= 8) ? 1 : 0);
    const int nty = (oy < 0) ? -1 : ((oy >= 8) ? 1 : 0);
    const int ntz = (oz < 0) ? -1 : ((oz >= 8) ? 1 : 0);
    const int ntid = s_nbrs[nbr27_index(ntx, nty, ntz)];
    const int nv =
        (ntid >= 0) ? ((ntid << 9) | (ox & 7) | ((oy & 7) << 3) | ((oz & 7) << 6)) : -1;
    if constexpr (COMPUTE_SURF) {
      s_surf[sz][sy][sx] = (nv >= 0) ? phi_surface[nv] : topo.sdf_background;
    }
    if (have_solid) {
      s_solid[sz][sy][sx] = (nv >= 0) ? phi_solid[nv] : topo.sdf_background;
    }
    if (have_dom) {
      s_dom[sz][sy][sx] = (nv >= 0) ? phi_domain[nv] : topo.sdf_background;
    }
  }
  __syncthreads();

  float *opens[3] = {open_u, open_v, open_w};
  float *surfs[3] = {surf_u, surf_v, surf_w};

  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;
  float sf_min = 1.0e30f;
  float sf_max = -1.0e30f;
  float sol_min = 1.0e30f;
  if constexpr (!COMPUTE_SURF) {
    (void)s_surf;
    (void)surfs;
    (void)sf_min;
    (void)sf_max;
  }
  if (COMPUTE_SURF || have_solid) {
    for (int dz = 0; dz <= 2; ++dz) {
      for (int dy = 0; dy <= 2; ++dy) {
        for (int dx_i = 0; dx_i <= 2; ++dx_i) {
          if constexpr (COMPUTE_SURF) {
            const float sfv = s_surf[lz + dz][ly + dy][lx + dx_i];
            sf_min = fminf(sf_min, sfv);
            sf_max = fmaxf(sf_max, sfv);
          }
          if (have_solid) {
            sol_min = fminf(sol_min, s_solid[lz + dz][ly + dy][lx + dx_i]);
          }
        }
      }
    }
  }
  const bool beta_all_open = (!have_solid && topo.implicit_box_domain &&
                              gi > topo.domain_min_cell.x + 1 && gi < topo.domain_max_cell.x - 1 &&
                              gj > topo.domain_min_cell.y + 1 && gj < topo.domain_max_cell.y - 1 &&
                              gk > topo.domain_min_cell.z + 1 && gk < topo.domain_max_cell.z - 1);
  if constexpr (COMPUTE_SURF) {
    const bool surf_all_zero =
        (sf_min >= 0.0f) && (!have_solid || surface_extrapolation <= 0.0f || sol_min >= 0.0f);
    const bool surf_all_one = (sf_max <= -topo.dx);
    if (beta_all_open && (surf_all_zero || surf_all_one)) {
      const float sw = surf_all_one ? 1.0f : 0.0f;
      for (int axis = 0; axis < 3; ++axis) {
        opens[axis][v] = 1.0f;
        surfs[axis][v] = sw;
      }
      return;
    }

    const float offsets[3] = {-1.0f / 3.0f, 0.0f, 1.0f / 3.0f};

    for (int axis = 0; axis < 3; ++axis) {
      const bool closed_dom = topo.is_closed_domain_face(axis, gi, gj, gk) ||
                              topo.is_face_outside_closed_domain(axis, gi, gj, gk);
      const float3 fc = topo.face_pos_world(axis, tid, local);
      const int ax1 = (axis + 1) % 3;
      const int ax2 = (axis + 2) % 3;

      if (beta_all_open) {
        float surf_sum = 0.0f;
        for (int m = 0; m < 3; ++m) {
          for (int n = 0; n < 3; ++n) {
            float3 q = fc;
            set_vcomp(q, ax1, vcomp(q, ax1) + offsets[m] * topo.dx);
            set_vcomp(q, ax2, vcomp(q, ax2) + offsets[n] * topo.dx);
            const float pf = cutcell_sample_smem_10(
                topo, s_surf, phi_surface, gx0, gy0, gz0, q, topo.sdf_background);
            surf_sum += (pf < 0.0f) ? fclamp(-pf * topo.inv_dx, 0.0f, 1.0f) : 0.0f;
          }
        }
        float sw = surf_sum * (1.0f / 9.0f);
        if (sw > 0.0f && sw < 0.01f) {
          sw = 0.01f;
        }
        opens[axis][v] = 1.0f;
        surfs[axis][v] = sw;
        continue;
      }

      float open_sum = 0.0f;
      float surf_sum = 0.0f;

      for (int m = 0; m < 3; ++m) {
        for (int n = 0; n < 3; ++n) {
          float3 q = fc;
          set_vcomp(q, ax1, vcomp(q, ax1) + offsets[m] * topo.dx);
          set_vcomp(q, ax2, vcomp(q, ax2) + offsets[n] * topo.dx);

          const float ps = have_solid ?
                               cutcell_sample_smem_10(
                                   topo, s_solid, phi_solid, gx0, gy0, gz0, q, topo.sdf_background) :
                               topo.sdf_background;
          const float pd = have_dom ?
                               cutcell_sample_smem_10(
                                   topo, s_dom, phi_domain, gx0, gy0, gz0, q, topo.sdf_background) :
                               topo.box_domain_sdf(q);
          const float eff_solid = topo.implicit_box_domain ? ps : fminf(ps, -pd);
          open_sum += heaviside_smooth(eff_solid, topo.inv_dx);

          if (!surf_all_zero && !surf_all_one) {
            float pf = cutcell_sample_smem_10(
                topo, s_surf, phi_surface, gx0, gy0, gz0, q, topo.sdf_background);
            if (surface_extrapolation > 0.0f && ps < 0.0f) {
              pf -= surface_extrapolation * topo.dx * fclamp(-ps * topo.inv_dx, 0.0f, 1.0f);
            }
            surf_sum += (pf < 0.0f) ? fclamp(-pf * topo.inv_dx, 0.0f, 1.0f) : 0.0f;
          }
        }
      }

      float beta = closed_dom ? 0.0f : (open_sum * (1.0f / 9.0f));
      if (beta < 0.025f) {
        beta = 0.0f;
      }
      float sw = surf_all_one ? 1.0f : (surf_all_zero ? 0.0f : (surf_sum * (1.0f / 9.0f)));
      if (sw > 0.0f && sw < 0.01f) {
        sw = 0.01f;
      }
      opens[axis][v] = beta;
      surfs[axis][v] = sw;
    }
  }
  else {
    if (beta_all_open) {
      opens[0][v] = 1.0f;
      opens[1][v] = 1.0f;
      opens[2][v] = 1.0f;
      return;
    }
    const float offsets[3] = {-1.0f / 3.0f, 0.0f, 1.0f / 3.0f};
    for (int axis = 0; axis < 3; ++axis) {
      const bool closed_dom = topo.is_closed_domain_face(axis, gi, gj, gk) ||
                              topo.is_face_outside_closed_domain(axis, gi, gj, gk);
      if (closed_dom) {
        opens[axis][v] = 0.0f;
        continue;
      }
      const float3 fc = topo.face_pos_world(axis, tid, local);
      const int ax1 = (axis + 1) % 3;
      const int ax2 = (axis + 2) % 3;
      float open_sum = 0.0f;
      for (int m = 0; m < 3; ++m) {
        for (int n = 0; n < 3; ++n) {
          float3 q = fc;
          set_vcomp(q, ax1, vcomp(q, ax1) + offsets[m] * topo.dx);
          set_vcomp(q, ax2, vcomp(q, ax2) + offsets[n] * topo.dx);
          const float ps = have_solid ?
                               cutcell_sample_smem_10(
                                   topo, s_solid, phi_solid, gx0, gy0, gz0, q, topo.sdf_background) :
                               topo.sdf_background;
          const float pd = have_dom ?
                               cutcell_sample_smem_10(
                                   topo, s_dom, phi_domain, gx0, gy0, gz0, q, topo.sdf_background) :
                               topo.box_domain_sdf(q);
          const float eff_solid = topo.implicit_box_domain ? ps : fminf(ps, -pd);
          open_sum += heaviside_smooth(eff_solid, topo.inv_dx);
        }
      }
      float beta = open_sum * (1.0f / 9.0f);
      if (beta < 0.025f) {
        beta = 0.0f;
      }
      opens[axis][v] = beta;
    }
  }
}

__global__ void k_compute_sdf_normals(const DeviceGridTopo topo,
                                      const float *phi_surface,
                                      float3 *normals)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float p0 = phi_surface[v];
  if (fabsf(p0) > 4.0f * topo.dx) {
    normals[v] = make_float3(0.0f, 0.0f, 0.0f);
    return;
  }
  const int px = topo.neighbor_voxel(tid, local, 1, 0, 0);
  const int mx = topo.neighbor_voxel(tid, local, -1, 0, 0);
  const int py = topo.neighbor_voxel(tid, local, 0, 1, 0);
  const int my = topo.neighbor_voxel(tid, local, 0, -1, 0);
  const int pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
  const int mz = topo.neighbor_voxel(tid, local, 0, 0, -1);
  const float gx = (px >= 0 && mx >= 0) ? (0.5f * topo.inv_dx * (phi_surface[px] - phi_surface[mx])) :
                   ((px >= 0) ? ((phi_surface[px] - p0) * topo.inv_dx) :
                                ((mx >= 0) ? ((p0 - phi_surface[mx]) * topo.inv_dx) : 0.0f));
  const float gy = (py >= 0 && my >= 0) ? (0.5f * topo.inv_dx * (phi_surface[py] - phi_surface[my])) :
                   ((py >= 0) ? ((phi_surface[py] - p0) * topo.inv_dx) :
                                ((my >= 0) ? ((p0 - phi_surface[my]) * topo.inv_dx) : 0.0f));
  const float gz = (pz >= 0 && mz >= 0) ? (0.5f * topo.inv_dx * (phi_surface[pz] - phi_surface[mz])) :
                   ((pz >= 0) ? ((phi_surface[pz] - p0) * topo.inv_dx) :
                                ((mz >= 0) ? ((p0 - phi_surface[mz]) * topo.inv_dx) : 0.0f));
  const float len = sqrtf(gx * gx + gy * gy + gz * gz);
  normals[v] = (len > 1.0e-6f) ? make_float3(gx / len, gy / len, gz / len) :
                                 make_float3(0.0f, 0.0f, 0.0f);
}

__global__ void k_compute_mean_curvature(const DeviceGridTopo topo,
                                         const float *phi_surface,
                                         const float3 *normals,
                                         float *curvature)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (fabsf(phi_surface[v]) > 3.0f * topo.dx) {
    curvature[v] = 0.0f;
    return;
  }
  const int px = topo.neighbor_voxel(tid, local, 1, 0, 0);
  const int mx = topo.neighbor_voxel(tid, local, -1, 0, 0);
  const int py = topo.neighbor_voxel(tid, local, 0, 1, 0);
  const int my = topo.neighbor_voxel(tid, local, 0, -1, 0);
  const int pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
  const int mz = topo.neighbor_voxel(tid, local, 0, 0, -1);
  const float3 n0 = normals[v];
  const float div_x = (((px >= 0) ? normals[px].x : n0.x) - ((mx >= 0) ? normals[mx].x : n0.x)) *
                      0.5f * topo.inv_dx;
  const float div_y = (((py >= 0) ? normals[py].y : n0.y) - ((my >= 0) ? normals[my].y : n0.y)) *
                      0.5f * topo.inv_dx;
  const float div_z = (((pz >= 0) ? normals[pz].z : n0.z) - ((mz >= 0) ? normals[mz].z : n0.z)) *
                      0.5f * topo.inv_dx;
  const float max_k = topo.inv_dx;
  curvature[v] = fclamp(div_x + div_y + div_z, -max_k, max_k);
}

__global__ void k_box_blur_axis(const DeviceGridTopo topo,
                                const float *phi_surface,
                                const float *src,
                                float *dst,
                                const int axis,
                                const int radius)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (fabsf(phi_surface[v]) > 3.0f * topo.dx) {
    dst[v] = 0.0f;
    return;
  }
  float sum = 0.0f;
  int cnt = 0;
  for (int o = -radius; o <= radius; ++o) {
    const int di = (axis == 0) ? o : 0;
    const int dj = (axis == 1) ? o : 0;
    const int dk = (axis == 2) ? o : 0;
    const int nv = topo.neighbor_voxel(tid, local, di, dj, dk);
    if (nv >= 0 && fabsf(phi_surface[nv]) <= 3.0f * topo.dx) {
      sum += src[nv];
      cnt++;
    }
  }
  dst[v] = (cnt > 0) ? (sum / float(cnt)) : src[v];
}

__global__ void k_scale_surface_pressure(const int total_voxels,
                                         const float sigma,
                                         const float *curvature,
                                         float *surface_pressure)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < total_voxels) {
    surface_pressure[v] = sigma * curvature[v];
  }
}

/** Houdini `ocl/sim/gasStickOnCollision.cl` 1:1 port (handles both Stick and Viscous Slip). */
__global__ void k_stick_or_slip_collision(const DeviceGridTopo topo,
                                          const float *phi_solid,
                                          const float3 *solid_vel_cell,
                                          const float *vel_u_in,
                                          const float *vel_v_in,
                                          const float *vel_w_in,
                                          float *dst_u,
                                          float *dst_v,
                                          float *dst_w,
                                          const float scale,
                                          const float stick_cells,
                                          const float stick_bias,
                                          const bool is_slip_pass)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float max_dist = fmaxf(stick_cells, 0.25f) * topo.dx;

  float *dsts[3] = {dst_u, dst_v, dst_w};
  const float *uins[3] = {vel_u_in, vel_v_in, vel_w_in};

  for (int axis = 0; axis < 3; ++axis) {
    const float3 xf = topo.face_pos_world(axis, tid, local);
    const float ps = topo.sample_cell_scalar(phi_solid, xf, topo.sdf_background);
    if (ps <= 0.0f || ps >= max_dist) {
      continue;
    }
    const float3 n = vnorm_safe(topo.sample_cell_gradient(phi_solid, xf, topo.sdf_background));
    const float3 u_fluid = topo.sample_mac_vel(vel_u_in, vel_v_in, vel_w_in, xf);
    const float3 u_solid = topo.sample_cell_vec3(solid_vel_cell, xf, make_float3(0, 0, 0));

    const float tau = 1.0f - fclamp(ps / max_dist, 0.0f, 1.0f);
    const float s = fclamp(scale, 0.0f, 1.0f) * houdini_bias(tau, stick_bias);
    if (!is_slip_pass) {
      /* Stick: blend fluid velocity toward collider velocity. */
      const float3 du = vsub(u_solid, u_fluid);
      const float du_n = vdot(du, n);
      const float3 du_norm = vmul(n, du_n);
      const float3 du_tang = vsub(du, du_norm);
      const float3 impulse = vmul(vadd(du_norm, du_tang), s);
      dsts[axis][v] = uins[axis][v] + vcomp(impulse, axis);
    }
    else {
      /* Viscous Slip: blend solid tangential velocity toward fluid (zero normal slip). */
      const float3 du = vsub(u_fluid, u_solid);
      const float du_n = vdot(du, n);
      const float3 du_tang = vsub(du, vmul(n, du_n));
      const float3 u_slip = vmad(du_tang, s, u_solid);
      dsts[axis][v] = vcomp(u_slip, axis);
    }
  }
}

__global__ void k_enforce_domain_and_guiding(const DeviceGridTopo topo,
                                             const float *open_u,
                                             const float *open_v,
                                             const float *open_w,
                                             const float *solid_u,
                                             const float *solid_v,
                                             const float *solid_w,
                                             const float *phi_velsurface,
                                             const float *phi_guidingsurface,
                                             const float *phi_pressuresurface,
                                             const float3 *boundary_vel,
                                             const bool enforce_guiding,
                                             const bool enforce_variational_solid,
                                             float *vel_u,
                                             float *vel_v,
                                             float *vel_w,
                                             uint8_t *valid_u,
                                             uint8_t *valid_v,
                                             uint8_t *valid_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);

  const float *opens[3] = {open_u, open_v, open_w};
  const float *solids[3] = {solid_u, solid_v, solid_w};
  float *vels[3] = {vel_u, vel_v, vel_w};
  uint8_t *valids[3] = {valid_u, valid_v, valid_w};

  for (int axis = 0; axis < 3; ++axis) {
    const bool closed_dom = topo.is_closed_domain_face(axis, gi, gj, gk);
    const bool outside_closed = topo.is_face_outside_closed_domain(axis, gi, gj, gk);
    const float beta = opens[axis][v];
    if (closed_dom) {
      vels[axis][v] = 0.0f;
      if (valids[axis] != nullptr) {
        valids[axis][v] = 1u;
      }
      continue;
    }
    if (enforce_variational_solid && (beta <= 0.0f || outside_closed)) {
      vels[axis][v] = outside_closed ? 0.0f : solids[axis][v];
      if (valids[axis] != nullptr) {
        valids[axis][v] = 1u;
      }
      continue;
    }
    if (enforce_guiding && boundary_vel != nullptr) {
      const int nbr = topo.lower_cell_across_face(axis, tid, local);
      const float pv0 = (phi_velsurface != nullptr) ? phi_velsurface[v] : topo.sdf_background;
      const float pv1 = (phi_velsurface != nullptr && nbr >= 0) ? phi_velsurface[nbr] : pv0;
      const float pg0 = (phi_guidingsurface != nullptr) ? phi_guidingsurface[v] : topo.sdf_background;
      const float pg1 = (phi_guidingsurface != nullptr && nbr >= 0) ? phi_guidingsurface[nbr] : pg0;
      const float pp0 = (phi_pressuresurface != nullptr) ? phi_pressuresurface[v] : topo.sdf_background;
      const float pp1 = (phi_pressuresurface != nullptr && nbr >= 0) ? phi_pressuresurface[nbr] : pp0;

      const bool in_vel = fminf(pv0, pv1) < 0.0f;
      const bool in_guide = fminf(pg0, pg1) < 0.0f;
      const bool near_pressure = fminf(pp0, pp1) < 2.5f * topo.dx;
      const float3 bv0 = boundary_vel[v];
      const float3 bv1 = (nbr >= 0) ? boundary_vel[nbr] : bv0;
      const float3 bv = vmul(vadd(bv0, bv1), 0.5f);
      const bool nonzero_bvel = vlen_sq(bv) > 1.0e-12f;

      if (in_vel || (in_guide && (!near_pressure || nonzero_bvel))) {
        vels[axis][v] = vcomp(bv, axis);
        if (valids[axis] != nullptr) {
          valids[axis][v] = 1u;
        }
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Coupled Full-Tensor Variational Viscosity PCG Kernels (Stage 03d)
 * \{ */

/** Computes cell volume fraction `V_c`, edge volume fractions `V_xy, V_xz, V_yz`, and edge
 * viscosities `mu_xy, mu_xz, mu_yz` for Batty & Bridson (2008) zero-traction coupled viscosity. */
__global__ void k_viscosity_prepare_stencils(const DeviceGridTopo topo,
                                             const float *phi_surface,
                                             const float *phi_solid,
                                             const float *viscosity_cell,
                                             const float default_viscosity,
                                             const bool varying_viscosity,
                                             const float wall_slip,
                                             float *vol_c,
                                             float *mu_c,
                                             float *mu_vol_xy,
                                             float *mu_vol_xz,
                                             float *mu_vol_yz)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  const float no_slip_weight = 1.0f - fclamp(wall_slip, 0.0f, 1.0f);

  auto cell_is_solid = [&](const int cv, const int cx, const int cy, const int cz) -> bool {
    if (topo.is_outside_closed_domain_cell(cx, cy, cz)) {
      return true;
    }
    return (cv >= 0 && phi_solid != nullptr && phi_solid[cv] < 0.0f);
  };

  auto cell_vol = [&](const int cv, const int cx, const int cy, const int cz) -> float {
    if (cv < 0 || topo.is_outside_closed_domain_cell(cx, cy, cz)) {
      return 0.0f;
    }
    const float pf = phi_surface[cv];
    /* Centered cut-cell fluid fraction (Batty & Bridson 2008): 0.5 at exact free surface,
     * 1.0 half a cell inside, 0.0 half a cell outside, so outer honey/cream skin retains full
     * coupled shear viscosity instead of shedding inviscid outer particles. */
    const float vf = fclamp(0.5f - pf * topo.inv_dx, 0.0f, 1.0f);
    if (vf <= 0.01f) {
      return 0.0f;
    }
    const float vs = (phi_solid != nullptr) ?
                         heaviside_smooth(phi_solid[cv] + 0.5f * topo.dx, topo.inv_dx) :
                         1.0f;
    const float val = vf * vs;
    return (val >= 0.01f) ? val : 0.0f;
  };
  auto cell_mu = [&](const int cv) -> float {
    if (cv < 0) {
      return 0.0f;
    }
    return varying_viscosity ? fmaxf(viscosity_cell[cv], 0.0f) : fmaxf(default_viscosity, 0.0f);
  };
  auto eval_edge_mv = [&](const int n0,
                          const int c0x,
                          const int c0y,
                          const int c0z,
                          const int n1,
                          const int c1x,
                          const int c1y,
                          const int c1z,
                          const int n2,
                          const int c2x,
                          const int c2y,
                          const int c2z,
                          const int n3,
                          const int c3x,
                          const int c3y,
                          const int c3z) -> float {
    const int ns[4] = {n0, n1, n2, n3};
    const int xs[4] = {c0x, c1x, c2x, c3x};
    const int ys[4] = {c0y, c1y, c2y, c3y};
    const int zs[4] = {c0z, c1z, c2z, c3z};
    float phi_open_sum = 0.0f;
    float mu_open_sum = 0.0f;
    int open_cnt = 0;
    int solid_cnt = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int cv = ns[i];
      if (cell_is_solid(cv, xs[i], ys[i], zs[i])) {
        solid_cnt++;
        continue;
      }
      if (cv < 0) {
        return 0.0f;
      }
      phi_open_sum += phi_surface[cv];
      mu_open_sum += cell_mu(cv);
      open_cnt++;
    }
    if (open_cnt == 0) {
      return 0.0f;
    }
    const float inv_open = 1.0f / float(open_cnt);
    /* Average phi_surface and viscosity over ONLY the non-solid cells bordering the edge so solid
     * walls and closed domain floors (which contain no particles and have phi_surface > 0) never
     * zero out the fluid-solid viscous shear coupling! Scale wall edges by (1 - wall_slip) to keep
     * the coupled stiffness matrix strictly SPD for all slip values [0, 1]. */
    const float phi_e = phi_open_sum * inv_open;
    const float vf = fclamp(0.5f - phi_e * topo.inv_dx, 0.0f, 1.0f);
    if (vf <= 0.01f) {
      return 0.0f;
    }
    const float slip_factor = (solid_cnt > 0) ? no_slip_weight : 1.0f;
    const float ve = vf * slip_factor;
    if (ve < 0.01f) {
      return 0.0f;
    }
    const float me = mu_open_sum * inv_open;
    return me * ve;
  };

  vol_c[v] = cell_vol(v, gi, gj, gk);
  mu_c[v] = cell_mu(v);

  /* Edge xy at (i-1/2, j-1/2, k). */
  mu_vol_xy[v] = eval_edge_mv(v,
                              gi,
                              gj,
                              gk,
                              topo.neighbor_voxel(tid, local, -1, 0, 0),
                              gi - 1,
                              gj,
                              gk,
                              topo.neighbor_voxel(tid, local, 0, -1, 0),
                              gi,
                              gj - 1,
                              gk,
                              topo.neighbor_voxel(tid, local, -1, -1, 0),
                              gi - 1,
                              gj - 1,
                              gk);
  /* Edge xz at (i-1/2, j, k-1/2). */
  mu_vol_xz[v] = eval_edge_mv(v,
                              gi,
                              gj,
                              gk,
                              topo.neighbor_voxel(tid, local, -1, 0, 0),
                              gi - 1,
                              gj,
                              gk,
                              topo.neighbor_voxel(tid, local, 0, 0, -1),
                              gi,
                              gj,
                              gk - 1,
                              topo.neighbor_voxel(tid, local, -1, 0, -1),
                              gi - 1,
                              gj,
                              gk - 1);
  /* Edge yz at (i, j-1/2, k-1/2). */
  mu_vol_yz[v] = eval_edge_mv(v,
                              gi,
                              gj,
                              gk,
                              topo.neighbor_voxel(tid, local, 0, -1, 0),
                              gi,
                              gj - 1,
                              gk,
                              topo.neighbor_voxel(tid, local, 0, 0, -1),
                              gi,
                              gj,
                              gk - 1,
                              topo.neighbor_voxel(tid, local, 0, -1, -1),
                              gi,
                              gj - 1,
                              gk - 1);
}

/** Coupled full-tensor viscosity operator `Ap = (rho * V_f * I - dt * div(2*mu*V*D)) p` on one
 * axis, plus diagonal assembly when `out_diag != nullptr`. */
__device__ __forceinline__ float eval_viscosity_row(const DeviceGridTopo &topo,
                                                    const int axis,
                                                    const int tid,
                                                    const int local,
                                                    const float *vol_c,
                                                    const float *mu_c,
                                                    const float *mu_vol_xy,
                                                    const float *mu_vol_xz,
                                                    const float *mu_vol_yz,
                                                    const float *pu,
                                                    const float *pv,
                                                    const float *pw,
                                                    const float dt_inv_dx2,
                                                    float &out_stress_diag)
{
  const int v = (tid << 9) | local;
  float stress_val = 0.0f;
  float s_diag = 0.0f;

  if (axis == 0) {
    /* u(i,j,k) between cells c+=(i,j,k) and c-=(i-1,j,k). */
    const int c_m = topo.neighbor_voxel(tid, local, -1, 0, 0);
    const int u_px = topo.neighbor_voxel(tid, local, 1, 0, 0);
    const int u_mx = c_m;
    const float u0 = pu[v];
    const float mv_cp = mu_c[v] * vol_c[v];
    const float mv_cm = (c_m >= 0) ? (mu_c[c_m] * vol_c[c_m]) : 0.0f;
    const float dxx_p = ((u_px >= 0) ? pu[u_px] : 0.0f) - u0;
    const float dxx_m = u0 - ((u_mx >= 0) ? pu[u_mx] : 0.0f);
    stress_val += 2.0f * dt_inv_dx2 * (mv_cm * dxx_m - mv_cp * dxx_p);
    s_diag += 2.0f * dt_inv_dx2 * (mv_cp + mv_cm);

    /* xy-edges: e- = (i,j,k), e+ = (i,j+1,k). */
    const int e_py = topo.neighbor_voxel(tid, local, 0, 1, 0);
    const int u_my = topo.neighbor_voxel(tid, local, 0, -1, 0);
    const int v_mx = c_m;
    const int v_py_mx = topo.neighbor_voxel(tid, local, -1, 1, 0);
    const float mv_xy_m = mu_vol_xy[v];
    const float mv_xy_p = (e_py >= 0) ? mu_vol_xy[e_py] : 0.0f;
    const float gxy_m = (u0 - ((u_my >= 0) ? pu[u_my] : 0.0f)) +
                        (pv[v] - ((v_mx >= 0) ? pv[v_mx] : 0.0f));
    const float gxy_p = (((e_py >= 0) ? pu[e_py] : 0.0f) - u0) +
                        (((e_py >= 0) ? pv[e_py] : 0.0f) - ((v_py_mx >= 0) ? pv[v_py_mx] : 0.0f));
    stress_val += dt_inv_dx2 * (mv_xy_m * gxy_m - mv_xy_p * gxy_p);
    s_diag += dt_inv_dx2 * (mv_xy_m + mv_xy_p);

    /* xz-edges: e- = (i,j,k), e+ = (i,j,k+1). */
    const int e_pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
    const int u_mz = topo.neighbor_voxel(tid, local, 0, 0, -1);
    const int w_mx = c_m;
    const int w_pz_mx = topo.neighbor_voxel(tid, local, -1, 0, 1);
    const float mv_xz_m = mu_vol_xz[v];
    const float mv_xz_p = (e_pz >= 0) ? mu_vol_xz[e_pz] : 0.0f;
    const float gxz_m = (u0 - ((u_mz >= 0) ? pu[u_mz] : 0.0f)) +
                        (pw[v] - ((w_mx >= 0) ? pw[w_mx] : 0.0f));
    const float gxz_p = (((e_pz >= 0) ? pu[e_pz] : 0.0f) - u0) +
                        (((e_pz >= 0) ? pw[e_pz] : 0.0f) - ((w_pz_mx >= 0) ? pw[w_pz_mx] : 0.0f));
    stress_val += dt_inv_dx2 * (mv_xz_m * gxz_m - mv_xz_p * gxz_p);
    s_diag += dt_inv_dx2 * (mv_xz_m + mv_xz_p);
  }
  else if (axis == 1) {
    /* v(i,j,k) between cells c+=(i,j,k) and c-=(i,j-1,k). */
    const int c_m = topo.neighbor_voxel(tid, local, 0, -1, 0);
    const int v_py = topo.neighbor_voxel(tid, local, 0, 1, 0);
    const int v_my = c_m;
    const float v0 = pv[v];
    const float mv_cp = mu_c[v] * vol_c[v];
    const float mv_cm = (c_m >= 0) ? (mu_c[c_m] * vol_c[c_m]) : 0.0f;
    const float dyy_p = ((v_py >= 0) ? pv[v_py] : 0.0f) - v0;
    const float dyy_m = v0 - ((v_my >= 0) ? pv[v_my] : 0.0f);
    stress_val += 2.0f * dt_inv_dx2 * (mv_cm * dyy_m - mv_cp * dyy_p);
    s_diag += 2.0f * dt_inv_dx2 * (mv_cp + mv_cm);

    /* xy-edges: e- = (i,j,k), e+ = (i+1,j,k). */
    const int e_px = topo.neighbor_voxel(tid, local, 1, 0, 0);
    const int v_mx = topo.neighbor_voxel(tid, local, -1, 0, 0);
    const int u_my = c_m;
    const int u_px_my = topo.neighbor_voxel(tid, local, 1, -1, 0);
    const float mv_xy_m = mu_vol_xy[v];
    const float mv_xy_p = (e_px >= 0) ? mu_vol_xy[e_px] : 0.0f;
    const float gxy_m = (pu[v] - ((u_my >= 0) ? pu[u_my] : 0.0f)) +
                        (v0 - ((v_mx >= 0) ? pv[v_mx] : 0.0f));
    const float gxy_p = (((e_px >= 0) ? pu[e_px] : 0.0f) - ((u_px_my >= 0) ? pu[u_px_my] : 0.0f)) +
                        (((e_px >= 0) ? pv[e_px] : 0.0f) - v0);
    stress_val += dt_inv_dx2 * (mv_xy_m * gxy_m - mv_xy_p * gxy_p);
    s_diag += dt_inv_dx2 * (mv_xy_m + mv_xy_p);

    /* yz-edges: e- = (i,j,k), e+ = (i,j,k+1). */
    const int e_pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
    const int v_mz = topo.neighbor_voxel(tid, local, 0, 0, -1);
    const int w_my = c_m;
    const int w_pz_my = topo.neighbor_voxel(tid, local, 0, -1, 1);
    const float mv_yz_m = mu_vol_yz[v];
    const float mv_yz_p = (e_pz >= 0) ? mu_vol_yz[e_pz] : 0.0f;
    const float gyz_m = (v0 - ((v_mz >= 0) ? pv[v_mz] : 0.0f)) +
                        (pw[v] - ((w_my >= 0) ? pw[w_my] : 0.0f));
    const float gyz_p = (((e_pz >= 0) ? pv[e_pz] : 0.0f) - v0) +
                        (((e_pz >= 0) ? pw[e_pz] : 0.0f) - ((w_pz_my >= 0) ? pw[w_pz_my] : 0.0f));
    stress_val += dt_inv_dx2 * (mv_yz_m * gyz_m - mv_yz_p * gyz_p);
    s_diag += dt_inv_dx2 * (mv_yz_m + mv_yz_p);
  }
  else {
    /* w(i,j,k) between cells c+=(i,j,k) and c-=(i,j,k-1). */
    const int c_m = topo.neighbor_voxel(tid, local, 0, 0, -1);
    const int w_pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
    const int w_mz = c_m;
    const float w0 = pw[v];
    const float mv_cp = mu_c[v] * vol_c[v];
    const float mv_cm = (c_m >= 0) ? (mu_c[c_m] * vol_c[c_m]) : 0.0f;
    const float dzz_p = ((w_pz >= 0) ? pw[w_pz] : 0.0f) - w0;
    const float dzz_m = w0 - ((w_mz >= 0) ? pw[w_mz] : 0.0f);
    stress_val += 2.0f * dt_inv_dx2 * (mv_cm * dzz_m - mv_cp * dzz_p);
    s_diag += 2.0f * dt_inv_dx2 * (mv_cp + mv_cm);

    /* xz-edges: e- = (i,j,k), e+ = (i+1,j,k). */
    const int e_px = topo.neighbor_voxel(tid, local, 1, 0, 0);
    const int w_mx = topo.neighbor_voxel(tid, local, -1, 0, 0);
    const int u_mz = c_m;
    const int u_px_mz = topo.neighbor_voxel(tid, local, 1, 0, -1);
    const float mv_xz_m = mu_vol_xz[v];
    const float mv_xz_p = (e_px >= 0) ? mu_vol_xz[e_px] : 0.0f;
    const float gxz_m = (pu[v] - ((u_mz >= 0) ? pu[u_mz] : 0.0f)) +
                        (w0 - ((w_mx >= 0) ? pw[w_mx] : 0.0f));
    const float gxz_p = (((e_px >= 0) ? pu[e_px] : 0.0f) - ((u_px_mz >= 0) ? pu[u_px_mz] : 0.0f)) +
                        (((e_px >= 0) ? pw[e_px] : 0.0f) - w0);
    stress_val += dt_inv_dx2 * (mv_xz_m * gxz_m - mv_xz_p * gxz_p);
    s_diag += dt_inv_dx2 * (mv_xz_m + mv_xz_p);

    /* yz-edges: e- = (i,j,k), e+ = (i,j+1,k). */
    const int e_py = topo.neighbor_voxel(tid, local, 0, 1, 0);
    const int w_my = topo.neighbor_voxel(tid, local, 0, -1, 0);
    const int v_mz = c_m;
    const int v_py_mz = topo.neighbor_voxel(tid, local, 0, 1, -1);
    const float mv_yz_m = mu_vol_yz[v];
    const float mv_yz_p = (e_py >= 0) ? mu_vol_yz[e_py] : 0.0f;
    const float gyz_m = (pv[v] - ((v_mz >= 0) ? pv[v_mz] : 0.0f)) +
                        (w0 - ((w_my >= 0) ? pw[w_my] : 0.0f));
    const float gyz_p = (((e_py >= 0) ? pv[e_py] : 0.0f) - ((v_py_mz >= 0) ? pv[v_py_mz] : 0.0f)) +
                        (((e_py >= 0) ? pw[e_py] : 0.0f) - w0);
    stress_val += dt_inv_dx2 * (mv_yz_m * gyz_m - mv_yz_p * gyz_p);
    s_diag += dt_inv_dx2 * (mv_yz_m + mv_yz_p);
  }

  out_stress_diag = s_diag;
  return stress_val;
}

__global__ void k_viscosity_build_system(const DeviceGridTopo topo,
                                         const float *open_u,
                                         const float *open_v,
                                         const float *open_w,
                                         const float *surf_u,
                                         const float *surf_v,
                                         const float *surf_w,
                                         const float *phi_solid,
                                         const float *solid_u,
                                         const float *solid_v,
                                         const float *solid_w,
                                         const float wall_slip,
                                         const float *density_cell,
                                         const float default_density,
                                         const bool varying_density,
                                         const float *vol_c,
                                         const float *mu_c,
                                         const float *mu_vol_xy,
                                         const float *mu_vol_xz,
                                         const float *mu_vol_yz,
                                         const float *vel_u,
                                         const float *vel_v,
                                         const float *vel_w,
                                         const float *bc_u,
                                         const float *bc_v,
                                         const float *bc_w,
                                         const float dt_inv_dx2,
                                         uint8_t *active_u,
                                         uint8_t *active_v,
                                         uint8_t *active_w,
                                         float *mass_u,
                                         float *mass_v,
                                         float *mass_w,
                                         float *inv_diag_u,
                                         float *inv_diag_v,
                                         float *inv_diag_w,
                                         float *rhs_u,
                                         float *rhs_v,
                                         float *rhs_w,
                                         float *x_u,
                                         float *x_v,
                                         float *x_w,
                                         const float *d_dt_sub = nullptr,
                                         const float inv_dx2 = 0.0f)
{
  const float eff_dt_inv = (d_dt_sub != nullptr) ? ((*d_dt_sub) * inv_dx2) : dt_inv_dx2;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float no_slip_weight = 1.0f - fclamp(wall_slip, 0.0f, 1.0f);

  const float *opens[3] = {open_u, open_v, open_w};
  const float *surfs[3] = {surf_u, surf_v, surf_w};
  const float *solids[3] = {solid_u, solid_v, solid_w};
  const float *vels[3] = {vel_u, vel_v, vel_w};
  uint8_t *actives[3] = {active_u, active_v, active_w};
  float *masses[3] = {mass_u, mass_v, mass_w};
  float *inv_diags[3] = {inv_diag_u, inv_diag_v, inv_diag_w};
  float *rhss[3] = {rhs_u, rhs_v, rhs_w};
  float *xs[3] = {x_u, x_v, x_w};

  for (int axis = 0; axis < 3; ++axis) {
    const float beta = opens[axis][v];
    const int nbr = topo.lower_cell_across_face(axis, tid, local);
    float rho = fmaxf(default_density, 1.0e-3f);
    if (varying_density && density_cell != nullptr) {
      const float r0 = density_cell[v];
      const float r1 = (nbr >= 0) ? density_cell[nbr] : r0;
      rho = fmaxf(0.5f * (r0 + r1), 1.0e-3f);
    }
    const float vf = surfs[axis][v] * beta;
    const float face_mass = rho * fmaxf(vf, 0.02f);

    /* Symmetric implicit Robin no-slip shear coupling on cut-cell / near-collider faces (0 < beta < 1
     * or adjacent cell within 0.35*dx of a collider). Guarantees thin ramps and curved colliders
     * enforce exact viscous no-slip even when sub-voxel faces are partially open, while scaling
     * cleanly to 0 when Wall Slip == 1.0. */
    float w_wall = 0.0f;
    float u_wall = 0.0f;
    if (beta > 0.0f && no_slip_weight > 1.0e-4f) {
      float solid_contact = 1.0f - fclamp(beta, 0.0f, 1.0f);
      if (phi_solid != nullptr) {
        const float ps0 = phi_solid[v];
        const float ps1 = (nbr >= 0) ? phi_solid[nbr] : ps0;
        const float ps_min = fminf(ps0, ps1);
        const float prox_band = 0.35f * topo.dx;
        if (ps_min < prox_band) {
          const float prox = 1.0f - fclamp(fmaxf(ps_min, 0.0f) / prox_band, 0.0f, 1.0f);
          solid_contact = fmaxf(solid_contact, prox);
        }
      }
      if (solid_contact > 1.0e-3f) {
        const float mu0 = mu_c[v];
        const float mu1 = (nbr >= 0) ? mu_c[nbr] : mu0;
        const float mu_f = fmaxf(0.5f * (mu0 + mu1), fmaxf(mu0, mu1) * 0.5f);
        w_wall = no_slip_weight * 2.0f * mu_f * eff_dt_inv * solid_contact;
        u_wall = (solids[axis] != nullptr) ? solids[axis][v] : 0.0f;
      }
    }

    float s_diag = 0.0f;
    const float bc_stress = eval_viscosity_row(topo,
                                               axis,
                                               tid,
                                               local,
                                               vol_c,
                                               mu_c,
                                               mu_vol_xy,
                                               mu_vol_xz,
                                               mu_vol_yz,
                                               bc_u,
                                               bc_v,
                                               bc_w,
                                               eff_dt_inv,
                                               s_diag);
    const float eff_mass = face_mass + w_wall;
    const float total_diag = eff_mass + s_diag;
    if (beta > 0.0f && total_diag > 1.0e-8f && (vf > 0.0f || s_diag > 1.0e-8f)) {
      actives[axis][v] = 1u;
      masses[axis][v] = eff_mass;
      inv_diags[axis][v] = 1.0f / total_diag;
      rhss[axis][v] = face_mass * vels[axis][v] + w_wall * u_wall - bc_stress;
      xs[axis][v] = vels[axis][v];
    }
    else {
      actives[axis][v] = 0u;
      masses[axis][v] = 0.0f;
      inv_diags[axis][v] = 0.0f;
      rhss[axis][v] = 0.0f;
      xs[axis][v] = 0.0f;
    }
  }
}

__global__ void k_viscosity_fill_dirichlet_bc(const int total_voxels,
                                              const float *open_u,
                                              const float *open_v,
                                              const float *open_w,
                                              const float *solid_u,
                                              const float *solid_v,
                                              const float *solid_w,
                                              float *bc_u,
                                              float *bc_v,
                                              float *bc_w)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  bc_u[v] = (open_u[v] <= 0.0f) ? solid_u[v] : 0.0f;
  bc_v[v] = (open_v[v] <= 0.0f) ? solid_v[v] : 0.0f;
  bc_w[v] = (open_w[v] <= 0.0f) ? solid_w[v] : 0.0f;
}

__global__ void k_viscosity_spmv(const DeviceGridTopo topo,
                                 const uint8_t *active_u,
                                 const uint8_t *active_v,
                                 const uint8_t *active_w,
                                 const float *mass_u,
                                 const float *mass_v,
                                 const float *mass_w,
                                 const float *vol_c,
                                 const float *mu_c,
                                 const float *mu_vol_xy,
                                 const float *mu_vol_xz,
                                 const float *mu_vol_yz,
                                 const float *pu,
                                 const float *pv,
                                 const float *pw,
                                 const float dt_inv_dx2,
                                 float *apu,
                                 float *apv,
                                 float *apw,
                                 const float *d_dt_sub = nullptr,
                                 const float inv_dx2 = 0.0f)
{
  const float eff_dt_inv = (d_dt_sub != nullptr) ? ((*d_dt_sub) * inv_dx2) : dt_inv_dx2;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const uint8_t *actives[3] = {active_u, active_v, active_w};
  const float *masses[3] = {mass_u, mass_v, mass_w};
  const float *ps[3] = {pu, pv, pw};
  float *aps[3] = {apu, apv, apw};

  for (int axis = 0; axis < 3; ++axis) {
    if (actives[axis][v] == 0u) {
      aps[axis][v] = 0.0f;
      continue;
    }
    float dummy_diag = 0.0f;
    const float stress = eval_viscosity_row(topo,
                                            axis,
                                            tid,
                                            local,
                                            vol_c,
                                            mu_c,
                                            mu_vol_xy,
                                            mu_vol_xz,
                                            mu_vol_yz,
                                            pu,
                                            pv,
                                            pw,
                                            eff_dt_inv,
                                            dummy_diag);
    aps[axis][v] = masses[axis][v] * ps[axis][v] + stress;
  }
}

__global__ void k_viscosity_commit(const int total_voxels,
                                   const uint8_t *active_u,
                                   const uint8_t *active_v,
                                   const uint8_t *active_w,
                                   const float *x_u,
                                   const float *x_v,
                                   const float *x_w,
                                   float *vel_u,
                                   float *vel_v,
                                   float *vel_w)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  if (active_u[v] != 0u) {
    vel_u[v] = x_u[v];
  }
  if (active_v[v] != 0u) {
    vel_v[v] = x_v[v];
  }
  if (active_w[v] != 0u) {
    vel_w[v] = x_w[v];
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Variational Cut-Cell GFM Pressure & 4-Level Tile Galerkin MG-PCG (Stage 03e)
 * \{ */

template<int SHIFT>
__device__ __forceinline__ int mg_neighbor_idx(const DeviceGridTopo &topo,
                                               const int tid,
                                               const int local_idx,
                                               const int di,
                                               const int dj,
                                               const int dk)
{
  constexpr int DIM = 1 << SHIFT;
  constexpr int MASK = DIM - 1;
  int lx = local_idx & MASK;
  int ly = (local_idx >> SHIFT) & MASK;
  int lz = (local_idx >> (2 * SHIFT)) & MASK;
  int nx = lx + di;
  int ny = ly + dj;
  int nz = lz + dk;
  if (uint32_t(nx | ny | nz) < uint32_t(DIM)) {
    return (tid << (3 * SHIFT)) | nx | (ny << SHIFT) | (nz << (2 * SHIFT));
  }
  int dtx = 0;
  int dty = 0;
  int dtz = 0;
  if (nx < 0) {
    dtx = -1;
    nx += DIM;
  }
  else if (nx >= DIM) {
    dtx = 1;
    nx -= DIM;
  }
  if (ny < 0) {
    dty = -1;
    ny += DIM;
  }
  else if (ny >= DIM) {
    dty = 1;
    ny -= DIM;
  }
  if (nz < 0) {
    dtz = -1;
    nz += DIM;
  }
  else if (nz >= DIM) {
    dtz = 1;
    nz -= DIM;
  }
  const int ntid = (dtx == 0 && dty == 0 && dtz == 0) ?
                       tid :
                       topo.tile_neighbors[tid * NBR_COUNT + nbr27_index(dtx, dty, dtz)];
  if (ntid < 0) {
    return -1;
  }
  return (ntid << (3 * SHIFT)) | nx | (ny << SHIFT) | (nz << (2 * SHIFT));
}

struct DeviceMgLevelView {
  float *diag = nullptr;
  float *dir_excess = nullptr;
  float *px = nullptr;
  float *py = nullptr;
  float *pz = nullptr;
  float *inv_diag = nullptr;
  float *rhs = nullptr;
  float *x = nullptr;
  float *x_alt = nullptr;
};

/** Sparse super-tile Galerkin MG level (L4: 2x2x2 tiles, L5: 4x4x4 tiles) eliminating the
 * high-resolution Level-3 coarse-grid convergence & single-CTA cliff at >= 4096 tiles. */
struct DeviceMgSuperLevelView {
  int32_t count = 0;
  const int3 *coords = nullptr;
  const int32_t *nbrs6 = nullptr;          /* [count * 6]: {-x, +x, -y, +y, -z, +z} */
  const int32_t *children = nullptr;       /* [count * 8]: up to 8 fine children (-1 if absent) */
  const int32_t *parent_of_fine = nullptr; /* [fine_count]: parent coarse node index */
  float *diag = nullptr;
  float *dir_excess = nullptr;
  float *px = nullptr;
  float *py = nullptr;
  float *pz = nullptr;
  float *inv_diag = nullptr;
  float *rhs = nullptr;
  float *x = nullptr;
};

__host__ __device__ __forceinline__ int floor_div2(const int x)
{
  return (x >= 0) ? (x >> 1) : -((-x + 1) >> 1);
}

__device__ __forceinline__ int mg_super_lookup_hash(const uint64_t *hash_keys,
                                                    const int32_t *hash_ids,
                                                    const uint32_t hash_mask,
                                                    const int cx,
                                                    const int cy,
                                                    const int cz)
{
  const uint64_t key = pack_tile_key(cx, cy, cz);
  uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
  for (uint32_t p = 0; p <= hash_mask; ++p) {
    const uint64_t k = hash_keys[slot];
    if (k == key) {
      return hash_ids[slot];
    }
    if (k == EMPTY_TILE_KEY) {
      return -1;
    }
    slot = (slot + 1u) & hash_mask;
  }
  return -1;
}

__global__ void k_mg_insert_super_keys(const int3 *fine_coords,
                                       const int fine_count,
                                       uint64_t *hash_keys,
                                       const uint32_t hash_mask)
{
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= fine_count) {
    return;
  }
  const int3 fc = fine_coords[f];
  insert_tile_key_atomic(
      hash_keys, hash_mask, pack_tile_key(floor_div2(fc.x), floor_div2(fc.y), floor_div2(fc.z)));
}

__global__ void k_mg_link_super_topology(const int3 *fine_coords,
                                         const int fine_count,
                                         const int3 *coarse_coords,
                                         const int coarse_count,
                                         const uint64_t *coarse_hash_keys,
                                         const int32_t *coarse_hash_ids,
                                         const uint32_t coarse_hash_mask,
                                         int32_t *parent_of_fine,
                                         int32_t *children_out,
                                         int32_t *nbrs6_out)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < fine_count) {
    const int3 fc = fine_coords[idx];
    const int cx = floor_div2(fc.x);
    const int cy = floor_div2(fc.y);
    const int cz = floor_div2(fc.z);
    const int c = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cx, cy, cz);
    parent_of_fine[idx] = c;
    if (c >= 0) {
      const int oct = (fc.x & 1) | ((fc.y & 1) << 1) | ((fc.z & 1) << 2);
      children_out[c * 8 + oct] = idx;
    }
  }
  if (idx < coarse_count) {
    const int3 cc = coarse_coords[idx];
    int32_t *nb = nbrs6_out + idx * 6;
    nb[0] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x - 1, cc.y, cc.z);
    nb[1] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x + 1, cc.y, cc.z);
    nb[2] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x, cc.y - 1, cc.z);
    nb[3] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x, cc.y + 1, cc.z);
    nb[4] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x, cc.y, cc.z - 1);
    nb[5] = mg_super_lookup_hash(
        coarse_hash_keys, coarse_hash_ids, coarse_hash_mask, cc.x, cc.y, cc.z + 1);
  }
}

__global__ void k_mg_build_super_matrix(const float *fine_diag,
                                        const float *fine_dir_excess,
                                        const float *fine_px,
                                        const float *fine_py,
                                        const float *fine_pz,
                                        DeviceMgSuperLevelView coarse,
                                        const int32_t *fine_active_slot = nullptr,
                                        const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= coarse.count) {
    return;
  }
  const int32_t *ch = coarse.children + c * 8;
  const int32_t *nb = coarse.nbrs6 + c * 6;
  const bool has_px = (nb[1] >= 0);
  const bool has_py = (nb[3] >= 0);
  const bool has_pz = (nb[5] >= 0);

  float dir_ex = 0.0f;
  float c_px = 0.0f;
  float c_py = 0.0f;
  float c_pz = 0.0f;
#pragma unroll
  for (int oct = 0; oct < 8; ++oct) {
    const int f = ch[oct];
    if (f < 0 || (fine_active_slot != nullptr && fine_active_slot[f] < 0) || fine_diag[f] <= 0.0f) {
      continue;
    }
    dir_ex += fine_dir_excess[f];
    if ((oct & 1) != 0 && has_px) {
      c_px += fine_px[f];
    }
    if ((oct & 2) != 0 && has_py) {
      c_py += fine_py[f];
    }
    if ((oct & 4) != 0 && has_pz) {
      c_pz += fine_pz[f];
    }
  }
  constexpr float COARSE_COND_SUPER = 0.72f;
  coarse.dir_excess[c] = dir_ex;
  coarse.px[c] = c_px * COARSE_COND_SUPER;
  coarse.py[c] = c_py * COARSE_COND_SUPER;
  coarse.pz[c] = c_pz * COARSE_COND_SUPER;
}

__global__ void k_mg_finalize_super_diag(DeviceMgSuperLevelView coarse,
                                         const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= coarse.count) {
    return;
  }
  const int32_t *nb = coarse.nbrs6 + c * 6;
  const int n_mx = nb[0];
  const int n_my = nb[2];
  const int n_mz = nb[4];
  const float d = coarse.dir_excess[c] + coarse.px[c] + coarse.py[c] + coarse.pz[c] +
                  ((n_mx >= 0) ? coarse.px[n_mx] : 0.0f) +
                  ((n_my >= 0) ? coarse.py[n_my] : 0.0f) +
                  ((n_mz >= 0) ? coarse.pz[n_mz] : 0.0f);
  coarse.diag[c] = d;
  coarse.inv_diag[c] = (d > 1.0e-12f) ? (1.0f / d) : 0.0f;
}

__global__ void k_pressure_build_proj_sdf(const DeviceGridTopo topo,
                                          const int32_t *tile_list,
                                          const int list_len,
                                          const float *phi_surface,
                                          const float *phi_solid,
                                          const float *phi_domain,
                                          const float *phi_pressuresurface,
                                          const uint8_t *wall_detached,
                                          const float surface_extrapolation,
                                          float *phi_proj,
                                          const int32_t *list_len_ptr = nullptr,
                                          const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const int eff_len = (list_len_ptr != nullptr) ? *list_len_ptr : list_len;
  const int tid = (tile_list != nullptr) ?
                      ((int(blockIdx.x) < eff_len) ? tile_list[blockIdx.x] : -1) :
                      int(blockIdx.x);
  if (tid < 0 || tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (wall_detached != nullptr && wall_detached[v] != 0u) {
    phi_proj[v] = 0.25f * topo.dx;
    return;
  }
  float pf = phi_surface[v];
  if (surface_extrapolation > 0.0f && phi_solid != nullptr && phi_solid[v] < 0.0f) {
    pf -= surface_extrapolation * topo.dx * fclamp(-phi_solid[v] * topo.inv_dx, 0.0f, 1.0f);
  }
  const float pd = topo.domain_sdf_at_cell(phi_domain, tid, local);
  float pp = fmaxf(pf, pd);
  if (phi_pressuresurface != nullptr && phi_pressuresurface[v] < 0.0f) {
    pp = fmaxf(pp, -phi_pressuresurface[v]);
  }
  phi_proj[v] = pp;
}

__global__ void k_pressure_assemble_variational(const DeviceGridTopo topo,
                                                const int32_t *tile_list,
                                                const int list_len,
                                                const float *phi_proj,
                                                const float *phi_pressuresurface,
                                                const float *boundary_pressure,
                                                const float *surface_pressure,
                                                const float *open_u,
                                                const float *open_v,
                                                const float *open_w,
                                                const float *vel_u,
                                                const float *vel_v,
                                                const float *vel_w,
                                                const float *solid_u,
                                                const float *solid_v,
                                                const float *solid_w,
                                                const float *density_cell,
                                                const float *goal_div,
                                                const float default_density,
                                                const bool varying_density,
                                                const float p_scale, /* dt_sub / (rho0 * dx) */
                                                float *a_diag,
                                                float *a_dir_excess,
                                                float *a_px,
                                                float *a_py,
                                                float *a_pz,
                                                float *a_inv_diag,
                                                float *rhs,
                                                uint8_t *is_dof,
                                                uint8_t *touches_wall,
                                                int32_t *fluid_count_out,
                                                double *div_sum_out,
                                                float *div_max_out,
                                                int32_t *active_tiles_out,
                                                int32_t *active_tile_slot_out,
                                                int32_t *active_tile_count_out,
                                                int32_t *first_dof_out,
                                                int32_t *has_dirichlet_out,
                                                const int32_t *list_len_ptr = nullptr,
                                                const int32_t *run_gate = nullptr,
                                                const float *d_dt_sub = nullptr,
                                                const float p_scale_coef = 0.0f,
                                                const int32_t *cell_start = nullptr,
                                                const int32_t *cell_end = nullptr,
                                                const float drift_rest_ppc = 0.0f,
                                                const float dt_sub_host = 0.0f,
                                                const float *phi_solid = nullptr,
                                                const uint8_t *wall_detached = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const float p_scale_eff = (d_dt_sub != nullptr) ? ((*d_dt_sub) * p_scale_coef) : p_scale;
  const int eff_len = (list_len_ptr != nullptr) ? *list_len_ptr : list_len;
  const int tid = (tile_list != nullptr) ?
                      ((int(blockIdx.x) < eff_len) ? tile_list[blockIdx.x] : -1) :
                      int(blockIdx.x);
  if (tid < 0 || tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const float phi_i = phi_proj[v];
  int ux_p = -1;
  int vy_p = -1;
  int wz_p = -1;
  float b_mx = 0.0f;
  float b_px = 0.0f;
  float b_my = 0.0f;
  float b_py = 0.0f;
  float b_mz = 0.0f;
  float b_pz = 0.0f;
  bool active = false;
  if (phi_i < 0.0f) {
    ux_p = topo.upper_face(0, tid, local);
    vy_p = topo.upper_face(1, tid, local);
    wz_p = topo.upper_face(2, tid, local);

    b_mx = open_u[v];
    b_px = (ux_p >= 0) ? open_u[ux_p] : 0.0f;
    b_my = open_v[v];
    b_py = (vy_p >= 0) ? open_v[vy_p] : 0.0f;
    b_mz = open_w[v];
    b_pz = (wz_p >= 0) ? open_w[wz_p] : 0.0f;

    active = (b_mx + b_px + b_my + b_py + b_mz + b_pz) > 0.0f;
  }

  int local_fc = 0;
  double local_div = 0.0;
  float local_max = 0.0f;
  bool has_dir_face = false;

  if (!active) {
    a_diag[v] = 0.0f;
    a_dir_excess[v] = 0.0f;
    a_px[v] = 0.0f;
    a_py[v] = 0.0f;
    a_pz[v] = 0.0f;
    a_inv_diag[v] = 0.0f;
    rhs[v] = 0.0f;
    is_dof[v] = 0u;
    touches_wall[v] = 0u;
  }
  else {
    const float rho0 = fmaxf(default_density, 1.0e-3f);
    const float rho_i = varying_density ? fmaxf(density_cell[v], 1.0e-3f) : rho0;
    const float ps_i = (surface_pressure != nullptr) ? surface_pressure[v] : 0.0f;

    float diag = 0.0f;
    float dir_excess = 0.0f;
    float off_px = 0.0f;
    float off_py = 0.0f;
    float off_pz = 0.0f;
    float div_flux = 0.0f;
    float rhs_bc = 0.0f;
    bool wall_adj = false;
    bool adj_press_bnd = (phi_pressuresurface != nullptr && phi_pressuresurface[v] < 2.0f * topo.dx);

#pragma unroll
    for (int f = 0; f < 6; ++f) {
      int j = -1;
      float beta = 0.0f;
      float u_f = 0.0f;
      float us_f = 0.0f;
      const float sgn = ((f & 1) == 0) ? -1.0f : 1.0f;
      if (f == 0) {
        j = topo.neighbor_voxel(tid, local, -1, 0, 0);
        beta = b_mx;
        u_f = vel_u[v];
        us_f = solid_u[v];
      }
      else if (f == 1) {
        j = ux_p;
        beta = b_px;
        u_f = (j >= 0) ? vel_u[j] : 0.0f;
        us_f = (j >= 0) ? solid_u[j] : 0.0f;
      }
      else if (f == 2) {
        j = topo.neighbor_voxel(tid, local, 0, -1, 0);
        beta = b_my;
        u_f = vel_v[v];
        us_f = solid_v[v];
      }
      else if (f == 3) {
        j = vy_p;
        beta = b_py;
        u_f = (j >= 0) ? vel_v[j] : 0.0f;
        us_f = (j >= 0) ? solid_v[j] : 0.0f;
      }
      else if (f == 4) {
        j = topo.neighbor_voxel(tid, local, 0, 0, -1);
        beta = b_mz;
        u_f = vel_w[v];
        us_f = solid_w[v];
      }
      else {
        j = wz_p;
        beta = b_pz;
        u_f = (j >= 0) ? vel_w[j] : 0.0f;
        us_f = (j >= 0) ? solid_w[j] : 0.0f;
      }

      const float phi_j = (j >= 0) ? phi_proj[j] : topo.sdf_background;
      const bool solid_neumann_j =
          (beta > 0.0f && j >= 0 && phi_j >= 0.0f && phi_solid != nullptr && phi_solid[j] <= 0.0f &&
           !(phi_pressuresurface != nullptr && phi_pressuresurface[j] < 0.0f) &&
           (wall_detached == nullptr || wall_detached[j] == 0u));

      if (beta < 0.999f || solid_neumann_j) {
        wall_adj = true;
      }
      if (solid_neumann_j) {
        /* Never treat a submerged solid cell (phi_solid <= 0) as atmospheric p=0 air. */
        div_flux += sgn * us_f;
        continue;
      }
      div_flux += sgn * (beta * u_f + (1.0f - beta) * us_f);
      if (beta <= 0.0f) {
        continue;
      }

      if (j >= 0 && phi_pressuresurface != nullptr && phi_pressuresurface[j] < 0.0f) {
        adj_press_bnd = true;
      }
      const float rho_j = (varying_density && j >= 0) ? fmaxf(density_cell[j], 1.0e-3f) : rho0;
      const float eta = fclamp(rho0 / (0.5f * (rho_i + rho_j)), 0.01f, 100.0f);

      if (j >= 0 && phi_j < 0.0f) {
        const float w = beta * eta;
        diag += w;
        if (f == 1) off_px = w;
        else if (f == 3) off_py = w;
        else if (f == 5) off_pz = w;
      }
      else {
        float theta = 1.0f;
        float p_bc = 0.0f;
        if (j >= 0 && phi_pressuresurface != nullptr && phi_pressuresurface[j] < 0.0f &&
            boundary_pressure != nullptr)
        {
          theta = 1.0f;
          p_bc = boundary_pressure[j];
        }
        else {
          const float denom = fabsf(phi_i) + fabsf(phi_j);
          theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_i) / denom) : 1.0f, 0.20f, 1.0f);
          if (surface_pressure != nullptr) {
            const float ps_j = (j >= 0) ? surface_pressure[j] : ps_i;
            p_bc = (1.0f - theta) * ps_i + theta * ps_j;
          }
        }
        const float w_dir = (beta * eta) / theta;
        diag += w_dir;
        dir_excess += w_dir;
        rhs_bc += w_dir * (p_scale_eff * p_bc);
      }
    }

    float goal_d = (goal_div != nullptr) ? goal_div[v] : 0.0f;
    if (cell_start != nullptr && cell_end != nullptr && drift_rest_ppc > 0.0f &&
        (d_dt_sub == nullptr || (*d_dt_sub) > 1.0e-7f))
    {
      const int cs = cell_start[v];
      const int ce = cell_end[v];
      const float ppc = (cs >= 0 && ce > cs) ? float(ce - cs) : 0.0f;
      /* Maintain physical incompressible volume smoothly without discontinuous surface-to-interior
       * jumps: ramp gain & cap smoothly with SDF depth from free surface to interior. */
      const float thresh = drift_rest_ppc * 1.28f;
      if (ppc > thresh) {
        const float dt_eff = fmaxf((d_dt_sub != nullptr) ? (*d_dt_sub) : dt_sub_host, 1.0e-4f);
        const bool is_interior = (dir_excess <= 1.0e-9f);
        const float cell_open =
            fclamp((b_mx + b_px + b_my + b_py + b_mz + b_pz) * (1.0f / 6.0f), 0.0f, 1.0f);
        if (is_interior && !wall_adj) {
          const float depth_t = fclamp((-phi_i) / fmaxf(1.5f * topo.dx, 1.0e-6f), 0.0f, 1.0f);
          const float smooth_d = depth_t * depth_t * (3.0f - 2.0f * depth_t);
          const float max_exc = 0.15f + 0.65f * smooth_d;
          const float gain = (0.025f + 0.175f * smooth_d) * cell_open;
          const float excess = fminf((ppc - thresh) / fmaxf(drift_rest_ppc, 1.0f), max_exc);
          goal_d += (gain / dt_eff) * excess;
        }
      }
    }
    const float b_val = -div_flux + topo.dx * goal_d + rhs_bc;

    if (diag <= 1.0e-5f) {
      /* Completely enclosed by solid walls (no valid fluid/Dirichlet coupling): deactivate cell
       * cleanly to prevent zero-diagonal singular pressure blowup. */
      active = false;
      a_diag[v] = 0.0f;
      a_dir_excess[v] = 0.0f;
      a_px[v] = 0.0f;
      a_py[v] = 0.0f;
      a_pz[v] = 0.0f;
      a_inv_diag[v] = 0.0f;
      rhs[v] = 0.0f;
      is_dof[v] = 0u;
      touches_wall[v] = 0u;
      has_dir_face = false;
    }
    else {
      a_diag[v] = diag;
      a_dir_excess[v] = dir_excess;
      a_px[v] = off_px;
      a_py[v] = off_py;
      a_pz[v] = off_pz;
      a_inv_diag[v] = 1.0f / diag;
      rhs[v] = b_val;
      is_dof[v] = 1u;
      touches_wall[v] = (wall_adj && !adj_press_bnd) ? 1u : 0u;
      has_dir_face = (dir_excess > 1.0e-9f);

      const float abs_div = fabsf(div_flux * topo.inv_dx);
      local_fc = 1;
      local_div = double(abs_div);
      local_max = abs_div;
    }
  }

  /* Active-tile compaction & sealed-pocket pin detection: single hardware ballot when stats aren't requested. */
  if (fluid_count_out == nullptr && div_sum_out == nullptr && div_max_out == nullptr) {
    const int any_act = __syncthreads_or(active ? 1 : 0);
    const int any_dir = __syncthreads_or(has_dir_face ? 1 : 0);
    if (any_act != 0 && any_dir == 0 && first_dof_out != nullptr && active) {
      atomicMin(first_dof_out, v);
    }
    if (local == 0) {
      if (any_dir != 0 && has_dirichlet_out != nullptr) {
        *has_dirichlet_out = 1;
      }
      if (active_tile_count_out != nullptr) {
        if (any_act != 0 && active_tiles_out != nullptr) {
          const int slot = atomicAdd(active_tile_count_out, 1);
          active_tiles_out[slot] = tid;
          if (active_tile_slot_out != nullptr) {
            active_tile_slot_out[tid] = slot;
          }
        }
        else if (active_tile_slot_out != nullptr) {
          active_tile_slot_out[tid] = -1;
        }
      }
    }
  }
  else {
    const unsigned mask = 0xFFFFFFFFu;
    const int lane = local & 31;
    const int warp = local >> 5;
    int w_fc = local_fc;
    double w_div = local_div;
    float w_max = local_max;
    int w_dir = has_dir_face ? 1 : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      w_fc += __shfl_down_sync(mask, w_fc, off);
      w_div += __shfl_down_sync(mask, w_div, off);
      w_max = fmaxf(w_max, __shfl_down_sync(mask, w_max, off));
      w_dir |= __shfl_down_sync(mask, w_dir, off);
    }
    __shared__ int s_fc[16];
    __shared__ double s_div[16];
    __shared__ float s_max[16];
    __shared__ int s_dir[16];
    if (lane == 0) {
      s_fc[warp] = w_fc;
      s_div[warp] = w_div;
      s_max[warp] = w_max;
      s_dir[warp] = w_dir;
    }
    __syncthreads();
    if (warp == 0) {
      int b_fc = (lane < 16) ? s_fc[lane] : 0;
      double b_div = (lane < 16) ? s_div[lane] : 0.0;
      float b_max = (lane < 16) ? s_max[lane] : 0.0f;
      int b_dir = (lane < 16) ? s_dir[lane] : 0;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        b_fc += __shfl_down_sync(mask, b_fc, off);
        b_div += __shfl_down_sync(mask, b_div, off);
        b_max = fmaxf(b_max, __shfl_down_sync(mask, b_max, off));
        b_dir |= __shfl_down_sync(mask, b_dir, off);
      }
      if (lane == 0) {
        if (fluid_count_out != nullptr && b_fc > 0) {
          atomicAdd(fluid_count_out, b_fc);
        }
        if (div_sum_out != nullptr && b_div != 0.0) {
          atomicAdd(div_sum_out, b_div);
        }
        if (div_max_out != nullptr && b_max > 0.0f) {
          atomicMaxFloat(div_max_out, b_max);
        }
        if (b_dir != 0 && has_dirichlet_out != nullptr) {
          *has_dirichlet_out = 1;
        }
        if (active_tiles_out != nullptr && active_tile_count_out != nullptr && b_fc > 0) {
          const int slot = atomicAdd(active_tile_count_out, 1);
          active_tiles_out[slot] = tid;
          if (active_tile_slot_out != nullptr) {
            active_tile_slot_out[tid] = slot;
          }
        }
        else if (active_tile_slot_out != nullptr) {
          active_tile_slot_out[tid] = -1;
        }
      }
    }
    /* Only compute min DOF index if this tile had DOFs with zero Dirichlet faces. */
    const int tile_dir = __syncthreads_or(has_dir_face ? 1 : 0);
    if (tile_dir == 0 && active && first_dof_out != nullptr) {
      atomicMin(first_dof_out, v);
    }
  }
}

__global__ void k_pressure_init_slots(int32_t *int_slots,
                                      double *double_slots,
                                      float *float_slots,
                                      const bool reset_stats_slots,
                                      const bool reset_active_tiles,
                                      const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int_slots[1] = INT_MAX;
    int_slots[2] = 0;
    int_slots[5] = 0;
    if (reset_stats_slots) {
      int_slots[0] = 0;
      double_slots[0] = 0.0;
      double_slots[1] = 0.0;
      float_slots[0] = 0.0f;
      float_slots[1] = 0.0f;
    }
    if (reset_active_tiles) {
      int_slots[4] = 0;
    }
  }
}

/** Pin one DOF inside sealed zero-Dirichlet pockets (warp/block reduced to avoid atomic storms). */
__global__ void k_pressure_pin_sealed_check(const int total_voxels,
                                            const uint8_t *is_dof,
                                            const float *a_dir_excess,
                                            int32_t *first_dof_out,
                                            int32_t *has_dirichlet_out)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const bool active = (v < total_voxels) && (is_dof[v] != 0u);
  const bool has_dir = active && (a_dir_excess[v] > 1.0e-9f);
  const unsigned mask = 0xFFFFFFFFu;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int min_v = active ? v : INT_MAX;
  int dir_any = has_dir ? 1 : 0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    min_v = min(min_v, __shfl_down_sync(mask, min_v, off));
    dir_any |= __shfl_down_sync(mask, dir_any, off);
  }
  __shared__ int s_min[8];
  __shared__ int s_dir[8];
  if (lane == 0) {
    s_min[warp] = min_v;
    s_dir[warp] = dir_any;
  }
  __syncthreads();
  if (warp == 0) {
    int bmin = (lane < 8) ? s_min[lane] : INT_MAX;
    int bdir = (lane < 8) ? s_dir[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      bmin = min(bmin, __shfl_down_sync(mask, bmin, off));
      bdir |= __shfl_down_sync(mask, bdir, off);
    }
    if (lane == 0) {
      if (bmin < INT_MAX) {
        atomicMin(first_dof_out, bmin);
      }
      if (bdir != 0) {
        *has_dirichlet_out = 1;
      }
    }
  }
}

__global__ void k_pressure_apply_pin(const int32_t *first_dof,
                                     const int32_t *has_dirichlet,
                                     float *a_diag,
                                     float *a_dir_excess,
                                     float *a_inv_diag,
                                     const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0 && *has_dirichlet == 0) {
    const int v = *first_dof;
    if (v >= 0 && v < INT_MAX) {
      a_diag[v] += 1.0f;
      a_dir_excess[v] += 1.0f;
      a_inv_diag[v] = 1.0f / a_diag[v];
    }
  }
}

/** Exact 7-point symmetric matrix-vector product at any MG level `SHIFT in {3, 2, 1, 0}`. */
template<int SHIFT>
__global__ void k_spmv_level(const DeviceGridTopo topo,
                             const float *a_diag,
                             const float *a_px,
                             const float *a_py,
                             const float *a_pz,
                             const float *x,
                             float *ax)
{
  constexpr int CELL_PER_TILE = 1 << (3 * SHIFT);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * CELL_PER_TILE;
  if (idx >= total) {
    return;
  }
  const float d = a_diag[idx];
  if (d <= 0.0f) {
    ax[idx] = 0.0f;
    return;
  }
  const int tid = idx >> (3 * SHIFT);
  const int loc = idx & (CELL_PER_TILE - 1);

  float sum = d * x[idx];
  const int n_px = mg_neighbor_idx<SHIFT>(topo, tid, loc, 1, 0, 0);
  const int n_mx = mg_neighbor_idx<SHIFT>(topo, tid, loc, -1, 0, 0);
  const int n_py = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 1, 0);
  const int n_my = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, -1, 0);
  const int n_pz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, 1);
  const int n_mz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, -1);

  if (n_px >= 0) sum -= a_px[idx] * x[n_px];
  if (n_mx >= 0) sum -= a_px[n_mx] * x[n_mx];
  if (n_py >= 0) sum -= a_py[idx] * x[n_py];
  if (n_my >= 0) sum -= a_py[n_my] * x[n_my];
  if (n_pz >= 0) sum -= a_pz[idx] * x[n_pz];
  if (n_mz >= 0) sum -= a_pz[n_mz] * x[n_mz];
  ax[idx] = sum;
}

/** Exact Galerkin coarsening `A_c = P^T A_f P` from `FINE_SHIFT` to `FINE_SHIFT - 1`. */
template<int FINE_SHIFT>
__global__ void k_mg_build_coarse_offdiag(const DeviceGridTopo topo,
                                          const float *f_dir_excess,
                                          const float *f_px,
                                          const float *f_py,
                                          const float *f_pz,
                                          float *c_dir_excess,
                                          float *c_px,
                                          float *c_py,
                                          float *c_pz)
{
  constexpr int C_SHIFT = FINE_SHIFT - 1;
  constexpr int C_CELLS = 1 << (3 * C_SHIFT);
  constexpr int C_MASK = (1 << C_SHIFT) - 1;

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * C_CELLS;
  if (idx >= total) {
    return;
  }
  const int tid = idx >> (3 * C_SHIFT);
  const int cloc = idx & (C_CELLS - 1);
  const int cx = cloc & C_MASK;
  const int cy = (cloc >> C_SHIFT) & C_MASK;
  const int cz = (cloc >> (2 * C_SHIFT)) & C_MASK;

  float dir_sum = 0.0f;
  float px_sum = 0.0f;
  float py_sum = 0.0f;
  float pz_sum = 0.0f;

  for (int oz = 0; oz < 2; ++oz) {
    const int fz = (cz << 1) + oz;
    for (int oy = 0; oy < 2; ++oy) {
      const int fy = (cy << 1) + oy;
      for (int ox = 0; ox < 2; ++ox) {
        const int fx = (cx << 1) + ox;
        const int fidx = (tid << (3 * FINE_SHIFT)) | fx | (fy << FINE_SHIFT) |
                         (fz << (2 * FINE_SHIFT));
        dir_sum += f_dir_excess[fidx];
        if (ox == 1) px_sum += f_px[fidx];
        if (oy == 1) py_sum += f_py[fidx];
        if (oz == 1) pz_sum += f_pz[fidx];
      }
    }
  }
  c_dir_excess[idx] = dir_sum;
  c_px[idx] = px_sum;
  c_py[idx] = py_sum;
  c_pz[idx] = pz_sum;
}

template<int C_SHIFT>
__global__ void k_mg_finalize_coarse_diag(const DeviceGridTopo topo,
                                          const float *c_dir_excess,
                                          const float *c_px,
                                          const float *c_py,
                                          const float *c_pz,
                                          float *c_diag,
                                          float *c_inv_diag)
{
  constexpr int C_CELLS = 1 << (3 * C_SHIFT);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * C_CELLS;
  if (idx >= total) {
    return;
  }
  const int tid = idx >> (3 * C_SHIFT);
  const int cloc = idx & (C_CELLS - 1);

  const int n_mx = mg_neighbor_idx<C_SHIFT>(topo, tid, cloc, -1, 0, 0);
  const int n_my = mg_neighbor_idx<C_SHIFT>(topo, tid, cloc, 0, -1, 0);
  const int n_mz = mg_neighbor_idx<C_SHIFT>(topo, tid, cloc, 0, 0, -1);

  const float diag = c_dir_excess[idx] + c_px[idx] + ((n_mx >= 0) ? c_px[n_mx] : 0.0f) +
                     c_py[idx] + ((n_my >= 0) ? c_py[n_my] : 0.0f) + c_pz[idx] +
                     ((n_mz >= 0) ? c_pz[n_mz] : 0.0f);
  c_diag[idx] = diag;
  c_inv_diag[idx] = (diag > 1.0e-12f) ? (1.0f / diag) : 0.0f;
}

/** Fused shared-memory Galerkin coarsening `mg0 -> mg1 -> mg2 -> mg3` (`<<<nt, 64>>>`). */
__global__ void k_mg_build_coarse_hierarchy(const DeviceGridTopo topo,
                                            const int32_t *tile_list,
                                            const int list_len,
                                            const int32_t *active_tile_slot,
                                            const float *f_dir_excess,
                                            const float *f_px,
                                            const float *f_py,
                                            const float *f_pz,
                                            DeviceMgLevelView mg1,
                                            DeviceMgLevelView mg2,
                                            DeviceMgLevelView mg3,
                                            const int32_t *list_len_ptr = nullptr,
                                            const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const int eff_len = (list_len_ptr != nullptr) ? *list_len_ptr : list_len;
  const int tid = (tile_list != nullptr) ?
                      ((int(blockIdx.x) < eff_len) ? tile_list[blockIdx.x] : -1) :
                      int(blockIdx.x);
  if (tid < 0 || tid >= topo.num_tiles) {
    return;
  }
  const int cloc1 = threadIdx.x;
  if (active_tile_slot != nullptr && active_tile_slot[tid] < 0) {
    const int idx1 = (tid << 6) | cloc1;
    mg1.dir_excess[idx1] = 0.0f;
    mg1.px[idx1] = 0.0f;
    mg1.py[idx1] = 0.0f;
    mg1.pz[idx1] = 0.0f;
    if (cloc1 < 8) {
      const int idx2 = (tid << 3) | cloc1;
      mg2.dir_excess[idx2] = 0.0f;
      mg2.px[idx2] = 0.0f;
      mg2.py[idx2] = 0.0f;
      mg2.pz[idx2] = 0.0f;
    }
    if (cloc1 == 0) {
      mg3.dir_excess[tid] = 0.0f;
      mg3.px[tid] = 0.0f;
      mg3.py[tid] = 0.0f;
      mg3.pz[tid] = 0.0f;
    }
    return;
  }
  const int cx1 = cloc1 & 3;
  const int cy1 = (cloc1 >> 2) & 3;
  const int cz1 = cloc1 >> 4;

  float dir1 = 0.0f;
  float px1 = 0.0f;
  float py1 = 0.0f;
  float pz1 = 0.0f;
  for (int oz = 0; oz < 2; ++oz) {
    const int fz = (cz1 << 1) + oz;
    for (int oy = 0; oy < 2; ++oy) {
      const int fy = (cy1 << 1) + oy;
      for (int ox = 0; ox < 2; ++ox) {
        const int fx = (cx1 << 1) + ox;
        const int fidx = (tid << 9) | fx | (fy << 3) | (fz << 6);
        dir1 += f_dir_excess[fidx];
        if (ox == 1) px1 += f_px[fidx];
        if (oy == 1) py1 += f_py[fidx];
        if (oz == 1) pz1 += f_pz[fidx];
      }
    }
  }
  /* Scale interior face conductances toward exact 3D geometric FVM coarsening (0.5/level)
   * with mild L1/L2 Dirichlet attenuation (keeps thin splash L3 stable while aiding bulk). */
  constexpr float COARSE_COND_L1 = 0.62f;
  constexpr float COARSE_COND_L2 = 0.68f;
  constexpr float COARSE_COND_L3 = 0.72f;
  dir1 *= 0.88f;
  px1 *= COARSE_COND_L1;
  py1 *= COARSE_COND_L1;
  pz1 *= COARSE_COND_L1;
  const int idx1 = (tid << 6) | cloc1;
  mg1.dir_excess[idx1] = dir1;
  mg1.px[idx1] = px1;
  mg1.py[idx1] = py1;
  mg1.pz[idx1] = pz1;

  __shared__ float s1_dir[64];
  __shared__ float s1_px[64];
  __shared__ float s1_py[64];
  __shared__ float s1_pz[64];
  s1_dir[cloc1] = dir1;
  s1_px[cloc1] = px1;
  s1_py[cloc1] = py1;
  s1_pz[cloc1] = pz1;
  __syncthreads();

  __shared__ float s2_dir[8];
  __shared__ float s2_px[8];
  __shared__ float s2_py[8];
  __shared__ float s2_pz[8];
  if (cloc1 < 8) {
    const int cx2 = cloc1 & 1;
    const int cy2 = (cloc1 >> 1) & 1;
    const int cz2 = cloc1 >> 2;
    float dir2 = 0.0f;
    float px2 = 0.0f;
    float py2 = 0.0f;
    float pz2 = 0.0f;
    for (int oz = 0; oz < 2; ++oz) {
      const int fz = (cz2 << 1) + oz;
      for (int oy = 0; oy < 2; ++oy) {
        const int fy = (cy2 << 1) + oy;
        for (int ox = 0; ox < 2; ++ox) {
          const int fx = (cx2 << 1) + ox;
          const int floc1 = fx | (fy << 2) | (fz << 4);
          dir2 += s1_dir[floc1];
          if (ox == 1) px2 += s1_px[floc1];
          if (oy == 1) py2 += s1_py[floc1];
          if (oz == 1) pz2 += s1_pz[floc1];
        }
      }
    }
    dir2 *= 0.92f;
    px2 *= COARSE_COND_L2;
    py2 *= COARSE_COND_L2;
    pz2 *= COARSE_COND_L2;
    const int idx2 = (tid << 3) | cloc1;
    mg2.dir_excess[idx2] = dir2;
    mg2.px[idx2] = px2;
    mg2.py[idx2] = py2;
    mg2.pz[idx2] = pz2;
    s2_dir[cloc1] = dir2;
    s2_px[cloc1] = px2;
    s2_py[cloc1] = py2;
    s2_pz[cloc1] = pz2;
  }
  __syncthreads();

  if (cloc1 == 0) {
    float dir3 = 0.0f;
    float px3 = 0.0f;
    float py3 = 0.0f;
    float pz3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      dir3 += s2_dir[k];
      if ((k & 1) != 0) px3 += s2_px[k];
      if ((k & 2) != 0) py3 += s2_py[k];
      if ((k & 4) != 0) pz3 += s2_pz[k];
    }
    mg3.dir_excess[tid] = dir3;
    mg3.px[tid] = px3 * COARSE_COND_L3;
    mg3.py[tid] = py3 * COARSE_COND_L3;
    mg3.pz[tid] = pz3 * COARSE_COND_L3;
  }
}

/** Fused diagonal + inverse-diagonal finalizer for MG levels 1, 2, 3 (`<<<nt, 64>>>`). */
__global__ void k_mg_finalize_all_coarse_diags(const DeviceGridTopo topo,
                                               const int32_t *tile_list,
                                               const int list_len,
                                               const int32_t *active_tile_slot,
                                               DeviceMgLevelView mg1,
                                               DeviceMgLevelView mg2,
                                               DeviceMgLevelView mg3,
                                               const int32_t *list_len_ptr = nullptr,
                                               const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const int eff_len = (list_len_ptr != nullptr) ? *list_len_ptr : list_len;
  const int tid = (tile_list != nullptr) ?
                      ((int(blockIdx.x) < eff_len) ? tile_list[blockIdx.x] : -1) :
                      int(blockIdx.x);
  if (tid < 0 || tid >= topo.num_tiles) {
    return;
  }
  const int cloc = threadIdx.x;
  if (active_tile_slot != nullptr && active_tile_slot[tid] < 0) {
    const int idx1 = (tid << 6) | cloc;
    mg1.diag[idx1] = 0.0f;
    mg1.inv_diag[idx1] = 0.0f;
    mg1.x[idx1] = 0.0f;
    if (cloc < 8) {
      const int idx2 = (tid << 3) | cloc;
      mg2.diag[idx2] = 0.0f;
      mg2.inv_diag[idx2] = 0.0f;
      mg2.x[idx2] = 0.0f;
    }
    if (cloc == 0) {
      mg3.diag[tid] = 0.0f;
      mg3.inv_diag[tid] = 0.0f;
      mg3.x[tid] = 0.0f;
    }
    return;
  }
  {
    const int idx1 = (tid << 6) | cloc;
    const int n_mx = mg_neighbor_idx<2>(topo, tid, cloc, -1, 0, 0);
    const int n_my = mg_neighbor_idx<2>(topo, tid, cloc, 0, -1, 0);
    const int n_mz = mg_neighbor_idx<2>(topo, tid, cloc, 0, 0, -1);
    const float diag = mg1.dir_excess[idx1] + mg1.px[idx1] + ((n_mx >= 0) ? mg1.px[n_mx] : 0.0f) +
                       mg1.py[idx1] + ((n_my >= 0) ? mg1.py[n_my] : 0.0f) + mg1.pz[idx1] +
                       ((n_mz >= 0) ? mg1.pz[n_mz] : 0.0f);
    mg1.diag[idx1] = diag;
    mg1.inv_diag[idx1] = (diag > 1.0e-12f) ? (1.0f / diag) : 0.0f;
    mg1.x[idx1] = 0.0f;
  }
  if (cloc < 8) {
    const int idx2 = (tid << 3) | cloc;
    const int n_mx = mg_neighbor_idx<1>(topo, tid, cloc, -1, 0, 0);
    const int n_my = mg_neighbor_idx<1>(topo, tid, cloc, 0, -1, 0);
    const int n_mz = mg_neighbor_idx<1>(topo, tid, cloc, 0, 0, -1);
    const float diag = mg2.dir_excess[idx2] + mg2.px[idx2] + ((n_mx >= 0) ? mg2.px[n_mx] : 0.0f) +
                       mg2.py[idx2] + ((n_my >= 0) ? mg2.py[n_my] : 0.0f) + mg2.pz[idx2] +
                       ((n_mz >= 0) ? mg2.pz[n_mz] : 0.0f);
    mg2.diag[idx2] = diag;
    mg2.inv_diag[idx2] = (diag > 1.0e-12f) ? (1.0f / diag) : 0.0f;
    mg2.x[idx2] = 0.0f;
  }
  if (cloc == 0) {
    const int n_mx = mg_neighbor_idx<0>(topo, tid, 0, -1, 0, 0);
    const int n_my = mg_neighbor_idx<0>(topo, tid, 0, 0, -1, 0);
    const int n_mz = mg_neighbor_idx<0>(topo, tid, 0, 0, 0, -1);
    const float diag = mg3.dir_excess[tid] + mg3.px[tid] + ((n_mx >= 0) ? mg3.px[n_mx] : 0.0f) +
                       mg3.py[tid] + ((n_my >= 0) ? mg3.py[n_my] : 0.0f) + mg3.pz[tid] +
                       ((n_mz >= 0) ? mg3.pz[n_mz] : 0.0f);
    mg3.diag[tid] = diag;
    mg3.inv_diag[tid] = (diag > 1.0e-12f) ? (1.0f / diag) : 0.0f;
    mg3.x[tid] = 0.0f;
  }
}

/** Symmetric Damped-Jacobi smoother (`omega = 2/3`) at MG level `SHIFT`. */
template<int SHIFT>
__global__ void k_mg_smooth_jacobi(const DeviceGridTopo topo,
                                   const float *a_diag,
                                   const float *a_inv_diag,
                                   const float *a_px,
                                   const float *a_py,
                                   const float *a_pz,
                                   const float *rhs,
                                   const float *x_in,
                                   float *x_out,
                                   const float omega)
{
  constexpr int CELLS = 1 << (3 * SHIFT);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * CELLS;
  if (idx >= total) {
    return;
  }
  const float inv_d = a_inv_diag[idx];
  if (inv_d <= 0.0f) {
    x_out[idx] = 0.0f;
    return;
  }
  const int tid = idx >> (3 * SHIFT);
  const int loc = idx & (CELLS - 1);

  const int n_px = mg_neighbor_idx<SHIFT>(topo, tid, loc, 1, 0, 0);
  const int n_mx = mg_neighbor_idx<SHIFT>(topo, tid, loc, -1, 0, 0);
  const int n_py = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 1, 0);
  const int n_my = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, -1, 0);
  const int n_pz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, 1);
  const int n_mz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, -1);

  float off = 0.0f;
  if (n_px >= 0) off += a_px[idx] * x_in[n_px];
  if (n_mx >= 0) off += a_px[n_mx] * x_in[n_mx];
  if (n_py >= 0) off += a_py[idx] * x_in[n_py];
  if (n_my >= 0) off += a_py[n_my] * x_in[n_my];
  if (n_pz >= 0) off += a_pz[idx] * x_in[n_pz];
  if (n_mz >= 0) off += a_pz[n_mz] * x_in[n_mz];

  const float x0 = x_in[idx];
  const float res = rhs[idx] - (a_diag[idx] * x0 - off);
  x_out[idx] = x0 + omega * inv_d * res;
}

/** Red-Black SOR smoother (`0 < omega < 2`) at MG level `SHIFT` for fallback MG V-cycle. */
template<int SHIFT, bool ZERO_NON_COLOR>
__global__ void k_mg_smooth_rbgs(const DeviceGridTopo topo,
                                 const float *a_inv_diag,
                                 const float *a_px,
                                 const float *a_py,
                                 const float *a_pz,
                                 const float *rhs,
                                 float *x_io,
                                 const int color,
                                 const float omega)
{
  constexpr int CELLS = 1 << (3 * SHIFT);
  constexpr int MASK = (1 << SHIFT) - 1;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * CELLS;
  if (idx >= total) {
    return;
  }
  const int tid = idx >> (3 * SHIFT);
  const int loc = idx & (CELLS - 1);
  int par;
  if constexpr (SHIFT == 0) {
    const int3 tc = topo.tile_coords[tid];
    par = (tc.x + tc.y + tc.z) & 1;
  }
  else {
    par = ((loc & MASK) + ((loc >> SHIFT) & MASK) + ((loc >> (2 * SHIFT)) & MASK)) & 1;
  }
  const float inv_d = a_inv_diag[idx];
  if (inv_d <= 0.0f) {
    if (ZERO_NON_COLOR || par == color) {
      x_io[idx] = 0.0f;
    }
    return;
  }
  if (par != color) {
    if constexpr (ZERO_NON_COLOR) {
      x_io[idx] = 0.0f;
    }
    return;
  }
  if constexpr (ZERO_NON_COLOR) {
    x_io[idx] = omega * rhs[idx] * inv_d;
  }
  else {
    const int n_px = mg_neighbor_idx<SHIFT>(topo, tid, loc, 1, 0, 0);
    const int n_mx = mg_neighbor_idx<SHIFT>(topo, tid, loc, -1, 0, 0);
    const int n_py = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 1, 0);
    const int n_my = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, -1, 0);
    const int n_pz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, 1);
    const int n_mz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, -1);

    float off = 0.0f;
    if (n_px >= 0) off += a_px[idx] * x_io[n_px];
    if (n_mx >= 0) off += a_px[n_mx] * x_io[n_mx];
    if (n_py >= 0) off += a_py[idx] * x_io[n_py];
    if (n_my >= 0) off += a_py[n_my] * x_io[n_my];
    if (n_pz >= 0) off += a_pz[idx] * x_io[n_pz];
    if (n_mz >= 0) off += a_pz[n_mz] * x_io[n_mz];

    x_io[idx] = (1.0f - omega) * x_io[idx] + omega * (rhs[idx] + off) * inv_d;
  }
}

/** First damped-Jacobi sweep from `x_in == 0`: `x_out = omega * inv_diag * rhs`. */
__global__ void k_mg_smooth_from_zero(const int count,
                                      const float *a_inv_diag,
                                      const float *rhs,
                                      float *x_out,
                                      const float omega)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    x_out[idx] = omega * a_inv_diag[idx] * rhs[idx];
  }
}

/** Exact transpose restriction `r_c = P^T (r_f - A_f x_f)` from `FINE_SHIFT` to `FINE_SHIFT - 1`. */
template<int FINE_SHIFT>
__global__ void k_mg_restrict_residual(const DeviceGridTopo topo,
                                       const float *f_diag,
                                       const float *f_px,
                                       const float *f_py,
                                       const float *f_pz,
                                       const float *f_rhs,
                                       const float *f_x,
                                       float *c_rhs)
{
  constexpr int C_SHIFT = FINE_SHIFT - 1;
  constexpr int C_CELLS = 1 << (3 * C_SHIFT);
  constexpr int C_MASK = (1 << C_SHIFT) - 1;
  constexpr int F_CELLS = 1 << (3 * FINE_SHIFT);

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * C_CELLS;
  if (idx >= total) {
    return;
  }
  const int tid = idx >> (3 * C_SHIFT);
  const int cloc = idx & (C_CELLS - 1);
  const int cx = cloc & C_MASK;
  const int cy = (cloc >> C_SHIFT) & C_MASK;
  const int cz = (cloc >> (2 * C_SHIFT)) & C_MASK;

  float r_sum = 0.0f;
  for (int oz = 0; oz < 2; ++oz) {
    const int fz = (cz << 1) + oz;
    for (int oy = 0; oy < 2; ++oy) {
      const int fy = (cy << 1) + oy;
      for (int ox = 0; ox < 2; ++ox) {
        const int fx = (cx << 1) + ox;
        const int floc = fx | (fy << FINE_SHIFT) | (fz << (2 * FINE_SHIFT));
        const int fidx = (tid << (3 * FINE_SHIFT)) | floc;
        const float d = f_diag[fidx];
        if (d <= 0.0f) {
          continue;
        }
        float ax = d * f_x[fidx];
        const int n_px = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 1, 0, 0);
        const int n_mx = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, -1, 0, 0);
        const int n_py = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 1, 0);
        const int n_my = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, -1, 0);
        const int n_pz = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 0, 1);
        const int n_mz = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 0, -1);
        if (n_px >= 0) ax -= f_px[fidx] * f_x[n_px];
        if (n_mx >= 0) ax -= f_px[n_mx] * f_x[n_mx];
        if (n_py >= 0) ax -= f_py[fidx] * f_x[n_py];
        if (n_my >= 0) ax -= f_py[n_my] * f_x[n_my];
        if (n_pz >= 0) ax -= f_pz[fidx] * f_x[n_pz];
        if (n_mz >= 0) ax -= f_pz[n_mz] * f_x[n_mz];
        r_sum += (f_rhs[fidx] - ax);
      }
    }
  }
  (void)F_CELLS;
  c_rhs[idx] = r_sum;
}

/** Exact piecewise-constant prolongation `x_f += P x_c` from `C_SHIFT` to `C_SHIFT + 1`. */
template<int C_SHIFT>
__global__ void k_mg_prolongate_add(const DeviceGridTopo topo,
                                    const float *f_diag,
                                    const float *c_x,
                                    float *f_x)
{
  constexpr int F_SHIFT = C_SHIFT + 1;
  constexpr int F_CELLS = 1 << (3 * F_SHIFT);
  constexpr int F_MASK = (1 << F_SHIFT) - 1;

  const int fidx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = topo.num_tiles * F_CELLS;
  if (fidx >= total || f_diag[fidx] <= 0.0f) {
    return;
  }
  const int tid = fidx >> (3 * F_SHIFT);
  const int floc = fidx & (F_CELLS - 1);
  const int cx = (floc & F_MASK) >> 1;
  const int cy = ((floc >> F_SHIFT) & F_MASK) >> 1;
  const int cz = ((floc >> (2 * F_SHIFT)) & F_MASK) >> 1;
  const int cidx = (tid << (3 * C_SHIFT)) | cx | (cy << C_SHIFT) | (cz << (2 * C_SHIFT));
  f_x[fidx] += c_x[cidx];
}

/** Single-block shared-memory Level-3 coarse solver (mirroring Houdini `smoothLaplacianGaussSeidelSmall`)
 * for up to `2048` active tiles (covers grids up to ~128^3-256^3 sparse!). */
__global__ void k_mg_solve_level3_shared(const DeviceGridTopo topo,
                                         const float *a_diag,
                                         const float *a_inv_diag,
                                         const float *a_px,
                                         const float *a_py,
                                         const float *a_pz,
                                         const float *rhs,
                                         float *x_out,
                                         const int num_sweeps,
                                         const float omega)
{
  extern __shared__ float smem[];
  const int n = topo.num_tiles;
  float *x_a = smem;
  float *x_b = smem + n;

  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    x_a[i] = omega * a_inv_diag[i] * rhs[i];
  }
  __syncthreads();

  for (int sweep = 1; sweep < num_sweeps; ++sweep) {
    float *src = (sweep & 1) ? x_a : x_b;
    float *dst = (sweep & 1) ? x_b : x_a;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const float inv_d = a_inv_diag[i];
      if (inv_d <= 0.0f) {
        dst[i] = 0.0f;
        continue;
      }
      const int32_t *nbr = topo.tile_neighbors + i * NBR_COUNT;
      const int n_px = nbr[nbr27_index(1, 0, 0)];
      const int n_mx = nbr[nbr27_index(-1, 0, 0)];
      const int n_py = nbr[nbr27_index(0, 1, 0)];
      const int n_my = nbr[nbr27_index(0, -1, 0)];
      const int n_pz = nbr[nbr27_index(0, 0, 1)];
      const int n_mz = nbr[nbr27_index(0, 0, -1)];
      float off = 0.0f;
      if (n_px >= 0) off += a_px[i] * src[n_px];
      if (n_mx >= 0) off += a_px[n_mx] * src[n_mx];
      if (n_py >= 0) off += a_py[i] * src[n_py];
      if (n_my >= 0) off += a_py[n_my] * src[n_my];
      if (n_pz >= 0) off += a_pz[i] * src[n_pz];
      if (n_mz >= 0) off += a_pz[n_mz] * src[n_mz];
      const float x0 = src[i];
      dst[i] = x0 + omega * inv_d * (rhs[i] - (a_diag[i] * x0 - off));
    }
    __syncthreads();
  }

  float *final_x = (num_sweeps & 1) ? x_a : x_b;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    x_out[i] = final_x[i];
  }
}

/* Generic double-precision PCG vector kernels (`ocl/compute/vector.cl` 1:1 port). */

__global__ void k_pcg_dot_pair(const int n,
                               const float *a,
                               const float *b,
                               double *out_sum)
{
  using BlockReduce = cub::BlockReduce<double, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  double local_sum = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    local_sum += double(a[i]) * double(b[i]);
  }
  const double block_sum = BlockReduce(temp).Sum(local_sum);
  if (threadIdx.x == 0 && block_sum != 0.0) {
    atomicAdd(out_sum, block_sum);
  }
}

__global__ void k_pcg_dot_triple(const int n,
                                 const float *a0,
                                 const float *b0,
                                 const float *a1,
                                 const float *b1,
                                 const float *a2,
                                 const float *b2,
                                 double *out_sum)
{
  using BlockReduce = cub::BlockReduce<double, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  double local_sum = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    local_sum += double(a0[i]) * double(b0[i]) + double(a1[i]) * double(b1[i]) +
                 double(a2[i]) * double(b2[i]);
  }
  const double block_sum = BlockReduce(temp).Sum(local_sum);
  if (threadIdx.x == 0 && block_sum != 0.0) {
    atomicAdd(out_sum, block_sum);
  }
}

__global__ void k_pcg_init_residual(const int n,
                                    const float *rhs,
                                    const float *ax,
                                    float *r)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    r[i] = rhs[i] - ax[i];
  }
}

__global__ void k_pcg_jacobi_apply(const int n,
                                   const float *inv_diag,
                                   const float *r,
                                   float *z)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    z[i] = inv_diag[i] * r[i];
  }
}

__global__ void k_pcg_update_xr(const int n,
                                const float alpha,
                                const float *p,
                                const float *ap,
                                float *x,
                                float *r)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] += alpha * p[i];
    r[i] -= alpha * ap[i];
  }
}

__global__ void k_pcg_update_p(const int n, const float beta, const float *z, float *p)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    p[i] = z[i] + beta * p[i];
  }
}

/* -------------------------------------------------------------------- */
/** \name Cooperative Zero-Sync Persistent PCG & Coupled Viscosity Solvers
 * \{ */

struct DevicePcgControl {
  double slot[2][3]; /* [parity][0=pAp, 1=rz_new, 2=rr] */
  double rhs_norm_sq;
  double init_rz;
  double init_rr;
  double final_rel_res;
  int32_t iters;
  int32_t converged;
  int32_t breakdown;
  int32_t detached_count;
};

struct DeviceFrameStatsAccum {
  int32_t fluid_cells;
  int32_t narrow_band_cells;
  int32_t particles_seeded;
  int32_t particles_culled;
  int32_t particles_killed_sink;
  int32_t particles_killed_domain;
  int32_t particles_killed_droplet;
  int32_t droplet_count;
  int32_t collider_particles_projected;
  int32_t pressure_iterations;
  int32_t pressure_converged;
  int32_t pressure_breakdown;
  double pressure_rel_res;
  double div_before_sum;
  double div_after_sum;
  float div_before_max;
  float div_after_max;
  int32_t viscosity_iterations;
  int32_t viscosity_converged;
  int32_t viscosity_breakdown;
  double viscosity_rel_res;
};

struct DeviceFrameControlBlock {
  int32_t pt_count;
  int32_t emit_base;
  int32_t pt_overflow;
  int32_t needed_pt_cap;
  int32_t cfl_overflow;
  int32_t has_dead;
  int32_t tile_overflow;
  int32_t did_emit;
  int64_t next_id;
  float sub_max_speed;
  float frame_max_speed;
  float end_max_speed;
  float cur_dt_sub;
  float cur_alpha_end;
  float t_accum;
  int32_t actual_substeps;
  int32_t substep_active;
  int32_t needed_substeps;
  int32_t cfl_clamped;
  int32_t collider_cfl_clamped;
};

template<int SHIFT>
__device__ __forceinline__ float dev_spmv_level(const DeviceGridTopo &topo,
                                                const DeviceMgLevelView &lvl,
                                                const float *x,
                                                const int idx)
{
  const float d = lvl.diag[idx];
  if (d <= 0.0f) {
    return 0.0f;
  }
  constexpr int CELL_PER_TILE = 1 << (3 * SHIFT);
  const int tid = idx >> (3 * SHIFT);
  const int loc = idx & (CELL_PER_TILE - 1);

  float sum = d * x[idx];
  const int n_px = mg_neighbor_idx<SHIFT>(topo, tid, loc, 1, 0, 0);
  const int n_mx = mg_neighbor_idx<SHIFT>(topo, tid, loc, -1, 0, 0);
  const int n_py = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 1, 0);
  const int n_my = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, -1, 0);
  const int n_pz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, 1);
  const int n_mz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, -1);

  if (n_px >= 0) {
    const float w = lvl.px[idx];
    if (w > 0.0f) sum -= w * x[n_px];
  }
  if (n_mx >= 0) {
    const float w = lvl.px[n_mx];
    if (w > 0.0f) sum -= w * x[n_mx];
  }
  if (n_py >= 0) {
    const float w = lvl.py[idx];
    if (w > 0.0f) sum -= w * x[n_py];
  }
  if (n_my >= 0) {
    const float w = lvl.py[n_my];
    if (w > 0.0f) sum -= w * x[n_my];
  }
  if (n_pz >= 0) {
    const float w = lvl.pz[idx];
    if (w > 0.0f) sum -= w * x[n_pz];
  }
  if (n_mz >= 0) {
    const float w = lvl.pz[n_mz];
    if (w > 0.0f) sum -= w * x[n_mz];
  }
  return sum;
}

template<int SHIFT, bool ZERO_NON_COLOR>
__device__ __forceinline__ void dev_mg_smooth_rbgs_range(const DeviceGridTopo &topo,
                                                         const DeviceMgLevelView &lvl,
                                                         const float *rhs,
                                                         float *x_io,
                                                         const int color,
                                                         const float omega,
                                                         const int32_t *active_tiles,
                                                         const int first,
                                                         const int stride,
                                                         const int total)
{
  constexpr int MASK = (1 << SHIFT) - 1;
  if constexpr (ZERO_NON_COLOR) {
    constexpr int CELLS = 1 << (3 * SHIFT);
    for (int di = first; di < total; di += stride) {
      const int loc = di & (CELLS - 1);
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> (3 * SHIFT)] :
                                                  (di >> (3 * SHIFT));
      const int idx = (tid << (3 * SHIFT)) | loc;
      const int par = ((loc & MASK) + ((loc >> SHIFT) & MASK) + ((loc >> (2 * SHIFT)) & MASK)) & 1;
      const float inv_d = lvl.inv_diag[idx];
      if (inv_d <= 0.0f || par != color) {
        x_io[idx] = 0.0f;
        continue;
      }
      x_io[idx] = omega * rhs[idx] * inv_d;
    }
  }
  else {
    /* 100%-active Red/Black bijection: visits ONLY matching-color voxels with zero branch waste! */
    constexpr int HALF_SHIFT = 3 * SHIFT - 1;
    constexpr int HALF_CELLS = 1 << HALF_SHIFT;
    const int total_color = total >> 1;
    for (int di = first; di < total_color; di += stride) {
      const int k = di & (HALF_CELLS - 1);
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> HALF_SHIFT] :
                                                  (di >> HALF_SHIFT);
      const int x = k & MASK;
      const int y = (k >> SHIFT) & MASK;
      const int z = ((k >> (2 * SHIFT)) << 1) | ((x ^ y ^ color) & 1);
      const int loc = x | (y << SHIFT) | (z << (2 * SHIFT));
      const int idx = (tid << (3 * SHIFT)) | loc;
      const float inv_d = lvl.inv_diag[idx];
      if (inv_d <= 0.0f) {
        x_io[idx] = 0.0f;
        continue;
      }
      const int n_px = mg_neighbor_idx<SHIFT>(topo, tid, loc, 1, 0, 0);
      const int n_mx = mg_neighbor_idx<SHIFT>(topo, tid, loc, -1, 0, 0);
      const int n_py = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 1, 0);
      const int n_my = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, -1, 0);
      const int n_pz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, 1);
      const int n_mz = mg_neighbor_idx<SHIFT>(topo, tid, loc, 0, 0, -1);

      float off = 0.0f;
      if (n_px >= 0 && lvl.px[idx] > 0.0f) off += lvl.px[idx] * x_io[n_px];
      if (n_mx >= 0 && lvl.px[n_mx] > 0.0f) off += lvl.px[n_mx] * x_io[n_mx];
      if (n_py >= 0 && lvl.py[idx] > 0.0f) off += lvl.py[idx] * x_io[n_py];
      if (n_my >= 0 && lvl.py[n_my] > 0.0f) off += lvl.py[n_my] * x_io[n_my];
      if (n_pz >= 0 && lvl.pz[idx] > 0.0f) off += lvl.pz[idx] * x_io[n_pz];
      if (n_mz >= 0 && lvl.pz[n_mz] > 0.0f) off += lvl.pz[n_mz] * x_io[n_mz];

      x_io[idx] = (1.0f - omega) * x_io[idx] + omega * (rhs[idx] + off) * inv_d;
    }
  }
}

template<bool ZERO_NON_COLOR>
__device__ __forceinline__ void dev_mg_smooth_rbgs_lvl3_range(const DeviceGridTopo &topo,
                                                              const DeviceMgLevelView &lvl,
                                                              const float *rhs,
                                                              float *x_io,
                                                              const int color,
                                                              const float omega,
                                                              const int32_t *active_tiles,
                                                              const int first,
                                                              const int stride,
                                                              const int total)
{
  for (int di = first; di < total; di += stride) {
    const int idx = (active_tiles != nullptr) ? active_tiles[di] : di;
    const int3 tc = topo.tile_coords[idx];
    const int par = (tc.x + tc.y + tc.z) & 1;
    const float inv_d = lvl.inv_diag[idx];
    if (inv_d <= 0.0f) {
      if (ZERO_NON_COLOR || par == color) {
        x_io[idx] = 0.0f;
      }
      continue;
    }
    if (par != color) {
      if constexpr (ZERO_NON_COLOR) {
        x_io[idx] = 0.0f;
      }
      continue;
    }
    if constexpr (ZERO_NON_COLOR) {
      x_io[idx] = omega * rhs[idx] * inv_d;
    }
    else {
      const int32_t *nbr = topo.tile_neighbors + idx * NBR_COUNT;
      const int n_px = nbr[nbr27_index(1, 0, 0)];
      const int n_mx = nbr[nbr27_index(-1, 0, 0)];
      const int n_py = nbr[nbr27_index(0, 1, 0)];
      const int n_my = nbr[nbr27_index(0, -1, 0)];
      const int n_pz = nbr[nbr27_index(0, 0, 1)];
      const int n_mz = nbr[nbr27_index(0, 0, -1)];

      float off = 0.0f;
      if (n_px >= 0 && lvl.px[idx] > 0.0f) off += lvl.px[idx] * x_io[n_px];
      if (n_mx >= 0 && lvl.px[n_mx] > 0.0f) off += lvl.px[n_mx] * x_io[n_mx];
      if (n_py >= 0 && lvl.py[idx] > 0.0f) off += lvl.py[idx] * x_io[n_py];
      if (n_my >= 0 && lvl.py[n_my] > 0.0f) off += lvl.py[n_my] * x_io[n_my];
      if (n_pz >= 0 && lvl.pz[idx] > 0.0f) off += lvl.pz[idx] * x_io[n_pz];
      if (n_mz >= 0 && lvl.pz[n_mz] > 0.0f) off += lvl.pz[n_mz] * x_io[n_mz];

      x_io[idx] = (1.0f - omega) * x_io[idx] + omega * (rhs[idx] + off) * inv_d;
    }
  }
}

template<int FINE_SHIFT>
__device__ __forceinline__ void dev_mg_restrict_range(const DeviceGridTopo &topo,
                                                      const DeviceMgLevelView &fine,
                                                      const float *f_rhs,
                                                      const float *f_x,
                                                      float *c_rhs,
                                                      const int32_t *active_tiles,
                                                      const int first,
                                                      const int stride,
                                                      const int total_coarse)
{
  constexpr int C_SHIFT = FINE_SHIFT - 1;
  constexpr int C_CELLS = 1 << (3 * C_SHIFT);
  constexpr int C_MASK = (1 << C_SHIFT) - 1;

  for (int di = first; di < total_coarse; di += stride) {
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> (3 * C_SHIFT)] :
                                                (di >> (3 * C_SHIFT));
    const int cloc = di & (C_CELLS - 1);
    const int idx = (tid << (3 * C_SHIFT)) | cloc;
    const int cx = cloc & C_MASK;
    const int cy = (cloc >> C_SHIFT) & C_MASK;
    const int cz = (cloc >> (2 * C_SHIFT)) & C_MASK;

    float r_sum = 0.0f;
    for (int oz = 0; oz < 2; ++oz) {
      const int fz = (cz << 1) + oz;
      for (int oy = 0; oy < 2; ++oy) {
        const int fy = (cy << 1) + oy;
        for (int ox = 0; ox < 2; ++ox) {
          const int fx = (cx << 1) + ox;
          const int floc = fx | (fy << FINE_SHIFT) | (fz << (2 * FINE_SHIFT));
          const int fidx = (tid << (3 * FINE_SHIFT)) | floc;
          const float d = fine.diag[fidx];
          if (d <= 0.0f) {
            continue;
          }
          float ax = d * f_x[fidx];
          const int n_px = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 1, 0, 0);
          const int n_mx = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, -1, 0, 0);
          const int n_py = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 1, 0);
          const int n_my = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, -1, 0);
          const int n_pz = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 0, 1);
          const int n_mz = mg_neighbor_idx<FINE_SHIFT>(topo, tid, floc, 0, 0, -1);
          if (n_px >= 0) ax -= fine.px[fidx] * f_x[n_px];
          if (n_mx >= 0) ax -= fine.px[n_mx] * f_x[n_mx];
          if (n_py >= 0) ax -= fine.py[fidx] * f_x[n_py];
          if (n_my >= 0) ax -= fine.py[n_my] * f_x[n_my];
          if (n_pz >= 0) ax -= fine.pz[fidx] * f_x[n_pz];
          if (n_mz >= 0) ax -= fine.pz[n_mz] * f_x[n_mz];
          r_sum += (f_rhs[fidx] - ax);
        }
      }
    }
    c_rhs[idx] = r_sum;
  }
}

template<int C_SHIFT>
__device__ __forceinline__ void dev_mg_prolongate_add_range(const DeviceMgLevelView &fine,
                                                            const float *c_x,
                                                            float *f_x,
                                                            const int32_t *active_tiles,
                                                            const int first,
                                                            const int stride,
                                                            const int total_fine)
{
  constexpr int F_SHIFT = C_SHIFT + 1;
  constexpr int F_CELLS = 1 << (3 * F_SHIFT);
  constexpr int F_MASK = (1 << F_SHIFT) - 1;

  for (int di = first; di < total_fine; di += stride) {
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> (3 * F_SHIFT)] :
                                                (di >> (3 * F_SHIFT));
    const int floc = di & (F_CELLS - 1);
    const int fidx = (tid << (3 * F_SHIFT)) | floc;
    if (fine.diag[fidx] <= 0.0f) {
      continue;
    }
    const int cx = (floc & F_MASK) >> 1;
    const int cy = ((floc >> F_SHIFT) & F_MASK) >> 1;
    const int cz = ((floc >> (2 * F_SHIFT)) & F_MASK) >> 1;
    const int cidx = (tid << (3 * C_SHIFT)) | cx | (cy << C_SHIFT) | (cz << (2 * C_SHIFT));
    f_x[fidx] += c_x[cidx];
  }
}

__device__ __forceinline__ void dev_load_face_nbrs(const DeviceGridTopo &topo,
                                                    const int tid,
                                                    const int32_t *active_tile_slot,
                                                    int32_t s_f6[6])
{
  const int t = threadIdx.x;
  if (t < 6) {
    static constexpr int8_t d_xyz[6][3] = {
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    const int raw = topo.tile_neighbors[tid * NBR_COUNT +
                                        nbr27_index(d_xyz[t][0], d_xyz[t][1], d_xyz[t][2])];
    s_f6[t] = (raw >= 0 && (active_tile_slot == nullptr || active_tile_slot[raw] >= 0)) ? raw : -1;
  }
}

template<bool OMEGA_IS_ONE>
__device__ __forceinline__ void dev_mg_smooth_l0_fast(const DeviceGridTopo &topo,
                                                      const DeviceMgLevelView &mg0,
                                                      const float *rhs,
                                                      float *x_io,
                                                      const int color,
                                                      const float omega,
                                                      const int32_t *active_tiles,
                                                      const int32_t *active_tile_slot,
                                                      const int n_act,
                                                      int32_t s_f6[6])
{
  const int t = threadIdx.x;
  const int ly = (t >> 2) & 7;
  const int lz = t >> 5;
  const int hx = t & 3;
  const int lx = (hx << 1) | ((ly ^ lz ^ color) & 1);
  const int loc = lx | (ly << 3) | (lz << 6);

  for (int bi = blockIdx.x; bi < n_act; bi += gridDim.x) {
    const int tid = (active_tiles != nullptr) ? active_tiles[bi] : bi;
    dev_load_face_nbrs(topo, tid, active_tile_slot, s_f6);
    __syncthreads();

    const int idx = (tid << 9) | loc;
    const float inv_d = mg0.inv_diag[idx];
    if (inv_d > 0.0f) {
      const int n_mx = (lx > 0) ?
                           (idx - 1) :
                           ((s_f6[0] >= 0) ? ((s_f6[0] << 9) | 7 | (ly << 3) | (lz << 6)) : -1);
      const int n_px = (lx < 7) ?
                           (idx + 1) :
                           ((s_f6[1] >= 0) ? ((s_f6[1] << 9) | 0 | (ly << 3) | (lz << 6)) : -1);
      const int n_my = (ly > 0) ?
                           (idx - 8) :
                           ((s_f6[2] >= 0) ? ((s_f6[2] << 9) | lx | (7 << 3) | (lz << 6)) : -1);
      const int n_py = (ly < 7) ?
                           (idx + 8) :
                           ((s_f6[3] >= 0) ? ((s_f6[3] << 9) | lx | (0 << 3) | (lz << 6)) : -1);
      const int n_mz = (lz > 0) ?
                           (idx - 64) :
                           ((s_f6[4] >= 0) ? ((s_f6[4] << 9) | lx | (ly << 3) | (7 << 6)) : -1);
      const int n_pz = (lz < 7) ?
                           (idx + 64) :
                           ((s_f6[5] >= 0) ? ((s_f6[5] << 9) | lx | (ly << 3) | (0 << 6)) : -1);

      float off = 0.0f;
      if (n_px >= 0) off += mg0.px[idx] * x_io[n_px];
      if (n_mx >= 0) off += mg0.px[n_mx] * x_io[n_mx];
      if (n_py >= 0) off += mg0.py[idx] * x_io[n_py];
      if (n_my >= 0) off += mg0.py[n_my] * x_io[n_my];
      if (n_pz >= 0) off += mg0.pz[idx] * x_io[n_pz];
      if (n_mz >= 0) off += mg0.pz[n_mz] * x_io[n_mz];

      if constexpr (OMEGA_IS_ONE) {
        x_io[idx] = (rhs[idx] + off) * inv_d;
      }
      else {
        x_io[idx] = (1.0f - omega) * x_io[idx] + omega * (rhs[idx] + off) * inv_d;
      }
    }
    else {
      x_io[idx] = 0.0f;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void dev_mg_restrict_l0_smem(const DeviceGridTopo &topo,
                                                        const DeviceMgLevelView &mg0,
                                                        const float *f_rhs,
                                                        const float *f_x,
                                                        float *c_rhs,
                                                        const int32_t *active_tiles,
                                                        const int32_t *active_tile_slot,
                                                        const int n_act,
                                                        float s_x[10][10][10],
                                                        float s_res[512],
                                                        int32_t s_f6[6])
{
  const int t = threadIdx.x;
  for (int bi = blockIdx.x; bi < n_act; bi += gridDim.x) {
    const int tid = (active_tiles != nullptr) ? active_tiles[bi] : bi;
    dev_load_face_nbrs(topo, tid, active_tile_slot, s_f6);
    __syncthreads();

    const int nxm_t = s_f6[0];
    const int nxp_t = s_f6[1];
    const int nym_t = s_f6[2];
    const int nyp_t = s_f6[3];
    const int nzm_t = s_f6[4];
    const int nzp_t = s_f6[5];

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int loc = t + (k << 8);
      const int idx = (tid << 9) | loc;
      const int lx = loc & 7;
      const int ly = (loc >> 3) & 7;
      const int lz = loc >> 6;
      s_x[lz + 1][ly + 1][lx + 1] = f_x[idx];
      if (lx == 0) {
        s_x[lz + 1][ly + 1][0] =
            (nxm_t >= 0) ? f_x[(nxm_t << 9) | 7 | (ly << 3) | (lz << 6)] : 0.0f;
      }
      if (lx == 7) {
        s_x[lz + 1][ly + 1][9] =
            (nxp_t >= 0) ? f_x[(nxp_t << 9) | 0 | (ly << 3) | (lz << 6)] : 0.0f;
      }
      if (ly == 0) {
        s_x[lz + 1][0][lx + 1] =
            (nym_t >= 0) ? f_x[(nym_t << 9) | lx | (7 << 3) | (lz << 6)] : 0.0f;
      }
      if (ly == 7) {
        s_x[lz + 1][9][lx + 1] =
            (nyp_t >= 0) ? f_x[(nyp_t << 9) | lx | (0 << 3) | (lz << 6)] : 0.0f;
      }
      if (lz == 0) {
        s_x[0][ly + 1][lx + 1] =
            (nzm_t >= 0) ? f_x[(nzm_t << 9) | lx | (ly << 3) | (7 << 6)] : 0.0f;
      }
      if (lz == 7) {
        s_x[9][ly + 1][lx + 1] =
            (nzp_t >= 0) ? f_x[(nzp_t << 9) | lx | (ly << 3) | (0 << 6)] : 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int loc = t + (k << 8);
      const int idx = (tid << 9) | loc;
      const float d = mg0.diag[idx];
      float res = 0.0f;
      if (d > 0.0f) {
        const int lx = loc & 7;
        const int ly = (loc >> 3) & 7;
        const int lz = loc >> 6;
        const int sx = lx + 1;
        const int sy = ly + 1;
        const int sz = lz + 1;
        const float w_mx = (lx > 0) ? mg0.px[idx - 1] :
                                      ((nxm_t >= 0) ? mg0.px[(nxm_t << 9) | 7 | (ly << 3) | (lz << 6)] : 0.0f);
        const float w_my = (ly > 0) ? mg0.py[idx - 8] :
                                      ((nym_t >= 0) ? mg0.py[(nym_t << 9) | lx | (7 << 3) | (lz << 6)] : 0.0f);
        const float w_mz = (lz > 0) ? mg0.pz[idx - 64] :
                                      ((nzm_t >= 0) ? mg0.pz[(nzm_t << 9) | lx | (ly << 3) | (7 << 6)] : 0.0f);
        const float ax = d * s_x[sz][sy][sx] - mg0.px[idx] * s_x[sz][sy][sx + 1] -
                         w_mx * s_x[sz][sy][sx - 1] - mg0.py[idx] * s_x[sz][sy + 1][sx] -
                         w_my * s_x[sz][sy - 1][sx] - mg0.pz[idx] * s_x[sz + 1][sy][sx] -
                         w_mz * s_x[sz - 1][sy][sx];
        res = f_rhs[idx] - ax;
      }
      s_res[loc] = res;
    }
    __syncthreads();

    if (t < 64) {
      const int cx = t & 3;
      const int cy = (t >> 2) & 3;
      const int cz = t >> 4;
      const int base = (cx << 1) | ((cy << 1) << 3) | ((cz << 1) << 6);
      c_rhs[(tid << 6) | t] = s_res[base] + s_res[base | 1] + s_res[base | 8] + s_res[base | 9] +
                              s_res[base | 64] + s_res[base | 65] + s_res[base | 72] +
                              s_res[base | 73];
    }
    __syncthreads();
  }
}

/** Tile-shared-memory SpMV (`ap = A * p; dot(p, ap)`) with zero `mg_neighbor_idx` lookups. */
__device__ __forceinline__ double dev_spmv_mg0_smem_range(const DeviceGridTopo &topo,
                                                          const DeviceMgLevelView &mg0,
                                                          const float *p_vec,
                                                          float *ap_out,
                                                          const int32_t *active_tiles,
                                                          const int32_t *active_tile_slot,
                                                          const int n_act,
                                                          float s_x[10][10][10],
                                                          int32_t *s_nbrs)
{
  const int t = threadIdx.x;
  double local_pAp = 0.0;
  for (int bi = blockIdx.x; bi < n_act; bi += gridDim.x) {
    const int tid = (active_tiles != nullptr) ? active_tiles[bi] : bi;
    dev_load_face_nbrs(topo, tid, active_tile_slot, s_nbrs);
    __syncthreads();

    const int nxm_t = s_nbrs[0];
    const int nxp_t = s_nbrs[1];
    const int nym_t = s_nbrs[2];
    const int nyp_t = s_nbrs[3];
    const int nzm_t = s_nbrs[4];
    const int nzp_t = s_nbrs[5];

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int loc = t + (k << 8);
      const int idx = (tid << 9) | loc;
      const int lx = loc & 7;
      const int ly = (loc >> 3) & 7;
      const int lz = loc >> 6;
      s_x[lz + 1][ly + 1][lx + 1] = p_vec[idx];
      if (lx == 0) {
        s_x[lz + 1][ly + 1][0] =
            (nxm_t >= 0) ? p_vec[(nxm_t << 9) | 7 | (ly << 3) | (lz << 6)] : 0.0f;
      }
      if (lx == 7) {
        s_x[lz + 1][ly + 1][9] =
            (nxp_t >= 0) ? p_vec[(nxp_t << 9) | 0 | (ly << 3) | (lz << 6)] : 0.0f;
      }
      if (ly == 0) {
        s_x[lz + 1][0][lx + 1] =
            (nym_t >= 0) ? p_vec[(nym_t << 9) | lx | (7 << 3) | (lz << 6)] : 0.0f;
      }
      if (ly == 7) {
        s_x[lz + 1][9][lx + 1] =
            (nyp_t >= 0) ? p_vec[(nyp_t << 9) | lx | (0 << 3) | (lz << 6)] : 0.0f;
      }
      if (lz == 0) {
        s_x[0][ly + 1][lx + 1] =
            (nzm_t >= 0) ? p_vec[(nzm_t << 9) | lx | (ly << 3) | (7 << 6)] : 0.0f;
      }
      if (lz == 7) {
        s_x[9][ly + 1][lx + 1] =
            (nzp_t >= 0) ? p_vec[(nzp_t << 9) | lx | (ly << 3) | (0 << 6)] : 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int loc = t + (k << 8);
      const int idx = (tid << 9) | loc;
      const float d = mg0.diag[idx];
      float api = 0.0f;
      const float pi = s_x[(loc >> 6) + 1][((loc >> 3) & 7) + 1][(loc & 7) + 1];
      if (d > 0.0f) {
        const int lx = loc & 7;
        const int ly = (loc >> 3) & 7;
        const int lz = loc >> 6;
        const int sx = lx + 1;
        const int sy = ly + 1;
        const int sz = lz + 1;
        const float w_mx = (lx > 0) ? mg0.px[idx - 1] :
                                      ((nxm_t >= 0) ? mg0.px[(nxm_t << 9) | 7 | (ly << 3) | (lz << 6)] : 0.0f);
        const float w_my = (ly > 0) ? mg0.py[idx - 8] :
                                      ((nym_t >= 0) ? mg0.py[(nym_t << 9) | lx | (7 << 3) | (lz << 6)] : 0.0f);
        const float w_mz = (lz > 0) ? mg0.pz[idx - 64] :
                                      ((nzm_t >= 0) ? mg0.pz[(nzm_t << 9) | lx | (ly << 3) | (7 << 6)] : 0.0f);
        api = d * pi - mg0.px[idx] * s_x[sz][sy][sx + 1] - w_mx * s_x[sz][sy][sx - 1] -
              mg0.py[idx] * s_x[sz][sy + 1][sx] - w_my * s_x[sz][sy - 1][sx] -
              mg0.pz[idx] * s_x[sz + 1][sy][sx] - w_mz * s_x[sz - 1][sy][sx];
        local_pAp += double(pi) * double(api);
      }
      ap_out[idx] = api;
    }
    __syncthreads();
  }
  return local_pAp;
}

/**
 * Final strictly symmetric Red RB-SOR sweep on L0 reading finalized Black values from `z_in`,
 * copying `z_in` Black values and writing updated Red values into `z_final_out`, and accumulating
 * exact `dot(r_in, z_final_out)` in registers without an extra memory pass.
 */
template<bool OMEGA_IS_ONE>
__device__ __forceinline__ double dev_mg_smooth_l0_red_and_rz_range(const DeviceGridTopo &topo,
                                                                     const DeviceMgLevelView &mg0,
                                                                     const float *r_in,
                                                                     const float *z_in,
                                                                     float *z_final_out,
                                                                     const float omega,
                                                                     const int32_t *active_tiles,
                                                                     const int32_t *active_tile_slot,
                                                                     const int n_act,
                                                                     int32_t s_f6[6])
{
  const int t = threadIdx.x;
  const int ly = (t >> 2) & 7;
  const int lz = t >> 5;
  const int hx = t & 3;
  const int rx = (hx << 1) | ((ly + lz) & 1);
  const int bx = rx ^ 1;
  const int rloc = rx | (ly << 3) | (lz << 6);
  const int bloc = bx | (ly << 3) | (lz << 6);

  double local_rz = 0.0;
  for (int bi = blockIdx.x; bi < n_act; bi += gridDim.x) {
    const int tid = (active_tiles != nullptr) ? active_tiles[bi] : bi;
    dev_load_face_nbrs(topo, tid, active_tile_slot, s_f6);
    __syncthreads();

    const int ridx = (tid << 9) | rloc;
    const int bidx = (tid << 9) | bloc;

    const float r_invd = mg0.inv_diag[ridx];
    float rv = 0.0f;
    if (r_invd > 0.0f) {
      const int n_mx = (rx > 0) ?
                           (ridx - 1) :
                           ((s_f6[0] >= 0) ? ((s_f6[0] << 9) | 7 | (ly << 3) | (lz << 6)) : -1);
      const int n_px = (rx < 7) ?
                           (ridx + 1) :
                           ((s_f6[1] >= 0) ? ((s_f6[1] << 9) | 0 | (ly << 3) | (lz << 6)) : -1);
      const int n_my = (ly > 0) ?
                           (ridx - 8) :
                           ((s_f6[2] >= 0) ? ((s_f6[2] << 9) | rx | (7 << 3) | (lz << 6)) : -1);
      const int n_py = (ly < 7) ?
                           (ridx + 8) :
                           ((s_f6[3] >= 0) ? ((s_f6[3] << 9) | rx | (0 << 3) | (lz << 6)) : -1);
      const int n_mz = (lz > 0) ?
                           (ridx - 64) :
                           ((s_f6[4] >= 0) ? ((s_f6[4] << 9) | rx | (ly << 3) | (7 << 6)) : -1);
      const int n_pz = (lz < 7) ?
                           (ridx + 64) :
                           ((s_f6[5] >= 0) ? ((s_f6[5] << 9) | rx | (ly << 3) | (0 << 6)) : -1);

      float off = 0.0f;
      if (n_px >= 0) off += mg0.px[ridx] * z_in[n_px];
      if (n_mx >= 0) off += mg0.px[n_mx] * z_in[n_mx];
      if (n_py >= 0) off += mg0.py[ridx] * z_in[n_py];
      if (n_my >= 0) off += mg0.py[n_my] * z_in[n_my];
      if (n_pz >= 0) off += mg0.pz[ridx] * z_in[n_pz];
      if (n_mz >= 0) off += mg0.pz[n_mz] * z_in[n_mz];
      const float r_rhs = r_in[ridx];
      if constexpr (OMEGA_IS_ONE) {
        rv = (r_rhs + off) * r_invd;
      }
      else {
        rv = (1.0f - omega) * z_in[ridx] + omega * (r_rhs + off) * r_invd;
      }
      local_rz += double(r_rhs) * double(rv);
    }
    z_final_out[ridx] = rv;

    const float bv = (mg0.inv_diag[bidx] > 0.0f) ? z_in[bidx] : 0.0f;
    z_final_out[bidx] = bv;
    if (bv != 0.0f) {
      local_rz += double(r_in[bidx]) * double(bv);
    }
    __syncthreads();
  }
  return local_rz;
}

template<bool ZERO_NON_COLOR>
__device__ __forceinline__ void dev_mg_smooth_super_range(const DeviceMgSuperLevelView &lvl,
                                                          const int color,
                                                          const float omega,
                                                          const int first,
                                                          const int stride)
{
  const int n = lvl.count;
  for (int i = first; i < n; i += stride) {
    const int3 cc = lvl.coords[i];
    const int par = (cc.x + cc.y + cc.z) & 1;
    const float inv_d = lvl.inv_diag[i];
    if (inv_d <= 0.0f) {
      if (ZERO_NON_COLOR || par == color) {
        lvl.x[i] = 0.0f;
      }
      continue;
    }
    if (par != color) {
      if constexpr (ZERO_NON_COLOR) {
        lvl.x[i] = 0.0f;
      }
      continue;
    }
    if constexpr (ZERO_NON_COLOR) {
      lvl.x[i] = omega * lvl.rhs[i] * inv_d;
    }
    else {
      const int32_t *nb = lvl.nbrs6 + i * 6;
      const int n_mx = nb[0];
      const int n_px = nb[1];
      const int n_my = nb[2];
      const int n_py = nb[3];
      const int n_mz = nb[4];
      const int n_pz = nb[5];
      float off = 0.0f;
      if (n_px >= 0 && lvl.px[i] > 0.0f) off += lvl.px[i] * lvl.x[n_px];
      if (n_mx >= 0 && lvl.px[n_mx] > 0.0f) off += lvl.px[n_mx] * lvl.x[n_mx];
      if (n_py >= 0 && lvl.py[i] > 0.0f) off += lvl.py[i] * lvl.x[n_py];
      if (n_my >= 0 && lvl.py[n_my] > 0.0f) off += lvl.py[n_my] * lvl.x[n_my];
      if (n_pz >= 0 && lvl.pz[i] > 0.0f) off += lvl.pz[i] * lvl.x[n_pz];
      if (n_mz >= 0 && lvl.pz[n_mz] > 0.0f) off += lvl.pz[n_mz] * lvl.x[n_mz];
      lvl.x[i] = (1.0f - omega) * lvl.x[i] + omega * (lvl.rhs[i] + off) * inv_d;
    }
  }
}

__device__ __forceinline__ void dev_mg_restrict_l3_to_super(const DeviceGridTopo &topo,
                                                            const DeviceMgLevelView &mg3,
                                                            const DeviceMgSuperLevelView &mg4,
                                                            const int32_t *active_tile_slot,
                                                            const int first,
                                                            const int stride)
{
  const int n4 = mg4.count;
  for (int c = first; c < n4; c += stride) {
    const int32_t *ch = mg4.children + c * 8;
    float r_sum = 0.0f;
#pragma unroll
    for (int oct = 0; oct < 8; ++oct) {
      const int f = ch[oct];
      if (f < 0 || (active_tile_slot != nullptr && active_tile_slot[f] < 0)) {
        continue;
      }
      const float d = mg3.diag[f];
      if (d <= 0.0f) {
        continue;
      }
      const int32_t *nbr = topo.tile_neighbors + f * NBR_COUNT;
      const int n_px = nbr[nbr27_index(1, 0, 0)];
      const int n_mx = nbr[nbr27_index(-1, 0, 0)];
      const int n_py = nbr[nbr27_index(0, 1, 0)];
      const int n_my = nbr[nbr27_index(0, -1, 0)];
      const int n_pz = nbr[nbr27_index(0, 0, 1)];
      const int n_mz = nbr[nbr27_index(0, 0, -1)];
      float ax = d * mg3.x[f];
      if (n_px >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_px] >= 0) &&
          mg3.px[f] > 0.0f)
        ax -= mg3.px[f] * mg3.x[n_px];
      if (n_mx >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_mx] >= 0) &&
          mg3.px[n_mx] > 0.0f)
        ax -= mg3.px[n_mx] * mg3.x[n_mx];
      if (n_py >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_py] >= 0) &&
          mg3.py[f] > 0.0f)
        ax -= mg3.py[f] * mg3.x[n_py];
      if (n_my >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_my] >= 0) &&
          mg3.py[n_my] > 0.0f)
        ax -= mg3.py[n_my] * mg3.x[n_my];
      if (n_pz >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_pz] >= 0) &&
          mg3.pz[f] > 0.0f)
        ax -= mg3.pz[f] * mg3.x[n_pz];
      if (n_mz >= 0 && (active_tile_slot == nullptr || active_tile_slot[n_mz] >= 0) &&
          mg3.pz[n_mz] > 0.0f)
        ax -= mg3.pz[n_mz] * mg3.x[n_mz];
      r_sum += (mg3.rhs[f] - ax);
    }
    mg4.rhs[c] = r_sum;
  }
}

__device__ __forceinline__ void dev_mg_restrict_super_to_super(const DeviceMgSuperLevelView &fine,
                                                               const DeviceMgSuperLevelView &coarse,
                                                               const int first,
                                                               const int stride)
{
  const int nc = coarse.count;
  for (int c = first; c < nc; c += stride) {
    const int32_t *ch = coarse.children + c * 8;
    float r_sum = 0.0f;
#pragma unroll
    for (int oct = 0; oct < 8; ++oct) {
      const int f = ch[oct];
      if (f < 0) {
        continue;
      }
      const float d = fine.diag[f];
      if (d <= 0.0f) {
        continue;
      }
      const int32_t *nb = fine.nbrs6 + f * 6;
      const int n_mx = nb[0];
      const int n_px = nb[1];
      const int n_my = nb[2];
      const int n_py = nb[3];
      const int n_mz = nb[4];
      const int n_pz = nb[5];
      float ax = d * fine.x[f];
      if (n_px >= 0 && fine.px[f] > 0.0f) ax -= fine.px[f] * fine.x[n_px];
      if (n_mx >= 0 && fine.px[n_mx] > 0.0f) ax -= fine.px[n_mx] * fine.x[n_mx];
      if (n_py >= 0 && fine.py[f] > 0.0f) ax -= fine.py[f] * fine.x[n_py];
      if (n_my >= 0 && fine.py[n_my] > 0.0f) ax -= fine.py[n_my] * fine.x[n_my];
      if (n_pz >= 0 && fine.pz[f] > 0.0f) ax -= fine.pz[f] * fine.x[n_pz];
      if (n_mz >= 0 && fine.pz[n_mz] > 0.0f) ax -= fine.pz[n_mz] * fine.x[n_mz];
      r_sum += (fine.rhs[f] - ax);
    }
    coarse.rhs[c] = r_sum;
  }
}

__device__ __forceinline__ void dev_mg_solve_super_smem(const DeviceMgSuperLevelView &lvl,
                                                        float *s_coarse_a,
                                                        const int half_sweeps,
                                                        const float omega)
{
  const int n = lvl.count;
  if (blockIdx.x == 0) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const int3 cc = lvl.coords[i];
      const int par = (cc.x + cc.y + cc.z) & 1;
      const float inv_d = lvl.inv_diag[i];
      s_coarse_a[i] = (inv_d > 0.0f && par == 0) ? (omega * lvl.rhs[i] * inv_d) : 0.0f;
    }
    __syncthreads();
    for (int s = 1; s < half_sweeps; ++s) {
      const int color = s & 1;
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int3 cc = lvl.coords[i];
        if (((cc.x + cc.y + cc.z) & 1) != color) {
          continue;
        }
        const float inv_d = lvl.inv_diag[i];
        if (inv_d <= 0.0f) {
          continue;
        }
        const int32_t *nb = lvl.nbrs6 + i * 6;
        const int n_mx = nb[0];
        const int n_px = nb[1];
        const int n_my = nb[2];
        const int n_py = nb[3];
        const int n_mz = nb[4];
        const int n_pz = nb[5];
        float off = 0.0f;
        if (n_px >= 0) off += lvl.px[i] * s_coarse_a[n_px];
        if (n_mx >= 0) off += lvl.px[n_mx] * s_coarse_a[n_mx];
        if (n_py >= 0) off += lvl.py[i] * s_coarse_a[n_py];
        if (n_my >= 0) off += lvl.py[n_my] * s_coarse_a[n_my];
        if (n_pz >= 0) off += lvl.pz[i] * s_coarse_a[n_pz];
        if (n_mz >= 0) off += lvl.pz[n_mz] * s_coarse_a[n_mz];
        s_coarse_a[i] = (1.0f - omega) * s_coarse_a[i] + omega * (lvl.rhs[i] + off) * inv_d;
      }
      __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      lvl.x[i] = s_coarse_a[i];
    }
  }
}

template<typename GridGroup, typename BlockReduceT>
__device__ __forceinline__ double dev_mg_vcycle_and_rz_coop(
    const GridGroup &grid,
    const DeviceGridTopo &topo,
    const DeviceMgLevelView &mg0,
    const DeviceMgLevelView &mg1,
    const DeviceMgLevelView &mg2,
    const DeviceMgLevelView &mg3,
    const DeviceMgSuperLevelView &mg4,
    const DeviceMgSuperLevelView &mg5,
    const float *r_in,
    float *z_work,
    float *z_final_out,
    double *out_rz_slot,
    float *s_coarse_a,
    float s_x[10][10][10],
    float s_res[512],
    int32_t *s_nbrs,
    typename BlockReduceT::TempStorage &s_reduce,
    const int32_t *active_tiles,
    const int32_t *active_tile_slot,
    const int n_act,
    const int first,
    const int stride)
{
  const int nt = topo.num_tiles;
  const int n0 = n_act << 9;
  const int n1 = n_act << 6;
  const int n2 = n_act << 3;
  const int n3 = n_act;
  /* Pure Global strictly symmetric L0..L5 RB-GS V(1,1). */
  constexpr float OMEGA_L0 = 1.0f;
  constexpr bool L0_OMEGA_ONE = (OMEGA_L0 == 1.0f);
  constexpr float OMEGA_L1 = 1.0f;
  constexpr float OMEGA_L2 = 1.0f;
  constexpr float OMEGA_L3 = 1.0f;
  constexpr float OMEGA_COARSE = 1.30f;
  constexpr int COARSE_HALF_SWEEPS = 25;

  for (int di = first; di < n0; di += stride) {
    const int loc = di & 511;
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
    const int idx = (tid << 9) | loc;
    const int par = ((loc & 7) + ((loc >> 3) & 7) + (loc >> 6)) & 1;
    const float inv_d = mg0.inv_diag[idx];
    z_work[idx] = (par == 0 && inv_d > 0.0f) ? (OMEGA_L0 * r_in[idx] * inv_d) : 0.0f;
  }
  grid.sync();
  dev_mg_smooth_l0_fast<L0_OMEGA_ONE>(
      topo, mg0, r_in, z_work, 1, OMEGA_L0, active_tiles, active_tile_slot, n_act, s_nbrs);
  grid.sync();
  dev_mg_restrict_l0_smem(
      topo, mg0, r_in, z_work, mg1.rhs, active_tiles, active_tile_slot, n_act, s_x, s_res, s_nbrs);
  grid.sync();

  /* Level 1 pre-smooth (1 R->B sweep) & Restrict 1 -> 2. */
  dev_mg_smooth_rbgs_range<2, true>(
      topo, mg1, mg1.rhs, mg1.x, 0, OMEGA_L1, active_tiles, first, stride, n1);
  grid.sync();
  dev_mg_smooth_rbgs_range<2, false>(
      topo, mg1, mg1.rhs, mg1.x, 1, OMEGA_L1, active_tiles, first, stride, n1);
  grid.sync();
  dev_mg_restrict_range<2>(topo, mg1, mg1.rhs, mg1.x, mg2.rhs, active_tiles, first, stride, n2);
  grid.sync();

  /* Level 2 pre-smooth (1 R->B sweep) & Restrict 2 -> 3. */
  dev_mg_smooth_rbgs_range<1, true>(
      topo, mg2, mg2.rhs, mg2.x, 0, OMEGA_L2, active_tiles, first, stride, n2);
  grid.sync();
  dev_mg_smooth_rbgs_range<1, false>(
      topo, mg2, mg2.rhs, mg2.x, 1, OMEGA_L2, active_tiles, first, stride, n2);
  grid.sync();
  dev_mg_restrict_range<1>(topo, mg2, mg2.rhs, mg2.x, mg3.rhs, active_tiles, first, stride, n3);
  grid.sync();

  /* Level 3..5: True 6-level Galerkin hierarchy when nt > 512; fast SMEM coarse solve otherwise. */
  if (mg4.count > 0) {
    /* Level 3 pre-smooth (1 R->B sweep, all blocks parallel) & Restrict 3 -> 4. */
    dev_mg_smooth_rbgs_lvl3_range<true>(
        topo, mg3, mg3.rhs, mg3.x, 0, OMEGA_L3, active_tiles, first, stride, n3);
    grid.sync();
    dev_mg_smooth_rbgs_lvl3_range<false>(
        topo, mg3, mg3.rhs, mg3.x, 1, OMEGA_L3, active_tiles, first, stride, n3);
    grid.sync();
    dev_mg_restrict_l3_to_super(topo, mg3, mg4, active_tile_slot, first, stride);
    grid.sync();

    if (mg5.count > 0) {
      /* Level 4 pre-smooth (1 R->B sweep) & Restrict 4 -> 5. */
      dev_mg_smooth_super_range<true>(mg4, 0, OMEGA_L3, first, stride);
      grid.sync();
      dev_mg_smooth_super_range<false>(mg4, 1, OMEGA_L3, first, stride);
      grid.sync();
      dev_mg_restrict_super_to_super(mg4, mg5, first, stride);
      grid.sync();

      /* Level 5 coarse solve (<= 1024 nodes in 4 KiB SMEM covers up to 512^3 full / 1024^3 sparse). */
      if (mg5.count <= 1024) {
        dev_mg_solve_super_smem(mg5, s_coarse_a, COARSE_HALF_SWEEPS, OMEGA_COARSE);
        grid.sync();
      }
      else {
        dev_mg_smooth_super_range<true>(mg5, 0, OMEGA_COARSE, first, stride);
        grid.sync();
        for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
          dev_mg_smooth_super_range<false>(mg5, s & 1, OMEGA_COARSE, first, stride);
          grid.sync();
        }
      }

      /* Prolongate 5 -> 4 & symmetric post-smooth (B->R). */
      for (int i = first; i < mg4.count; i += stride) {
        if (mg4.diag[i] > 0.0f) {
          const int p5 = mg5.parent_of_fine[i];
          if (p5 >= 0) {
            mg4.x[i] += mg5.x[p5];
          }
        }
      }
      grid.sync();
      dev_mg_smooth_super_range<false>(mg4, 1, OMEGA_L3, first, stride);
      grid.sync();
      dev_mg_smooth_super_range<false>(mg4, 0, OMEGA_L3, first, stride);
      grid.sync();
    }
    else if (mg4.count <= 1024) {
      dev_mg_solve_super_smem(mg4, s_coarse_a, COARSE_HALF_SWEEPS, OMEGA_COARSE);
      grid.sync();
    }
    else {
      dev_mg_smooth_super_range<true>(mg4, 0, OMEGA_COARSE, first, stride);
      grid.sync();
      for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
        dev_mg_smooth_super_range<false>(mg4, s & 1, OMEGA_COARSE, first, stride);
        grid.sync();
      }
    }

    /* Prolongate 4 -> 3 & symmetric post-smooth (B->R). */
    for (int di = first; di < n3; di += stride) {
      const int tid = (active_tiles != nullptr) ? active_tiles[di] : di;
      if (mg3.diag[tid] > 0.0f) {
        const int p4 = mg4.parent_of_fine[tid];
        if (p4 >= 0) {
          mg3.x[tid] += mg4.x[p4];
        }
      }
    }
    grid.sync();
    dev_mg_smooth_rbgs_lvl3_range<false>(
        topo, mg3, mg3.rhs, mg3.x, 1, OMEGA_L3, active_tiles, first, stride, n3);
    grid.sync();
    dev_mg_smooth_rbgs_lvl3_range<false>(
        topo, mg3, mg3.rhs, mg3.x, 0, OMEGA_L3, active_tiles, first, stride, n3);
    grid.sync();
  }
  else if (nt <= 1024) {
    if (blockIdx.x == 0) {
      for (int i = threadIdx.x; i < nt; i += blockDim.x) {
        s_coarse_a[i] = 0.0f;
      }
      __syncthreads();
      for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
        const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
        const int3 tc = topo.tile_coords[i];
        const int par = (tc.x + tc.y + tc.z) & 1;
        const float inv_d = mg3.inv_diag[i];
        if (inv_d > 0.0f && par == 0) {
          s_coarse_a[i] = OMEGA_COARSE * mg3.rhs[i] * inv_d;
        }
      }
      __syncthreads();
      for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
        const int color = s & 1;
        for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
          const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
          const int3 tc = topo.tile_coords[i];
          if (((tc.x + tc.y + tc.z) & 1) != color) {
            continue;
          }
          const float inv_d = mg3.inv_diag[i];
          if (inv_d <= 0.0f) {
            continue;
          }
          const int32_t *nbr = topo.tile_neighbors + i * NBR_COUNT;
          const int n_px = nbr[nbr27_index(1, 0, 0)];
          const int n_mx = nbr[nbr27_index(-1, 0, 0)];
          const int n_py = nbr[nbr27_index(0, 1, 0)];
          const int n_my = nbr[nbr27_index(0, -1, 0)];
          const int n_pz = nbr[nbr27_index(0, 0, 1)];
          const int n_mz = nbr[nbr27_index(0, 0, -1)];
          float off = 0.0f;
          if (n_px >= 0) off += mg3.px[i] * s_coarse_a[n_px];
          if (n_mx >= 0) off += mg3.px[n_mx] * s_coarse_a[n_mx];
          if (n_py >= 0) off += mg3.py[i] * s_coarse_a[n_py];
          if (n_my >= 0) off += mg3.py[n_my] * s_coarse_a[n_my];
          if (n_pz >= 0) off += mg3.pz[i] * s_coarse_a[n_pz];
          if (n_mz >= 0) off += mg3.pz[n_mz] * s_coarse_a[n_mz];
          s_coarse_a[i] = (1.0f - OMEGA_COARSE) * s_coarse_a[i] +
                          OMEGA_COARSE * (mg3.rhs[i] + off) * inv_d;
        }
        __syncthreads();
      }
      for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
        const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
        mg3.x[i] = s_coarse_a[i];
      }
    }
    grid.sync();
  }
  else {
    dev_mg_smooth_rbgs_lvl3_range<true>(
        topo, mg3, mg3.rhs, mg3.x, 0, OMEGA_COARSE, active_tiles, first, stride, n3);
    grid.sync();
    for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
      dev_mg_smooth_rbgs_lvl3_range<false>(
          topo, mg3, mg3.rhs, mg3.x, s & 1, OMEGA_COARSE, active_tiles, first, stride, n3);
      grid.sync();
    }
  }

  /* Prolongate 3 -> 2 & symmetric post-smooth (B->R). */
  dev_mg_prolongate_add_range<0>(mg2, mg3.x, mg2.x, active_tiles, first, stride, n2);
  grid.sync();
  dev_mg_smooth_rbgs_range<1, false>(
      topo, mg2, mg2.rhs, mg2.x, 1, OMEGA_L2, active_tiles, first, stride, n2);
  grid.sync();
  dev_mg_smooth_rbgs_range<1, false>(
      topo, mg2, mg2.rhs, mg2.x, 0, OMEGA_L2, active_tiles, first, stride, n2);
  grid.sync();

  /* Prolongate 2 -> 1 & symmetric post-smooth (B->R). */
  dev_mg_prolongate_add_range<1>(mg1, mg2.x, mg1.x, active_tiles, first, stride, n1);
  grid.sync();
  dev_mg_smooth_rbgs_range<2, false>(
      topo, mg1, mg1.rhs, mg1.x, 1, OMEGA_L1, active_tiles, first, stride, n1);
  grid.sync();
  dev_mg_smooth_rbgs_range<2, false>(
      topo, mg1, mg1.rhs, mg1.x, 0, OMEGA_L1, active_tiles, first, stride, n1);
  grid.sync();

  /* Prolongate 1 -> 0 & strictly symmetric Global V(1,1) post-smooth (B -> R + rz). */
  dev_mg_prolongate_add_range<2>(mg0, mg1.x, z_work, active_tiles, first, stride, n0);
  grid.sync();
  dev_mg_smooth_l0_fast<L0_OMEGA_ONE>(
      topo, mg0, r_in, z_work, 1, OMEGA_L0, active_tiles, active_tile_slot, n_act, s_nbrs);
  grid.sync();

  const double local_rz = dev_mg_smooth_l0_red_and_rz_range<L0_OMEGA_ONE>(
      topo, mg0, r_in, z_work, z_final_out, OMEGA_L0, active_tiles, active_tile_slot, n_act, s_nbrs);
  const double block_rz = BlockReduceT(s_reduce).Sum(local_rz);
  __syncthreads();
  if (threadIdx.x == 0 && block_rz != 0.0) {
    atomicAdd(out_rz_slot, block_rz);
  }
  grid.sync();
  return *out_rz_slot;
}

/**
 * Single-launch zero-host-sync persistent cooperative Variational Pressure PCG / MG-PCG kernel.
 * Eliminates all per-iteration WDDM cudaMemset / cudaMemcpyDeviceToHost / kernel launch overhead.
 */
template<bool USE_MG>
__launch_bounds__(256, 3) __global__ void k_pressure_pcg_persistent(const DeviceGridTopo topo,
                                                                 const DeviceMgLevelView mg0,
                                                                 const DeviceMgLevelView mg1,
                                                                 const DeviceMgLevelView mg2,
                                                                 const DeviceMgLevelView mg3,
                                                                 const DeviceMgSuperLevelView mg4,
                                                                 const DeviceMgSuperLevelView mg5,
                                                                 const float *prev_pressure,
                                                                 const float p_scale,
                                                                 const bool init_from_warm,
                                                                 const bool keep_prev_x,
                                                                 const double tol,
                                                                 const int max_it,
                                                                 float *r,
                                                                 float *z,
                                                                 float *p,
                                                                 float *ap,
                                                                 const int32_t *active_tiles,
                                                                 const int32_t *active_tile_slot,
                                                                 const int32_t *active_tile_count,
                                                                 DevicePcgControl *ctrl,
                                                                 const int32_t *run_gate,
                                                                 const float *d_dt_sub = nullptr,
                                                                 const float p_scale_coef = 0.0f)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  const float p_scale_eff = (d_dt_sub != nullptr) ? ((*d_dt_sub) * p_scale_coef) : p_scale;
  namespace cg = cooperative_groups;
  using BlockReduce = cub::BlockReduce<double, 256>;
  __shared__ typename BlockReduce::TempStorage s_reduce;
  __shared__ union {
    float coarse_a[1024];
    float x[10][10][10];
  } s_work;
  __shared__ float s_res[512];
  __shared__ int32_t s_nbrs[6];

  const cg::grid_group grid = cg::this_grid();
  const int nt = topo.num_tiles;
  const int n_act = (active_tiles != nullptr && active_tile_count != nullptr) ? *active_tile_count :
                                                                                nt;
  const int act_vox = n_act << 9;
  const int first = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  const bool leader = (blockIdx.x == 0 && threadIdx.x == 0);

  if (leader) {
    ctrl->slot[0][0] = 0.0;
    ctrl->slot[0][1] = 0.0;
    ctrl->slot[0][2] = 0.0;
    ctrl->slot[1][0] = 0.0;
    ctrl->slot[1][1] = 0.0;
    ctrl->slot[1][2] = 0.0;
    ctrl->rhs_norm_sq = 0.0;
    ctrl->init_rz = 0.0;
    ctrl->init_rr = 0.0;
    ctrl->final_rel_res = 0.0;
    ctrl->iters = 0;
    ctrl->converged = 1;
    ctrl->breakdown = 0;
  }
  grid.sync();

  double local_bb = 0.0;
  for (int di = first; di < act_vox; di += stride) {
    const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
    if (init_from_warm) {
      const float pv = prev_pressure[i];
      mg0.x[i] = (mg0.diag[i] > 0.0f && isfinite(pv)) ? (pv * p_scale_eff) : 0.0f;
    }
    else if (keep_prev_x) {
      const float xv = mg0.x[i];
      mg0.x[i] = (mg0.diag[i] > 0.0f && isfinite(xv) && xv > 0.0f) ? xv : 0.0f;
    }
    else {
      mg0.x[i] = 0.0f;
      r[i] = mg0.rhs[i];
    }
    const double b = double(mg0.rhs[i]);
    local_bb += b * b;
  }
  const double block_bb = BlockReduce(s_reduce).Sum(local_bb);
  __syncthreads();
  if (threadIdx.x == 0 && block_bb != 0.0) {
    atomicAdd(&ctrl->rhs_norm_sq, block_bb);
  }
  grid.sync();

  const double rhs_norm_sq = ctrl->rhs_norm_sq;
  if (rhs_norm_sq <= 1.0e-30) {
    for (int di = first; di < act_vox; di += stride) {
      const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
      mg0.x[i] = 0.0f;
    }
    if (leader) {
      ctrl->final_rel_res = 0.0;
      ctrl->converged = 1;
    }
    return;
  }

  double r_norm_sq = rhs_norm_sq;
  if (init_from_warm || keep_prev_x) {
    double local_rr = 0.0;
    for (int di = first; di < act_vox; di += stride) {
      const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
      const float ri = mg0.rhs[i] - dev_spmv_level<3>(topo, mg0, mg0.x, i);
      r[i] = ri;
      local_rr += double(ri) * double(ri);
    }
    const double block_rr = BlockReduce(s_reduce).Sum(local_rr);
    __syncthreads();
    if (threadIdx.x == 0 && block_rr != 0.0) {
      atomicAdd(&ctrl->init_rr, block_rr);
    }
    grid.sync();
    const double warm_rr = ctrl->init_rr;
    const double warm_limit = rhs_norm_sq * 1.0001;
    if (!isfinite(warm_rr) || warm_rr > warm_limit) {
      for (int di = first; di < act_vox; di += stride) {
        const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) :
                                                  di;
        mg0.x[i] = 0.0f;
        r[i] = mg0.rhs[i];
      }
      r_norm_sq = rhs_norm_sq;
      grid.sync();
    }
    else {
      r_norm_sq = warm_rr;
    }
  }

  const double rhs_norm = sqrt(rhs_norm_sq);
  const double abs_tol = fmax(tol * rhs_norm, 1.0e-12);
  double r_norm = sqrt(r_norm_sq);
  double rel_res = r_norm / rhs_norm;
  if (r_norm <= abs_tol) {
    if (leader) {
      ctrl->final_rel_res = rel_res;
      ctrl->converged = 1;
    }
    return;
  }

  double rz = 0.0;
  if constexpr (!USE_MG) {
    (void)s_work;
    (void)s_res;
    (void)s_nbrs;
    double local_rz = 0.0;
    for (int di = first; di < act_vox; di += stride) {
      const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
      const float zi = mg0.inv_diag[i] * r[i];
      z[i] = zi;
      p[i] = zi;
      local_rz += double(r[i]) * double(zi);
    }
    const double block_rz = BlockReduce(s_reduce).Sum(local_rz);
    __syncthreads();
    if (threadIdx.x == 0 && block_rz != 0.0) {
      atomicAdd(&ctrl->init_rz, block_rz);
    }
    grid.sync();
    rz = ctrl->init_rz;
  }

  int iter = 0;
  bool converged = false;
  bool breakdown = false;

  while (iter < max_it) {
    const int cur = iter & 1;
    const int nxt = 1 - cur;

    if constexpr (USE_MG) {
      double *rz_slot = (iter == 0) ? &ctrl->init_rz : &ctrl->slot[1 - cur][1];
      const double rz_new = dev_mg_vcycle_and_rz_coop<cg::grid_group, BlockReduce>(grid,
                                                                                   topo,
                                                                                   mg0,
                                                                                   mg1,
                                                                                   mg2,
                                                                                   mg3,
                                                                                   mg4,
                                                                                   mg5,
                                                                                   r,
                                                                                   z,
                                                                                   ap,
                                                                                   rz_slot,
                                                                                   s_work.coarse_a,
                                                                                   s_work.x,
                                                                                   s_res,
                                                                                   s_nbrs,
                                                                                   s_reduce,
                                                                                   active_tiles,
                                                                                   active_tile_slot,
                                                                                   n_act,
                                                                                   first,
                                                                                   stride);
      if (iter == 0) {
        if (!isfinite(rz_new) || rz_new <= 1.0e-30) {
          if (r_norm > abs_tol) {
            breakdown = true;
          }
          break;
        }
        for (int di = first; di < act_vox; di += stride) {
          const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) :
                                                    di;
          p[i] = ap[i];
        }
        rz = rz_new;
      }
      else {
        if (!isfinite(rz_new) || rz_new <= 0.0) {
          breakdown = true;
          break;
        }
        const float beta = float(rz_new / rz);
        for (int di = first; di < act_vox; di += stride) {
          const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) :
                                                    di;
          p[i] = ap[i] + beta * p[i];
        }
        rz = rz_new;
      }
      if (leader) {
        ctrl->slot[cur][1] = 0.0;
        ctrl->slot[cur][2] = 0.0;
        ctrl->slot[nxt][0] = 0.0;
      }
      grid.sync();
    }
    else {
      if (iter == 0 && (!isfinite(rz) || rz <= 1.0e-30)) {
        if (r_norm > abs_tol) {
          breakdown = true;
        }
        break;
      }
      if (leader) {
        ctrl->slot[cur][1] = 0.0;
        ctrl->slot[cur][2] = 0.0;
        ctrl->slot[nxt][0] = 0.0;
      }
    }

    double pAp_acc = 0.0;
    if constexpr (USE_MG) {
      pAp_acc = dev_spmv_mg0_smem_range(
          topo, mg0, p, ap, active_tiles, active_tile_slot, n_act, s_work.x, s_nbrs);
    }
    else {
      for (int di = first; di < act_vox; di += stride) {
        const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
        const float api = dev_spmv_level<3>(topo, mg0, p, i);
        ap[i] = api;
        pAp_acc += double(p[i]) * double(api);
      }
    }
    const double block_pAp = BlockReduce(s_reduce).Sum(pAp_acc);
    __syncthreads();
    if (threadIdx.x == 0 && block_pAp != 0.0) {
      atomicAdd(&ctrl->slot[cur][0], block_pAp);
    }
    grid.sync();

    const double pAp = ctrl->slot[cur][0];
    if (!isfinite(pAp) || pAp <= 1.0e-30) {
      breakdown = true;
      break;
    }

    const float alpha = float(rz / pAp);
    double local_rr = 0.0;
    if constexpr (!USE_MG) {
      double local_rz = 0.0;
      for (int di = first; di < act_vox; di += stride) {
        const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
        mg0.x[i] += alpha * p[i];
        const float ri = r[i] - alpha * ap[i];
        r[i] = ri;
        local_rr += double(ri) * double(ri);
        const float zi = mg0.inv_diag[i] * ri;
        z[i] = zi;
        local_rz += double(ri) * double(zi);
      }
      /* Reduce both norms together. Only one block barrier is needed before the
       * grid barrier, which also protects reuse of this storage next iteration. */
      __shared__ double2 warp_norms[8];
      const int lane = threadIdx.x & 31;
      const int warp = threadIdx.x >> 5;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_rr += __shfl_down_sync(0xffffffffu, local_rr, off);
        local_rz += __shfl_down_sync(0xffffffffu, local_rz, off);
      }
      if (lane == 0) {
        warp_norms[warp] = make_double2(local_rr, local_rz);
      }
      __syncthreads();
      if (warp == 0) {
        double2 pair = lane < 8 ? warp_norms[lane] : make_double2(0.0, 0.0);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          pair.x += __shfl_down_sync(0xffffffffu, pair.x, off);
          pair.y += __shfl_down_sync(0xffffffffu, pair.y, off);
        }
        if (lane == 0) {
          if (pair.x != 0.0) {
            atomicAdd(&ctrl->slot[cur][2], pair.x);
          }
          if (pair.y != 0.0) {
            atomicAdd(&ctrl->slot[cur][1], pair.y);
          }
        }
      }
      grid.sync();

      r_norm = sqrt(ctrl->slot[cur][2]);
      rel_res = r_norm / rhs_norm;
      iter++;
      if (r_norm <= abs_tol) {
        converged = true;
        break;
      }
      const double rz_new = ctrl->slot[cur][1];
      if (!isfinite(rz_new) || rz_new <= 0.0) {
        breakdown = true;
        break;
      }
      const float beta = float(rz_new / rz);
      for (int di = first; di < act_vox; di += stride) {
        const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
        p[i] = z[i] + beta * p[i];
      }
      rz = rz_new;
      grid.sync();
    }
    else {
      for (int di = first; di < act_vox; di += stride) {
        const int i = (active_tiles != nullptr) ? ((active_tiles[di >> 9] << 9) | (di & 511)) : di;
        mg0.x[i] += alpha * p[i];
        const float ri = r[i] - alpha * ap[i];
        r[i] = ri;
        local_rr += double(ri) * double(ri);
      }
      const double block_rr = BlockReduce(s_reduce).Sum(local_rr);
      __syncthreads();
      if (threadIdx.x == 0 && block_rr != 0.0) {
        atomicAdd(&ctrl->slot[cur][2], block_rr);
      }
      grid.sync();

      r_norm = sqrt(ctrl->slot[cur][2]);
      rel_res = r_norm / rhs_norm;
      iter++;
      if (r_norm <= abs_tol) {
        converged = true;
        break;
      }
    }
  }

  if (leader) {
    ctrl->iters = iter;
    ctrl->final_rel_res = rel_res;
    ctrl->converged = converged ? 1 : 0;
    ctrl->breakdown = breakdown ? 1 : 0;
  }
}

/** Compact tiles containing any active viscosity face and zero inactive search directions `p`. */
__global__ void k_viscosity_compact_active_tiles(const DeviceGridTopo topo,
                                                 const uint8_t *active_u,
                                                 const uint8_t *active_v,
                                                 const uint8_t *active_w,
                                                 float *p_u,
                                                 float *p_v,
                                                 float *p_w,
                                                 int32_t *active_tiles,
                                                 int32_t *active_tile_slot,
                                                 int32_t *active_tile_count)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int v = (tid << 9) | threadIdx.x;
  const uint8_t au = active_u[v];
  const uint8_t av = active_v[v];
  const uint8_t aw = active_w[v];
  if (au == 0u) p_u[v] = 0.0f;
  if (av == 0u) p_v[v] = 0.0f;
  if (aw == 0u) p_w[v] = 0.0f;
  const int has_any = __syncthreads_or((au | av | aw) != 0u);
  if (threadIdx.x == 0) {
    if (has_any) {
      const int slot = atomicAdd(active_tile_count, 1);
      active_tiles[slot] = tid;
      active_tile_slot[tid] = slot;
    }
    else {
      active_tile_slot[tid] = -1;
    }
  }
}

/** Extract exact 6-neighbor SPD diagonal-block M-matrix `(dir_excess, px, py, pz)` for axis `axis`
 *  so `k_mg_build_coarse_hierarchy` + `k_mg_finalize_all_coarse_diags` construct Levels 1..3. */
__global__ void k_viscosity_extract_mg0_axis(const DeviceGridTopo topo,
                                             const int axis,
                                             const int32_t *active_tile_slot,
                                             const uint8_t *active_a,
                                             const float *mass_a,
                                             const float *vol_c,
                                             const float *mu_c,
                                             const float *mu_vol_xy,
                                             const float *mu_vol_xz,
                                             const float *mu_vol_yz,
                                             const float dt_inv_dx2,
                                             float *out_dir_excess,
                                             float *out_px,
                                             float *out_py,
                                             float *out_pz,
                                             const float *d_dt_sub = nullptr,
                                             const float inv_dx2 = 0.0f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if ((active_tile_slot != nullptr && active_tile_slot[tid] < 0) || active_a[v] == 0u) {
    out_dir_excess[v] = 0.0f;
    out_px[v] = 0.0f;
    out_py[v] = 0.0f;
    out_pz[v] = 0.0f;
    return;
  }

  const float eff_dt_inv = (d_dt_sub != nullptr) ? ((*d_dt_sub) * inv_dx2) : dt_inv_dx2;
  const int n_px = topo.neighbor_voxel(tid, local, 1, 0, 0);
  const int n_mx = topo.neighbor_voxel(tid, local, -1, 0, 0);
  const int n_py = topo.neighbor_voxel(tid, local, 0, 1, 0);
  const int n_my = topo.neighbor_voxel(tid, local, 0, -1, 0);
  const int n_pz = topo.neighbor_voxel(tid, local, 0, 0, 1);
  const int n_mz = topo.neighbor_voxel(tid, local, 0, 0, -1);

  float c_px = 0.0f, c_mx = 0.0f, c_py = 0.0f, c_my = 0.0f, c_pz = 0.0f, c_mz = 0.0f;
  if (axis == 0) {
    c_px = 2.0f * eff_dt_inv * (mu_c[v] * vol_c[v]);
    c_mx = (n_mx >= 0) ? (2.0f * eff_dt_inv * (mu_c[n_mx] * vol_c[n_mx])) : 0.0f;
    c_py = (n_py >= 0) ? (eff_dt_inv * mu_vol_xy[n_py]) : 0.0f;
    c_my = eff_dt_inv * mu_vol_xy[v];
    c_pz = (n_pz >= 0) ? (eff_dt_inv * mu_vol_xz[n_pz]) : 0.0f;
    c_mz = eff_dt_inv * mu_vol_xz[v];
  }
  else if (axis == 1) {
    c_py = 2.0f * eff_dt_inv * (mu_c[v] * vol_c[v]);
    c_my = (n_my >= 0) ? (2.0f * eff_dt_inv * (mu_c[n_my] * vol_c[n_my])) : 0.0f;
    c_px = (n_px >= 0) ? (eff_dt_inv * mu_vol_xy[n_px]) : 0.0f;
    c_mx = eff_dt_inv * mu_vol_xy[v];
    c_pz = (n_pz >= 0) ? (eff_dt_inv * mu_vol_yz[n_pz]) : 0.0f;
    c_mz = eff_dt_inv * mu_vol_yz[v];
  }
  else {
    c_pz = 2.0f * eff_dt_inv * (mu_c[v] * vol_c[v]);
    c_mz = (n_mz >= 0) ? (2.0f * eff_dt_inv * (mu_c[n_mz] * vol_c[n_mz])) : 0.0f;
    c_px = (n_px >= 0) ? (eff_dt_inv * mu_vol_xz[n_px]) : 0.0f;
    c_mx = eff_dt_inv * mu_vol_xz[v];
    c_py = (n_py >= 0) ? (eff_dt_inv * mu_vol_yz[n_py]) : 0.0f;
    c_my = eff_dt_inv * mu_vol_yz[v];
  }

  float dir_e = mass_a[v];
  if (n_px >= 0 && active_a[n_px] != 0u) {
    out_px[v] = c_px;
  }
  else {
    out_px[v] = 0.0f;
    dir_e += c_px;
  }
  if (n_mx < 0 || active_a[n_mx] == 0u) {
    dir_e += c_mx;
  }

  if (n_py >= 0 && active_a[n_py] != 0u) {
    out_py[v] = c_py;
  }
  else {
    out_py[v] = 0.0f;
    dir_e += c_py;
  }
  if (n_my < 0 || active_a[n_my] == 0u) {
    dir_e += c_my;
  }

  if (n_pz >= 0 && active_a[n_pz] != 0u) {
    out_pz[v] = c_pz;
  }
  else {
    out_pz[v] = 0.0f;
    dir_e += c_pz;
  }
  if (n_mz < 0 || active_a[n_mz] == 0u) {
    dir_e += c_mz;
  }

  out_dir_excess[v] = dir_e;
}

/** Strictly SPD Additive 4-Level Multigrid Preconditioner across all 3 coupled viscosity axes:
 *  `z_a = D_{0,a}^{-1} r_a + P_{01} V_{1..3,a}(P_{01}^T r_a)` with zero extra fine-level SpMVs. */
template<typename GridGroup, typename BlockReduceT>
__device__ __forceinline__ double dev_visc_mg_precond_3axis_coop(
    const GridGroup &grid,
    const DeviceGridTopo &topo,
    const DeviceMgLevelView mg1[3],
    const DeviceMgLevelView mg2[3],
    const DeviceMgLevelView mg3[3],
    const uint8_t *const actives[3],
    const float *const invd[3],
    const float *const rs[3],
    float *const zs[3],
    double *out_rz_slot,
    float *s_coarse_a,
    typename BlockReduceT::TempStorage &s_reduce,
    const int32_t *active_tiles,
    const int32_t *active_tile_slot,
    const int n_act,
    const int first,
    const int stride)
{
  const int nt = topo.num_tiles;
  const int n0 = n_act << 9;
  const int n1 = n_act << 6;
  const int n2 = n_act << 3;
  const int n3 = n_act;
  constexpr float OMEGA_L1 = 1.0f;
  constexpr float OMEGA_L2 = 1.0f;
  constexpr float OMEGA_L3 = 1.25f;
  constexpr int COARSE_HALF_SWEEPS = 25; /* Odd -> strictly symmetric Red..Red RB-SOR. */

  /* 1. Direct transpose restriction r_1 = P_{01}^T r_0 for all 3 axes. */
  for (int di = first; di < n1; di += stride) {
    const int cloc = di & 63;
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> 6] : (di >> 6);
    const int cidx = (tid << 6) | cloc;
    const int cx = cloc & 3;
    const int cy = (cloc >> 2) & 3;
    const int cz = cloc >> 4;
    const int base = (tid << 9) | (cx << 1) | ((cy << 1) << 3) | ((cz << 1) << 6);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const float *ra = rs[a];
      mg1[a].rhs[cidx] = ra[base] + ra[base | 1] + ra[base | 8] + ra[base | 9] +
                         ra[base | 64] + ra[base | 65] + ra[base | 72] + ra[base | 73];
    }
  }
  grid.sync();

  /* 2. L1 Pre-smooth (R->B) & Restrict 1 -> 2 across all 3 axes. */
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<2, true>(
        topo, mg1[a], mg1[a].rhs, mg1[a].x, 0, OMEGA_L1, active_tiles, first, stride, n1);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<2, false>(
        topo, mg1[a], mg1[a].rhs, mg1[a].x, 1, OMEGA_L1, active_tiles, first, stride, n1);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_restrict_range<2>(
        topo, mg1[a], mg1[a].rhs, mg1[a].x, mg2[a].rhs, active_tiles, first, stride, n2);
  }
  grid.sync();

  /* 3. L2 Pre-smooth (R->B) & Restrict 2 -> 3 across all 3 axes. */
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<1, true>(
        topo, mg2[a], mg2[a].rhs, mg2[a].x, 0, OMEGA_L2, active_tiles, first, stride, n2);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<1, false>(
        topo, mg2[a], mg2[a].rhs, mg2[a].x, 1, OMEGA_L2, active_tiles, first, stride, n2);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_restrict_range<1>(
        topo, mg2[a], mg2[a].rhs, mg2[a].x, mg3[a].rhs, active_tiles, first, stride, n3);
  }
  grid.sync();

  /* 4. L3 Coarse symmetric RB-SOR solve (all 3 axes sequentially inside Block 0 SMEM -> 1 sync). */
  if (nt <= 4096) {
    if (blockIdx.x == 0) {
      for (int a = 0; a < 3; ++a) {
        const DeviceMgLevelView &m3 = mg3[a];
        for (int i = threadIdx.x; i < nt; i += blockDim.x) {
          s_coarse_a[i] = 0.0f;
        }
        __syncthreads();
        for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
          const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
          const int3 tc = topo.tile_coords[i];
          const int par = (tc.x + tc.y + tc.z) & 1;
          const float inv_d = m3.inv_diag[i];
          if (inv_d > 0.0f && par == 0) {
            s_coarse_a[i] = OMEGA_L3 * m3.rhs[i] * inv_d;
          }
        }
        __syncthreads();
        for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
          const int color = s & 1;
          for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
            const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
            const int3 tc = topo.tile_coords[i];
            if (((tc.x + tc.y + tc.z) & 1) != color) {
              continue;
            }
            const float inv_d = m3.inv_diag[i];
            if (inv_d <= 0.0f) {
              continue;
            }
            const int32_t *nbr = topo.tile_neighbors + i * NBR_COUNT;
            const int n_px = nbr[nbr27_index(1, 0, 0)];
            const int n_mx = nbr[nbr27_index(-1, 0, 0)];
            const int n_py = nbr[nbr27_index(0, 1, 0)];
            const int n_my = nbr[nbr27_index(0, -1, 0)];
            const int n_pz = nbr[nbr27_index(0, 0, 1)];
            const int n_mz = nbr[nbr27_index(0, 0, -1)];
            float off = 0.0f;
            if (n_px >= 0) off += m3.px[i] * s_coarse_a[n_px];
            if (n_mx >= 0) off += m3.px[n_mx] * s_coarse_a[n_mx];
            if (n_py >= 0) off += m3.py[i] * s_coarse_a[n_py];
            if (n_my >= 0) off += m3.py[n_my] * s_coarse_a[n_my];
            if (n_pz >= 0) off += m3.pz[i] * s_coarse_a[n_pz];
            if (n_mz >= 0) off += m3.pz[n_mz] * s_coarse_a[n_mz];
            s_coarse_a[i] = (1.0f - OMEGA_L3) * s_coarse_a[i] +
                            OMEGA_L3 * (m3.rhs[i] + off) * inv_d;
          }
          __syncthreads();
        }
        for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
          const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
          m3.x[i] = s_coarse_a[i];
        }
        __syncthreads();
      }
    }
    grid.sync();
  }
  else if (n_act <= 4096 && active_tile_slot != nullptr) {
    if (blockIdx.x == 0) {
      for (int a = 0; a < 3; ++a) {
        const DeviceMgLevelView &m3 = mg3[a];
        for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
          const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
          const int3 tc = topo.tile_coords[i];
          const int par = (tc.x + tc.y + tc.z) & 1;
          const float inv_d = m3.inv_diag[i];
          s_coarse_a[k] = (inv_d > 0.0f && par == 0) ? (OMEGA_L3 * m3.rhs[i] * inv_d) : 0.0f;
        }
        __syncthreads();
        for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
          const int color = s & 1;
          for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
            const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
            const int3 tc = topo.tile_coords[i];
            if (((tc.x + tc.y + tc.z) & 1) != color) {
              continue;
            }
            const float inv_d = m3.inv_diag[i];
            if (inv_d <= 0.0f) {
              continue;
            }
            const int32_t *nbr = topo.tile_neighbors + i * NBR_COUNT;
            const int n_px = nbr[nbr27_index(1, 0, 0)];
            const int n_mx = nbr[nbr27_index(-1, 0, 0)];
            const int n_py = nbr[nbr27_index(0, 1, 0)];
            const int n_my = nbr[nbr27_index(0, -1, 0)];
            const int n_pz = nbr[nbr27_index(0, 0, 1)];
            const int n_mz = nbr[nbr27_index(0, 0, -1)];
            const int spx = (n_px >= 0) ? active_tile_slot[n_px] : -1;
            const int smx = (n_mx >= 0) ? active_tile_slot[n_mx] : -1;
            const int spy = (n_py >= 0) ? active_tile_slot[n_py] : -1;
            const int smy = (n_my >= 0) ? active_tile_slot[n_my] : -1;
            const int spz = (n_pz >= 0) ? active_tile_slot[n_pz] : -1;
            const int smz = (n_mz >= 0) ? active_tile_slot[n_mz] : -1;
            float off = 0.0f;
            if (spx >= 0) off += m3.px[i] * s_coarse_a[spx];
            if (smx >= 0) off += m3.px[n_mx] * s_coarse_a[smx];
            if (spy >= 0) off += m3.py[i] * s_coarse_a[spy];
            if (smy >= 0) off += m3.py[n_my] * s_coarse_a[smy];
            if (spz >= 0) off += m3.pz[i] * s_coarse_a[spz];
            if (smz >= 0) off += m3.pz[n_mz] * s_coarse_a[smz];
            s_coarse_a[k] = (1.0f - OMEGA_L3) * s_coarse_a[k] +
                            OMEGA_L3 * (m3.rhs[i] + off) * inv_d;
          }
          __syncthreads();
        }
        for (int k = threadIdx.x; k < n_act; k += blockDim.x) {
          const int i = (active_tiles != nullptr) ? active_tiles[k] : k;
          m3.x[i] = s_coarse_a[k];
        }
        __syncthreads();
      }
    }
    grid.sync();
  }
  else {
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      dev_mg_smooth_rbgs_lvl3_range<true>(
          topo, mg3[a], mg3[a].rhs, mg3[a].x, 0, OMEGA_L3, active_tiles, first, stride, n3);
    }
    grid.sync();
    for (int s = 1; s < COARSE_HALF_SWEEPS; ++s) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        dev_mg_smooth_rbgs_lvl3_range<false>(
            topo, mg3[a], mg3[a].rhs, mg3[a].x, s & 1, OMEGA_L3, active_tiles, first, stride, n3);
      }
      grid.sync();
    }
  }

  /* 5. Prolongate 3 -> 2 & symmetric post-smooth (B->R) across all 3 axes. */
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_prolongate_add_range<0>(mg2[a], mg3[a].x, mg2[a].x, active_tiles, first, stride, n2);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<1, false>(
        topo, mg2[a], mg2[a].rhs, mg2[a].x, 1, OMEGA_L2, active_tiles, first, stride, n2);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<1, false>(
        topo, mg2[a], mg2[a].rhs, mg2[a].x, 0, OMEGA_L2, active_tiles, first, stride, n2);
  }
  grid.sync();

  /* 6. Prolongate 2 -> 1 & symmetric post-smooth (B->R) across all 3 axes. */
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_prolongate_add_range<1>(mg1[a], mg2[a].x, mg1[a].x, active_tiles, first, stride, n1);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<2, false>(
        topo, mg1[a], mg1[a].rhs, mg1[a].x, 1, OMEGA_L1, active_tiles, first, stride, n1);
  }
  grid.sync();
#pragma unroll 1
  for (int a = 0; a < 3; ++a) {
    dev_mg_smooth_rbgs_range<2, false>(
        topo, mg1[a], mg1[a].rhs, mg1[a].x, 0, OMEGA_L1, active_tiles, first, stride, n1);
  }
  grid.sync();

  /* 7. Combine fine Jacobi + coarse L1 prolongation & accumulate dot(r, z). */
  double local_rz = 0.0;
  for (int di = first; di < n0; di += stride) {
    const int loc = di & 511;
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
    const int v = (tid << 9) | loc;
    const int cloc = ((loc >> 1) & 3) | (((loc >> 4) & 3) << 2) | (((loc >> 7) & 3) << 4);
    const int cidx = (tid << 6) | cloc;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      if (actives[a][v] != 0u) {
        const float ri = rs[a][v];
        const float zi = invd[a][v] * ri + mg1[a].x[cidx];
        zs[a][v] = zi;
        local_rz += double(ri) * double(zi);
      }
      else {
        zs[a][v] = 0.0f;
      }
    }
  }
  const double blk_rz = BlockReduceT(s_reduce).Sum(local_rz);
  __syncthreads();
  if (threadIdx.x == 0 && blk_rz != 0.0) {
    atomicAdd(out_rz_slot, blk_rz);
  }
  grid.sync();
  return *out_rz_slot;
}

/** Single-launch zero-host-sync coupled 3-axis full-tensor Variational Viscosity PCG / MG-PCG. */
template<bool USE_MG>
__launch_bounds__(256, 2) __global__ void k_viscosity_pcg_persistent(
    const DeviceGridTopo topo,
    const uint8_t *active_u,
    const uint8_t *active_v,
    const uint8_t *active_w,
    const float *mass_u,
    const float *mass_v,
    const float *mass_w,
    const float *inv_diag_u,
    const float *inv_diag_v,
    const float *inv_diag_w,
    const float *vol_c,
    const float *mu_c,
    const float *mv_xy,
    const float *mv_xz,
    const float *mv_yz,
    const float *rhs_u,
    const float *rhs_v,
    const float *rhs_w,
    const float dt_inv_dx2,
    const double tol,
    const int max_it,
    float *x_u,
    float *x_v,
    float *x_w,
    float *r_u,
    float *r_v,
    float *r_w,
    float *z_u,
    float *z_v,
    float *z_w,
    float *p_u,
    float *p_v,
    float *p_w,
    float *ap_u,
    float *ap_v,
    float *ap_w,
    const DeviceMgLevelView mg1_u,
    const DeviceMgLevelView mg1_v,
    const DeviceMgLevelView mg1_w,
    const DeviceMgLevelView mg2_u,
    const DeviceMgLevelView mg2_v,
    const DeviceMgLevelView mg2_w,
    const DeviceMgLevelView mg3_u,
    const DeviceMgLevelView mg3_v,
    const DeviceMgLevelView mg3_w,
    const int32_t *active_tiles,
    const int32_t *active_tile_slot,
    const int32_t *active_tile_count,
    DevicePcgControl *ctrl,
    const float *d_dt_sub = nullptr,
    const float inv_dx2 = 0.0f)
{
  const float eff_dt_inv = (d_dt_sub != nullptr) ? ((*d_dt_sub) * inv_dx2) : dt_inv_dx2;
  namespace cg = cooperative_groups;
  using BlockReduce = cub::BlockReduce<double, 256>;
  __shared__ typename BlockReduce::TempStorage s_reduce;
  __shared__ float s_coarse_a[USE_MG ? 4096 : 1];

  const cg::grid_group grid = cg::this_grid();
  const int nt = topo.num_tiles;
  const int n_act = (active_tiles != nullptr && active_tile_count != nullptr) ? *active_tile_count :
                                                                                nt;
  const int act_vox = n_act << 9;
  const int first = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  const bool leader = (blockIdx.x == 0 && threadIdx.x == 0);

  if (leader) {
    ctrl->slot[0][0] = 0.0;
    ctrl->slot[0][1] = 0.0;
    ctrl->slot[0][2] = 0.0;
    ctrl->slot[1][0] = 0.0;
    ctrl->slot[1][1] = 0.0;
    ctrl->slot[1][2] = 0.0;
    ctrl->rhs_norm_sq = 0.0;
    ctrl->init_rz = 0.0;
    ctrl->init_rr = 0.0;
    ctrl->final_rel_res = 0.0;
    ctrl->iters = 0;
    ctrl->converged = 1;
    ctrl->breakdown = 0;
  }
  grid.sync();

  if (act_vox <= 0) {
    return;
  }

  double local_bb = 0.0;
  double local_rr = 0.0;
  double local_rz = 0.0;
  const uint8_t *actives[3] = {active_u, active_v, active_w};
  const float *masses[3] = {mass_u, mass_v, mass_w};
  const float *invd[3] = {inv_diag_u, inv_diag_v, inv_diag_w};
  const float *rhss[3] = {rhs_u, rhs_v, rhs_w};
  float *xs[3] = {x_u, x_v, x_w};
  float *rs[3] = {r_u, r_v, r_w};
  float *zs[3] = {z_u, z_v, z_w};
  float *ps[3] = {p_u, p_v, p_w};
  float *aps[3] = {ap_u, ap_v, ap_w};
  const DeviceMgLevelView mg1[3] = {mg1_u, mg1_v, mg1_w};
  const DeviceMgLevelView mg2[3] = {mg2_u, mg2_v, mg2_w};
  const DeviceMgLevelView mg3[3] = {mg3_u, mg3_v, mg3_w};

  for (int di = first; di < act_vox; di += stride) {
    const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
    const int loc = di & 511;
    const int v = (tid << 9) | loc;
    for (int axis = 0; axis < 3; ++axis) {
      const double bi = double(rhss[axis][v]);
      local_bb += bi * bi;
      if (actives[axis][v] == 0u) {
        rs[axis][v] = 0.0f;
        zs[axis][v] = 0.0f;
        ps[axis][v] = 0.0f;
        continue;
      }
      float dummy = 0.0f;
      const float stress = eval_viscosity_row(topo,
                                              axis,
                                              tid,
                                              loc,
                                              vol_c,
                                              mu_c,
                                              mv_xy,
                                              mv_xz,
                                              mv_yz,
                                              xs[0],
                                              xs[1],
                                              xs[2],
                                              eff_dt_inv,
                                              dummy);
      const float ax0 = masses[axis][v] * xs[axis][v] + stress;
      const float ri = float(bi) - ax0;
      rs[axis][v] = ri;
      local_rr += double(ri) * double(ri);
      if constexpr (!USE_MG) {
        const float zi = invd[axis][v] * ri;
        zs[axis][v] = zi;
        ps[axis][v] = zi;
        local_rz += double(ri) * double(zi);
      }
    }
  }
  const double b_bb = BlockReduce(s_reduce).Sum(local_bb);
  __syncthreads();
  const double b_rr = BlockReduce(s_reduce).Sum(local_rr);
  __syncthreads();
  if constexpr (!USE_MG) {
    const double b_rz = BlockReduce(s_reduce).Sum(local_rz);
    __syncthreads();
    if (threadIdx.x == 0 && b_rz != 0.0) {
      atomicAdd(&ctrl->init_rz, b_rz);
    }
  }
  if (threadIdx.x == 0) {
    if (b_bb != 0.0) atomicAdd(&ctrl->rhs_norm_sq, b_bb);
    if (b_rr != 0.0) atomicAdd(&ctrl->init_rr, b_rr);
  }
  grid.sync();

  if (ctrl->rhs_norm_sq <= 1.0e-30) {
    if (leader) {
      ctrl->final_rel_res = 0.0;
      ctrl->converged = 1;
    }
    return;
  }

  const double rhs_norm = sqrt(ctrl->rhs_norm_sq);
  const double abs_tol = fmax(tol * rhs_norm, 1.0e-12);
  double r_norm = sqrt(ctrl->init_rr);
  double rel_res = r_norm / rhs_norm;
  if (r_norm <= abs_tol) {
    if (leader) {
      ctrl->final_rel_res = rel_res;
      ctrl->converged = 1;
    }
    return;
  }

  double rz = 0.0;
  if constexpr (USE_MG) {
    rz = dev_visc_mg_precond_3axis_coop<cg::grid_group, BlockReduce>(grid,
                                                                     topo,
                                                                     mg1,
                                                                     mg2,
                                                                     mg3,
                                                                     actives,
                                                                     invd,
                                                                     rs,
                                                                     zs,
                                                                     &ctrl->init_rz,
                                                                     s_coarse_a,
                                                                     s_reduce,
                                                                     active_tiles,
                                                                     active_tile_slot,
                                                                     n_act,
                                                                     first,
                                                                     stride);
    for (int di = first; di < act_vox; di += stride) {
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
      const int v = (tid << 9) | (di & 511);
      ps[0][v] = zs[0][v];
      ps[1][v] = zs[1][v];
      ps[2][v] = zs[2][v];
    }
    grid.sync();
  }
  else {
    rz = ctrl->init_rz;
  }

  int iter = 0;
  bool converged = false;
  bool breakdown = false;

  while (iter < max_it) {
    if (!isfinite(rz) || rz <= 1.0e-30) {
      if (r_norm > abs_tol) {
        breakdown = true;
      }
      break;
    }
    const int cur = iter & 1;
    const int nxt = 1 - cur;
    if (leader) {
      ctrl->slot[cur][1] = 0.0;
      ctrl->slot[cur][2] = 0.0;
      ctrl->slot[nxt][0] = 0.0;
    }

    double local_pAp = 0.0;
    for (int di = first; di < act_vox; di += stride) {
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
      const int loc = di & 511;
      const int v = (tid << 9) | loc;
      for (int axis = 0; axis < 3; ++axis) {
        if (actives[axis][v] == 0u) {
          aps[axis][v] = 0.0f;
          continue;
        }
        float dummy = 0.0f;
        const float stress = eval_viscosity_row(topo,
                                                axis,
                                                tid,
                                                loc,
                                                vol_c,
                                                mu_c,
                                                mv_xy,
                                                mv_xz,
                                                mv_yz,
                                                ps[0],
                                                ps[1],
                                                ps[2],
                                                eff_dt_inv,
                                                dummy);
        const float apv = masses[axis][v] * ps[axis][v] + stress;
        aps[axis][v] = apv;
        local_pAp += double(ps[axis][v]) * double(apv);
      }
    }
    const double block_pAp = BlockReduce(s_reduce).Sum(local_pAp);
    __syncthreads();
    if (threadIdx.x == 0 && block_pAp != 0.0) {
      atomicAdd(&ctrl->slot[cur][0], block_pAp);
    }
    grid.sync();

    const double pAp = ctrl->slot[cur][0];
    if (!isfinite(pAp) || pAp <= 1.0e-30) {
      breakdown = true;
      break;
    }

    const float alpha = float(rz / pAp);
    double iter_rr = 0.0;
    double iter_rz = 0.0;
    for (int di = first; di < act_vox; di += stride) {
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
      const int v = (tid << 9) | (di & 511);
      for (int axis = 0; axis < 3; ++axis) {
        if (actives[axis][v] == 0u) {
          continue;
        }
        xs[axis][v] += alpha * ps[axis][v];
        const float ri = rs[axis][v] - alpha * aps[axis][v];
        rs[axis][v] = ri;
        iter_rr += double(ri) * double(ri);
        if constexpr (!USE_MG) {
          const float zi = invd[axis][v] * ri;
          zs[axis][v] = zi;
          iter_rz += double(ri) * double(zi);
        }
      }
    }
    const double blk_rr = BlockReduce(s_reduce).Sum(iter_rr);
    __syncthreads();
    if constexpr (!USE_MG) {
      const double blk_rz = BlockReduce(s_reduce).Sum(iter_rz);
      __syncthreads();
      if (threadIdx.x == 0 && blk_rz != 0.0) {
        atomicAdd(&ctrl->slot[cur][1], blk_rz);
      }
    }
    if (threadIdx.x == 0 && blk_rr != 0.0) {
      atomicAdd(&ctrl->slot[cur][2], blk_rr);
    }
    grid.sync();

    r_norm = sqrt(ctrl->slot[cur][2]);
    rel_res = r_norm / rhs_norm;
    iter++;
    if (r_norm <= abs_tol) {
      converged = true;
      break;
    }

    double rz_new = 0.0;
    if constexpr (USE_MG) {
      rz_new = dev_visc_mg_precond_3axis_coop<cg::grid_group, BlockReduce>(grid,
                                                                           topo,
                                                                           mg1,
                                                                           mg2,
                                                                           mg3,
                                                                           actives,
                                                                           invd,
                                                                           rs,
                                                                           zs,
                                                                           &ctrl->slot[cur][1],
                                                                           s_coarse_a,
                                                                           s_reduce,
                                                                           active_tiles,
                                                                           active_tile_slot,
                                                                           n_act,
                                                                           first,
                                                                           stride);
    }
    else {
      rz_new = ctrl->slot[cur][1];
    }
    if (!isfinite(rz_new) || rz_new <= 0.0) {
      breakdown = true;
      break;
    }

    const float beta = float(rz_new / rz);
    for (int di = first; di < act_vox; di += stride) {
      const int tid = (active_tiles != nullptr) ? active_tiles[di >> 9] : (di >> 9);
      const int v = (tid << 9) | (di & 511);
      for (int axis = 0; axis < 3; ++axis) {
        ps[axis][v] = zs[axis][v] + beta * ps[axis][v];
      }
    }
    rz = rz_new;
    grid.sync();
  }

  if (leader) {
    ctrl->iters = iter;
    ctrl->final_rel_res = rel_res;
    ctrl->converged = converged ? 1 : 0;
    ctrl->breakdown = breakdown ? 1 : 0;
  }
}

__global__ void k_accumulate_pressure_stats(const DevicePcgControl *ctrl,
                                            const int32_t *int_slots,
                                            const double *double_slots,
                                            const float *float_slots,
                                            const int stage,
                                            DeviceFrameStatsAccum *accum,
                                            const int32_t *run_gate = nullptr)
{
  if (run_gate != nullptr && *run_gate == 0) {
    return;
  }
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (stage == 0) {
    accum->fluid_cells = int_slots[0];
    accum->div_before_sum = double_slots[0];
    accum->div_before_max = float_slots[0];
  }
  else if (stage == 1) {
    accum->pressure_iterations += ctrl->iters;
    accum->pressure_rel_res = ctrl->final_rel_res;
    accum->pressure_converged = (accum->pressure_converged != 0 && ctrl->converged != 0) ? 1 : 0;
    accum->pressure_breakdown = (accum->pressure_breakdown != 0 || ctrl->breakdown != 0) ? 1 : 0;
  }
  else if (stage == 2) {
    accum->div_after_sum = double_slots[0];
    accum->div_after_max = float_slots[0];
  }
  else if (stage == 3) {
    accum->viscosity_iterations += ctrl->iters;
    accum->viscosity_rel_res = ctrl->final_rel_res;
    accum->viscosity_converged = (accum->viscosity_converged != 0 && ctrl->converged != 0) ? 1 : 0;
    accum->viscosity_breakdown = (accum->viscosity_breakdown != 0 || ctrl->breakdown != 0) ? 1 : 0;
  }
  else if (stage == 4) {
    accum->particles_killed_sink += int_slots[0];
    accum->particles_killed_domain += int_slots[1];
    accum->particles_culled += int_slots[2];
    accum->particles_seeded += int_slots[3];
    accum->narrow_band_cells = int_slots[4];
  }
  else if (stage == 5) {
    accum->collider_particles_projected += int_slots[0];
    accum->particles_killed_domain += int_slots[1];
    accum->particles_killed_sink += int_slots[2];
  }
  else if (stage == 6) {
    accum->droplet_count = int_slots[0];
    accum->particles_killed_droplet += int_slots[1];
  }
}

__global__ void k_pressure_prepare_wall_pass1(const int nt,
                                              const DevicePcgControl *ctrl,
                                              const int32_t *detached_count,
                                              const int32_t *active_tile_count_in,
                                              const int32_t *active_tiles_in,
                                              int32_t *prev_n_act_out,
                                              int32_t *active_tiles_prev_out,
                                              int32_t *run_wpass1_out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool trigger = (ctrl->converged != 0 && *detached_count > 0);
  const int n_act = *active_tile_count_in;
  if (i == 0) {
    *run_wpass1_out = trigger ? 1 : 0;
    *prev_n_act_out = trigger ? n_act : 0;
  }
  if (trigger && i < n_act && i < nt) {
    active_tiles_prev_out[i] = active_tiles_in[i];
  }
}

__global__ void k_init_frame_control(DeviceFrameControlBlock *ctrl,
                                     const int32_t init_pt_count,
                                     const int64_t init_next_id)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *ctrl = DeviceFrameControlBlock{};
    ctrl->pt_count = init_pt_count;
    ctrl->next_id = init_next_id;
  }
}

__global__ void k_reseed_prepare_emit(const int nvox,
                                      const int32_t *spawn_offsets,
                                      const int32_t *spawn_counts,
                                      DeviceFrameControlBlock *ctrl,
                                      const int cap_limit,
                                      const int allocated_cap)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const int32_t base = ctrl->pt_count;
  const int32_t total_spawn =
      (nvox > 0) ? (spawn_offsets[nvox - 1] + spawn_counts[nvox - 1]) : 0;
  ctrl->emit_base = base;
  ctrl->did_emit = (total_spawn > 0) ? 1 : 0;
  const int32_t raw_total = base + total_spawn;
  if (raw_total > allocated_cap && base < cap_limit) {
    ctrl->pt_overflow = 1;
    const int32_t want = min(cap_limit, raw_total);
    if (want > ctrl->needed_pt_cap) {
      ctrl->needed_pt_cap = want;
    }
  }
  const int32_t max_cap = min(cap_limit, allocated_cap);
  ctrl->pt_count = min(max_cap, raw_total);
}

__global__ void k_reseed_finalize_emit(DeviceFrameControlBlock *ctrl)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int32_t actual_spawn = ctrl->pt_count - ctrl->emit_base;
    if (actual_spawn > 0) {
      ctrl->next_id += int64_t(actual_spawn);
    }
  }
}

__global__ void k_check_cfl_substep(DeviceFrameControlBlock *ctrl,
                                    const float collider_max_speed,
                                    const float cfl_speed_limit,
                                    const float min_dt_speed_thresh,
                                    const bool has_st_clamp,
                                    const int used_substeps,
                                    const int max_sub,
                                    const bool update_frame_max_always = true,
                                    const float dev_cfl_dx = 0.0f)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (dev_cfl_dx > 0.0f && ctrl->substep_active == 0) {
    return;
  }
  const float s = fmaxf(ctrl->sub_max_speed, collider_max_speed);
  ctrl->end_max_speed = s;
  if (update_frame_max_always && s > ctrl->frame_max_speed) {
    ctrl->frame_max_speed = s;
  }
  if (s > 1.0e-5f && min_dt_speed_thresh > 0.0f && s > min_dt_speed_thresh) {
    ctrl->cfl_clamped = 1;
    if (collider_max_speed >= s * 0.99f && collider_max_speed > 0.0f) {
      ctrl->collider_cfl_clamped = 1;
    }
  }
  if (has_st_clamp) {
    ctrl->cfl_clamped = 1;
  }
  const float eff_limit =
      (dev_cfl_dx > 0.0f && ctrl->cur_dt_sub > 1.0e-7f) ? (dev_cfl_dx / ctrl->cur_dt_sub) : cfl_speed_limit;
  if (used_substeps < max_sub && eff_limit > 0.0f && s > eff_limit * 1.001f) {
    ctrl->cfl_overflow = 1;
    if (s > ctrl->frame_max_speed) {
      ctrl->frame_max_speed = s;
    }
    const int ratio_need = int(ceilf(float(used_substeps) * (s / fmaxf(eff_limit, 1.0e-6f))));
    const int est_need = min(max_sub, max(used_substeps + 1, ratio_need));
    if (est_need > ctrl->needed_substeps) {
      ctrl->needed_substeps = est_need;
    }
  }
}

__global__ void k_begin_adaptive_substep(DeviceFrameControlBlock *ctrl,
                                         const float collider_max_speed,
                                         const float cfl_dx,
                                         const float st_cap_dt,
                                         const bool has_st_cap,
                                         const float min_dt_sub,
                                         const float max_dt_sub,
                                         const float min_dt_speed_thresh,
                                         const bool has_st_clamp,
                                         const float total_dt,
                                         const int substep_idx,
                                         const int max_sub,
                                         const float fixed_dt_sub)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (fixed_dt_sub > 0.0f) {
    ctrl->cur_dt_sub = fixed_dt_sub;
    ctrl->t_accum += fixed_dt_sub;
    ctrl->cur_alpha_end = fclamp(ctrl->t_accum / fmaxf(total_dt, 1.0e-12f), 0.0f, 1.0f);
    ctrl->actual_substeps += 1;
    ctrl->substep_active = 1;
    return;
  }
  const float rem = fmaxf(0.0f, total_dt - ctrl->t_accum);
  if (rem <= 1.0e-7f * fmaxf(total_dt, 1.0f)) {
    ctrl->cur_dt_sub = 0.0f;
    ctrl->cur_alpha_end = 1.0f;
    ctrl->substep_active = 0;
    return;
  }
  const float s = fmaxf(ctrl->sub_max_speed, collider_max_speed);
  ctrl->end_max_speed = s;
  if (s > ctrl->frame_max_speed) {
    ctrl->frame_max_speed = s;
  }
  if (s > 1.0e-5f && min_dt_speed_thresh > 0.0f && s > min_dt_speed_thresh) {
    ctrl->cfl_clamped = 1;
    if (collider_max_speed >= s * 0.99f && collider_max_speed > 0.0f) {
      ctrl->collider_cfl_clamped = 1;
    }
  }
  if (has_st_clamp) {
    ctrl->cfl_clamped = 1;
  }

  float dt_est = max_dt_sub;
  if (s > 1.0e-5f) {
    dt_est = cfl_dx / s;
  }
  if (has_st_cap) {
    dt_est = fminf(dt_est, st_cap_dt);
  }
  dt_est = fclamp(dt_est, min_dt_sub, max_dt_sub);
  float dt_k = fminf(rem, dt_est);
  if ((rem - dt_k) <= 1.0e-6f * fmaxf(total_dt, 1.0f) || substep_idx >= max_sub - 1) {
    dt_k = rem;
  }
  ctrl->cur_dt_sub = dt_k;
  ctrl->t_accum += dt_k;
  ctrl->cur_alpha_end = fclamp(ctrl->t_accum / fmaxf(total_dt, 1.0e-12f), 0.0f, 1.0f);
  ctrl->actual_substeps += 1;
  ctrl->substep_active = 1;
}

__global__ void k_finalize_adaptive_frame(DeviceFrameControlBlock *ctrl,
                                          const float total_dt,
                                          const float min_dt_sub,
                                          const int used_substeps,
                                          const int max_sub)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const float rem = total_dt - ctrl->t_accum;
  if (rem > 1.0e-5f * fmaxf(total_dt, 1.0f) && used_substeps < max_sub) {
    ctrl->cfl_overflow = 1;
    const float last_dt = fmaxf(ctrl->cur_dt_sub, fmaxf(min_dt_sub, 1.0e-6f));
    const int extra = max(1, int(ceilf(rem / last_dt - 1.0e-5f)));
    const int want = min(max_sub, max(used_substeps + 1, used_substeps + extra));
    if (want > ctrl->needed_substeps) {
      ctrl->needed_substeps = want;
    }
  }
  else if (ctrl->actual_substeps > 0 && ctrl->actual_substeps < used_substeps) {
    ctrl->cfl_overflow = 1;
    ctrl->needed_substeps = ctrl->actual_substeps;
  }
}

__global__ void k_pack_scan_totals(const int32_t *spawn_offsets,
                                     const int32_t *spawn_counts,
                                     const int nvox,
                                     const int32_t *alive_offsets,
                                     const int32_t *alive_flags,
                                     const int pt_count,
                                     int32_t *out_pair)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_pair[0] = (nvox > 0) ? (spawn_offsets[nvox - 1] + spawn_counts[nvox - 1]) : 0;
    out_pair[1] = (pt_count > 0) ? (alive_offsets[pt_count - 1] + alive_flags[pt_count - 1]) : 0;
  }
}

__global__ void k_init_stats_accum(DeviceFrameStatsAccum *accum)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *accum = DeviceFrameStatsAccum{};
    accum->pressure_converged = 1;
    accum->viscosity_converged = 1;
  }
}

__global__ void k_unpack_sorted_tile_coords(const uint64_t *sorted_keys,
                                            const int num_tiles,
                                            int3 *tile_coords)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < num_tiles) {
    tile_coords[tid] = unpack_tile_key(sorted_keys[tid]);
  }
}

/** \} */

__global__ void k_pressure_wall_separation(const int num_tiles,
                                           const int32_t *active_tiles,
                                           const int32_t *active_tile_count,
                                           const uint8_t *is_dof,
                                           const uint8_t *touches_wall,
                                           float *p_scaled,
                                           const float neg_threshold,
                                           uint8_t *wall_detached,
                                           int32_t *detached_count,
                                           const float *d_dt_sub = nullptr,
                                           const float neg_thresh_coef = 0.0f)
{
  const int tid = (active_tiles != nullptr) ?
                      ((active_tile_count != nullptr && int(blockIdx.x) < *active_tile_count) ?
                           active_tiles[blockIdx.x] :
                           -1) :
                      int(blockIdx.x);
  if (tid < 0 || tid >= num_tiles) {
    return;
  }
  const float neg_thresh_eff = (d_dt_sub != nullptr) ? ((*d_dt_sub) * neg_thresh_coef) : neg_threshold;
  const int v = (tid << 9) | threadIdx.x;
  if (is_dof[v] != 0u && touches_wall[v] != 0u && wall_detached[v] == 0u &&
      p_scaled[v] < -neg_thresh_eff)
  {
    wall_detached[v] = 1u;
    p_scaled[v] = 0.0f;
    atomicAdd(detached_count, 1);
  }
}

__global__ void k_pressure_project_velocity(const DeviceGridTopo topo,
                                            const float *phi_proj,
                                            const uint8_t *is_dof,
                                            const float *phi_pressuresurface,
                                            const float *boundary_pressure,
                                            const float *surface_pressure,
                                            const float *open_u,
                                            const float *open_v,
                                            const float *open_w,
                                            const float *solid_u,
                                            const float *solid_v,
                                            const float *solid_w,
                                            const float *density_cell,
                                            const float default_density,
                                            const bool varying_density,
                                            const float p_scale,
                                            const float inv_p_scale,
                                            const float *p_scaled,
                                            const bool write_to_visc,
                                            float *pressure_out,
                                            float *visc_pressure,
                                            float *vel_u,
                                            float *vel_v,
                                            float *vel_w,
                                            uint8_t *valid_u,
                                            uint8_t *valid_v,
                                            uint8_t *valid_w,
                                            const float *d_dt_sub = nullptr,
                                            const float p_scale_coef = 0.0f,
                                            const float inv_p_scale_coef = 0.0f,
                                            const float *phi_solid = nullptr,
                                            const uint8_t *wall_detached = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : 1.0f;
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    return;
  }
  const float p_scale_eff = (d_dt_sub != nullptr) ? (dt_eff * p_scale_coef) : p_scale;
  const float inv_p_scale_eff =
      (d_dt_sub != nullptr) ? (inv_p_scale_coef / fmaxf(dt_eff, 1.0e-12f)) : inv_p_scale;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);

  /* Recover physical pressure p = (rho0 * dx / dt_sub) * p_scaled. */
  auto read_p_scaled = [&](const int cell_idx) -> float {
    const float val = p_scaled[cell_idx];
    return isfinite(val) ? fclamp(val, -250.0f, 250.0f) : 0.0f;
  };
  const float p_phys = (is_dof[v] != 0u) ? (read_p_scaled(v) * inv_p_scale_eff) : 0.0f;
  if (write_to_visc) {
    visc_pressure[v] = p_phys;
  }
  else {
    pressure_out[v] = p_phys + ((visc_pressure != nullptr) ? visc_pressure[v] : 0.0f);
    if (visc_pressure != nullptr) {
      visc_pressure[v] = 0.0f;
    }
  }

  const float rho0 = fmaxf(default_density, 1.0e-3f);
  const float *opens[3] = {open_u, open_v, open_w};
  const float *solids[3] = {solid_u, solid_v, solid_w};
  float *vels[3] = {vel_u, vel_v, vel_w};
  uint8_t *valids[3] = {valid_u, valid_v, valid_w};

  for (int axis = 0; axis < 3; ++axis) {
    const float beta = opens[axis][v];
    if (beta <= 0.0f) {
      vels[axis][v] = topo.is_closed_domain_face(axis, gi, gj, gk) ? 0.0f : solids[axis][v];
      if (valids[axis] != nullptr) {
        valids[axis][v] = 0u;
      }
      continue;
    }
    const int c_minus = topo.lower_cell_across_face(axis, tid, local);
    const int c_plus = v;

    const float phi_m = (c_minus >= 0) ? phi_proj[c_minus] : topo.sdf_background;
    const float phi_p = phi_proj[c_plus];
    const bool fluid_m = (c_minus >= 0 && is_dof[c_minus] != 0u);
    const bool fluid_p = (is_dof[c_plus] != 0u);
    if (!fluid_m && !fluid_p) {
      if (valids[axis] != nullptr) {
        valids[axis][v] = 0u;
      }
      continue;
    }

    const float rho_m = (varying_density && c_minus >= 0) ? fmaxf(density_cell[c_minus], 1.0e-3f) :
                                                            rho0;
    const float rho_p = varying_density ? fmaxf(density_cell[c_plus], 1.0e-3f) : rho0;
    const float eta = fclamp(rho0 / (0.5f * (rho_m + rho_p)), 0.01f, 100.0f);

    if (fluid_m && fluid_p) {
      vels[axis][v] -= eta * (read_p_scaled(c_plus) - read_p_scaled(c_minus));
    }
    else if (fluid_m) {
      if (phi_solid != nullptr && phi_solid[c_plus] <= 0.0f &&
          !(phi_pressuresurface != nullptr && phi_pressuresurface[c_plus] < 0.0f) &&
          (wall_detached == nullptr || wall_detached[c_plus] == 0u))
      {
        vels[axis][v] = solids[axis][v];
        if (valids[axis] != nullptr) {
          valids[axis][v] = 0u;
        }
        continue;
      }
      /* Minus is fluid, Plus is Dirichlet (`theta = 1` for pressure BCs, GFM `theta` for air). */
      float theta = 1.0f;
      float p_bc = 0.0f;
      if (phi_pressuresurface != nullptr && phi_pressuresurface[c_plus] < 0.0f &&
          boundary_pressure != nullptr)
      {
        theta = 1.0f;
        p_bc = boundary_pressure[c_plus];
      }
      else {
        const float denom = fabsf(phi_m) + fabsf(phi_p);
        theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_m) / denom) : 1.0f, 0.20f, 1.0f);
        if (surface_pressure != nullptr) {
          p_bc = (1.0f - theta) * surface_pressure[c_minus] + theta * surface_pressure[c_plus];
        }
      }
      vels[axis][v] -= (eta / theta) * (p_scale_eff * p_bc - read_p_scaled(c_minus));
    }
    else {
      if (c_minus >= 0 && phi_solid != nullptr && phi_solid[c_minus] <= 0.0f &&
          !(phi_pressuresurface != nullptr && phi_pressuresurface[c_minus] < 0.0f) &&
          (wall_detached == nullptr || wall_detached[c_minus] == 0u))
      {
        vels[axis][v] = solids[axis][v];
        if (valids[axis] != nullptr) {
          valids[axis][v] = 0u;
        }
        continue;
      }
      /* Plus is fluid, Minus is Dirichlet (`theta = 1` for pressure BCs, GFM `theta` for air). */
      float theta = 1.0f;
      float p_bc = 0.0f;
      if (c_minus >= 0 && phi_pressuresurface != nullptr && phi_pressuresurface[c_minus] < 0.0f &&
          boundary_pressure != nullptr)
      {
        theta = 1.0f;
        p_bc = boundary_pressure[c_minus];
      }
      else {
        const float denom = fabsf(phi_p) + fabsf(phi_m);
        theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_p) / denom) : 1.0f, 0.20f, 1.0f);
        if (surface_pressure != nullptr) {
          const float psm = (c_minus >= 0) ? surface_pressure[c_minus] : surface_pressure[c_plus];
          p_bc = (1.0f - theta) * surface_pressure[c_plus] + theta * psm;
        }
      }
      vels[axis][v] -= (eta / theta) * (read_p_scaled(c_plus) - p_scale_eff * p_bc);
    }
    if (valids[axis] != nullptr) {
      valids[axis][v] = 1u;
    }
  }
}

__global__ void k_pressure_measure_post_div(const DeviceGridTopo topo,
                                            const uint8_t *is_dof,
                                            const float *open_u,
                                            const float *open_v,
                                            const float *open_w,
                                            const float *vel_u,
                                            const float *vel_v,
                                            const float *vel_w,
                                            const float *solid_u,
                                            const float *solid_v,
                                            const float *solid_w,
                                            double *div_sum_out,
                                            float *div_max_out)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (is_dof[v] == 0u) {
    return;
  }
  const int ux_p = topo.upper_face(0, tid, local);
  const int vy_p = topo.upper_face(1, tid, local);
  const int wz_p = topo.upper_face(2, tid, local);

  const float b_mx = open_u[v];
  const float b_px = (ux_p >= 0) ? open_u[ux_p] : 0.0f;
  const float b_my = open_v[v];
  const float b_py = (vy_p >= 0) ? open_v[vy_p] : 0.0f;
  const float b_mz = open_w[v];
  const float b_pz = (wz_p >= 0) ? open_w[wz_p] : 0.0f;

  float flux = 0.0f;
  flux -= b_mx * vel_u[v] + (1.0f - b_mx) * solid_u[v];
  flux += b_px * ((ux_p >= 0) ? vel_u[ux_p] : 0.0f) +
          (1.0f - b_px) * ((ux_p >= 0) ? solid_u[ux_p] : 0.0f);
  flux -= b_my * vel_v[v] + (1.0f - b_my) * solid_v[v];
  flux += b_py * ((vy_p >= 0) ? vel_v[vy_p] : 0.0f) +
          (1.0f - b_py) * ((vy_p >= 0) ? solid_v[vy_p] : 0.0f);
  flux -= b_mz * vel_w[v] + (1.0f - b_mz) * solid_w[v];
  flux += b_pz * ((wz_p >= 0) ? vel_w[wz_p] : 0.0f) +
          (1.0f - b_pz) * ((wz_p >= 0) ? solid_w[wz_p] : 0.0f);

  const float abs_div = fabsf(flux * topo.inv_dx);
  atomicAdd(div_sum_out, double(abs_div));
  atomicMaxFloat(div_max_out, abs_div);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Wavefront MAC Velocity Extrapolation (Stage 03f)
 * \{ */

__global__ void k_init_apic_delta(const int total_voxels,
                                  const float *vel_u,
                                  const float *vel_v,
                                  const float *vel_w,
                                  const float *old_u,
                                  const float *old_v,
                                  const float *old_w,
                                  const uint8_t *valid_u,
                                  const uint8_t *valid_v,
                                  const uint8_t *valid_w,
                                  float *dlt_u,
                                  float *dlt_v,
                                  float *dlt_w,
                                  uint8_t *valid_init_u,
                                  uint8_t *valid_init_v,
                                  uint8_t *valid_init_w)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  valid_init_u[v] = valid_u[v];
  valid_init_v[v] = valid_v[v];
  valid_init_w[v] = valid_w[v];
  dlt_u[v] = (valid_u[v] != 0u) ? (vel_u[v] - old_u[v]) : 0.0f;
  dlt_v[v] = (valid_v[v] != 0u) ? (vel_v[v] - old_v[v]) : 0.0f;
  dlt_w[v] = (valid_w[v] != 0u) ? (vel_w[v] - old_w[v]) : 0.0f;
}

__global__ void k_apply_apic_delta_extrap(const DeviceGridTopo topo,
                                          const uint8_t *valid_init_u,
                                          const uint8_t *valid_init_v,
                                          const uint8_t *valid_init_w,
                                          const uint8_t *valid_final_u,
                                          const uint8_t *valid_final_v,
                                          const uint8_t *valid_final_w,
                                          const float *w_u,
                                          const float *w_v,
                                          const float *w_w,
                                          const float *open_u,
                                          const float *open_v,
                                          const float *open_w,
                                          const float *phi_pressuresurface,
                                          const float *old_u,
                                          const float *old_v,
                                          const float *old_w,
                                          const float *dlt_u,
                                          const float *dlt_v,
                                          const float *dlt_w,
                                          float *vel_u,
                                          float *vel_v,
                                          float *vel_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const uint8_t *vinits[3] = {valid_init_u, valid_init_v, valid_init_w};
  const uint8_t *vfinals[3] = {valid_final_u, valid_final_v, valid_final_w};
  const float *ws[3] = {w_u, w_v, w_w};
  const float *opens[3] = {open_u, open_v, open_w};
  const float *olds[3] = {old_u, old_v, old_w};
  const float *dlts[3] = {dlt_u, dlt_v, dlt_w};
  float *vels[3] = {vel_u, vel_v, vel_w};

  for (int axis = 0; axis < 3; ++axis) {
    if (vinits[axis][v] != 0u || vfinals[axis][v] == 0u) {
      continue;
    }
    if (ws[axis][v] <= 1.0e-7f || opens[axis][v] <= 0.0f) {
      continue;
    }
    if (phi_pressuresurface != nullptr) {
      const int nbr = topo.lower_cell_across_face(axis, tid, local);
      const float pp0 = phi_pressuresurface[v];
      const float pp1 = (nbr >= 0) ? phi_pressuresurface[nbr] : pp0;
      if (fminf(pp0, pp1) < 0.0f) {
        continue;
      }
    }
    vels[axis][v] = olds[axis][v] + dlts[axis][v];
  }
}

__global__ void k_extrapolate_mac_layer(const DeviceGridTopo topo,
                                        const float *phi_solid,
                                        const float *src_u,
                                        const float *src_v,
                                        const float *src_w,
                                        const float *src_dlt_u,
                                        const float *src_dlt_v,
                                        const float *src_dlt_w,
                                        const uint8_t *valid_in_u,
                                        const uint8_t *valid_in_v,
                                        const uint8_t *valid_in_w,
                                        float *dst_u,
                                        float *dst_v,
                                        float *dst_w,
                                        float *dst_dlt_u,
                                        float *dst_dlt_v,
                                        float *dst_dlt_w,
                                        uint8_t *valid_out_u,
                                        uint8_t *valid_out_v,
                                        uint8_t *valid_out_w,
                                        const bool into_solids_only)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const int lx = local & 7;
  const int ly = (local >> 3) & 7;
  const int lz = (local >> 6) & 7;

  __shared__ int32_t s_nbrs[NBR_COUNT];
  __shared__ uint8_t s_vmask[10][10][10];

  if (local < NBR_COUNT) {
    s_nbrs[local] = topo.tile_neighbors[tid * NBR_COUNT + local];
  }
  __syncthreads();

  const int sx = lx + 1;
  const int sy = ly + 1;
  const int sz = lz + 1;
  const uint8_t m0 = (valid_in_u[v] != 0u ? 1u : 0u) | (valid_in_v[v] != 0u ? 2u : 0u) |
                     (valid_in_w[v] != 0u ? 4u : 0u);
  s_vmask[sz][sy][sx] = m0;
  uint8_t local_valid = m0;

  auto load_halo_vmask = [&](const int dtx, const int dty, const int dtz, const int hx, const int hy, const int hz, const int s_x, const int s_y, const int s_z) {
    const int ntid = s_nbrs[nbr27_index(dtx, dty, dtz)];
    uint8_t hm = 0u;
    if (ntid >= 0) {
      const int nv = (ntid << 9) | hx | (hy << 3) | (hz << 6);
      hm = (valid_in_u[nv] != 0u ? 1u : 0u) | (valid_in_v[nv] != 0u ? 2u : 0u) |
           (valid_in_w[nv] != 0u ? 4u : 0u);
      local_valid |= hm;
    }
    s_vmask[s_z][s_y][s_x] = hm;
  };
  if (lx == 0) load_halo_vmask(-1, 0, 0, 7, ly, lz, 0, sy, sz);
  if (lx == 7) load_halo_vmask(1, 0, 0, 0, ly, lz, 9, sy, sz);
  if (ly == 0) load_halo_vmask(0, -1, 0, lx, 7, lz, sx, 0, sz);
  if (ly == 7) load_halo_vmask(0, 1, 0, lx, 0, lz, sx, 9, sz);
  if (lz == 0) load_halo_vmask(0, 0, -1, lx, ly, 7, sx, sy, 0);
  if (lz == 7) load_halo_vmask(0, 0, 1, lx, ly, 0, sx, sy, 9);
  const int tile_has_valid = __syncthreads_or(local_valid != 0u);
  const int tile_has_invalid = __syncthreads_or(m0 != 7u);

  const float *srcs[3] = {src_u, src_v, src_w};
  const float *sdlt[3] = {src_dlt_u, src_dlt_v, src_dlt_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  float *ddlt[3] = {dst_dlt_u, dst_dlt_v, dst_dlt_w};
  uint8_t *vouts[3] = {valid_out_u, valid_out_v, valid_out_w};
  const bool do_delta = (src_dlt_u != nullptr && dst_dlt_u != nullptr);

  if (tile_has_valid == 0 || tile_has_invalid == 0) {
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      dsts[axis][v] = srcs[axis][v];
      if (do_delta) {
        ddlt[axis][v] = sdlt[axis][v];
      }
      vouts[axis][v] = uint8_t((m0 >> axis) & 1u);
    }
    return;
  }

  const int nvs[6] = {
      (lx > 0) ? (v - 1) : ((s_nbrs[nbr27_index(-1, 0, 0)] >= 0) ? ((s_nbrs[nbr27_index(-1, 0, 0)] << 9) | 7 | (ly << 3) | (lz << 6)) : -1),
      (lx < 7) ? (v + 1) : ((s_nbrs[nbr27_index(1, 0, 0)] >= 0) ? ((s_nbrs[nbr27_index(1, 0, 0)] << 9) | 0 | (ly << 3) | (lz << 6)) : -1),
      (ly > 0) ? (v - 8) : ((s_nbrs[nbr27_index(0, -1, 0)] >= 0) ? ((s_nbrs[nbr27_index(0, -1, 0)] << 9) | lx | (7 << 3) | (lz << 6)) : -1),
      (ly < 7) ? (v + 8) : ((s_nbrs[nbr27_index(0, 1, 0)] >= 0) ? ((s_nbrs[nbr27_index(0, 1, 0)] << 9) | lx | (0 << 3) | (lz << 6)) : -1),
      (lz > 0) ? (v - 64) : ((s_nbrs[nbr27_index(0, 0, -1)] >= 0) ? ((s_nbrs[nbr27_index(0, 0, -1)] << 9) | lx | (ly << 3) | (7 << 6)) : -1),
      (lz < 7) ? (v + 64) : ((s_nbrs[nbr27_index(0, 0, 1)] >= 0) ? ((s_nbrs[nbr27_index(0, 0, 1)] << 9) | lx | (ly << 3) | (0 << 6)) : -1),
  };
  const uint8_t nbr_masks[6] = {
      s_vmask[sz][sy][sx - 1],
      s_vmask[sz][sy][sx + 1],
      s_vmask[sz][sy - 1][sx],
      s_vmask[sz][sy + 1][sx],
      s_vmask[sz - 1][sy][sx],
      s_vmask[sz + 1][sy][sx],
  };

#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    const uint8_t bit = uint8_t(1u << axis);
    if ((m0 & bit) != 0u) {
      dsts[axis][v] = srcs[axis][v];
      if (do_delta) {
        ddlt[axis][v] = sdlt[axis][v];
      }
      vouts[axis][v] = 1u;
      continue;
    }
    if (into_solids_only && phi_solid != nullptr) {
      const int nbr_c = (axis == 0) ? nvs[0] : ((axis == 1) ? nvs[2] : nvs[4]);
      const float ps0 = phi_solid[v];
      const float ps1 = (nbr_c >= 0) ? phi_solid[nbr_c] : ps0;
      if (fminf(ps0, ps1) >= 0.0f) {
        dsts[axis][v] = srcs[axis][v];
        if (do_delta) {
          ddlt[axis][v] = sdlt[axis][v];
        }
        vouts[axis][v] = 0u;
        continue;
      }
    }
    float sum = 0.0f;
    float dsum = 0.0f;
    int cnt = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d) {
      if ((nbr_masks[d] & bit) != 0u) {
        const int nv = nvs[d];
        sum += srcs[axis][nv];
        if (do_delta) {
          dsum += sdlt[axis][nv];
        }
        cnt++;
      }
    }
    if (cnt > 0) {
      const float inv_c = 1.0f / float(cnt);
      dsts[axis][v] = sum * inv_c;
      if (do_delta) {
        ddlt[axis][v] = dsum * inv_c;
      }
      vouts[axis][v] = 1u;
    }
    else {
      dsts[axis][v] = srcs[axis][v];
      if (do_delta) {
        ddlt[axis][v] = sdlt[axis][v];
      }
      vouts[axis][v] = 0u;
    }
  }
}

/** Single-launch cooperative wavefront MAC extrapolation (writes ONLY active border faces). */
template<bool DO_DELTA>
__launch_bounds__(256, 3) __global__ void k_extrapolate_mac_coop(const DeviceGridTopo topo,
                                                                 const float *phi_solid,
                                                                 const float *old_u,
                                                                 const float *old_v,
                                                                 const float *old_w,
                                                                 const float *w_u,
                                                                 const float *w_v,
                                                                 const float *w_w,
                                                                 const float *open_u,
                                                                 const float *open_v,
                                                                 const float *open_w,
                                                                 const float *phi_pressuresurface,
                                                                 float *vel_u,
                                                                 float *vel_v,
                                                                 float *vel_w,
                                                                 float *temp_u,
                                                                 float *temp_v,
                                                                 float *temp_w,
                                                                 float *dlt_u,
                                                                 float *dlt_v,
                                                                 float *dlt_w,
                                                                 float *dlt_alt_u,
                                                                 float *dlt_alt_v,
                                                                 float *dlt_alt_w,
                                                                 uint8_t *valid_u,
                                                                 uint8_t *valid_v,
                                                                 uint8_t *valid_w,
                                                                 uint8_t *change_mask_buf,
                                                                 uint8_t *tile_dirty,
                                                                 uint8_t *valid_init_u,
                                                                 uint8_t *valid_init_v,
                                                                 uint8_t *valid_init_w,
                                                                 const int solid_passes,
                                                                 const int fluid_layers)
{
  namespace cg = cooperative_groups;
  const cg::grid_group grid = cg::this_grid();
  const int nt = topo.num_tiles;
  const int nvox = nt << 9;
  const int t = threadIdx.x;
  const int first = blockIdx.x * blockDim.x + t;
  const int stride = blockDim.x * gridDim.x;

  if constexpr (DO_DELTA) {
    for (int v = first; v < nvox; v += stride) {
      const uint8_t vu = valid_u[v];
      const uint8_t vv = valid_v[v];
      const uint8_t vw = valid_w[v];
      valid_init_u[v] = vu;
      valid_init_v[v] = vv;
      valid_init_w[v] = vw;
      dlt_u[v] = (vu != 0u) ? (vel_u[v] - old_u[v]) : 0.0f;
      dlt_v[v] = (vv != 0u) ? (vel_v[v] - old_v[v]) : 0.0f;
      dlt_w[v] = (vw != 0u) ? (vel_w[v] - old_w[v]) : 0.0f;
    }
    grid.sync();
  }
  else {
    (void)nvox;
    (void)first;
    (void)stride;
  }

  __shared__ int32_t s_f6[6];
  __shared__ uint8_t s_vmask[10][10][10];

  const float *vels[3] = {vel_u, vel_v, vel_w};
  float *v_wrs[3] = {vel_u, vel_v, vel_w};
  float *temps[3] = {temp_u, temp_v, temp_w};
  const float *dlts[3] = {dlt_u, dlt_v, dlt_w};
  float *dlt_wrs[3] = {dlt_u, dlt_v, dlt_w};
  float *dlt_alts[3] = {dlt_alt_u, dlt_alt_v, dlt_alt_w};
  uint8_t *valids[3] = {valid_u, valid_v, valid_w};
  if constexpr (!DO_DELTA) {
    (void)dlts;
    (void)dlt_wrs;
    (void)dlt_alts;
  }

  const int total_passes = solid_passes + fluid_layers;
  for (int pass = 0; pass < total_passes; ++pass) {
    const bool solids_only = (pass < solid_passes);

    for (int tid = blockIdx.x; tid < nt; tid += gridDim.x) {
      dev_load_face_nbrs(topo, tid, nullptr, s_f6);
      __syncthreads();

      const int nxm_t = s_f6[0];
      const int nxp_t = s_f6[1];
      const int nym_t = s_f6[2];
      const int nyp_t = s_f6[3];
      const int nzm_t = s_f6[4];
      const int nzp_t = s_f6[5];

      uint8_t m0_arr[2];
      uint8_t local_valid = 0u;
      bool local_invalid = false;

#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int loc = t + (k << 8);
        const int v = (tid << 9) | loc;
        const int lx = loc & 7;
        const int ly = (loc >> 3) & 7;
        const int lz = loc >> 6;
        const int sx = lx + 1;
        const int sy = ly + 1;
        const int sz = lz + 1;
        const uint8_t m0 = (valid_u[v] != 0u ? 1u : 0u) | (valid_v[v] != 0u ? 2u : 0u) |
                           (valid_w[v] != 0u ? 4u : 0u);
        m0_arr[k] = m0;
        s_vmask[sz][sy][sx] = m0;
        local_valid |= m0;
        if (m0 != 7u) {
          local_invalid = true;
        }
        auto load_h = [&](const int ntid, const int hx, const int hy, const int hz, const int h_x, const int h_y, const int h_z) {
          uint8_t hm = 0u;
          if (ntid >= 0) {
            const int nv = (ntid << 9) | hx | (hy << 3) | (hz << 6);
            hm = (valid_u[nv] != 0u ? 1u : 0u) | (valid_v[nv] != 0u ? 2u : 0u) |
                 (valid_w[nv] != 0u ? 4u : 0u);
            local_valid |= hm;
          }
          s_vmask[h_z][h_y][h_x] = hm;
        };
        if (lx == 0) load_h(nxm_t, 7, ly, lz, 0, sy, sz);
        if (lx == 7) load_h(nxp_t, 0, ly, lz, 9, sy, sz);
        if (ly == 0) load_h(nym_t, lx, 7, lz, sx, 0, sz);
        if (ly == 7) load_h(nyp_t, lx, 0, lz, sx, 9, sz);
        if (lz == 0) load_h(nzm_t, lx, ly, 7, sx, sy, 0);
        if (lz == 7) load_h(nzp_t, lx, ly, 0, sx, sy, 9);
      }

      const int tile_has_valid = __syncthreads_or(local_valid != 0u);
      const int tile_has_invalid = __syncthreads_or(local_invalid ? 1 : 0);
      if (tile_has_valid == 0 || tile_has_invalid == 0) {
        if (t == 0) {
          tile_dirty[tid] = 0u;
        }
        __syncthreads();
        continue;
      }

      uint8_t local_changed = 0u;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int loc = t + (k << 8);
        const int v = (tid << 9) | loc;
        const int lx = loc & 7;
        const int ly = (loc >> 3) & 7;
        const int lz = loc >> 6;
        const int sx = lx + 1;
        const int sy = ly + 1;
        const int sz = lz + 1;
        const uint8_t m0 = m0_arr[k];
        uint8_t cm = 0u;
        if (m0 != 7u) {
          const int nvs[6] = {
              (lx > 0) ? (v - 1) : ((nxm_t >= 0) ? ((nxm_t << 9) | 7 | (ly << 3) | (lz << 6)) : -1),
              (lx < 7) ? (v + 1) : ((nxp_t >= 0) ? ((nxp_t << 9) | 0 | (ly << 3) | (lz << 6)) : -1),
              (ly > 0) ? (v - 8) : ((nym_t >= 0) ? ((nym_t << 9) | lx | (7 << 3) | (lz << 6)) : -1),
              (ly < 7) ? (v + 8) : ((nyp_t >= 0) ? ((nyp_t << 9) | lx | (0 << 3) | (lz << 6)) : -1),
              (lz > 0) ? (v - 64) : ((nzm_t >= 0) ? ((nzm_t << 9) | lx | (ly << 3) | (7 << 6)) : -1),
              (lz < 7) ? (v + 64) : ((nzp_t >= 0) ? ((nzp_t << 9) | lx | (ly << 3) | (0 << 6)) : -1),
          };
          const uint8_t nmasks[6] = {
              s_vmask[sz][sy][sx - 1],
              s_vmask[sz][sy][sx + 1],
              s_vmask[sz][sy - 1][sx],
              s_vmask[sz][sy + 1][sx],
              s_vmask[sz - 1][sy][sx],
              s_vmask[sz + 1][sy][sx],
          };
#pragma unroll
          for (int axis = 0; axis < 3; ++axis) {
            const uint8_t bit = uint8_t(1u << axis);
            if ((m0 & bit) != 0u) {
              continue;
            }
            if (solids_only && phi_solid != nullptr) {
              const int nbr_c = (axis == 0) ? nvs[0] : ((axis == 1) ? nvs[2] : nvs[4]);
              const float ps0 = phi_solid[v];
              const float ps1 = (nbr_c >= 0) ? phi_solid[nbr_c] : ps0;
              if (fminf(ps0, ps1) >= 0.0f) {
                continue;
              }
            }
            float sum = 0.0f;
            float dsum = 0.0f;
            if constexpr (!DO_DELTA) {
              (void)dsum;
            }
            int cnt = 0;
#pragma unroll
            for (int d = 0; d < 6; ++d) {
              if ((nmasks[d] & bit) != 0u) {
                const int nv = nvs[d];
                sum += vels[axis][nv];
                if constexpr (DO_DELTA) {
                  dsum += dlts[axis][nv];
                }
                cnt++;
              }
            }
            if (cnt > 0) {
              const float inv_c = 1.0f / float(cnt);
              temps[axis][v] = sum * inv_c;
              if constexpr (DO_DELTA) {
                dlt_alts[axis][v] = dsum * inv_c;
              }
              cm |= bit;
            }
          }
        }
        change_mask_buf[v] = cm;
        local_changed |= cm;
      }
      const int any_ch = __syncthreads_or(local_changed != 0u);
      if (t == 0) {
        tile_dirty[tid] = (any_ch != 0) ? 1u : 0u;
      }
      __syncthreads();
    }
    grid.sync();

    for (int tid = blockIdx.x; tid < nt; tid += gridDim.x) {
      if (tile_dirty[tid] == 0u) {
        continue;
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int v = (tid << 9) | t | (k << 8);
        const uint8_t cm = change_mask_buf[v];
        if (cm & 1u) {
          v_wrs[0][v] = temps[0][v];
          if constexpr (DO_DELTA) dlt_wrs[0][v] = dlt_alts[0][v];
          valids[0][v] = 1u;
        }
        if (cm & 2u) {
          v_wrs[1][v] = temps[1][v];
          if constexpr (DO_DELTA) dlt_wrs[1][v] = dlt_alts[1][v];
          valids[1][v] = 1u;
        }
        if (cm & 4u) {
          v_wrs[2][v] = temps[2][v];
          if constexpr (DO_DELTA) dlt_wrs[2][v] = dlt_alts[2][v];
          valids[2][v] = 1u;
        }
      }
    }
    if (pass + 1 < total_passes || DO_DELTA) {
      grid.sync();
    }
  }

  if constexpr (DO_DELTA) {
    const uint8_t *vinits[3] = {valid_init_u, valid_init_v, valid_init_w};
    const float *ws[3] = {w_u, w_v, w_w};
    const float *opens[3] = {open_u, open_v, open_w};
    const float *olds[3] = {old_u, old_v, old_w};
    for (int v = first; v < nvox; v += stride) {
      const int tid = v >> 9;
      const int local = v & 511;
      for (int axis = 0; axis < 3; ++axis) {
        if (vinits[axis][v] != 0u || valids[axis][v] == 0u) {
          continue;
        }
        if (ws[axis][v] <= 1.0e-7f || opens[axis][v] <= 0.0f) {
          continue;
        }
        if (phi_pressuresurface != nullptr) {
          const int nbr = topo.lower_cell_across_face(axis, tid, local);
          const float pp0 = phi_pressuresurface[v];
          const float pp1 = (nbr >= 0) ? phi_pressuresurface[nbr] : pp0;
          if (fminf(pp0, pp1) < 0.0f) {
            continue;
          }
        }
        v_wrs[axis][v] = olds[axis][v] + dlt_wrs[axis][v];
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Single-Pass Dynamic Reseeding, Culling & Sourcing (Stage 04a)
 * \{ */

__global__ void k_reseed_mark_sinks_and_nb_cull(const DeviceGridTopo topo,
                                                DeviceParticlesView pt,
                                                const float *phi_surface,
                                                const float *phi_sink,
                                                const float *phi_domain,
                                                const bool enable_nb,
                                                const float nb_width,
                                                const bool kill_outside_domain,
                                                int32_t *killed_sink_out,
                                                int32_t *killed_domain_out,
                                                int32_t *culled_out,
                                                int32_t *has_dead_out = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = pt.active_count();
  if (p >= n || pt.alive[p] == 0u) {
    return;
  }
  const float3 xp = pt.pos[p];
  if (phi_sink != nullptr) {
    if (topo.sample_cell_scalar(phi_sink, xp, topo.sdf_background) < 0.0f) {
      pt.alive[p] = 0u;
      if (has_dead_out != nullptr) *has_dead_out = 1;
      atomicAdd(killed_sink_out, 1);
      return;
    }
  }
  if (kill_outside_domain) {
    if (topo.domain_sdf_at_world(phi_domain, xp) > 0.0f) {
      pt.alive[p] = 0u;
      if (has_dead_out != nullptr) *has_dead_out = 1;
      atomicAdd(killed_domain_out, 1);
      return;
    }
  }
  if (enable_nb && phi_surface != nullptr) {
    const float pf = topo.sample_cell_scalar(phi_surface, xp, topo.sdf_background);
    if (pf < -(nb_width + 0.5f) * topo.dx) {
      pt.alive[p] = 0u;
      if (has_dead_out != nullptr) *has_dead_out = 1;
      atomicAdd(culled_out, 1);
      return;
    }
  }
}

__global__ void k_reseed_cell_cull_and_count(const DeviceGridTopo topo,
                                             DeviceParticlesView pt,
                                             const int32_t *sorted_indices,
                                             const int32_t *cell_start,
                                             const int32_t *cell_end,
                                             const float *phi_surface,
                                             const float *phi_particles,
                                             const float *phi_solid,
                                             const float *phi_domain,
                                             const float *phi_source,
                                             const float *phi_sink,
                                             const float *phi_velsurface,
                                             const float *phi_guidingsurface,
                                             const float *phi_pressuresurface,
                                             const uint8_t *is_dof,
                                             const float *pressure,
                                             const float *boundary_pressure,
                                             const bool enable_reseeding,
                                             const bool enable_nb,
                                             const float nb_width,
                                             const int target_ppc,
                                             const int min_ppc,
                                             const int max_ppc,
                                             const float surface_oversampling,
                                             const float oversampling_band,
                                             const uint32_t step_seed,
                                             int32_t *spawn_counts,
                                             uint8_t *spawn_is_source,
                                             int32_t *culled_out,
                                             int32_t *nb_cell_count_out,
                                             int32_t *has_dead_out = nullptr)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const float ps = (phi_solid != nullptr) ? phi_solid[v] : topo.sdf_background;
  const float pd = topo.domain_sdf_at_cell(phi_domain, tid, local);
  const float psink = (phi_sink != nullptr) ? phi_sink[v] : topo.sdf_background;
  const float psrc = (phi_source != nullptr) ? phi_source[v] : topo.sdf_background;
  const float pf = phi_surface[v];

  const bool in_nb_deep = enable_nb && (pf < -nb_width * topo.dx);
  const bool in_nb_shell = enable_nb && (pf < 0.0f) && !in_nb_deep;
  if (in_nb_shell && nb_cell_count_out != nullptr) {
    atomicAdd(nb_cell_count_out, 1);
  }

  const bool valid_cell = (ps > 0.02f * topo.dx) && (pd <= 0.0f) && (psink >= 0.0f);
  const bool is_source = valid_cell && (psrc < 0.0f);
  const bool exposed_nb_gap =
      enable_nb && (phi_particles != nullptr) &&
      (fmaxf(pf, fmaxf(-(pf + nb_width * topo.dx), -phi_particles[v])) < 0.0f);
  const bool is_fluid_cell = valid_cell && (pf < -0.1f * topo.dx) && !in_nb_deep;
  const bool is_fluid_seedable =
      valid_cell && !in_nb_deep && ((pf < -0.5f * topo.dx) || (exposed_nb_gap && pf < -0.25f * topo.dx));

  int goal = 0;
  if (valid_cell && !in_nb_deep && (pf <= 0.0f) && (is_fluid_cell || is_source)) {
    const bool in_surface_band = (pf >= -oversampling_band * topo.dx);
    goal = in_surface_band ? max(1, int(ceilf(float(target_ppc) * surface_oversampling))) :
                             max(1, target_ppc);
  }
  else if (is_source) {
    goal = max(1, target_ppc);
  }

  const int s = cell_start[v];
  const int e = cell_end[v];
  int alive_cnt = 0;
  if (s >= 0 && e > s) {
    for (int k = s; k < e; ++k) {
      const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
      if (pt.alive[p] != 0u) {
        alive_cnt++;
      }
    }
  }

  /* Deterministic culling of over-populated cells down to `cull_limit` (protecting droplets).
   * Using `max(2*max_ppc, 2*goal)` prevents Poisson-tail ratcheting over many substeps (`T03`/`T12`). */
  const int cull_limit = max(2 * max_ppc, 2 * max(goal, 1));
  if (enable_reseeding && goal > 0 && alive_cnt > cull_limit && s >= 0) {
    const int to_cull = alive_cnt - cull_limit;
    int gi, gj, gk;
    topo.global_coord(tid, local, gi, gj, gk);
    const uint32_t chash = hash_u32(uint32_t(gi * 73856093) ^ uint32_t(gj * 19349663) ^
                                    uint32_t(gk * 83492791) ^ step_seed);
    int culled = 0;
    /* Cull highest hash-ranked non-droplet particles first.
     * Use O(K) binary-search rank threshold for large over-populated cells to avoid O(K^2) stalls. */
    if (to_cull <= 4) {
      for (int iter = 0; iter < to_cull; ++iter) {
        uint32_t best_rank = 0u;
        int best_p = -1;
        for (int k = s; k < e; ++k) {
          const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
          if (pt.alive[p] == 0u) {
            continue;
          }
          if (pt.droplet != nullptr && pt.droplet[p] > 0.5f) {
            continue;
          }
          const uint32_t pid = (pt.id != nullptr) ? uint32_t(pt.id[p]) : uint32_t(p);
          const uint32_t rank = hash_u32(pid ^ chash) | 1u;
          if (rank >= best_rank) {
            best_rank = rank;
            best_p = p;
          }
        }
        if (best_p < 0) {
          break;
        }
        pt.alive[best_p] = 0u;
        culled++;
      }
    }
    else {
      int eligible_cnt = 0;
      uint32_t lo = 0xFFFFFFFFu;
      uint32_t hi = 0u;
      for (int k = s; k < e; ++k) {
        const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
        if (pt.alive[p] == 0u) {
          continue;
        }
        if (pt.droplet != nullptr && pt.droplet[p] > 0.5f) {
          continue;
        }
        const uint32_t pid = (pt.id != nullptr) ? uint32_t(pt.id[p]) : uint32_t(p);
        const uint32_t rank = hash_u32(pid ^ chash) | 1u;
        eligible_cnt++;
        if (rank < lo) {
          lo = rank;
        }
        if (rank > hi) {
          hi = rank;
        }
      }
      if (eligible_cnt > 0 && eligible_cnt <= to_cull) {
        for (int k = s; k < e; ++k) {
          const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
          if (pt.alive[p] == 0u) {
            continue;
          }
          if (pt.droplet != nullptr && pt.droplet[p] > 0.5f) {
            continue;
          }
          pt.alive[p] = 0u;
          culled++;
        }
      }
      else if (eligible_cnt > to_cull) {
        while (lo < hi) {
          const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
          int ge_cnt = 0;
          for (int k = s; k < e; ++k) {
            const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
            if (pt.alive[p] == 0u || (pt.droplet != nullptr && pt.droplet[p] > 0.5f)) {
              continue;
            }
            const uint32_t pid = (pt.id != nullptr) ? uint32_t(pt.id[p]) : uint32_t(p);
            const uint32_t rank = hash_u32(pid ^ chash) | 1u;
            if (rank >= mid) {
              ge_cnt++;
            }
          }
          if (ge_cnt >= to_cull) {
            lo = mid;
          }
          else {
            hi = mid - 1u;
          }
        }
        const uint32_t thresh = lo;
        for (int k = s; k < e; ++k) {
          const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
          if (pt.alive[p] == 0u || (pt.droplet != nullptr && pt.droplet[p] > 0.5f)) {
            continue;
          }
          const uint32_t pid = (pt.id != nullptr) ? uint32_t(pt.id[p]) : uint32_t(p);
          const uint32_t rank = hash_u32(pid ^ chash) | 1u;
          if (rank > thresh) {
            pt.alive[p] = 0u;
            culled++;
          }
        }
        if (culled < to_cull) {
          for (int k = e - 1; k >= s && culled < to_cull; --k) {
            const int p = (sorted_indices != nullptr) ? sorted_indices[k] : k;
            if (pt.alive[p] == 0u || (pt.droplet != nullptr && pt.droplet[p] > 0.5f)) {
              continue;
            }
            const uint32_t pid = (pt.id != nullptr) ? uint32_t(pt.id[p]) : uint32_t(p);
            const uint32_t rank = hash_u32(pid ^ chash) | 1u;
            if (rank == thresh) {
              pt.alive[p] = 0u;
              culled++;
            }
          }
        }
      }
    }
    alive_cnt -= culled;
    if (culled > 0 && has_dead_out != nullptr) {
      *has_dead_out = 1;
    }
    atomicAdd(culled_out, culled);
  }

  /* Compute spawn count for under-populated fluid/NB cells and active source emitters. */
  int spawn = 0;
  uint8_t src_flag = 0u;
  if (is_source && alive_cnt < goal) {
    const bool vel_bnd = ((phi_velsurface != nullptr && phi_velsurface[v] < 0.0f) ||
                          (phi_guidingsurface != nullptr && phi_guidingsurface[v] < 0.0f));
    const bool press_bnd = !vel_bnd && (phi_pressuresurface != nullptr) &&
                           (phi_pressuresurface[v] < 2.5f * topo.dx) &&
                           (boundary_pressure == nullptr || boundary_pressure[v] > 0.0f ||
                            phi_pressuresurface[v] < 0.0f);
    bool allow_emit = false;
    if (vel_bnd) {
      allow_emit = true;
    }
    else if (press_bnd) {
      /* Self-throttle hydrostatic pressure source once local/adjacent DOF pressure meets head. */
      float p_local = -1.0f;
      if (pressure != nullptr) {
        if (is_dof != nullptr && is_dof[v] != 0u) {
          p_local = pressure[v];
        }
        else if (is_dof != nullptr) {
          float p_sum = 0.0f;
          int p_cnt = 0;
          for (int dk = -1; dk <= 1; ++dk) {
            for (int dj = -1; dj <= 1; ++dj) {
              for (int di = -1; di <= 1; ++di) {
                const int nv = topo.neighbor_voxel(tid, local, di, dj, dk);
                if (nv >= 0 && is_dof[nv] != 0u) {
                  p_sum += pressure[nv];
                  p_cnt++;
                }
              }
            }
          }
          if (p_cnt > 0) {
            p_local = p_sum / float(p_cnt);
          }
        }
      }
      const float p_bnd = (boundary_pressure != nullptr) ? boundary_pressure[v] : 0.0f;
      allow_emit = (p_local <= p_bnd * 1.02f + 1.0e-3f);
    }
    else {
      /* Boundary Type == None: emit only when cell is unsubmerged. */
      allow_emit = (pf > -0.25f * topo.dx);
    }
    if (allow_emit) {
      spawn = goal - alive_cnt;
      src_flag = vel_bnd ? 1u : 2u;
    }
  }
  else if (enable_reseeding && is_fluid_seedable && alive_cnt < goal) {
    const int seed_thresh = min(min_ppc, max(1, (goal + 1) / 2));
    if (alive_cnt < seed_thresh || exposed_nb_gap) {
      spawn = goal - alive_cnt;
    }
  }

  spawn_counts[v] = spawn;
  spawn_is_source[v] = src_flag;
}

__global__ void k_extract_alive_flags(const uint8_t *alive,
                                      int32_t *flags,
                                      const int count,
                                      const int32_t *d_count = nullptr)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (d_count != nullptr) ? *d_count : count;
  if (p < n) {
    flags[p] = (alive[p] != 0u) ? 1 : 0;
  }
}

__global__ void k_compact_particles(const DeviceParticlesView src,
                                    DeviceParticlesView dst,
                                    const int32_t *offsets)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = src.active_count();
  if (p >= n || src.alive[p] == 0u) {
    return;
  }
  const int d = offsets[p];
  dst.pos[d] = src.pos[p];
  dst.vel[d] = src.vel[p];
  if (dst.vel_ballistic && src.vel_ballistic) dst.vel_ballistic[d] = src.vel_ballistic[p];
  if (dst.id && src.id) dst.id[d] = src.id[p];
  if (dst.source_index && src.source_index) dst.source_index[d] = src.source_index[p];
  if (dst.apic_cx && src.apic_cx) dst.apic_cx[d] = src.apic_cx[p];
  if (dst.apic_cy && src.apic_cy) dst.apic_cy[d] = src.apic_cy[p];
  if (dst.apic_cz && src.apic_cz) dst.apic_cz[d] = src.apic_cz[p];
  if (dst.radius && src.radius) dst.radius[d] = src.radius[p];
  if (dst.age && src.age) dst.age[d] = src.age[p];
  if (dst.life && src.life) dst.life[d] = src.life[p];
  if (dst.vorticity && src.vorticity) dst.vorticity[d] = src.vorticity[p];
  if (dst.viscosity && src.viscosity) dst.viscosity[d] = src.viscosity[p];
  if (dst.density && src.density) dst.density[d] = src.density[p];
  if (dst.divergence && src.divergence) dst.divergence[d] = src.divergence[p];
  if (dst.droplet && src.droplet) dst.droplet[d] = src.droplet[p];
  if (dst.underresolved && src.underresolved) dst.underresolved[d] = src.underresolved[p];
  if (dst.ballistic && src.ballistic) dst.ballistic[d] = src.ballistic[p];
  if (dst.rest && src.rest) dst.rest[d] = src.rest[p];
  if (dst.rest2 && src.rest2) dst.rest2[d] = src.rest2[p];
  if (dst.sourced && src.sourced) dst.sourced[d] = src.sourced[p];
  dst.alive[d] = 1u;
}

__global__ void k_compact_float_array(const float *src,
                                      const uint8_t *alive,
                                      const int32_t *offsets,
                                      const int count,
                                      float *dst)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < count && alive[p] != 0u) {
    dst[offsets[p]] = src[p];
  }
}

__global__ void k_compact_vec3_array(const float3 *src,
                                     const uint8_t *alive,
                                     const int32_t *offsets,
                                     const int count,
                                     float3 *dst)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < count && alive[p] != 0u) {
    dst[offsets[p]] = src[p];
  }
}

/** Physically permute particle SoA arrays into cell-sorted order so P2G/G2P/Advection/SDF/Viewport
 * achieve sequential coalesced memory accesses instead of random L2-thrashing gathers. */
__global__ void k_reorder_particles_soa(const DeviceParticlesView src,
                                        DeviceParticlesView dst,
                                        const int32_t *sorted_order,
                                        const int count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int p = sorted_order[i];
  dst.pos[i] = src.pos[p];
  dst.vel[i] = src.vel[p];
  if (dst.vel_ballistic && src.vel_ballistic) dst.vel_ballistic[i] = src.vel_ballistic[p];
  if (dst.id && src.id) dst.id[i] = src.id[p];
  if (dst.source_index && src.source_index) dst.source_index[i] = src.source_index[p];
  if (dst.apic_cx && src.apic_cx) dst.apic_cx[i] = src.apic_cx[p];
  if (dst.apic_cy && src.apic_cy) dst.apic_cy[i] = src.apic_cy[p];
  if (dst.apic_cz && src.apic_cz) dst.apic_cz[i] = src.apic_cz[p];
  if (dst.radius && src.radius) dst.radius[i] = src.radius[p];
  if (dst.age && src.age) dst.age[i] = src.age[p];
  if (dst.life && src.life) dst.life[i] = src.life[p];
  if (dst.vorticity && src.vorticity) dst.vorticity[i] = src.vorticity[p];
  if (dst.viscosity && src.viscosity) dst.viscosity[i] = src.viscosity[p];
  if (dst.density && src.density) dst.density[i] = src.density[p];
  if (dst.divergence && src.divergence) dst.divergence[i] = src.divergence[p];
  if (dst.droplet && src.droplet) dst.droplet[i] = src.droplet[p];
  if (dst.underresolved && src.underresolved) dst.underresolved[i] = src.underresolved[p];
  if (dst.ballistic && src.ballistic) dst.ballistic[i] = src.ballistic[p];
  if (dst.rest && src.rest) dst.rest[i] = src.rest[p];
  if (dst.rest2 && src.rest2) dst.rest2[i] = src.rest2[p];
  if (dst.sourced && src.sourced) dst.sourced[i] = src.sourced[p];
  dst.alive[i] = (src.alive != nullptr) ? src.alive[p] : 1u;
}

__global__ void k_reorder_float_array(const float *src,
                                      const int32_t *sorted_order,
                                      const int count,
                                      float *dst)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = src[sorted_order[i]];
  }
}

__global__ void k_reorder_vec3_array(const float3 *src,
                                     const int32_t *sorted_order,
                                     const int count,
                                     float3 *dst)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = src[sorted_order[i]];
  }
}

__global__ void k_fill_iota(int32_t *dst, const int count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = i;
  }
}

__global__ void k_reseed_emit_particles(const DeviceGridTopo topo,
                                        const DeviceParticlesView old_pt,
                                        DeviceParticlesView dst_pt,
                                        const int base_dst_offset,
                                        const int max_total_particles,
                                        const int64_t next_id_base,
                                        const int32_t *spawn_counts,
                                        const int32_t *spawn_offsets,
                                        const uint8_t *spawn_is_source,
                                        const int32_t *sorted_old_indices,
                                        const int32_t *old_cell_start,
                                        const int32_t *old_cell_end,
                                        const float *phi_surface,
                                        const float *phi_source,
                                        const float *phi_solid,
                                        const float *phi_domain,
                                        const float *vel_u,
                                        const float *vel_v,
                                        const float *vel_w,
                                        const float3 *boundary_vel,
                                        const float *density_cell,
                                        const float *viscosity_cell,
                                        const float default_radius,
                                        const float default_density,
                                        const float default_viscosity,
                                        const float dp,
                                        const uint32_t step_seed,
                                        int32_t *seeded_out,
                                        const DeviceFrameControlBlock *ctrl = nullptr,
                                        int32_t *has_dead_out = nullptr)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const int n_spawn = spawn_counts[v];
  if (n_spawn <= 0) {
    return;
  }
  const int eff_base = (ctrl != nullptr) ? ctrl->emit_base : base_dst_offset;
  const int eff_max_total = (ctrl != nullptr) ? ctrl->pt_count : max_total_particles;
  const int64_t eff_next_id_base = (ctrl != nullptr) ? ctrl->next_id : next_id_base;
  const int off = spawn_offsets[v];
  const uint8_t src_mode = spawn_is_source[v];
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  const float3 cell_min = make_float3(topo.origin.x + float(gi) * topo.dx,
                                      topo.origin.y + float(gj) * topo.dx,
                                      topo.origin.z + float(gk) * topo.dx);

  /* Find a parent source_index from this cell or its 3x3x3 neighbors if any exist. */
  int parent_src_idx = -1;
  if (eff_base > 0 && old_pt.source_index != nullptr) {
    const int cs = old_cell_start[v];
    if (cs >= 0 && old_cell_end[v] > cs) {
      const int idx = (sorted_old_indices != nullptr) ? sorted_old_indices[cs] : cs;
      parent_src_idx = old_pt.source_index[idx];
    }
    else {
      for (int dk = -1; dk <= 1 && parent_src_idx < 0; ++dk) {
        for (int dj = -1; dj <= 1 && parent_src_idx < 0; ++dj) {
          for (int di = -1; di <= 1 && parent_src_idx < 0; ++di) {
            const int nv = topo.neighbor_voxel(tid, local, di, dj, dk);
            if (nv >= 0 && old_cell_start[nv] >= 0 && old_cell_end[nv] > old_cell_start[nv]) {
              const int ocs = old_cell_start[nv];
              const int idx = (sorted_old_indices != nullptr) ? sorted_old_indices[ocs] : ocs;
              parent_src_idx = old_pt.source_index[idx];
            }
          }
        }
      }
    }
  }

  const int sx = (n_spawn > 8) ? 3 : 2;
  const int sy = 2;
  const int sz = 2;
  const uint32_t cell_hash = hash_u32(uint32_t(gi * 73856093) ^ uint32_t(gj * 19349663) ^
                                      uint32_t(gk * 83492791) ^ step_seed);
  const float min_sep_sq = (0.45f * dp) * (0.45f * dp);

  int emitted_here = 0;
  for (int s = 0; s < n_spawn; ++s) {
    const int dst_p = eff_base + off + s;
    if (dst_p >= eff_max_total) {
      break;
    }

    float3 xp = vadd(cell_min, make_float3(0.5f * topo.dx, 0.5f * topo.dx, 0.5f * topo.dx));
    bool found_good = false;
    for (int trial = 0; trial < 8; ++trial) {
      const int slot = (s + trial) % (sx * sy * sz);
      const int ix = slot % sx;
      const int iy = (slot / sx) % sy;
      const int iz = slot / (sx * sy);
      const uint32_t rseed = cell_hash ^ uint32_t((s * 31 + trial * 17) * 2654435761u);
      const float jx = (float(ix) + 0.15f + 0.70f * rand_float01(rseed + 1u)) / float(sx);
      const float jy = (float(iy) + 0.15f + 0.70f * rand_float01(rseed + 2u)) / float(sy);
      const float jz = (float(iz) + 0.15f + 0.70f * rand_float01(rseed + 3u)) / float(sz);
      const float3 cand = make_float3(cell_min.x + jx * topo.dx,
                                      cell_min.y + jy * topo.dx,
                                      cell_min.z + jz * topo.dx);
      if (phi_solid != nullptr &&
          topo.sample_cell_scalar(phi_solid, cand, topo.sdf_background) <= 0.02f * topo.dx)
      {
        continue;
      }
      if (topo.domain_sdf_at_world(phi_domain, cand) > 0.0f) {
        continue;
      }
      if (src_mode != 0u) {
        if (phi_source != nullptr &&
            topo.sample_cell_scalar(phi_source, cand, topo.dx) >= 0.0f)
        {
          continue;
        }
      }
      else {
        if (phi_surface != nullptr &&
            topo.sample_cell_scalar(phi_surface, cand, topo.sdf_background) >= -0.25f * topo.dx)
        {
          continue;
        }
      }
      bool too_close = false;
      const int cs = old_cell_start[v];
      const int ce = old_cell_end[v];
      if (cs >= 0) {
        for (int k = cs; k < ce; ++k) {
          const int op = (sorted_old_indices != nullptr) ? sorted_old_indices[k] : k;
          if (old_pt.alive[op] != 0u && vlen_sq(vsub(cand, old_pt.pos[op])) < min_sep_sq) {
            too_close = true;
            break;
          }
        }
      }
      if (!too_close) {
        xp = cand;
        found_good = true;
        break;
      }
      if (trial == 7) {
        xp = cand;
        found_good = true;
      }
    }

    float3 vp = topo.sample_mac_vel(vel_u, vel_v, vel_w, xp);
    if (boundary_vel != nullptr) {
      if (src_mode == 1u) {
        vp = topo.sample_cell_vec3(boundary_vel, xp, vp);
      }
      else if (src_mode == 2u && vlen_sq(vp) <= 1.0e-12f) {
        vp = topo.sample_cell_vec3(boundary_vel, xp, vp);
      }
    }

    dst_pt.pos[dst_p] = xp;
    dst_pt.vel[dst_p] = vp;
    if (dst_pt.vel_ballistic) dst_pt.vel_ballistic[dst_p] = vp;
    if (dst_pt.id) dst_pt.id[dst_p] = eff_next_id_base + int64_t(off + s);
    if (dst_pt.source_index) dst_pt.source_index[dst_p] = parent_src_idx;
    if (dst_pt.apic_cx) store_half3(dst_pt.apic_cx, dst_p, make_float3(0, 0, 0));
    if (dst_pt.apic_cy) store_half3(dst_pt.apic_cy, dst_p, make_float3(0, 0, 0));
    if (dst_pt.apic_cz) store_half3(dst_pt.apic_cz, dst_p, make_float3(0, 0, 0));
    if (dst_pt.radius) dst_pt.radius[dst_p] = default_radius;
    if (dst_pt.age) dst_pt.age[dst_p] = 0.0f;
    if (dst_pt.life) dst_pt.life[dst_p] = 100.0f;
    if (dst_pt.vorticity) dst_pt.vorticity[dst_p] = 0.0f;
    if (dst_pt.viscosity) {
      dst_pt.viscosity[dst_p] = (viscosity_cell != nullptr) ?
                                    topo.sample_cell_scalar(viscosity_cell, xp, default_viscosity) :
                                    default_viscosity;
    }
    if (dst_pt.density) {
      dst_pt.density[dst_p] = (density_cell != nullptr) ?
                                  topo.sample_cell_scalar(density_cell, xp, default_density) :
                                  default_density;
    }
    if (dst_pt.divergence) dst_pt.divergence[dst_p] = 0.0f;
    if (dst_pt.droplet) dst_pt.droplet[dst_p] = 0.0f;
    if (dst_pt.underresolved) dst_pt.underresolved[dst_p] = 0.0f;
    if (dst_pt.ballistic) dst_pt.ballistic[dst_p] = 0.0f;
    if (dst_pt.rest) dst_pt.rest[dst_p] = xp;
    if (dst_pt.rest2) dst_pt.rest2[dst_p] = xp;
    if (dst_pt.sourced) dst_pt.sourced[dst_p] = (src_mode == 1u) ? 1u : 0u;
    dst_pt.alive[dst_p] = found_good ? 1u : 0u;
    if (found_good) {
      emitted_here++;
    }
    else if (has_dead_out != nullptr) {
      *has_dead_out = 1;
    }
  }
  if (emitted_here > 0 && seeded_out != nullptr) {
    atomicAdd(seeded_out, emitted_here);
  }
}

__global__ void k_init_emitted_paired_float(const DeviceGridTopo topo,
                                            const float3 *pos,
                                            const int start_p,
                                            const int end_p,
                                            const float *grid_field,
                                            float *p_vals,
                                            const DeviceFrameControlBlock *ctrl = nullptr)
{
  const int sp = (ctrl != nullptr) ? ctrl->emit_base : start_p;
  const int ep = (ctrl != nullptr) ? ctrl->pt_count : end_p;
  for (int p = sp + blockIdx.x * blockDim.x + threadIdx.x; p < ep; p += gridDim.x * blockDim.x) {
    p_vals[p] = (grid_field != nullptr) ? topo.sample_cell_scalar(grid_field, pos[p], 0.0f) : 0.0f;
  }
}

__global__ void k_init_emitted_paired_vec3(const DeviceGridTopo topo,
                                           const float3 *pos,
                                           const int start_p,
                                           const int end_p,
                                           const float3 *grid_field,
                                           float3 *p_vals,
                                           const DeviceFrameControlBlock *ctrl = nullptr)
{
  const int sp = (ctrl != nullptr) ? ctrl->emit_base : start_p;
  const int ep = (ctrl != nullptr) ? ctrl->pt_count : end_p;
  for (int p = sp + blockIdx.x * blockDim.x + threadIdx.x; p < ep; p += gridDim.x * blockDim.x) {
    p_vals[p] = (grid_field != nullptr) ?
                    topo.sample_cell_vec3(grid_field, pos[p], make_float3(0, 0, 0)) :
                    make_float3(0, 0, 0);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Droplets, G2P (FLIP/PIC & MAC APIC), Vorticity & Dual-Vel RK3 Advection (Stages 04b-05)
 * \{ */

__global__ void k_count_non_droplet_cells(const DeviceGridTopo topo,
                                          const DeviceParticlesView pt,
                                          const int32_t *sorted_indices,
                                          const int32_t *cell_start,
                                          const int32_t *cell_end,
                                          const float norm_ppc,
                                          float *rel_density_cell)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  int sum_27 = 0;
  for (int dk = -1; dk <= 1; ++dk) {
    for (int dj = -1; dj <= 1; ++dj) {
      for (int di = -1; di <= 1; ++di) {
        const int nv = (di == 0 && dj == 0 && dk == 0) ?
                           v :
                           topo.neighbor_voxel(tid, local, di, dj, dk);
        if (nv >= 0) {
          const int s = cell_start[nv];
          const int e = cell_end[nv];
          if (s >= 0 && e > s) {
            sum_27 += (e - s);
          }
        }
      }
    }
  }
  rel_density_cell[v] = float(sum_27) / (6.0f * fmaxf(norm_ppc, 1.0f));
}

__global__ void k_add_custom_force_vel(float3 *vel,
                                       const uint8_t *alive,
                                       const float3 *custom_force,
                                       const int count,
                                       const float dt)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count || alive[p] == 0u) {
    return;
  }
  const float3 f = custom_force[p];
  vel[p] = make_float3(vel[p].x + f.x * dt, vel[p].y + f.y * dt, vel[p].z + f.z * dt);
}

/** Bootstrap-only G2P affine matrix sampling (`apic_cx/cy/cz` only; `pt.vel` untouched). */
__global__ void k_g2p_apic_affines_only(const DeviceGridTopo topo,
                                        DeviceParticlesView pt,
                                        const int32_t *sorted_order,
                                        const int32_t *sorted_keys,
                                        const int total_voxels,
                                        const float *vel_u,
                                        const float *vel_v,
                                        const float *vel_w,
                                        const bool use_bspline)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int act_n = pt.active_count();
  const int loop_n = act_n;
  if (tid >= loop_n) {
    return;
  }
  const int p = (sorted_order != nullptr) ? sorted_order[tid] : tid;
  if (p >= act_n || pt.alive[p] == 0u) {
    return;
  }
  const float3 xp = pt.pos[p];
  DeviceTileCache27 tcache;
  const int p_key = (sorted_keys != nullptr) ? sorted_keys[tid] : total_voxels;
  if (p_key >= 0 && p_key < total_voxels) {
    tcache.init_from_tile(topo, p_key >> 9);
  }
  else {
    tcache.init(topo, xp);
  }
  const float *vels[3] = {vel_u, vel_v, vel_w};
  Half3 *c_dst[3] = {pt.apic_cx, pt.apic_cy, pt.apic_cz};
  const float inv_dx2_4 = 4.0f * topo.inv_dx * topo.inv_dx;

  for (int axis = 0; axis < 3; ++axis) {
    if (c_dst[axis] == nullptr) {
      continue;
    }
    const float fx = (xp.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (xp.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (xp.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);

    float w_sum = 0.0f;
    float3 c_acc = make_float3(0.0f, 0.0f, 0.0f);

    if (use_bspline) {
      const int bx = floor_to_int(fx + 0.5f) - 1;
      const int by = floor_to_int(fy + 0.5f) - 1;
      const int bz = floor_to_int(fz + 0.5f) - 1;
      float wx[3], wy[3], wz[3];
      for (int o = 0; o < 3; ++o) {
        wx[o] = bspline_n2(fx - float(bx + o));
        wy[o] = bspline_n2(fy - float(by + o));
        wz[o] = bspline_n2(fz - float(bz + o));
      }
      for (int oz = 0; oz < 3; ++oz) {
        if (wz[oz] <= 0.0f) continue;
        const float dz_w = (float(bz + oz) - fz) * topo.dx;
        for (int oy = 0; oy < 3; ++oy) {
          const float wyz = wy[oy] * wz[oz];
          if (wyz <= 0.0f) continue;
          const float dy_w = (float(by + oy) - fy) * topo.dx;
          for (int ox = 0; ox < 3; ++ox) {
            const float w = wx[ox] * wyz;
            if (w <= 0.0f) continue;
            const int v = tcache.find_voxel(topo, bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float wu = w * vels[axis][v];
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            w_sum += w;
            c_acc.x += wu * dx_w;
            c_acc.y += wu * dy_w;
            c_acc.z += wu * dz_w;
          }
        }
      }
      if (w_sum > 1.0e-7f) {
        c_acc = vmul(c_acc, inv_dx2_4 / w_sum);
      }
      else {
        c_acc = make_float3(0.0f, 0.0f, 0.0f);
      }
    }
    else {
      const int bx = floor_to_int(fx);
      const int by = floor_to_int(fy);
      const int bz = floor_to_int(fz);
      const float tx = fx - float(bx);
      const float ty = fy - float(by);
      const float tz = fz - float(bz);
      const float wx[2] = {1.0f - tx, tx};
      const float wy[2] = {1.0f - ty, ty};
      const float wz[2] = {1.0f - tz, tz};
      const float dwx[2] = {-topo.inv_dx, topo.inv_dx};
      const float dwy[2] = {-topo.inv_dx, topo.inv_dx};
      const float dwz[2] = {-topo.inv_dx, topo.inv_dx};
      for (int oz = 0; oz < 2; ++oz) {
        for (int oy = 0; oy < 2; ++oy) {
          for (int ox = 0; ox < 2; ++ox) {
            const float w = wx[ox] * wy[oy] * wz[oz];
            const int v = tcache.find_voxel(topo, bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float u_val = vels[axis][v];
            w_sum += w;
            c_acc.x += u_val * (dwx[ox] * wy[oy] * wz[oz]);
            c_acc.y += u_val * (wx[ox] * dwy[oy] * wz[oz]);
            c_acc.z += u_val * (wx[ox] * wy[oy] * dwz[oz]);
          }
        }
      }
      if (w_sum <= 1.0e-7f) {
        c_acc = make_float3(0.0f, 0.0f, 0.0f);
      }
    }
    const float clen = vlen(c_acc);
    if (clen > 1.0e4f) {
      c_acc = vmul(c_acc, 1.0e4f / clen);
    }
    store_half3(c_dst[axis], p, c_acc);
  }
}

template<bool USE_APIC, bool USE_BSPLINE, bool HAS_EXTRAS, bool FUSE_ADVECT = false>
__device__ __forceinline__ void d_g2p_finalize_particle(const DeviceGridTopo &topo,
                                                        DeviceParticlesView &pt,
                                                        const int p,
                                                        const float3 xp,
                                                        const float3 v_prev,
                                                        const float d_val,
                                                        const float3 v_pic,
                                                        const float3 v_old_sample,
                                                        const float min_valid_w,
                                                        const float3 *c_new,
                                                        const float *curl_mag_cell,
                                                        const float *phi_velsurface,
                                                        const float *phi_guidingsurface,
                                                        const float3 *boundary_vel,
                                                        const float alpha_pic,
                                                        const bool enable_vorticity,
                                                        const float dt_sub,
                                                        const float *vel_u = nullptr,
                                                        const float *vel_v = nullptr,
                                                        const float *vel_w = nullptr,
                                                        const float particle_cfl = 0.5f,
                                                        const float padding = 0.0f,
                                                        const int bt = -1,
                                                        const bool kill_outside_domain = false,
                                                        int32_t *has_dead_out = nullptr)
{
  const float underres = fclamp(1.0f - min_valid_w, 0.0f, 1.0f);
  if (pt.underresolved != nullptr) {
    pt.underresolved[p] = underres;
  }

  /* Under high viscosity (alpha_pic > 0.5), keep boundary particles coupled to the solved viscous
   * velocity field whenever any valid stencil face exists instead of reverting to stale v_prev. */
  const float eff_underres = (alpha_pic > 0.5f && min_valid_w > 0.05f) ?
                                 (underres * (1.0f - alpha_pic)) :
                                 underres;
  const float b = fclamp(
      fmaxf((pt.ballistic != nullptr) ? pt.ballistic[p] : 0.0f, fmaxf(d_val, eff_underres)),
      0.0f,
      1.0f);

  float3 v_solved;
  if constexpr (USE_APIC) {
    v_solved = v_pic;
    const float c_scale = (d_val >= 0.999f) ? 0.0f : (1.0f - b);
    const float max_c = fmaxf(50.0f, 4.0f * (vlen(v_pic) + 2.0f) * topo.inv_dx);
    float3 cx = vmul(c_new[0], c_scale);
    float3 cy = vmul(c_new[1], c_scale);
    float3 cz = vmul(c_new[2], c_scale);
    const float lcx = vlen(cx);
    if (lcx > max_c) cx = vmul(cx, max_c / lcx);
    const float lcy = vlen(cy);
    if (lcy > max_c) cy = vmul(cy, max_c / lcy);
    const float lcz = vlen(cz);
    if (lcz > max_c) cz = vmul(cz, max_c / lcz);
    if (pt.apic_cx != nullptr) store_half3(pt.apic_cx, p, cx);
    if (pt.apic_cy != nullptr) store_half3(pt.apic_cy, p, cy);
    if (pt.apic_cz != nullptr) store_half3(pt.apic_cz, p, cz);
  }
  else {
    const float3 v_flip = vadd(v_prev, vsub(v_pic, v_old_sample));
    v_solved = vmix(v_flip, v_pic, alpha_pic);
  }
  float3 v_new = vmix(v_solved, v_prev, b);

  if constexpr (HAS_EXTRAS) {
    if (phi_guidingsurface != nullptr && boundary_vel != nullptr &&
        topo.sample_cell_scalar(phi_guidingsurface, xp, topo.dx) < 0.0f)
    {
      v_new = topo.sample_cell_vec3(boundary_vel, xp, v_new);
    }

    if (pt.sourced != nullptr && pt.sourced[p] != 0u) {
      pt.sourced[p] = 0u;
      if (boundary_vel != nullptr) {
        const float pv = (phi_velsurface != nullptr) ?
                             topo.sample_cell_scalar(phi_velsurface, xp, topo.sdf_background) :
                             1.0f;
        const float3 bv = topo.sample_cell_vec3(boundary_vel, xp, make_float3(0, 0, 0));
        if (pv < 0.0f || vlen_sq(bv) > 1.0e-12f) {
          v_new = bv;
          if (pt.vel_ballistic != nullptr) {
            pt.vel_ballistic[p] = bv;
          }
        }
      }
    }
  }
  else if (pt.sourced != nullptr && pt.sourced[p] != 0u) {
    pt.sourced[p] = 0u;
  }

  pt.vel[p] = v_new;

  if constexpr (HAS_EXTRAS) {
    if (enable_vorticity && pt.vorticity != nullptr && curl_mag_cell != nullptr) {
      const float w_cur = topo.sample_cell_scalar(curl_mag_cell, xp, 0.0f);
      const float blend = fclamp(5.0f * dt_sub, 0.0f, 1.0f);
      pt.vorticity[p] = fmix(pt.vorticity[p], w_cur, blend);
    }
  }

  if constexpr (FUSE_ADVECT) {
    DeviceTileCache27 tcache;
    if (bt >= 0) {
      tcache.init_from_tile(topo, bt);
    }
    else {
      tcache.init(topo, xp);
    }
    const float3 x_mid = vmad(v_new, 0.5f * dt_sub, xp);
    const float3 v_trace = tcache.sample_mac_vel_or_fallback(topo, vel_u, vel_v, vel_w, x_mid, v_prev);
    const float3 v_move = vmix(v_trace, v_prev, b);
    float3 x_new = vmad(v_move, dt_sub, xp);
    float3 v_final = v_new;

    if (topo.closed_bounds_mask & BOUND_X_NEG) {
      if (x_new.x < topo.domain_min.x + padding) {
        x_new.x = topo.domain_min.x + padding;
        if (v_final.x < 0.0f) v_final.x = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_X_POS) {
      if (x_new.x > topo.domain_max.x - padding) {
        x_new.x = topo.domain_max.x - padding;
        if (v_final.x > 0.0f) v_final.x = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Y_NEG) {
      if (x_new.y < topo.domain_min.y + padding) {
        x_new.y = topo.domain_min.y + padding;
        if (v_final.y < 0.0f) v_final.y = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Y_POS) {
      if (x_new.y > topo.domain_max.y - padding) {
        x_new.y = topo.domain_max.y - padding;
        if (v_final.y > 0.0f) v_final.y = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Z_NEG) {
      if (x_new.z < topo.domain_min.z + padding) {
        x_new.z = topo.domain_min.z + padding;
        if (v_final.z < 0.0f) v_final.z = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Z_POS) {
      if (x_new.z > topo.domain_max.z - padding) {
        x_new.z = topo.domain_max.z - padding;
        if (v_final.z > 0.0f) v_final.z = 0.0f;
      }
    }
    if (kill_outside_domain && topo.closed_bounds_mask != 0x3Fu) {
      const bool out = ((!(topo.closed_bounds_mask & BOUND_X_NEG)) && x_new.x < topo.domain_min.x) ||
                       ((!(topo.closed_bounds_mask & BOUND_X_POS)) && x_new.x > topo.domain_max.x) ||
                       ((!(topo.closed_bounds_mask & BOUND_Y_NEG)) && x_new.y < topo.domain_min.y) ||
                       ((!(topo.closed_bounds_mask & BOUND_Y_POS)) && x_new.y > topo.domain_max.y) ||
                       ((!(topo.closed_bounds_mask & BOUND_Z_NEG)) && x_new.z < topo.domain_min.z) ||
                       ((!(topo.closed_bounds_mask & BOUND_Z_POS)) && x_new.z > topo.domain_max.z);
      if (out) {
        pt.alive[p] = 0u;
        v_final = make_float3(0.0f, 0.0f, 0.0f);
        if (has_dead_out != nullptr) *has_dead_out = 1;
      }
    }
    pt.pos[p] = x_new;
    pt.vel[p] = v_final;
  }
}

template<bool USE_APIC, bool USE_BSPLINE, bool HAS_EXTRAS, bool FUSE_ADVECT = false>
__launch_bounds__(256, 3) __global__ void k_g2p_and_attributes(const DeviceGridTopo topo,
                                                             DeviceParticlesView pt,
                                                             const int32_t *sorted_order,
                                                             const int32_t *sorted_keys,
                                                             const int total_voxels,
                                                             const float *vel_u,
                                                             const float *vel_v,
                                                             const float *vel_w,
                                                             const float *old_u,
                                                             const float *old_v,
                                                             const float *old_w,
                                                             const uint8_t *valid_u,
                                                             const uint8_t *valid_v,
                                                             const uint8_t *valid_w,
                                                             const float *rel_density_cell,
                                                             const float *curl_mag_cell,
                                                             const float *phi_velsurface,
                                                             const float *phi_guidingsurface,
                                                             const float3 *boundary_vel,
                                                             const float alpha_pic,
                                                             const bool detect_droplets,
                                                             const float droplet_min_density,
                                                             const float droplet_max_density,
                                                             const int8_t droplet_behavior,
                                                             const bool enable_vorticity,
                                                             const float dt_sub,
                                                             int32_t *droplet_count_out,
                                                             int32_t *killed_droplet_out,
                                                             const DeviceFrameControlBlock *emit_ctrl = nullptr,
                                                             int32_t *has_dead_out = nullptr,
                                                             const float *d_dt_sub = nullptr,
                                                             const float particle_cfl = 0.5f,
                                                             const float boundary_padding = 0.0f,
                                                             const bool kill_outside_domain = false)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const bool tail_mode = (sorted_order == nullptr && emit_ctrl != nullptr);
  if (tail_mode && (emit_ctrl->did_emit == 0 ||
                    (emit_ctrl->emit_base + int(blockIdx.x) * int(blockDim.x)) >= emit_ctrl->pt_count))
  {
    return;
  }
  const int act_n = pt.active_count();
  const bool use_sort = (!tail_mode) && (sorted_order != nullptr);
  const int base_p = tail_mode ? emit_ctrl->emit_base : 0;
  const int loop_n = (use_sort && emit_ctrl != nullptr && emit_ctrl->did_emit != 0) ?
                         emit_ctrl->emit_base :
                         act_n;
  const int tid = base_p + blockIdx.x * blockDim.x + threadIdx.x;
  if (!tail_mode && (blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >= loop_n) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ int32_t s_nb27[8][NBR_COUNT];

  const int p = (tid < loop_n) ? (use_sort ? sorted_order[tid] : tid) : 0;
  const bool active_p = (tid < loop_n) && (p < act_n) && (pt.alive[p] != 0u);
  const float3 xp = active_p ? pt.pos[p] : make_float3(0.0f, 0.0f, 0.0f);
  const int p_key = (active_p && use_sort && sorted_keys != nullptr) ? sorted_keys[tid] : total_voxels;
  const int bt = (active_p && p_key >= 0 && p_key < total_voxels) ? (p_key >> 9) : -1;

  const uint32_t valid_bt_mask = __ballot_sync(0xFFFFFFFFu, bt >= 0);
  bool uniform_bt = false;
  int gx0 = 0;
  int gy0 = 0;
  int gz0 = 0;
  if (valid_bt_mask != 0u) {
    const int lead_lane = __ffs(valid_bt_mask) - 1;
    const int bt0 = __shfl_sync(0xFFFFFFFFu, bt, lead_lane);
    uniform_bt = __all_sync(0xFFFFFFFFu, (bt < 0) || (bt == bt0));
    if (uniform_bt) {
      if (lane < NBR_COUNT) {
        s_nb27[warp][lane] = topo.tile_neighbors[bt0 * NBR_COUNT + lane];
      }
      const int3 tc = topo.tile_coords[bt0];
      gx0 = tc.x << 3;
      gy0 = tc.y << 3;
      gz0 = tc.z << 3;
      __syncwarp();
    }
  }
  if (!active_p) {
    return;
  }

  auto fast_find_voxel = [&](const int gx, const int gy, const int gz) -> int {
    if (uniform_bt && bt >= 0) {
      const int rx = gx - gx0;
      const int ry = gy - gy0;
      const int rz = gz - gz0;
      if (uint32_t(rx + 8) < 24u && uint32_t(ry + 8) < 24u && uint32_t(rz + 8) < 24u) {
        const int dtx = (rx < 0) ? 0 : ((rx >= 8) ? 2 : 1);
        const int dty = (ry < 0) ? 0 : ((ry >= 8) ? 2 : 1);
        const int dtz = (rz < 0) ? 0 : ((rz >= 8) ? 2 : 1);
        const int ntid = s_nb27[warp][dtz * 9 + dty * 3 + dtx];
        return (ntid >= 0) ? ((ntid << 9) | (rx & 7) | ((ry & 7) << 3) | ((rz & 7) << 6)) : -1;
      }
    }
    return topo.find_voxel(gx, gy, gz);
  };

  const float3 v_prev = pt.vel[p];
  if (pt.vel_ballistic != nullptr) {
    pt.vel_ballistic[p] = v_prev;
  }

  /* Droplet detection & behavior. */
  float d_val = 0.0f;
  if constexpr (HAS_EXTRAS) {
    if (detect_droplets && rel_density_cell != nullptr) {
    const float prev_d = (pt.droplet != nullptr) ? pt.droplet[p] : 0.0f;
    const int cx = floor_to_int((xp.x - topo.origin.x) * topo.inv_dx);
    const int cy = floor_to_int((xp.y - topo.origin.y) * topo.inv_dx);
    const int cz = floor_to_int((xp.z - topo.origin.z) * topo.inv_dx);
    const int v_own = fast_find_voxel(cx, cy, cz);
    const float rdens = (v_own >= 0) ? rel_density_cell[v_own] : 0.0f;
    d_val = 1.0f - fsmoothstep(droplet_min_density, droplet_max_density, rdens);
    if (pt.droplet != nullptr) {
      pt.droplet[p] = d_val;
    }
    if (d_val >= 0.999f) {
      atomicAdd(droplet_count_out, 1);
      if (droplet_behavior == 1) {
        pt.alive[p] = 0u;
        pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
        if (has_dead_out != nullptr) *has_dead_out = 1;
        atomicAdd(killed_droplet_out, 1);
        return;
      }
    }
      if (droplet_behavior == 2 && prev_d >= 0.999f && d_val < 0.5f) {
        pt.alive[p] = 0u;
        pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
        if (has_dead_out != nullptr) *has_dead_out = 1;
        atomicAdd(killed_droplet_out, 1);
        return;
      }
    }
  }

  /* G2P transfer for each axis + underresolved check (shared 6 1D B-spline stencils). */
  const float *vels[3] = {vel_u, vel_v, vel_w};
  const float *olds[3] = {old_u, old_v, old_w};
  const uint8_t *valids[3] = {valid_u, valid_v, valid_w};

  float3 v_pic = make_float3(0, 0, 0);
  float3 v_old_sample = make_float3(0, 0, 0);
  float3 c_new[3] = {make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};
  float min_valid_w = 1.0f;
  const float inv_dx2_4 = 4.0f * topo.inv_dx * topo.inv_dx;

  const float fx_p = (xp.x - topo.origin.x) * topo.inv_dx;
  const float fy_p = (xp.y - topo.origin.y) * topo.inv_dx;
  const float fz_p = (xp.z - topo.origin.z) * topo.inv_dx;

#pragma unroll 1
  for (int axis = 0; axis < 3; ++axis) {
    const float fx = (axis == 0) ? fx_p : (fx_p - 0.5f);
    const float fy = (axis == 1) ? fy_p : (fy_p - 0.5f);
    const float fz = (axis == 2) ? fz_p : (fz_p - 0.5f);

    float u_sum = 0.0f;
    float u_old_sum = 0.0f;
    float w_sum = 0.0f;
    float w_valid_sum = 0.0f;
    float3 c_acc = make_float3(0, 0, 0);

    if constexpr (USE_BSPLINE) {
      const int bx = floor_to_int(fx + 0.5f) - 1;
      const int by = floor_to_int(fy + 0.5f) - 1;
      const int bz = floor_to_int(fz + 0.5f) - 1;
      float wx[3], wy[3], wz[3];
#pragma unroll
      for (int o = 0; o < 3; ++o) {
        wx[o] = bspline_n2(fx - float(bx + o));
        wy[o] = bspline_n2(fy - float(by + o));
        wz[o] = bspline_n2(fz - float(bz + o));
      }
      const bool fast_lut = uniform_bt && (bt >= 0) && (uint32_t(bx - gx0 + 8) <= 16u) &&
                            (uint32_t(by - gy0 + 8) <= 16u) && (uint32_t(bz - gz0 + 8) <= 16u);
      for (int oz = 0; oz < 3; ++oz) {
        if (wz[oz] <= 0.0f) continue;
        const float dz_w = (float(bz + oz) - fz) * topo.dx;
        const int rz = (bz + oz) - gz0;
        const int dtz9 = (rz < 0) ? 0 : ((rz >= 8) ? 18 : 9);
        const int lz6 = (rz & 7) << 6;
        for (int oy = 0; oy < 3; ++oy) {
          const float wyz = wy[oy] * wz[oz];
          if (wyz <= 0.0f) continue;
          const float dy_w = (float(by + oy) - fy) * topo.dx;
          const int ry = (by + oy) - gy0;
          const int dty3 = (ry < 0) ? 0 : ((ry >= 8) ? 6 : 3);
          const int l_yz = ((ry & 7) << 3) | lz6;
          const int n_yz = dtz9 + dty3;
          for (int ox = 0; ox < 3; ++ox) {
            const float w = wx[ox] * wyz;
            if (w <= 0.0f) continue;
            int v = -1;
            if (fast_lut) {
              const int rx = (bx + ox) - gx0;
              const int dtx = (rx < 0) ? 0 : ((rx >= 8) ? 2 : 1);
              const int ntid = s_nb27[warp][n_yz + dtx];
              if (ntid >= 0) {
                v = (ntid << 9) | (rx & 7) | l_yz;
              }
            }
            else {
              v = fast_find_voxel(bx + ox, by + oy, bz + oz);
            }
            if (v < 0) continue;
            const float u_val = vels[axis][v];
            u_sum += w * u_val;
            w_sum += w;
            if constexpr (!USE_APIC) {
              if (olds[axis] != nullptr) {
                u_old_sum += w * olds[axis][v];
              }
            }
            if (valids[axis][v] != 0u) {
              w_valid_sum += w;
            }
            if constexpr (USE_APIC) {
              const float dx_w = (float(bx + ox) - fx) * topo.dx;
              const float wu = w * u_val;
              c_acc.x += wu * dx_w;
              c_acc.y += wu * dy_w;
              c_acc.z += wu * dz_w;
            }
          }
        }
      }
    }
    else {
      const int bx = floor_to_int(fx);
      const int by = floor_to_int(fy);
      const int bz = floor_to_int(fz);
      const float tx = fx - float(bx);
      const float ty = fy - float(by);
      const float tz = fz - float(bz);
      const float wx[2] = {1.0f - tx, tx};
      const float wy[2] = {1.0f - ty, ty};
      const float wz[2] = {1.0f - tz, tz};
      const float dwx[2] = {-topo.inv_dx, topo.inv_dx};
      const float dwy[2] = {-topo.inv_dx, topo.inv_dx};
      const float dwz[2] = {-topo.inv_dx, topo.inv_dx};
      for (int oz = 0; oz < 2; ++oz) {
        for (int oy = 0; oy < 2; ++oy) {
          for (int ox = 0; ox < 2; ++ox) {
            const float w = wx[ox] * wy[oy] * wz[oz];
            const int v = fast_find_voxel(bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float u_val = vels[axis][v];
            u_sum += w * u_val;
            w_sum += w;
            if constexpr (!USE_APIC) {
              if (olds[axis] != nullptr) {
                u_old_sum += w * olds[axis][v];
              }
            }
            if (valids[axis][v] != 0u) {
              w_valid_sum += w;
            }
            if constexpr (USE_APIC) {
              c_acc.x += u_val * (dwx[ox] * wy[oy] * wz[oz]);
              c_acc.y += u_val * (wx[ox] * dwy[oy] * wz[oz]);
              c_acc.z += u_val * (wx[ox] * wy[oy] * dwz[oz]);
            }
          }
        }
      }
    }

    if (w_sum > 1.0e-7f) {
      const float inv_w = 1.0f / w_sum;
      u_sum *= inv_w;
      u_old_sum *= inv_w;
      w_valid_sum *= inv_w;
      if constexpr (USE_APIC && USE_BSPLINE) {
        c_acc = vmul(c_acc, inv_dx2_4 * inv_w);
      }
    }
    else {
      u_sum = 0.0f;
      u_old_sum = 0.0f;
      w_valid_sum = 0.0f;
      c_acc = make_float3(0, 0, 0);
    }

    set_vcomp(v_pic, axis, u_sum);
    set_vcomp(v_old_sample, axis, u_old_sum);
    min_valid_w = fminf(min_valid_w, w_valid_sum);
    if constexpr (USE_APIC) {
      const float clen = vlen(c_acc);
      if (clen > 1.0e4f) {
        c_acc = vmul(c_acc, 1.0e4f / clen);
      }
      c_new[axis] = c_acc;
    }
  }

  d_g2p_finalize_particle<USE_APIC, USE_BSPLINE, HAS_EXTRAS, FUSE_ADVECT>(topo,
                                                                           pt,
                                                                           p,
                                                                           xp,
                                                                           v_prev,
                                                                           d_val,
                                                                           v_pic,
                                                                           v_old_sample,
                                                                           min_valid_w,
                                                                           c_new,
                                                                           curl_mag_cell,
                                                                           phi_velsurface,
                                                                           phi_guidingsurface,
                                                                           boundary_vel,
                                                                           alpha_pic,
                                                                           enable_vorticity,
                                                                           dt_eff,
                                                                           vel_u,
                                                                           vel_v,
                                                                           vel_w,
                                                                           particle_cfl,
                                                                           boundary_padding,
                                                                           bt,
                                                                           kill_outside_domain,
                                                                           has_dead_out);
}

template<bool USE_APIC, bool USE_BSPLINE, bool HAS_EXTRAS = true, bool FUSE_ADVECT = false>
__launch_bounds__(256, 3) __global__ void k_g2p_and_attributes_tile_smem(
    const DeviceGridTopo topo,
    DeviceParticlesView pt,
    const int32_t *sorted_order,
    const int32_t *chunk_tile_id,
    const int32_t *chunk_begin,
    const int32_t *chunk_end,
    const int32_t *total_chunks_ptr,
    const float *vel_u,
    const float *vel_v,
    const float *vel_w,
    const float *old_u,
    const float *old_v,
    const float *old_w,
    const uint8_t *valid_u,
    const uint8_t *valid_v,
    const uint8_t *valid_w,
    const float *rel_density_cell,
    const float *curl_mag_cell,
    const float *phi_velsurface,
    const float *phi_guidingsurface,
    const float3 *boundary_vel,
    const float alpha_pic,
    const bool detect_droplets,
    const float droplet_min_density,
    const float droplet_max_density,
    const int8_t droplet_behavior,
    const bool enable_vorticity,
    const float dt_sub,
    int32_t *droplet_count_out,
    int32_t *killed_droplet_out,
    int32_t *has_dead_out = nullptr,
    const float *d_dt_sub = nullptr,
    const float particle_cfl = 0.5f,
    const float boundary_padding = 0.0f,
    const bool kill_outside_domain = false)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const int cid = int(blockIdx.x) >> 1;
  if (total_chunks_ptr == nullptr || cid >= *total_chunks_ptr) {
    return;
  }
  const int half = int(blockIdx.x) & 1;
  const int h_begin = chunk_begin[cid] + (half << 8);
  const int h_end = min(chunk_end[cid], h_begin + 256);
  if (h_begin >= h_end) {
    return;
  }

  const int tid_tile = chunk_tile_id[cid];
  const int act_n = pt.active_count();
  const float *vels[3] = {vel_u, vel_v, vel_w};
  const float *olds[3] = {old_u, old_v, old_w};
  const uint8_t *valids[3] = {valid_u, valid_v, valid_w};
  const float inv_dx2_4 = 4.0f * topo.inv_dx * topo.inv_dx;

  const int pos = h_begin + int(threadIdx.x);
  int p = -1;
  bool active_p = false;
  if (pos < h_end) {
    const int cand_p = sorted_order[pos];
    if (cand_p >= 0 && cand_p < act_n && pt.alive[cand_p] != 0u) {
      p = cand_p;
      active_p = true;
    }
  }

  if (tid_tile >= topo.num_tiles) {
    if (!active_p) {
      return;
    }
    const float3 xp = pt.pos[p];
    const float3 v_prev = pt.vel[p];
    if (pt.vel_ballistic != nullptr) {
      pt.vel_ballistic[p] = v_prev;
    }
    float d_val = 0.0f;
    if constexpr (HAS_EXTRAS) {
      if (detect_droplets && rel_density_cell != nullptr) {
        const float prev_d = (pt.droplet != nullptr) ? pt.droplet[p] : 0.0f;
        const int cx = floor_to_int((xp.x - topo.origin.x) * topo.inv_dx);
        const int cy = floor_to_int((xp.y - topo.origin.y) * topo.inv_dx);
        const int cz = floor_to_int((xp.z - topo.origin.z) * topo.inv_dx);
        const int v_own = topo.find_voxel(cx, cy, cz);
        const float rdens = (v_own >= 0) ? rel_density_cell[v_own] : 0.0f;
        d_val = 1.0f - fsmoothstep(droplet_min_density, droplet_max_density, rdens);
        if (pt.droplet != nullptr) pt.droplet[p] = d_val;
        if (d_val >= 0.999f) {
          atomicAdd(droplet_count_out, 1);
          if (droplet_behavior == 1) {
            pt.alive[p] = 0u;
            pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
            if (has_dead_out != nullptr) *has_dead_out = 1;
            atomicAdd(killed_droplet_out, 1);
            return;
          }
        }
        if (droplet_behavior == 2 && prev_d >= 0.999f && d_val < 0.5f) {
          pt.alive[p] = 0u;
          pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
          if (has_dead_out != nullptr) *has_dead_out = 1;
          atomicAdd(killed_droplet_out, 1);
          return;
        }
      }
    }

    float3 v_pic = make_float3(0, 0, 0);
    float3 v_old_sample = make_float3(0, 0, 0);
    float3 c_new[3] = {make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};
    float min_valid_w = 1.0f;
    const float fx_p = (xp.x - topo.origin.x) * topo.inv_dx;
    const float fy_p = (xp.y - topo.origin.y) * topo.inv_dx;
    const float fz_p = (xp.z - topo.origin.z) * topo.inv_dx;
    for (int axis = 0; axis < 3; ++axis) {
      const float fx = (axis == 0) ? fx_p : (fx_p - 0.5f);
      const float fy = (axis == 1) ? fy_p : (fy_p - 0.5f);
      const float fz = (axis == 2) ? fz_p : (fz_p - 0.5f);
      float u_sum = 0.0f, u_old_sum = 0.0f, w_sum = 0.0f, w_valid_sum = 0.0f;
      float3 c_acc = make_float3(0, 0, 0);
      if constexpr (USE_BSPLINE) {
        const int bx = floor_to_int(fx + 0.5f) - 1;
        const int by = floor_to_int(fy + 0.5f) - 1;
        const int bz = floor_to_int(fz + 0.5f) - 1;
        float wx[3], wy[3], wz[3];
        for (int o = 0; o < 3; ++o) {
          wx[o] = bspline_n2(fx - float(bx + o));
          wy[o] = bspline_n2(fy - float(by + o));
          wz[o] = bspline_n2(fz - float(bz + o));
        }
        for (int oz = 0; oz < 3; ++oz) {
          if (wz[oz] <= 0.0f) continue;
          const float dz_w = (float(bz + oz) - fz) * topo.dx;
          for (int oy = 0; oy < 3; ++oy) {
            const float wyz = wy[oy] * wz[oz];
            if (wyz <= 0.0f) continue;
            const float dy_w = (float(by + oy) - fy) * topo.dx;
            for (int ox = 0; ox < 3; ++ox) {
              const float w = wx[ox] * wyz;
              if (w <= 0.0f) continue;
              const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
              if (v < 0) continue;
              const float u_val = vels[axis][v];
              u_sum += w * u_val;
              w_sum += w;
              if constexpr (!USE_APIC) {
                if (olds[axis] != nullptr) u_old_sum += w * olds[axis][v];
              }
              if (valids[axis][v] != 0u) w_valid_sum += w;
              if constexpr (USE_APIC) {
                const float dx_w = (float(bx + ox) - fx) * topo.dx;
                const float wu = w * u_val;
                c_acc.x += wu * dx_w;
                c_acc.y += wu * dy_w;
                c_acc.z += wu * dz_w;
              }
            }
          }
        }
      }
      else {
        const int bx = floor_to_int(fx), by = floor_to_int(fy), bz = floor_to_int(fz);
        const float tx = fx - float(bx), ty = fy - float(by), tz = fz - float(bz);
        const float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        const float dxyz[2] = {-topo.inv_dx, topo.inv_dx};
        for (int oz = 0; oz < 2; ++oz) {
          for (int oy = 0; oy < 2; ++oy) {
            for (int ox = 0; ox < 2; ++ox) {
              const float w = wx[ox] * wy[oy] * wz[oz];
              const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
              if (v < 0) continue;
              const float u_val = vels[axis][v];
              u_sum += w * u_val;
              w_sum += w;
              if constexpr (!USE_APIC) {
                if (olds[axis] != nullptr) u_old_sum += w * olds[axis][v];
              }
              if (valids[axis][v] != 0u) w_valid_sum += w;
              if constexpr (USE_APIC) {
                c_acc.x += u_val * (dxyz[ox] * wy[oy] * wz[oz]);
                c_acc.y += u_val * (wx[ox] * dxyz[oy] * wz[oz]);
                c_acc.z += u_val * (wx[ox] * wy[oy] * dxyz[oz]);
              }
            }
          }
        }
      }
      if (w_sum > 1.0e-7f) {
        const float inv_w = 1.0f / w_sum;
        u_sum *= inv_w;
        u_old_sum *= inv_w;
        w_valid_sum *= inv_w;
        if constexpr (USE_APIC && USE_BSPLINE) c_acc = vmul(c_acc, inv_dx2_4 * inv_w);
      }
      else {
        u_sum = u_old_sum = w_valid_sum = 0.0f;
        c_acc = make_float3(0, 0, 0);
      }
      set_vcomp(v_pic, axis, u_sum);
      set_vcomp(v_old_sample, axis, u_old_sum);
      min_valid_w = fminf(min_valid_w, w_valid_sum);
      if constexpr (USE_APIC) {
        const float clen = vlen(c_acc);
        if (clen > 1.0e4f) c_acc = vmul(c_acc, 1.0e4f / clen);
        c_new[axis] = c_acc;
      }
    }
    d_g2p_finalize_particle<USE_APIC, USE_BSPLINE, HAS_EXTRAS, FUSE_ADVECT>(topo,
                                                                pt,
                                                                p,
                                                                xp,
                                                                v_prev,
                                                                d_val,
                                                                v_pic,
                                                                v_old_sample,
                                                                min_valid_w,
                                                                c_new,
                                                                curl_mag_cell,
                                                                phi_velsurface,
                                                                phi_guidingsurface,
                                                                boundary_vel,
                                                                alpha_pic,
                                                                enable_vorticity,
                                                                dt_sub,
                                                                vel_u,
                                                                vel_v,
                                                                vel_w,
                                                                particle_cfl,
                                                                boundary_padding,
                                                                tid_tile,
                                                                kill_outside_domain,
                                                                has_dead_out);
    return;
  }

  constexpr int SMEM_DIM = 11;
  constexpr int SMEM_VOXELS = 1331;
  __shared__ int32_t s_nb27[NBR_COUNT];
  __shared__ float s_vel[SMEM_VOXELS];
  __shared__ float s_old[USE_APIC ? 1 : SMEM_VOXELS];
  __shared__ uint8_t s_valid[SMEM_VOXELS];

  if (threadIdx.x < NBR_COUNT) {
    s_nb27[threadIdx.x] = topo.tile_neighbors[tid_tile * NBR_COUNT + threadIdx.x];
  }
  const int3 tc = topo.tile_coords[tid_tile];
  const int gx0 = tc.x << 3;
  const int gy0 = tc.y << 3;
  const int gz0 = tc.z << 3;

  const float3 xp = active_p ? pt.pos[p] : make_float3(0.0f, 0.0f, 0.0f);
  const float3 v_prev = active_p ? pt.vel[p] : make_float3(0.0f, 0.0f, 0.0f);
  if (active_p && pt.vel_ballistic != nullptr) {
    pt.vel_ballistic[p] = v_prev;
  }

  float d_val = 0.0f;
  if constexpr (HAS_EXTRAS) {
    if (active_p && detect_droplets && rel_density_cell != nullptr) {
      const float prev_d = (pt.droplet != nullptr) ? pt.droplet[p] : 0.0f;
      const int cx = floor_to_int((xp.x - topo.origin.x) * topo.inv_dx);
      const int cy = floor_to_int((xp.y - topo.origin.y) * topo.inv_dx);
      const int cz = floor_to_int((xp.z - topo.origin.z) * topo.inv_dx);
      const int rx = cx - gx0;
      const int ry = cy - gy0;
      const int rz = cz - gz0;
      int v_own = -1;
      if (uint32_t(rx) < 8u && uint32_t(ry) < 8u && uint32_t(rz) < 8u) {
        v_own = (tid_tile << 9) | rx | (ry << 3) | (rz << 6);
      }
      else {
        v_own = topo.find_voxel(cx, cy, cz);
      }
      const float rdens = (v_own >= 0) ? rel_density_cell[v_own] : 0.0f;
      d_val = 1.0f - fsmoothstep(droplet_min_density, droplet_max_density, rdens);
      if (pt.droplet != nullptr) {
        pt.droplet[p] = d_val;
      }
      if (d_val >= 0.999f) {
        atomicAdd(droplet_count_out, 1);
        if (droplet_behavior == 1) {
          pt.alive[p] = 0u;
          pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
          if (has_dead_out != nullptr) *has_dead_out = 1;
          atomicAdd(killed_droplet_out, 1);
          active_p = false;
        }
      }
      if (active_p && droplet_behavior == 2 && prev_d >= 0.999f && d_val < 0.5f) {
        pt.alive[p] = 0u;
        pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
        if (has_dead_out != nullptr) *has_dead_out = 1;
        atomicAdd(killed_droplet_out, 1);
        active_p = false;
      }
    }
  }

  __syncthreads();

  float3 v_pic = make_float3(0, 0, 0);
  float3 v_old_sample = make_float3(0, 0, 0);
  float3 c_new[3] = {make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};
  float min_valid_w = 1.0f;
  const float fx_p = (xp.x - topo.origin.x) * topo.inv_dx;
  const float fy_p = (xp.y - topo.origin.y) * topo.inv_dx;
  const float fz_p = (xp.z - topo.origin.z) * topo.inv_dx;

#pragma unroll 1
  for (int axis = 0; axis < 3; ++axis) {
    const float *vel_a = vels[axis];
    const float *old_a = olds[axis];
    const uint8_t *val_a = valids[axis];
    for (int idx = threadIdx.x; idx < SMEM_VOXELS; idx += 256) {
      const int rx = (idx % SMEM_DIM) - 1;
      const int tmp = idx / SMEM_DIM;
      const int ry = (tmp % SMEM_DIM) - 1;
      const int rz = (tmp / SMEM_DIM) - 1;
      const int dtx = (rx < 0) ? 0 : ((rx >= 8) ? 2 : 1);
      const int dty = (ry < 0) ? 0 : ((ry >= 8) ? 2 : 1);
      const int dtz = (rz < 0) ? 0 : ((rz >= 8) ? 2 : 1);
      const int ntid = s_nb27[dtz * 9 + dty * 3 + dtx];
      float uv = 0.0f;
      float ov = 0.0f;
      /* 0u = unallocated neighbor tile, 1u = allocated & invalid face, 2u = allocated & valid face. */
      uint8_t vv = 0u;
      if (ntid >= 0) {
        const int v = (ntid << 9) | (rx & 7) | ((ry & 7) << 3) | ((rz & 7) << 6);
        uv = vel_a[v];
        vv = (val_a[v] != 0u) ? 2u : 1u;
        if constexpr (!USE_APIC) {
          if (old_a != nullptr) {
            ov = old_a[v];
          }
        }
      }
      s_vel[idx] = uv;
      s_valid[idx] = vv;
      if constexpr (!USE_APIC) {
        s_old[idx] = ov;
      }
    }
    __syncthreads();

    if (active_p) {
      const float fx = (axis == 0) ? fx_p : (fx_p - 0.5f);
      const float fy = (axis == 1) ? fy_p : (fy_p - 0.5f);
      const float fz = (axis == 2) ? fz_p : (fz_p - 0.5f);
      float u_sum = 0.0f, u_old_sum = 0.0f, w_sum = 0.0f, w_valid_sum = 0.0f;
      float3 c_acc = make_float3(0, 0, 0);
      float3 wx_sum = make_float3(0, 0, 0);

      if constexpr (USE_BSPLINE) {
        const int bx = floor_to_int(fx + 0.5f) - 1;
        const int by = floor_to_int(fy + 0.5f) - 1;
        const int bz = floor_to_int(fz + 0.5f) - 1;
        float wx[3], wy[3], wz[3];
#pragma unroll
        for (int o = 0; o < 3; ++o) {
          wx[o] = bspline_n2(fx - float(bx + o));
          wy[o] = bspline_n2(fy - float(by + o));
          wz[o] = bspline_n2(fz - float(bz + o));
        }
        const int rx0 = bx - gx0 + 1;
        const int ry0 = by - gy0 + 1;
        const int rz0 = bz - gz0 + 1;
        const bool in_smem = (uint32_t(rx0) <= 8u) && (uint32_t(ry0) <= 8u) &&
                             (uint32_t(rz0) <= 8u);
        if (in_smem) {
#pragma unroll
          for (int oz = 0; oz < 3; ++oz) {
            if (wz[oz] <= 0.0f) continue;
            const float dz_w = (float(bz + oz) - fz) * topo.dx;
            const int sz_off = (rz0 + oz) * (SMEM_DIM * SMEM_DIM);
#pragma unroll
            for (int oy = 0; oy < 3; ++oy) {
              const float wyz = wy[oy] * wz[oz];
              if (wyz <= 0.0f) continue;
              const float dy_w = (float(by + oy) - fy) * topo.dx;
              const int syz_off = sz_off + (ry0 + oy) * SMEM_DIM + rx0;
#pragma unroll
              for (int ox = 0; ox < 3; ++ox) {
                const float w = wx[ox] * wyz;
                if (w <= 0.0f) continue;
                const int sidx = syz_off + ox;
                const uint8_t sv = s_valid[sidx];
                if (sv == 0u) continue;
                const float u_val = s_vel[sidx];
                u_sum += w * u_val;
                w_sum += w;
                if constexpr (!USE_APIC) {
                  u_old_sum += w * s_old[sidx];
                }
                if (sv == 2u) {
                  w_valid_sum += w;
                }
                if constexpr (USE_APIC) {
                  const float dx_w = (float(bx + ox) - fx) * topo.dx;
                  const float wu = w * u_val;
                  c_acc.x += wu * dx_w;
                  c_acc.y += wu * dy_w;
                  c_acc.z += wu * dz_w;
                  wx_sum.x += w * dx_w;
                  wx_sum.y += w * dy_w;
                  wx_sum.z += w * dz_w;
                }
              }
            }
          }
        }
        else {
          for (int oz = 0; oz < 3; ++oz) {
            if (wz[oz] <= 0.0f) continue;
            const float dz_w = (float(bz + oz) - fz) * topo.dx;
            for (int oy = 0; oy < 3; ++oy) {
              const float wyz = wy[oy] * wz[oz];
              if (wyz <= 0.0f) continue;
              const float dy_w = (float(by + oy) - fy) * topo.dx;
              for (int ox = 0; ox < 3; ++ox) {
                const float w = wx[ox] * wyz;
                if (w <= 0.0f) continue;
                const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
                if (v < 0) continue;
                const float u_val = vel_a[v];
                u_sum += w * u_val;
                w_sum += w;
                if constexpr (!USE_APIC) {
                  if (old_a != nullptr) u_old_sum += w * old_a[v];
                }
                if (val_a[v] != 0u) w_valid_sum += w;
                if constexpr (USE_APIC) {
                  const float dx_w = (float(bx + ox) - fx) * topo.dx;
                  const float wu = w * u_val;
                  c_acc.x += wu * dx_w;
                  c_acc.y += wu * dy_w;
                  c_acc.z += wu * dz_w;
                  wx_sum.x += w * dx_w;
                  wx_sum.y += w * dy_w;
                  wx_sum.z += w * dz_w;
                }
              }
            }
          }
        }
      }
      else {
        const int bx = floor_to_int(fx), by = floor_to_int(fy), bz = floor_to_int(fz);
        const float tx = fx - float(bx), ty = fy - float(by), tz = fz - float(bz);
        const float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        const float dxyz[2] = {-topo.inv_dx, topo.inv_dx};
        const int rx0 = bx - gx0 + 1;
        const int ry0 = by - gy0 + 1;
        const int rz0 = bz - gz0 + 1;
        const bool in_smem = (uint32_t(rx0) <= 9u) && (uint32_t(ry0) <= 9u) &&
                             (uint32_t(rz0) <= 9u);
        if (in_smem) {
          for (int oz = 0; oz < 2; ++oz) {
            const int sz_off = (rz0 + oz) * (SMEM_DIM * SMEM_DIM);
            for (int oy = 0; oy < 2; ++oy) {
              const int syz_off = sz_off + (ry0 + oy) * SMEM_DIM + rx0;
              for (int ox = 0; ox < 2; ++ox) {
                const float w = wx[ox] * wy[oy] * wz[oz];
                const int sidx = syz_off + ox;
                const uint8_t sv = s_valid[sidx];
                if (sv == 0u) continue;
                const float u_val = s_vel[sidx];
                u_sum += w * u_val;
                w_sum += w;
                if constexpr (!USE_APIC) u_old_sum += w * s_old[sidx];
                if (sv == 2u) w_valid_sum += w;
                if constexpr (USE_APIC) {
                  c_acc.x += u_val * (dxyz[ox] * wy[oy] * wz[oz]);
                  c_acc.y += u_val * (wx[ox] * dxyz[oy] * wz[oz]);
                  c_acc.z += u_val * (wx[ox] * wy[oy] * dxyz[oz]);
                }
              }
            }
          }
        }
        else {
          for (int oz = 0; oz < 2; ++oz) {
            for (int oy = 0; oy < 2; ++oy) {
              for (int ox = 0; ox < 2; ++ox) {
                const float w = wx[ox] * wy[oy] * wz[oz];
                const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
                if (v < 0) continue;
                const float u_val = vel_a[v];
                u_sum += w * u_val;
                w_sum += w;
                if constexpr (!USE_APIC) {
                  if (old_a != nullptr) u_old_sum += w * old_a[v];
                }
                if (val_a[v] != 0u) w_valid_sum += w;
                if constexpr (USE_APIC) {
                  c_acc.x += u_val * (dxyz[ox] * wy[oy] * wz[oz]);
                  c_acc.y += u_val * (wx[ox] * dxyz[oy] * wz[oz]);
                  c_acc.z += u_val * (wx[ox] * wy[oy] * dxyz[oz]);
                }
              }
            }
          }
        }
      }

      if (w_sum > 1.0e-7f) {
        const float inv_w = 1.0f / w_sum;
        u_sum *= inv_w;
        u_old_sum *= inv_w;
        w_valid_sum *= inv_w;
        if constexpr (USE_APIC && USE_BSPLINE) {
          /* Center APIC gradient on partial boundary stencils so uniform flow never creates fake shear. */
          if (w_sum < 0.999f) {
            c_acc = vsub(c_acc, vmul(wx_sum, u_sum));
          }
          c_acc = vmul(c_acc, inv_dx2_4 * inv_w);
        }
      }
      else {
        u_sum = u_old_sum = w_valid_sum = 0.0f;
        c_acc = make_float3(0, 0, 0);
      }

      set_vcomp(v_pic, axis, u_sum);
      set_vcomp(v_old_sample, axis, u_old_sum);
      min_valid_w = fminf(min_valid_w, w_valid_sum);
      if constexpr (USE_APIC) {
        const float clen = vlen(c_acc);
        if (clen > 1.0e4f) {
          c_acc = vmul(c_acc, 1.0e4f / clen);
        }
        c_new[axis] = c_acc;
      }
    }
    __syncthreads();
  }

  if (active_p) {
    d_g2p_finalize_particle<USE_APIC, USE_BSPLINE, HAS_EXTRAS, FUSE_ADVECT>(topo,
                                                                pt,
                                                                p,
                                                                xp,
                                                                v_prev,
                                                                d_val,
                                                                v_pic,
                                                                v_old_sample,
                                                                min_valid_w,
                                                                c_new,
                                                                curl_mag_cell,
                                                                phi_velsurface,
                                                                phi_guidingsurface,
                                                                boundary_vel,
                                                                alpha_pic,
                                                                enable_vorticity,
                                                                dt_eff,
                                                                vel_u,
                                                                vel_v,
                                                                vel_w,
                                                                particle_cfl,
                                                                boundary_padding,
                                                                tid_tile,
                                                                kill_outside_domain,
                                                                has_dead_out);
  }
}

__device__ __forceinline__ void d_apply_coulomb_contact(float3 &v_final,
                                                        const float3 u_solid,
                                                        const float3 n,
                                                        const float friction,
                                                        const float bounce,
                                                        const float stick,
                                                        const float3 gravity,
                                                        const float dt_eff,
                                                        const float contact_weight,
                                                        const bool apply_normal,
                                                        DeviceParticlesView &pt,
                                                        const int p)
{
  const float f = fclamp(friction, 0.0f, 10.0f);
  const float e = fclamp(bounce, 0.0f, 2.0f);
  const float s = fclamp(stick, 0.0f, 1.0f);
  const float w = fclamp(contact_weight, 0.0f, 1.0f);
  const float3 v_rel = vsub(v_final, u_solid);
  const float vn = vdot(v_rel, n);
  const float3 vt_vec = vsub(v_rel, vmul(n, vn));
  const float vt_len = vlen(vt_vec);

  float vn_new = vn;
  float imp_n = 0.0f;
  if (apply_normal && vn < 0.0f) {
    vn_new = -e * vn;
    imp_n = (1.0f + e) * (-vn);
  }

  /* Continuous Coulomb sliding friction proportional to normal pressing load (gravity into the
   * surface) + normal impact impulse, active for BOTH vn < 0 and steady sliding (vn >= 0)! */
  const float g_press = fmaxf(0.0f, -vdot(gravity, n));
  const float delta_vt = f * (imp_n + g_press * dt_eff) * w;
  const float coulomb_keep =
      (vt_len > 1.0e-7f) ? fmaxf(0.0f, 1.0f - delta_vt / vt_len) : 0.0f;
  const float stick_keep = 1.0f - s * w;
  const float fric_scale = stick_keep * coulomb_keep;

  v_final = vadd(u_solid, vadd(vmul(n, vn_new), vmul(vt_vec, fric_scale)));

  /* Damp APIC affine velocity gradient when friction/stick removes tangential slip so P2G does not
   * re-inject un-braked sliding shear on the next substep. */
  if (fric_scale < 0.999f) {
    const float c_keep = 0.5f + 0.5f * fric_scale;
    if (pt.apic_cx != nullptr) store_half3(pt.apic_cx, p, vmul(load_half3(pt.apic_cx, p), c_keep));
    if (pt.apic_cy != nullptr) store_half3(pt.apic_cy, p, vmul(load_half3(pt.apic_cy, p), c_keep));
    if (pt.apic_cz != nullptr) store_half3(pt.apic_cz, p, vmul(load_half3(pt.apic_cz, p), c_keep));
  }
}

template<bool HAS_MESH_COL, bool HAS_ADV_EXTRAS = true>
__launch_bounds__(256, 3) __global__ void k_advect_particles_rk3_collide(
    const DeviceGridTopo topo,
    DeviceParticlesView pt,
    const int32_t *sorted_order,
    const int32_t *sorted_keys,
    const int total_voxels,
    const float *vel_u,
    const float *vel_v,
    const float *vel_w,
    const float *phi_solid,
    const float3 *solid_vel_cell,
    const float *phi_domain,
    const float *phi_sink,
    const GpuMeshColliderView mesh_col,
    const float particle_cfl,
    const int8_t collision_mode,
    const bool has_vdb_col,
    const float default_friction,
    const float default_bounce,
    const float default_stick,
    const bool default_kill,
    const float padding,
    const bool kill_outside_domain,
    const float3 gravity,
    const float wall_slip,
    const bool has_viscosity,
    const float dt_sub,
    int32_t *projected_out,
    int32_t *killed_domain_out,
    int32_t *killed_sink_out,
    const DeviceFrameControlBlock *emit_ctrl = nullptr,
    int32_t *has_dead_out = nullptr,
    const float *d_dt_sub = nullptr,
    DeviceWrenchAccum *d_wrench_accum = nullptr,
    const float3 *d_collider_coms = nullptr,
    const int32_t num_collider_bodies = 0,
    const float particle_mass = 0.0f,
    const float inv_total_dt = 0.0f,
    const int32_t *solid_collider_id = nullptr,
    const float *phi_surface = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const bool tail_mode = (sorted_order == nullptr && emit_ctrl != nullptr);
  if (tail_mode && (emit_ctrl->did_emit == 0 ||
                    (emit_ctrl->emit_base + int(blockIdx.x) * int(blockDim.x)) >= emit_ctrl->pt_count))
  {
    return;
  }
  const int act_n = pt.active_count();
  const bool use_sort = (!tail_mode) && (sorted_order != nullptr);
  const int base_p = tail_mode ? emit_ctrl->emit_base : 0;
  const int loop_n = (use_sort && emit_ctrl != nullptr && emit_ctrl->did_emit != 0) ?
                         emit_ctrl->emit_base :
                         act_n;
  const int tid = base_p + blockIdx.x * blockDim.x + threadIdx.x;
  if (!tail_mode && (blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >= loop_n) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ int32_t s_nb27[8][NBR_COUNT];

  const int p = (tid < loop_n) ? (use_sort ? sorted_order[tid] : tid) : 0;
  const bool valid_p =
      (tid < loop_n) && (p < act_n) && (pt.alive == nullptr || pt.alive[p] != 0u);
  const float3 x0 = valid_p ? pt.pos[p] : make_float3(0.0f, 0.0f, 0.0f);
  const int p_key = (valid_p && use_sort && sorted_keys != nullptr) ? sorted_keys[tid] : total_voxels;
  const int bt = (valid_p && p_key >= 0 && p_key < total_voxels) ? (p_key >> 9) : -1;

  const uint32_t valid_bt_mask = __ballot_sync(0xFFFFFFFFu, bt >= 0);
  DeviceTileCache27 tcache;
  tcache.t_center = -1;
  tcache.nb27 = nullptr;
  if (valid_bt_mask != 0u) {
    const int lead_lane = __ffs(valid_bt_mask) - 1;
    const int bt0 = __shfl_sync(0xFFFFFFFFu, bt, lead_lane);
    if (__all_sync(0xFFFFFFFFu, (bt < 0) || (bt == bt0))) {
      if (lane < NBR_COUNT && topo.tile_neighbors != nullptr) {
        s_nb27[warp][lane] = topo.tile_neighbors[bt0 * NBR_COUNT + lane];
      }
      const int3 tc = topo.tile_coords[bt0];
      tcache.tc_x = tc.x;
      tcache.tc_y = tc.y;
      tcache.tc_z = tc.z;
      tcache.t_center = bt0;
      tcache.nb27 = (topo.tile_neighbors != nullptr) ? s_nb27[warp] : nullptr;
      __syncwarp();
    }
  }
  if (!valid_p) {
    return;
  }
  if (tcache.t_center < 0) {
    if (bt >= 0) {
      tcache.init_from_tile(topo, bt);
    }
    else {
      tcache.init(topo, x0);
    }
  }
  const float3 v_dyn = pt.vel[p];
  const float3 v_bal = (pt.vel_ballistic != nullptr) ? pt.vel_ballistic[p] : v_dyn;

  /* Pure-fluid box advection (`!HAS_MESH_COL && !HAS_ADV_EXTRAS`): reuse G2P `v_dyn` at `x0`
   * and perform a single midpoint MAC velocity lookup (O(1) vs 4–10+ RK3 lookups). */
  float3 v_trace;
  if constexpr (!HAS_MESH_COL && !HAS_ADV_EXTRAS) {
    const float3 x_mid = vmad(v_dyn, 0.5f * dt_eff, x0);
    v_trace = tcache.sample_mac_vel_or_fallback(topo, vel_u, vel_v, vel_w, x_mid, v_bal);
  }
  else {
    /* Ralston RK3 streamline trace with particle_cfl sub-traces (up to 16).
     * Fall back to `v_bal` whenever a sample steps into an unallocated tile so fast particles
     * coast smoothly instead of freezing in place and bursting on the next frame. */
    const float3 u0 = tcache.sample_mac_vel_or_fallback(topo, vel_u, vel_v, vel_w, x0, v_bal);
    const float speed0 = fmaxf(vlen(u0), vlen(v_dyn));
    const float cfl_denom = fmaxf(particle_cfl, 0.05f) * topo.dx;
    const int M = min(16, max(1, int(ceilf((speed0 * dt_eff) / cfl_denom))));
    const float ht = dt_eff / float(M);
    float3 y = x0;
    for (int m = 0; m < M; ++m) {
      const float3 k1 =
          (m == 0) ? u0 : tcache.sample_mac_vel_or_fallback(topo, vel_u, vel_v, vel_w, y, v_bal);
      const float3 k2 = tcache.sample_mac_vel_or_fallback(
          topo, vel_u, vel_v, vel_w, vmad(k1, 0.5f * ht, y), v_bal);
      const float3 k3 = tcache.sample_mac_vel_or_fallback(
          topo, vel_u, vel_v, vel_w, vmad(k2, 0.75f * ht, y), v_bal);
      y = vmad(vadd(vadd(vmul(k1, 2.0f / 9.0f), vmul(k2, 3.0f / 9.0f)), vmul(k3, 4.0f / 9.0f)),
               ht,
               y);
    }
    v_trace = (dt_eff > 1.0e-12f) ? vmul(vsub(y, x0), 1.0f / dt_eff) : u0;
  }

  /* Ballistic blend. */
  float b = 0.0f;
  if (pt.ballistic != nullptr) b = fmaxf(b, pt.ballistic[p]);
  if (pt.droplet != nullptr) b = fmaxf(b, pt.droplet[p]);
  if (pt.underresolved != nullptr) b = fmaxf(b, pt.underresolved[p]);
  b = fclamp(b, 0.0f, 1.0f);

  const float3 v_move = vmix(v_trace, v_bal, b);
  float3 x_new = vmad(v_move, dt_eff, x0);
  /* Ballistic blend `b` was already applied to `v_dyn` in Stage 04c G2P. */
  float3 v_final = v_dyn;

  const float margin = 0.02f * topo.dx;
  const float strict_excl_margin = 0.25f * topo.dx;
  const float push_eps = fmaxf(1.0e-5f, 0.02f * topo.dx);
  bool hit_collider = false;
  bool hit_is_thin_cloth = false;
  const float3 v_before_col = v_final;
  const float3 x_pre_col = x_new;
  int32_t hit_cid = -1;
  float3 hit_normal = make_float3(0.0f, 0.0f, 1.0f);
  float3 hit_u_sol = make_float3(0.0f, 0.0f, 0.0f);
  auto clamp_col_vel = [](const float3 uv, const float cap = 25.0f) -> float3 {
    if (!isfinite(uv.x) || !isfinite(uv.y) || !isfinite(uv.z)) {
      return make_float3(0.0f, 0.0f, 0.0f);
    }
    const float ulen = vlen(uv);
    return (ulen > cap) ? vmul(uv, cap / ulen) : uv;
  };

  /* 1. Swept mesh BVH triangle contact ONLY when thin-shell triangles (thickness > 0, e.g.
   *    Vellum cloth) exist and particle is within 1.5*dx of the thin collider AABB. Closed
   *    RBD/static colliders use the O(1) sparse-grid phi_solid push-out below with zero BVH. */
  if constexpr (HAS_MESH_COL) {
    if (collision_mode == 1 && mesh_col.enabled && mesh_col.num_tris > 0 && mesh_col.has_thin_tris) {
      const float thin_pad = 1.5f * topo.dx + mesh_col.max_thin_thickness;
      const bool near_thin =
          (x_new.x >= mesh_col.thin_bmin.x - thin_pad && x_new.x <= mesh_col.thin_bmax.x + thin_pad &&
           x_new.y >= mesh_col.thin_bmin.y - thin_pad && x_new.y <= mesh_col.thin_bmax.y + thin_pad &&
           x_new.z >= mesh_col.thin_bmin.z - thin_pad && x_new.z <= mesh_col.thin_bmax.z + thin_pad) ||
          (x0.x >= mesh_col.thin_bmin.x - thin_pad && x0.x <= mesh_col.thin_bmax.x + thin_pad &&
           x0.y >= mesh_col.thin_bmin.y - thin_pad && x0.y <= mesh_col.thin_bmax.y + thin_pad &&
           x0.z >= mesh_col.thin_bmin.z - thin_pad && x0.z <= mesh_col.thin_bmax.z + thin_pad);
      if (near_thin) {
        const float check_r = strict_excl_margin + mesh_col.max_thin_thickness + 0.5f * topo.dx;
        float hit_t;
        float3 hit_n, hit_vel;
        float hit_fric, hit_bounce, hit_stick;
        bool hit_kill;
        float hit_thickness = mesh_col.default_thickness;
        if (bvh_swept_segment_hit(mesh_col,
                                  x0,
                                  x_new,
                                  hit_t,
                                  hit_n,
                                  hit_vel,
                                  hit_fric,
                                  hit_bounce,
                                  hit_stick,
                                  hit_kill,
                                  &hit_thickness,
                                  &hit_cid) &&
            hit_thickness > 1.0e-6f)
        {
          if (hit_kill) {
            pt.alive[p] = 0u;
            pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
            if (has_dead_out != nullptr) *has_dead_out = 1;
            return;
          }
          const float t_clamped = fclamp(hit_t, 0.0f, 1.0f);
          const float3 seg = vsub(x_new, x0);
          const float3 hit_pos = vmad(seg, t_clamped, x0);
          const float3 rem = vmul(seg, 1.0f - t_clamped);
          const float3 rem_t = vmad(hit_n, -fminf(0.0f, vdot(rem, hit_n)), rem);
          const float slip = (1.0f - fclamp(hit_stick, 0.0f, 1.0f)) *
                             (1.0f - fclamp(hit_fric, 0.0f, 1.0f));
          const bool is_thin_cloth = (hit_thickness > 1.0e-6f && hit_cid < 0);
          const float swept_offset = hit_thickness + strict_excl_margin + push_eps;
          x_new = vadd(vmad(hit_n, swept_offset, hit_pos), vmul(rem_t, slip));
          hit_u_sol = clamp_col_vel(hit_vel, is_thin_cloth ? 2.5f : 25.0f);
          d_apply_coulomb_contact(v_final,
                                  hit_u_sol,
                                  hit_n,
                                  hit_fric,
                                  is_thin_cloth ? 0.0f : hit_bounce,
                                  hit_stick,
                                  gravity,
                                  dt_eff,
                                  1.0f,
                                  true,
                                  pt,
                                  p);
          hit_normal = hit_n;
          hit_is_thin_cloth = is_thin_cloth;
          hit_collider = true;
        }
        if (!hit_collider) {
          const DeviceColliderHit near_hit = bvh_sample_mesh(mesh_col, x_new, check_r * check_r);
          if (near_hit.valid && near_hit.thickness > 1.0e-6f && near_hit.phi < strict_excl_margin) {
            if (near_hit.kill) {
              pt.alive[p] = 0u;
              if (has_dead_out != nullptr) *has_dead_out = 1;
              return;
            }
            const bool is_thin_cloth = (near_hit.collider_id < 0);
            const float near_push = fclamp(
                strict_excl_margin + push_eps - near_hit.phi,
                0.0f,
                (is_thin_cloth ? 0.4f : 0.75f) * topo.dx);
            x_new = vmad(near_hit.normal, near_push, x_new);
            hit_u_sol = clamp_col_vel(near_hit.velocity, is_thin_cloth ? 2.5f : 25.0f);
            d_apply_coulomb_contact(v_final,
                                    hit_u_sol,
                                    near_hit.normal,
                                    near_hit.friction,
                                    is_thin_cloth ? 0.0f : near_hit.bounce,
                                    near_hit.stick,
                                    gravity,
                                    dt_eff,
                                    1.0f,
                                    true,
                                    pt,
                                    p);
            hit_cid = near_hit.collider_id;
            hit_normal = near_hit.normal;
            hit_is_thin_cloth = is_thin_cloth;
            hit_collider = true;
          }
        }
      }
    }
  }

  /* 2. Fast O(1) sparse-grid `phi_solid` projection (1-2 grid lookups, zero BVH traversal).
   *    Strictly pushes any particle with phi_s < 0.25*dx out to phi_s >= 0.25*dx along grad(phi_s)
   *    and enforces collider surface velocity. */
  if constexpr (HAS_ADV_EXTRAS) {
    if (phi_solid != nullptr) {
      const float fric_band = 0.65f * topo.dx;
      const float target_m = strict_excl_margin;
      for (int it = 0; it < 2; ++it) {
        const float ps = topo.sample_cell_scalar(phi_solid, x_new, topo.sdf_background);
        if (ps >= target_m) {
          if (it == 0 && !hit_collider && ps < target_m + fric_band &&
              (default_friction > 1.0e-5f || default_stick > 1.0e-5f))
          {
            const float3 g_phi = topo.sample_cell_gradient(phi_solid, x_new, topo.sdf_background);
            const float g_len = vlen(g_phi);
            if (g_len > 1.0e-4f) {
              const float3 n = vmul(g_phi, 1.0f / g_len);
              const float3 u_sol = clamp_col_vel(
                  (solid_vel_cell != nullptr) ?
                      topo.sample_cell_vec3(solid_vel_cell, x_new, make_float3(0, 0, 0)) :
                      make_float3(0, 0, 0));
              const float w_band = 1.0f - fclamp((ps - target_m) / fric_band, 0.0f, 1.0f);
              d_apply_coulomb_contact(v_final,
                                      u_sol,
                                      n,
                                      default_friction,
                                      default_bounce,
                                      default_stick,
                                      gravity,
                                      dt_eff,
                                      w_band,
                                      false,
                                      pt,
                                      p);
            }
          }
          break;
        }
        if (default_kill && ps <= 0.0f) {
          pt.alive[p] = 0u;
          if (has_dead_out != nullptr) *has_dead_out = 1;
          return;
        }
        const float3 g_phi = topo.sample_cell_gradient(phi_solid, x_new, topo.sdf_background);
        const float g_len = vlen(g_phi);
        if (g_len <= 1.0e-4f) {
          break;
        }
        const float3 n = vmul(g_phi, 1.0f / g_len);
        const float max_push = hit_is_thin_cloth ? (0.4f * topo.dx) : (2.5f * topo.dx);
        const float push_dist = fclamp(target_m + push_eps - ps, 0.0f, max_push);
        x_new = vmad(n, push_dist, x_new);
        if (it == 0 && !hit_collider) {
          int32_t step2_cid = -1;
          if (solid_collider_id != nullptr && num_collider_bodies > 0) {
            const int vi = topo.find_voxel(int(floorf((x_pre_col.x - topo.origin.x) * topo.inv_dx)),
                                           int(floorf((x_pre_col.y - topo.origin.y) * topo.inv_dx)),
                                           int(floorf((x_pre_col.z - topo.origin.z) * topo.inv_dx)));
            if (vi >= 0) {
              step2_cid = solid_collider_id[vi];
            }
          }
          const bool step2_thin = mesh_col.enabled && mesh_col.has_thin_tris && (step2_cid < 0);
          const float3 u_sol = clamp_col_vel(
              (solid_vel_cell != nullptr) ?
                  topo.sample_cell_vec3(solid_vel_cell, x_new, make_float3(0, 0, 0)) :
                  make_float3(0, 0, 0),
              step2_thin ? 2.5f : 25.0f);
          d_apply_coulomb_contact(v_final,
                                  u_sol,
                                  n,
                                  default_friction,
                                  step2_thin ? 0.0f : default_bounce,
                                  default_stick,
                                  gravity,
                                  dt_eff,
                                  1.0f,
                                  true,
                                  pt,
                                  p);
          hit_normal = n;
          hit_u_sol = u_sol;
          hit_cid = step2_cid;
          hit_is_thin_cloth = step2_thin;
          hit_collider = true;
        }
      }
    }
  }
  else {
    (void)phi_solid;
    (void)solid_vel_cell;
    (void)has_vdb_col;
    (void)default_friction;
    (void)default_bounce;
    (void)default_stick;
    (void)default_kill;
  }

  /* Airborne / free-surface particle stream impact momentum transfer onto rigid colliders
   * (strictly gated to particles outside continuous liquid where Eulerian pressure is 0). */
  if (hit_collider && d_wrench_accum != nullptr && num_collider_bodies > 0 &&
      particle_mass > 0.0f && inv_total_dt > 0.0f && hit_cid >= 0 &&
      hit_cid < num_collider_bodies)
  {
    const float pf_hit = (phi_surface != nullptr) ?
                             topo.sample_cell_scalar(phi_surface, x_pre_col, 0.0f) :
                             0.0f;
    if (b > 0.5f || pf_hit > 0.65f * topo.dx) {
      float3 dv_imp = vsub(v_before_col, v_final);
      const float dv_len = vlen(dv_imp);
      const float v_rel_max = fminf(10.0f, vlen(vsub(v_before_col, hit_u_sol)));
      if (dv_len > 1.0e-5f && v_rel_max > 0.1f && vdot(dv_imp, hit_normal) < 0.0f &&
          isfinite(dv_imp.x) && isfinite(dv_imp.y) && isfinite(dv_imp.z))
      {
        if (dv_len > v_rel_max) {
          dv_imp = vmul(dv_imp, v_rel_max / dv_len);
        }
        const float3 F_imp = vmul(dv_imp, particle_mass * inv_total_dt);
        const float3 com = (d_collider_coms != nullptr) ? d_collider_coms[hit_cid] :
                                                          make_float3(0.0f, 0.0f, 0.0f);
        const float3 T_imp = vcross(vsub(x_new, com), F_imp);
        atomicAdd(&d_wrench_accum[hit_cid].fx, F_imp.x);
        atomicAdd(&d_wrench_accum[hit_cid].fy, F_imp.y);
        atomicAdd(&d_wrench_accum[hit_cid].fz, F_imp.z);
        atomicAdd(&d_wrench_accum[hit_cid].tx, isfinite(T_imp.x) ? T_imp.x : 0.0f);
        atomicAdd(&d_wrench_accum[hit_cid].ty, isfinite(T_imp.y) ? T_imp.y : 0.0f);
        atomicAdd(&d_wrench_accum[hit_cid].tz, isfinite(T_imp.z) ? T_imp.z : 0.0f);
        atomicAdd(&d_wrench_accum[hit_cid].contacts, 1);
      }
    }
  }

  if (hit_collider && projected_out != nullptr) {
    atomicAdd(projected_out, 1);
  }

  /* 3. Closed container wall clamp and open-wall Kill Outside Domain. */
  if (topo.implicit_box_domain) {
    if (topo.closed_bounds_mask & BOUND_X_NEG) {
      if (x_new.x < topo.domain_min.x + padding) {
        x_new.x = topo.domain_min.x + padding;
        if (v_final.x < 0.0f) v_final.x = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_X_POS) {
      if (x_new.x > topo.domain_max.x - padding) {
        x_new.x = topo.domain_max.x - padding;
        if (v_final.x > 0.0f) v_final.x = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Y_NEG) {
      if (x_new.y < topo.domain_min.y + padding) {
        x_new.y = topo.domain_min.y + padding;
        if (v_final.y < 0.0f) v_final.y = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Y_POS) {
      if (x_new.y > topo.domain_max.y - padding) {
        x_new.y = topo.domain_max.y - padding;
        if (v_final.y > 0.0f) v_final.y = 0.0f;
      }
    }
    if (topo.closed_bounds_mask & BOUND_Z_NEG) {
      if (x_new.z < topo.domain_min.z + padding) {
        x_new.z = topo.domain_min.z + padding;
        if (v_final.z < 0.0f) v_final.z = 0.0f;
        if (has_viscosity && wall_slip < 0.999f) {
          /* Prevent stray isolated viscous droplets from skating on the floor. */
          const float keep = 1.0f - (1.0f - fclamp(wall_slip, 0.0f, 1.0f)) *
                                        fclamp(dt_eff * 24.0f, 0.0f, 0.85f);
          v_final.x *= keep;
          v_final.y *= keep;
        }
      }
    }
    if (topo.closed_bounds_mask & BOUND_Z_POS) {
      if (x_new.z > topo.domain_max.z - padding) {
        x_new.z = topo.domain_max.z - padding;
        if (v_final.z > 0.0f) v_final.z = 0.0f;
      }
    }

    if (kill_outside_domain) {
      const bool out = ((!(topo.closed_bounds_mask & BOUND_X_NEG)) && x_new.x < topo.domain_min.x) ||
                       ((!(topo.closed_bounds_mask & BOUND_X_POS)) && x_new.x > topo.domain_max.x) ||
                       ((!(topo.closed_bounds_mask & BOUND_Y_NEG)) && x_new.y < topo.domain_min.y) ||
                       ((!(topo.closed_bounds_mask & BOUND_Y_POS)) && x_new.y > topo.domain_max.y) ||
                       ((!(topo.closed_bounds_mask & BOUND_Z_NEG)) && x_new.z < topo.domain_min.z) ||
                       ((!(topo.closed_bounds_mask & BOUND_Z_POS)) && x_new.z > topo.domain_max.z);
      if (out) {
        pt.alive[p] = 0u;
        pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
        if (has_dead_out != nullptr) *has_dead_out = 1;
        atomicAdd(killed_domain_out, 1);
        return;
      }
    }
  }
  else if constexpr (HAS_ADV_EXTRAS) {
    if (phi_domain != nullptr) {
      const float pd = topo.domain_sdf_at_world(phi_domain, x_new);
      if (pd > 0.0f) {
        if (kill_outside_domain) {
          pt.alive[p] = 0u;
          pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
          if (has_dead_out != nullptr) *has_dead_out = 1;
          atomicAdd(killed_domain_out, 1);
          return;
        }
        const float3 n = vnorm_safe(topo.sample_cell_gradient(phi_domain, x_new, topo.sdf_background));
        x_new = vmad(n, -(pd + padding), x_new);
        const float vn = vdot(v_final, n);
        if (vn > 0.0f) {
          v_final = vmad(n, -vn, v_final);
        }
      }
    }
  }
  else {
    (void)phi_domain;
  }

  /* 4. Post-advection sink kill (prevents particles advected into sinks surviving to frame output). */
  if constexpr (HAS_ADV_EXTRAS) {
    if (phi_sink != nullptr &&
        topo.sample_cell_scalar(phi_sink, x_new, topo.sdf_background) < 0.0f)
    {
      pt.alive[p] = 0u;
      pt.vel[p] = make_float3(0.0f, 0.0f, 0.0f);
      if (has_dead_out != nullptr) *has_dead_out = 1;
      if (killed_sink_out != nullptr) {
        atomicAdd(killed_sink_out, 1);
      }
      return;
    }
  }
  else {
    (void)phi_sink;
    (void)killed_sink_out;
  }

  pt.pos[p] = x_new;
  pt.vel[p] = v_final;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Narrow-Band & Pressure Eulerian MacCormack Advection (Stage 06)
 * \{ */

__device__ __forceinline__ float3 backtrace_midpoint(const DeviceGridTopo &topo,
                                                     const float *vel_u,
                                                     const float *vel_v,
                                                     const float *vel_w,
                                                     const float3 x0,
                                                     const float dt)
{
  const float3 u0 = topo.sample_mac_vel(vel_u, vel_v, vel_w, x0);
  const float3 x_mid = vmad(u0, -0.5f * dt, x0);
  const float3 u_mid = topo.sample_mac_vel(vel_u, vel_v, vel_w, x_mid);
  return vmad(u_mid, -dt, x0);
}

__global__ void k_advect_cell_scalar_sl(const DeviceGridTopo topo,
                                        const float *vel_u,
                                        const float *vel_v,
                                        const float *vel_w,
                                        const float *src,
                                        float *dst,
                                        const float background,
                                        const float dt,
                                        const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    dst[v] = src[v];
    return;
  }
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt_eff);
  dst[v] = topo.sample_cell_scalar(src, x_back, background);
}

__global__ void k_advect_cell_scalar_mc_bwd_limit(const DeviceGridTopo topo,
                                                  const float *vel_u,
                                                  const float *vel_v,
                                                  const float *vel_w,
                                                  const float *src_orig,
                                                  const float *fwd_sl,
                                                  float *dst,
                                                  const float background,
                                                  const float dt,
                                                  const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    dst[v] = src_orig[v];
    return;
  }
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt_eff);
  float phi_hat, vmin, vmax;
  topo.sample_cell_scalar_minmax(src_orig, x_back, background, phi_hat, vmin, vmax);

  /* Forward trace from x0 by +dt to estimate backward error on fwd_sl. */
  const float3 x_fwd = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, -dt_eff);
  const float phi_orig_hat = topo.sample_cell_scalar(fwd_sl, x_fwd, background);
  const float corrected = phi_hat + 0.5f * (src_orig[v] - phi_orig_hat);
  dst[v] = fclamp(corrected, vmin, vmax);
}

__global__ void k_advect_cell_vec3_sl(const DeviceGridTopo topo,
                                      const float *vel_u,
                                      const float *vel_v,
                                      const float *vel_w,
                                      const float3 *src,
                                      float3 *dst,
                                      const float dt,
                                      const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    dst[v] = src[v];
    return;
  }
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt_eff);
  dst[v] = topo.sample_cell_vec3(src, x_back, make_float3(0, 0, 0));
}

__global__ void k_advect_mac_vel_sl(const DeviceGridTopo topo,
                                    const float *vel_u,
                                    const float *vel_v,
                                    const float *vel_w,
                                    float *dst_u,
                                    float *dst_v,
                                    float *dst_w,
                                    const float dt,
                                    const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float *srcs[3] = {vel_u, vel_v, vel_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    for (int axis = 0; axis < 3; ++axis) {
      dsts[axis][v] = srcs[axis][v];
    }
    return;
  }
  for (int axis = 0; axis < 3; ++axis) {
    const float3 xf = topo.face_pos_world(axis, tid, local);
    const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, dt_eff);
    dsts[axis][v] = topo.sample_mac_axis(axis, srcs[axis], x_back);
  }
}

__global__ void k_advect_mac_vel_mc_limit(const DeviceGridTopo topo,
                                          const float *vel_u,
                                          const float *vel_v,
                                          const float *vel_w,
                                          const float *fwd_u,
                                          const float *fwd_v,
                                          const float *fwd_w,
                                          float *dst_u,
                                          float *dst_v,
                                          float *dst_w,
                                          const float dt,
                                          const float *d_dt_sub = nullptr)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt;
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float *srcs[3] = {vel_u, vel_v, vel_w};
  const float *fwds[3] = {fwd_u, fwd_v, fwd_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  if (d_dt_sub != nullptr && dt_eff <= 1.0e-7f) {
    for (int axis = 0; axis < 3; ++axis) {
      dsts[axis][v] = srcs[axis][v];
    }
    return;
  }
  for (int axis = 0; axis < 3; ++axis) {
    const float3 xf = topo.face_pos_world(axis, tid, local);
    const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, dt_eff);
    float val_hat, vmin, vmax;
    topo.sample_mac_axis_minmax(axis, srcs[axis], x_back, val_hat, vmin, vmax);
    const float3 x_fwd = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, -dt_eff);
    const float back_est = topo.sample_mac_axis(axis, fwds[axis], x_fwd);
    const float corrected = val_hat + 0.5f * (srcs[axis][v] - back_est);
    dsts[axis][v] = fclamp(corrected, vmin, vmax);
  }
}

__global__ void k_clip_and_union_nb_surface(const int total_voxels,
                                            const float *phi_solid,
                                            const float *phi_source,
                                            const float *phi_sink,
                                            float *phi_surface)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  float phi = phi_surface[v];
  if (phi_solid != nullptr) {
    phi = fmaxf(phi, -phi_solid[v]);
  }
  if (phi_source != nullptr) {
    phi = fminf(phi, phi_source[v]);
  }
  if (phi_sink != nullptr) {
    phi = fmaxf(phi, -phi_sink[v]);
  }
  phi_surface[v] = phi;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Reduction Utilities (CFL Max Speed & Viscosity Activity Check)
 * \{ */

__global__ void k_reduce_max_particle_speed(const float3 *vel,
                                            const uint8_t *alive,
                                            const int count,
                                            const int32_t *d_count,
                                            float *max_speed_out)
{
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  const int n = (d_count != nullptr) ? *d_count : count;
  float local_max = 0.0f;
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
    if (alive == nullptr || alive[p] != 0u) {
      local_max = fmaxf(local_max, vlen_sq(vel[p]));
    }
  }
  const float block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
  if (threadIdx.x == 0 && block_max > 0.0f) {
    atomicMaxFloat(max_speed_out, sqrtf(block_max));
  }
}

__global__ void k_reduce_max_grid_speed(const int total_voxels,
                                        const float *vel_u,
                                        const float *vel_v,
                                        const float *vel_w,
                                        float *max_speed_out)
{
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  float local_max = 0.0f;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < total_voxels;
       v += gridDim.x * blockDim.x)
  {
    const float spd = (vel_u[v] * vel_u[v] + vel_v[v] * vel_v[v] + vel_w[v] * vel_w[v]);
    local_max = fmaxf(local_max, spd);
  }
  const float block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
  if (threadIdx.x == 0 && block_max > 0.0f) {
    atomicMaxFloat(max_speed_out, sqrtf(block_max));
  }
}

__global__ void k_reduce_max_float(const int count, const float *vals, float *max_out)
{
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  float local_max = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    local_max = fmaxf(local_max, vals[i]);
  }
  const float block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
  if (threadIdx.x == 0 && block_max > 0.0f) {
    atomicMaxFloat(max_out, block_max);
  }
}

__global__ void k_fill_float(float *dst, const int count, const float val)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = val;
  }
}

__global__ void k_fill_int32(int32_t *dst, const int count, const int32_t val)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = val;
  }
}

__global__ void k_scale_float(
    const float *src, float *dst, const int count, const float s, const float *d_dt_sub = nullptr)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float s_eff = (d_dt_sub != nullptr) ? ((*d_dt_sub) * s) : s;
    dst[i] = src[i] * s_eff;
  }
}

__global__ void k_init_particle_defaults(DeviceParticlesView pt,
                                         const int start_idx,
                                         const int count,
                                         const int64_t base_next_id,
                                         const float default_radius,
                                         const float default_viscosity,
                                         const float default_density,
                                         const bool fill_ids,
                                         const bool fill_src_idx,
                                         const bool fill_radii,
                                         const bool zero_vel,
                                         const bool zero_apic,
                                         const bool fill_age,
                                         const bool zero_vort,
                                         const bool fill_visc,
                                         const bool fill_dens,
                                         const bool zero_div,
                                         const bool zero_drop,
                                         const bool zero_bal,
                                         const bool copy_rest,
                                         const bool copy_rest2)
{
  const int local_i = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = start_idx + local_i;
  if (i >= count) {
    return;
  }
  if (zero_vel) {
    pt.vel[i] = make_float3(0.0f, 0.0f, 0.0f);
  }
  pt.vel_ballistic[i] = pt.vel[i];
  if (fill_ids) {
    pt.id[i] = base_next_id + int64_t(local_i);
  }
  if (fill_src_idx) {
    pt.source_index[i] = i;
  }
  if (fill_radii) {
    pt.radius[i] = default_radius;
  }
  pt.underresolved[i] = 0.0f;
  pt.sourced[i] = 0u;
  pt.alive[i] = 1u;
  if (zero_apic && pt.apic_cx != nullptr) {
    store_half3(pt.apic_cx, i, make_float3(0.0f, 0.0f, 0.0f));
    store_half3(pt.apic_cy, i, make_float3(0.0f, 0.0f, 0.0f));
    store_half3(pt.apic_cz, i, make_float3(0.0f, 0.0f, 0.0f));
  }
  if (fill_age && pt.age != nullptr) {
    pt.age[i] = 0.0f;
    pt.life[i] = 100.0f;
  }
  if (zero_vort && pt.vorticity != nullptr) {
    pt.vorticity[i] = 0.0f;
  }
  if (fill_visc && pt.viscosity != nullptr) {
    pt.viscosity[i] = default_viscosity;
  }
  if (fill_dens && pt.density != nullptr) {
    pt.density[i] = default_density;
  }
  if (zero_div && pt.divergence != nullptr) {
    pt.divergence[i] = 0.0f;
  }
  if (zero_drop && pt.droplet != nullptr) {
    pt.droplet[i] = 0.0f;
  }
  if (zero_bal && pt.ballistic != nullptr) {
    pt.ballistic[i] = 0.0f;
  }
  if (copy_rest && pt.rest != nullptr) {
    pt.rest[i] = pt.pos[i];
  }
  if (copy_rest2 && pt.rest2 != nullptr) {
    pt.rest2[i] = pt.pos[i];
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU FLIP Surface Particle-to-SDF Narrow-Band Kernels
 * \{ */

__global__ void k_surface_compute_bin_keys(const float3 *pos,
                                           const int count,
                                           const float inv_bin_size,
                                           uint64_t *keys_out,
                                           int32_t *idx_out)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const float3 xp = pos[p];
  const int bx = floor_to_int(xp.x * inv_bin_size);
  const int by = floor_to_int(xp.y * inv_bin_size);
  const int bz = floor_to_int(xp.z * inv_bin_size);
  keys_out[p] = pack_tile_key(bx, by, bz);
  idx_out[p] = p;
}

__global__ void k_surface_fill_bin_hash(const uint64_t *unique_keys,
                                        const int num_bins,
                                        uint64_t *hash_keys,
                                        int32_t *hash_ids,
                                        const uint32_t hash_mask)
{
  const int bid = blockIdx.x * blockDim.x + threadIdx.x;
  if (bid >= num_bins) {
    return;
  }
  const uint64_t k = unique_keys[bid];
  uint32_t slot = uint32_t(hash_tile_key(k)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const unsigned long long prev = atomicCAS(
        reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
        static_cast<unsigned long long>(EMPTY_TILE_KEY),
        static_cast<unsigned long long>(k));
    if (prev == EMPTY_TILE_KEY || prev == k) {
      hash_ids[slot] = bid;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

__global__ void k_surface_seed_particle_aabb_tiles(const float3 *sorted_pos,
                                                    const int count,
                                                    const float inv_dx,
                                                    const float r_dil,
                                                    uint64_t *hash_keys,
                                                    const uint32_t hash_mask)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (p < count);
  int tx0 = 0x7FFFFFFF, tx1 = 0, ty0 = 0, ty1 = 0, tz0 = 0, tz1 = 0;
  if (valid) {
    const float3 xp = sorted_pos[p];
    tx0 = floor_div8(floor_to_int((xp.x - r_dil) * inv_dx));
    tx1 = floor_div8(floor_to_int((xp.x + r_dil) * inv_dx));
    ty0 = floor_div8(floor_to_int((xp.y - r_dil) * inv_dx));
    ty1 = floor_div8(floor_to_int((xp.y + r_dil) * inv_dx));
    tz0 = floor_div8(floor_to_int((xp.z - r_dil) * inv_dx));
    tz1 = floor_div8(floor_to_int((xp.z + r_dil) * inv_dx));
  }
  const int lane = threadIdx.x & 31;
  const int p_tx0 = __shfl_up_sync(0xFFFFFFFFu, tx0, 1);
  const int p_tx1 = __shfl_up_sync(0xFFFFFFFFu, tx1, 1);
  const int p_ty0 = __shfl_up_sync(0xFFFFFFFFu, ty0, 1);
  const int p_ty1 = __shfl_up_sync(0xFFFFFFFFu, ty1, 1);
  const int p_tz0 = __shfl_up_sync(0xFFFFFFFFu, tz0, 1);
  const int p_tz1 = __shfl_up_sync(0xFFFFFFFFu, tz1, 1);
  if (!valid || (lane > 0 && tx0 == p_tx0 && tx1 == p_tx1 && ty0 == p_ty0 && ty1 == p_ty1 &&
                 tz0 == p_tz0 && tz1 == p_tz1))
  {
    return;
  }
  for (int tz = tz0; tz <= tz1; ++tz) {
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz));
      }
    }
  }
}

__global__ void k_surface_seed_particle_tiles(const float3 *pos,
                                              const int count,
                                              const float inv_dx,
                                              uint64_t *hash_keys,
                                              const uint32_t hash_mask)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const float3 xp = pos[p];
  const int gi = floor_to_int(xp.x * inv_dx);
  const int gj = floor_to_int(xp.y * inv_dx);
  const int gk = floor_to_int(xp.z * inv_dx);
  insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(floor_div8(gi), floor_div8(gj), floor_div8(gk)));
}

__global__ void k_surface_gather_sorted_particles(const int32_t *sorted_indices,
                                                  const float3 *pos_in,
                                                  const float *rad_in,
                                                  const float default_rad,
                                                  const float min_rad,
                                                  const int count,
                                                  float3 *pos_sorted,
                                                  float *rad_sorted,
                                                  float4 *pos_rad_sorted)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int src = sorted_indices[i];
  const float3 p = pos_in[src];
  const float raw_r = (rad_in != nullptr && rad_in[src] > 1.0e-6f) ? rad_in[src] : default_rad;
  const float r = fmaxf(raw_r, min_rad);
  if (pos_sorted != nullptr) {
    pos_sorted[i] = p;
  }
  if (rad_sorted != nullptr) {
    rad_sorted[i] = r;
  }
  if (pos_rad_sorted != nullptr) {
    pos_rad_sorted[i] = make_float4(p.x, p.y, p.z, r);
  }
}

__device__ __forceinline__ int surface_lookup_bin(const uint64_t *bin_hash_keys,
                                                  const int32_t *bin_hash_ids,
                                                  const uint32_t bin_hash_mask,
                                                  const uint64_t key)
{
  uint32_t slot = uint32_t(hash_tile_key(key)) & bin_hash_mask;
  for (uint32_t probe = 0; probe <= bin_hash_mask; ++probe) {
    const uint64_t existing = bin_hash_keys[slot];
    if (existing == key) {
      return bin_hash_ids[slot];
    }
    if (existing == EMPTY_TILE_KEY) {
      return -1;
    }
    slot = (slot + 1u) & bin_hash_mask;
  }
  return -1;
}

/**
 * Preclassify surface tiles (`0 = exterior (+hb)`, `1 = band`, `2 = deep interior (-hb)`) using
 * 64 sample points `(1,3,5,7)^3` per tile + exact 1-Lipschitz sphere & interior bounds, skipping full
 * 512-voxel SDF evaluation on pure-air and deep-interior tiles!
 */
template<int METHOD>
__global__ void k_surface_preclassify_tiles(const int3 *tile_coords,
                                            const int num_tiles,
                                            const float dx,
                                            const float influence_radius,
                                            const float zb_r_scale,
                                            const float iso,
                                            const float half_band_world,
                                            const float bin_size,
                                            const float inv_bin_size,
                                            const float max_query_radius,
                                            const bool allow_interior_skip,
                                            const float4 *sorted_pos_rad,
                                            const uint64_t *bin_hash_keys,
                                            const int32_t *bin_hash_ids,
                                            const uint32_t bin_hash_mask,
                                            const int32_t *bin_starts,
                                            const int32_t *bin_counts,
                                            float *out_phi_tiles,
                                            uint8_t *out_tile_class,
                                            int32_t *band_tiles,
                                            int32_t *band_count)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const int lane64 = threadIdx.x;
  const int lx = ((lane64 & 3) << 1) + 1;
  const int ly = (((lane64 >> 2) & 3) << 1) + 1;
  const int lz = ((lane64 >> 4) << 1) + 1;

  const int3 tc = tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  const float3 x = make_float3(float(tx0 + lx) * dx,
                               float(ty0 + ly) * dx,
                               float(tz0 + lz) * dx);

  const int bx_lo = floor_to_int((float(tx0) * dx) * inv_bin_size) - 1;
  const int by_lo = floor_to_int((float(ty0) * dx) * inv_bin_size) - 1;
  const int bz_lo = floor_to_int((float(tz0) * dx) * inv_bin_size) - 1;
  const int bx_hi = floor_to_int((float(tx0 + 7) * dx) * inv_bin_size) + 1;
  const int by_hi = floor_to_int((float(ty0 + 7) * dx) * inv_bin_size) + 1;
  const int bz_hi = floor_to_int((float(tz0 + 7) * dx) * inv_bin_size) + 1;
  const int nbx = bx_hi - bx_lo + 1;
  const int nby = by_hi - by_lo + 1;
  const int nbz = bz_hi - bz_lo + 1;
  const bool use_smem_bins = (nbx > 0 && nbx <= 9 && nby > 0 && nby <= 9 && nbz > 0 && nbz <= 9);

  const float3 t_min = make_float3(float(tx0 + 1) * dx, float(ty0 + 1) * dx, float(tz0 + 1) * dx);
  const float3 t_max = make_float3(float(tx0 + 7) * dx, float(ty0 + 7) * dx, float(tz0 + 7) * dx);
  const float R = influence_radius;
  const float R_sq = R * R;
  const float inv_R_sq = 1.0f / fmaxf(1.0e-12f, R_sq);
  const float ext_r = max_query_radius + 1.85f * dx;
  const float ext_sq = ext_r * ext_r;

  constexpr int MAX_NE_BINS = 256;
  constexpr int PT_CHUNK = 256;
  __shared__ int32_t s_ne_s[MAX_NE_BINS];
  __shared__ int32_t s_ne_cnt[MAX_NE_BINS];
  __shared__ int32_t s_ne_off[MAX_NE_BINS + 1];
  __shared__ float4 s_pts[PT_CHUNK];
  __shared__ int32_t s_num_ne;
  __shared__ int32_t s_pts_n;
  __shared__ int s_all_ext;
  __shared__ int s_all_int;

  if (lane64 == 0) {
    s_num_ne = 0;
    s_pts_n = 0;
    s_all_ext = 1;
    s_all_int = allow_interior_skip ? 1 : 0;
  }
  __syncthreads();

  if (use_smem_bins) {
    const int tot_b = nbx * nby * nbz;
    for (int idx = lane64; idx < tot_b; idx += 64) {
      const int ox = idx % nbx;
      const int oy = (idx / nbx) % nby;
      const int oz = idx / (nbx * nby);
      const int bx = bx_lo + ox;
      const int by = by_lo + oy;
      const int bz = bz_lo + oz;
      const float bmin_x = float(bx) * bin_size;
      const float bmin_y = float(by) * bin_size;
      const float bmin_z = float(bz) * bin_size;
      const float dx_b = fmaxf(fmaxf(bmin_x - t_max.x, 0.0f), t_min.x - (bmin_x + bin_size));
      const float dy_b = fmaxf(fmaxf(bmin_y - t_max.y, 0.0f), t_min.y - (bmin_y + bin_size));
      const float dz_b = fmaxf(fmaxf(bmin_z - t_max.z, 0.0f), t_min.z - (bmin_z + bin_size));
      if (dx_b * dx_b + dy_b * dy_b + dz_b * dz_b > ext_sq) {
        continue;
      }
      const int bid = surface_lookup_bin(
          bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
      if (bid >= 0) {
        const int cnt = bin_counts[bid];
        if (cnt > 0) {
          const int slot = atomicAdd(&s_num_ne, 1);
          if (slot < MAX_NE_BINS) {
            s_ne_s[slot] = bin_starts[bid];
            s_ne_cnt[slot] = cnt;
          }
        }
      }
    }
    __syncthreads();
    if (s_num_ne == 0) {
      const int tile_base = tid << 9;
      for (int k = 0; k < 8; ++k) {
        out_phi_tiles[tile_base + (k << 6) + lane64] = half_band_world;
      }
      if (lane64 == 0) {
        out_tile_class[tid] = 0u;
      }
      return;
    }
  }

  float min_sphere = half_band_world + 4.0f * dx;
  float min_dsq = 1.0e30f;
  float sum_w = 0.0f;
  float3 sum_pos = make_float3(0.0f, 0.0f, 0.0f);
  float sum_r = 0.0f;

  const int n_ne_raw = s_num_ne;
  if (use_smem_bins && n_ne_raw <= MAX_NE_BINS) {
    if (lane64 < 32) {
      int run = 0;
      for (int b = 0; b < n_ne_raw; b += 32) {
        const int i = b + lane64;
        const int c = (i < n_ne_raw) ? s_ne_cnt[i] : 0;
        int exc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int n = __shfl_up_sync(0xFFFFFFFFu, exc, d);
          if (lane64 >= d) {
            exc += n;
          }
        }
        if (i < n_ne_raw) {
          s_ne_off[i] = run + (exc - c);
        }
        run += __shfl_sync(0xFFFFFFFFu, exc, 31);
      }
      if (lane64 == 0) {
        s_ne_off[n_ne_raw] = run;
      }
    }
    __syncthreads();

    const int total_pts = s_ne_off[n_ne_raw];
    for (int c_base = 0; c_base < total_pts; c_base += PT_CHUNK) {
      for (int step = 0; step < 4; ++step) {
        const int g_i = c_base + (step << 6) + lane64;
        bool keep = false;
        float4 pr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g_i < total_pts) {
          int lo = 0;
          int hi = n_ne_raw - 1;
          while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (s_ne_off[mid] <= g_i) {
              lo = mid;
            }
            else {
              hi = mid - 1;
            }
          }
          pr = sorted_pos_rad[s_ne_s[lo] + (g_i - s_ne_off[lo])];
          const float dx_t = fmaxf(fmaxf(t_min.x - pr.x, 0.0f), pr.x - t_max.x);
          const float dy_t = fmaxf(fmaxf(t_min.y - pr.y, 0.0f), pr.y - t_max.y);
          const float dz_t = fmaxf(fmaxf(t_min.z - pr.z, 0.0f), pr.z - t_max.z);
          keep = (dx_t * dx_t + dy_t * dy_t + dz_t * dz_t <= ext_sq);
        }
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, keep);
        if (wmask != 0u) {
          const int lane = lane64 & 31;
          const int lead = __ffs(wmask) - 1;
          const int w_cnt = __popc(wmask);
          const int w_rank = __popc(wmask & ((1u << lane) - 1u));
          int w_base = 0;
          if (lane == lead) {
            w_base = atomicAdd(&s_pts_n, w_cnt);
          }
          w_base = __shfl_sync(0xFFFFFFFFu, w_base, lead);
          if (keep) {
            s_pts[w_base + w_rank] = pr;
          }
        }
      }
      __syncthreads();

      const int n_p = s_pts_n;
      for (int k = 0; k < n_p; ++k) {
        const float4 pr = s_pts[k];
        const float3 p = make_float3(pr.x, pr.y, pr.z);
        const float r = pr.w;
        const float dsq = vlen_sq(vsub(x, p));
        min_dsq = fminf(min_dsq, dsq);
        const float thresh = min_sphere + r;
        if (thresh > 0.0f && dsq < thresh * thresh) {
          const float dsph = sqrtf(dsq) - r;
          if (dsph < min_sphere) {
            min_sphere = dsph;
          }
        }
        if constexpr (METHOD == 1) {
          if (dsq < R_sq) {
            const float u = 1.0f - dsq * inv_R_sq;
            const float wk = u * u * u;
            sum_w += wk;
            sum_pos = vmad(p, wk, sum_pos);
            sum_r += r * wk;
          }
        }
      }
      if (c_base + PT_CHUNK < total_pts) {
        __syncthreads();
        if (lane64 == 0) {
          s_pts_n = 0;
        }
        __syncthreads();
      }
    }
  }
  else {
    const int bx0 = floor_to_int(x.x * inv_bin_size);
    const int by0 = floor_to_int(x.y * inv_bin_size);
    const int bz0 = floor_to_int(x.z * inv_bin_size);
    constexpr int ord1[3] = {0, -1, 1};
    for (int iz = 0; iz < 3; ++iz) {
      const int bz = bz0 + ord1[iz];
      const float bmin_z = float(bz) * bin_size;
      const float dz_box = fmaxf(fmaxf(bmin_z - x.z, 0.0f), x.z - (bmin_z + bin_size));
      if (dz_box * dz_box > ext_sq) {
        continue;
      }
      for (int iy = 0; iy < 3; ++iy) {
        const int by = by0 + ord1[iy];
        const float bmin_y = float(by) * bin_size;
        const float dy_box = fmaxf(fmaxf(bmin_y - x.y, 0.0f), x.y - (bmin_y + bin_size));
        const float dyz_sq = dz_box * dz_box + dy_box * dy_box;
        if (dyz_sq > ext_sq) {
          continue;
        }
        for (int ix = 0; ix < 3; ++ix) {
          const int bx = bx0 + ord1[ix];
          const float bmin_x = float(bx) * bin_size;
          const float dx_box = fmaxf(fmaxf(bmin_x - x.x, 0.0f), x.x - (bmin_x + bin_size));
          if (dyz_sq + dx_box * dx_box > ext_sq) {
            continue;
          }
          const int bid = surface_lookup_bin(
              bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
          if (bid < 0) {
            continue;
          }
          const int s = bin_starts[bid];
          const int e = s + bin_counts[bid];
          for (int k = s; k < e; ++k) {
            const float4 pr = sorted_pos_rad[k];
            const float3 p = make_float3(pr.x, pr.y, pr.z);
            const float r = pr.w;
            const float dsq = vlen_sq(vsub(x, p));
            min_dsq = fminf(min_dsq, dsq);
            const float thresh = min_sphere + r;
            if (thresh > 0.0f && dsq < thresh * thresh) {
              const float dsph = sqrtf(dsq) - r;
              min_sphere = fminf(min_sphere, dsph);
            }
            if constexpr (METHOD == 1) {
              if (dsq < R_sq) {
                const float u = 1.0f - dsq * inv_R_sq;
                const float wk = u * u * u;
                sum_w += wk;
                sum_pos = vmad(p, wk, sum_pos);
                sum_r += r * wk;
              }
            }
          }
        }
      }
    }
  }

  const float R_ext = R + 1.85f * dx;
  const bool is_ext = (min_sphere > iso + 1.85f * dx) &&
                      (METHOD == 0 || min_dsq > R_ext * R_ext);
  bool is_int = false;
  if (allow_interior_skip && min_sphere < iso - 1.85f * dx) {
    if constexpr (METHOD == 0) {
      is_int = true;
    }
    else if (sum_w > 2.5f) {
      const float inv_w = 1.0f / sum_w;
      const float3 x_bar = vmul(sum_pos, inv_w);
      const float r_bar = sum_r * inv_w;
      const float phi_avg = vlen(vsub(x, x_bar)) - zb_r_scale * r_bar;
      is_int = (phi_avg < iso - fmaxf(3.0f * dx, 0.75f * R));
    }
  }

  if (!is_ext) {
    s_all_ext = 0;
  }
  if (!is_int) {
    s_all_int = 0;
  }
  __syncthreads();

  if (s_all_ext != 0 || s_all_int != 0) {
    const float fill_val = (s_all_int != 0) ? -half_band_world : half_band_world;
    const int tile_base = tid << 9;
    for (int k = 0; k < 8; ++k) {
      out_phi_tiles[tile_base + (k << 6) + lane64] = fill_val;
    }
    if (lane64 == 0) {
      out_tile_class[tid] = (s_all_int != 0) ? 2u : 0u;
    }
    return;
  }

  if (lane64 == 0) {
    out_tile_class[tid] = 1u;
    const int slot = atomicAdd(band_count, 1);
    band_tiles[slot] = tid;
  }
}

/**
 * Evaluate Spherical (`METHOD=0`) or Zhu-Bridson AveragePosition (`METHOD=1`) on pre-filtered band tiles
 * with 128-bit coalesced `float4` particle loads and 3x3x3 SMEM bins (`bin_search_rad = 1`).
 */
template<int METHOD>
__global__ void k_surface_eval_sdf_band_tiles(const int3 *tile_coords,
                                              const int32_t *band_tiles,
                                              const int32_t *band_count,
                                              const float dx,
                                              const float influence_radius,
                                              const float zb_r_scale,
                                              const float half_band_world,
                                              const float bin_size,
                                              const float inv_bin_size,
                                              const float max_query_radius,
                                              const float4 *sorted_pos_rad,
                                              const uint64_t *bin_hash_keys,
                                              const int32_t *bin_hash_ids,
                                              const uint32_t bin_hash_mask,
                                              const int32_t *bin_starts,
                                              const int32_t *bin_counts,
                                              float *out_phi_tiles)
{
  const int bid_idx = blockIdx.x;
  if (bid_idx >= *band_count) {
    return;
  }
  const int tid = band_tiles[bid_idx];
  const int t_blk = threadIdx.x;
  const int warp = t_blk >> 5;
  const int lane = t_blk & 31;
  const int bx_w = warp >> 2;
  const int by_w = (warp >> 1) & 1;
  const int bz_w = warp & 1;
  const int lx = (bx_w << 1) | (lane >> 4);
  const int ly = (by_w << 2) | ((lane >> 2) & 3);
  const int lz = (bz_w << 2) | (lane & 3);
  const int ovdb_loc = (lx << 6) | (ly << 3) | lz;

  const int3 tc = tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  const float3 x = make_float3(float(tx0 + lx) * dx,
                               float(ty0 + ly) * dx,
                               float(tz0 + lz) * dx);
  const float3 w_min = make_float3(
      float(tx0 + (bx_w << 1)) * dx, float(ty0 + (by_w << 2)) * dx, float(tz0 + (bz_w << 2)) * dx);
  const float3 w_max = make_float3(float(tx0 + (bx_w << 1) + 1) * dx,
                                   float(ty0 + (by_w << 2) + 3) * dx,
                                   float(tz0 + (bz_w << 2) + 3) * dx);

  const int bx_lo = floor_to_int((float(tx0) * dx) * inv_bin_size) - 1;
  const int by_lo = floor_to_int((float(ty0) * dx) * inv_bin_size) - 1;
  const int bz_lo = floor_to_int((float(tz0) * dx) * inv_bin_size) - 1;
  const int bx_hi = floor_to_int((float(tx0 + 7) * dx) * inv_bin_size) + 1;
  const int by_hi = floor_to_int((float(ty0 + 7) * dx) * inv_bin_size) + 1;
  const int bz_hi = floor_to_int((float(tz0 + 7) * dx) * inv_bin_size) + 1;
  const int nbx = bx_hi - bx_lo + 1;
  const int nby = by_hi - by_lo + 1;
  const int nbz = bz_hi - bz_lo + 1;
  const bool use_smem_bins = (nbx > 0 && nbx <= 9 && nby > 0 && nby <= 9 && nbz > 0 && nbz <= 9);

  const float3 t_min = make_float3(float(tx0) * dx, float(ty0) * dx, float(tz0) * dx);
  const float3 t_max = make_float3(float(tx0 + 7) * dx, float(ty0 + 7) * dx, float(tz0 + 7) * dx);

  const float R = influence_radius;
  const float R_sq = R * R;
  const float inv_R_sq = 1.0f / fmaxf(1.0e-12f, R_sq);
  const float query_sq = max_query_radius * max_query_radius;

  constexpr int MAX_NE_BINS = 256;
  constexpr int PT_CHUNK = 512;
  __shared__ int32_t s_ne_s[MAX_NE_BINS];
  __shared__ int32_t s_ne_cnt[MAX_NE_BINS];
  __shared__ int32_t s_ne_off[MAX_NE_BINS + 1];
  __shared__ float4 s_pts[PT_CHUNK];
  __shared__ int32_t s_num_ne;
  __shared__ int32_t s_pts_n;

  if (t_blk == 0) {
    s_num_ne = 0;
    s_pts_n = 0;
  }
  __syncthreads();

  if (use_smem_bins) {
    const int tot_b = nbx * nby * nbz;
    for (int idx = t_blk; idx < tot_b; idx += TILE_VOXELS) {
      const int ox = idx % nbx;
      const int oy = (idx / nbx) % nby;
      const int oz = idx / (nbx * nby);
      const int bx = bx_lo + ox;
      const int by = by_lo + oy;
      const int bz = bz_lo + oz;
      const float bmin_x = float(bx) * bin_size;
      const float bmin_y = float(by) * bin_size;
      const float bmin_z = float(bz) * bin_size;
      const float dx_b = fmaxf(fmaxf(bmin_x - t_max.x, 0.0f), t_min.x - (bmin_x + bin_size));
      const float dy_b = fmaxf(fmaxf(bmin_y - t_max.y, 0.0f), t_min.y - (bmin_y + bin_size));
      const float dz_b = fmaxf(fmaxf(bmin_z - t_max.z, 0.0f), t_min.z - (bmin_z + bin_size));
      if (dx_b * dx_b + dy_b * dy_b + dz_b * dz_b > query_sq) {
        continue;
      }
      const int bid = surface_lookup_bin(
          bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
      if (bid >= 0) {
        const int cnt = bin_counts[bid];
        if (cnt > 0) {
          const int slot = atomicAdd(&s_num_ne, 1);
          if (slot < MAX_NE_BINS) {
            s_ne_s[slot] = bin_starts[bid];
            s_ne_cnt[slot] = cnt;
          }
        }
      }
    }
    __syncthreads();
  }

  float min_sphere = half_band_world;
  float sum_w = 0.0f;
  float3 sum_pos = make_float3(0.0f, 0.0f, 0.0f);
  float sum_r = 0.0f;
  if constexpr (METHOD == 0) {
    (void)sum_r;
  }

  const int n_ne_raw = s_num_ne;
  if (use_smem_bins && n_ne_raw == 0) {
    out_phi_tiles[(tid << 9) | ovdb_loc] = half_band_world;
    return;
  }

  if (use_smem_bins && n_ne_raw <= MAX_NE_BINS) {
    if (t_blk < 32) {
      int run = 0;
      for (int b = 0; b < n_ne_raw; b += 32) {
        const int i = b + t_blk;
        const int c = (i < n_ne_raw) ? s_ne_cnt[i] : 0;
        int exc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int n = __shfl_up_sync(0xFFFFFFFFu, exc, d);
          if (t_blk >= d) {
            exc += n;
          }
        }
        if (i < n_ne_raw) {
          s_ne_off[i] = run + (exc - c);
        }
        run += __shfl_sync(0xFFFFFFFFu, exc, 31);
      }
      if (t_blk == 0) {
        s_ne_off[n_ne_raw] = run;
      }
    }
    __syncthreads();

    const int total_pts = s_ne_off[n_ne_raw];
    for (int c_base = 0; c_base < total_pts; c_base += PT_CHUNK) {
      const int g_i = c_base + t_blk;
      bool keep = false;
      float4 pr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (g_i < total_pts) {
        int lo = 0;
        int hi = n_ne_raw - 1;
        while (lo < hi) {
          const int mid = (lo + hi + 1) >> 1;
          if (s_ne_off[mid] <= g_i) {
            lo = mid;
          }
          else {
            hi = mid - 1;
          }
        }
        pr = sorted_pos_rad[s_ne_s[lo] + (g_i - s_ne_off[lo])];
        const float dx_t = fmaxf(fmaxf(t_min.x - pr.x, 0.0f), pr.x - t_max.x);
        const float dy_t = fmaxf(fmaxf(t_min.y - pr.y, 0.0f), pr.y - t_max.y);
        const float dz_t = fmaxf(fmaxf(t_min.z - pr.z, 0.0f), pr.z - t_max.z);
        keep = (dx_t * dx_t + dy_t * dy_t + dz_t * dz_t <= query_sq);
      }
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, keep);
      if (wmask != 0u) {
        const int lead = __ffs(wmask) - 1;
        const int w_cnt = __popc(wmask);
        const int w_rank = __popc(wmask & ((1u << lane) - 1u));
        int w_base = 0;
        if (lane == lead) {
          w_base = atomicAdd(&s_pts_n, w_cnt);
        }
        w_base = __shfl_sync(0xFFFFFFFFu, w_base, lead);
        if (keep) {
          s_pts[w_base + w_rank] = pr;
        }
      }
      __syncthreads();

      const int n_p = s_pts_n;
      for (int k_base = 0; k_base < n_p; k_base += 32) {
        const int k_i = k_base + lane;
        bool w_hit = false;
        if (k_i < n_p) {
          const float4 p_test = s_pts[k_i];
          const float dx_w = fmaxf(fmaxf(w_min.x - p_test.x, 0.0f), p_test.x - w_max.x);
          const float dy_w = fmaxf(fmaxf(w_min.y - p_test.y, 0.0f), p_test.y - w_max.y);
          const float dz_w = fmaxf(fmaxf(w_min.z - p_test.z, 0.0f), p_test.z - w_max.z);
          w_hit = (dx_w * dx_w + dy_w * dy_w + dz_w * dz_w <= query_sq);
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, w_hit);
        while (m != 0u) {
          const int bit = __ffs(m) - 1;
          m &= m - 1u;
          const float4 pt_k = s_pts[k_base + bit];
          const float dxp = x.x - pt_k.x;
          const float dyp = x.y - pt_k.y;
          const float dzp = x.z - pt_k.z;
          const float dsq = dxp * dxp + dyp * dyp + dzp * dzp;
          if (dsq > query_sq) {
            continue;
          }
          const float r = pt_k.w;
          const float thresh = min_sphere + r;
          if (thresh > 0.0f && dsq < thresh * thresh) {
            const float dsph = sqrtf(dsq) - r;
            if (dsph < min_sphere) {
              min_sphere = dsph;
            }
          }
          if constexpr (METHOD == 1) {
            if (dsq < R_sq) {
              const float u = 1.0f - dsq * inv_R_sq;
              const float wk = u * u * u;
              sum_w += wk;
              sum_pos.x = fmaf(pt_k.x, wk, sum_pos.x);
              sum_pos.y = fmaf(pt_k.y, wk, sum_pos.y);
              sum_pos.z = fmaf(pt_k.z, wk, sum_pos.z);
              sum_r = fmaf(r, wk, sum_r);
            }
          }
        }
      }
      if (c_base + PT_CHUNK < total_pts) {
        __syncthreads();
        if (t_blk == 0) {
          s_pts_n = 0;
        }
        __syncthreads();
      }
    }
  }
  else {
    const int bx0 = floor_to_int(x.x * inv_bin_size);
    const int by0 = floor_to_int(x.y * inv_bin_size);
    const int bz0 = floor_to_int(x.z * inv_bin_size);
    constexpr int ord1[3] = {0, -1, 1};
    for (int iz = 0; iz < 3; ++iz) {
      const int bz = bz0 + ord1[iz];
      const float bmin_z = float(bz) * bin_size;
      const float dz_box = fmaxf(fmaxf(bmin_z - x.z, 0.0f), x.z - (bmin_z + bin_size));
      if (dz_box * dz_box > query_sq) {
        continue;
      }
      for (int iy = 0; iy < 3; ++iy) {
        const int by = by0 + ord1[iy];
        const float bmin_y = float(by) * bin_size;
        const float dy_box = fmaxf(fmaxf(bmin_y - x.y, 0.0f), x.y - (bmin_y + bin_size));
        const float dyz_sq = dz_box * dz_box + dy_box * dy_box;
        if (dyz_sq > query_sq) {
          continue;
        }
        for (int ix = 0; ix < 3; ++ix) {
          const int bx = bx0 + ord1[ix];
          const float bmin_x = float(bx) * bin_size;
          const float dx_box = fmaxf(fmaxf(bmin_x - x.x, 0.0f), x.x - (bmin_x + bin_size));
          if (dyz_sq + dx_box * dx_box > query_sq) {
            continue;
          }
          const int bid = surface_lookup_bin(
              bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
          if (bid < 0) {
            continue;
          }
          const int s = bin_starts[bid];
          const int e = s + bin_counts[bid];
          for (int k = s; k < e; ++k) {
            const float4 pr = sorted_pos_rad[k];
            const float3 p = make_float3(pr.x, pr.y, pr.z);
            const float3 dvec = vsub(x, p);
            const float dsq = vlen_sq(dvec);
            if (dsq > query_sq) {
              continue;
            }
            const float r = pr.w;
            const float thresh = min_sphere + r;
            if (thresh > 0.0f && dsq < thresh * thresh) {
              const float dsph = sqrtf(dsq) - r;
              if (dsph < min_sphere) {
                min_sphere = dsph;
              }
            }
            if constexpr (METHOD == 1) {
              if (dsq < R_sq) {
                const float u = 1.0f - dsq * inv_R_sq;
                const float wk = u * u * u;
                sum_w += wk;
                sum_pos = vmad(p, wk, sum_pos);
                sum_r += r * wk;
              }
            }
          }
        }
      }
    }
  }

  float phi = min_sphere;
  if constexpr (METHOD == 1) {
    if (sum_w > 1.0e-6f) {
      const float inv_w = 1.0f / sum_w;
      const float3 x_bar = vmul(sum_pos, inv_w);
      const float r_bar = sum_r * inv_w;
      const float phi_avg = vlen(vsub(x, x_bar)) - zb_r_scale * r_bar;
      const float alpha = fclamp(sum_w, 0.0f, 1.0f);
      phi = (1.0f - alpha) * min_sphere + alpha * phi_avg;
    }
  }
  out_phi_tiles[(tid << 9) | ovdb_loc] = fclamp(phi, -half_band_world, half_band_world);
}

/**
 * Evaluate Spherical or Zhu-Bridson AveragePosition narrow-band SDF directly into OpenVDB
 * leaf voxel order (`(lx << 6) | (ly << 3) | lz`), classifying tiles as:
 *   0 = exterior (+bg), 1 = active narrow-band leaf, 2 = deep interior (-bg constant tile).
 */
__global__ void k_surface_eval_sdf_tiles(const int3 *tile_coords,
                                         const int num_tiles,
                                         const float dx,
                                         const int method,
                                         const float influence_radius,
                                         const float zb_r_scale,
                                         const float half_band_world,
                                         const float bin_size,
                                         const float inv_bin_size,
                                         const int bin_search_rad,
                                         const float max_query_radius,
                                         const float3 *sorted_pos,
                                         const float *sorted_rad,
                                         const uint64_t *bin_hash_keys,
                                         const int32_t *bin_hash_ids,
                                         const uint32_t bin_hash_mask,
                                         const int32_t *bin_starts,
                                         const int32_t *bin_counts,
                                         float *out_phi_tiles,
                                         uint64_t *out_active_masks,
                                         uint8_t *out_tile_class)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const int ovdb_loc = threadIdx.x;
  const int lx = (ovdb_loc >> 6) & 7;
  const int ly = (ovdb_loc >> 3) & 7;
  const int lz = ovdb_loc & 7;

  const int3 tc = tile_coords[tid];
  const int tx0 = tc.x << 3;
  const int ty0 = tc.y << 3;
  const int tz0 = tc.z << 3;
  const float3 x = make_float3(float(tx0 + lx) * dx,
                               float(ty0 + ly) * dx,
                               float(tz0 + lz) * dx);

  const int bx_lo = floor_to_int((float(tx0) * dx) * inv_bin_size) - bin_search_rad;
  const int by_lo = floor_to_int((float(ty0) * dx) * inv_bin_size) - bin_search_rad;
  const int bz_lo = floor_to_int((float(tz0) * dx) * inv_bin_size) - bin_search_rad;
  const int bx_hi = floor_to_int((float(tx0 + 7) * dx) * inv_bin_size) + bin_search_rad;
  const int by_hi = floor_to_int((float(ty0 + 7) * dx) * inv_bin_size) + bin_search_rad;
  const int bz_hi = floor_to_int((float(tz0 + 7) * dx) * inv_bin_size) + bin_search_rad;
  const int nbx = bx_hi - bx_lo + 1;
  const int nby = by_hi - by_lo + 1;
  const int nbz = bz_hi - bz_lo + 1;
  const bool use_smem_bins = (nbx > 0 && nbx <= 9 && nby > 0 && nby <= 9 && nbz > 0 && nbz <= 9);

  __shared__ int32_t s_bin_s[729];
  __shared__ int32_t s_bin_e[729];
  __shared__ int s_has_pts;
  if (use_smem_bins) {
    if (ovdb_loc == 0) {
      s_has_pts = 0;
    }
    __syncthreads();
    const int tot_b = nbx * nby * nbz;
    for (int idx = ovdb_loc; idx < tot_b; idx += TILE_VOXELS) {
      const int ox = idx % nbx;
      const int oy = (idx / nbx) % nby;
      const int oz = idx / (nbx * nby);
      const int bid = surface_lookup_bin(bin_hash_keys,
                                         bin_hash_ids,
                                         bin_hash_mask,
                                         pack_tile_key(bx_lo + ox, by_lo + oy, bz_lo + oz));
      if (bid >= 0) {
        const int st = bin_starts[bid];
        const int cnt = bin_counts[bid];
        s_bin_s[idx] = st;
        s_bin_e[idx] = st + cnt;
        if (cnt > 0) {
          s_has_pts = 1;
        }
      }
      else {
        s_bin_s[idx] = 0;
        s_bin_e[idx] = 0;
      }
    }
    __syncthreads();
    if (s_has_pts == 0) {
      out_phi_tiles[(tid << 9) | ovdb_loc] = half_band_world;
      if (ovdb_loc < 8) {
        out_active_masks[tid * 8 + ovdb_loc] = 0ULL;
      }
      if (ovdb_loc == 0) {
        out_tile_class[tid] = 0u;
      }
      return;
    }
  }

  const int bx0 = floor_to_int(x.x * inv_bin_size);
  const int by0 = floor_to_int(x.y * inv_bin_size);
  const int bz0 = floor_to_int(x.z * inv_bin_size);

  const float R = influence_radius;
  const float R_sq = R * R;
  const float inv_R_sq = 1.0f / fmaxf(1.0e-12f, R_sq);
  const float query_sq = max_query_radius * max_query_radius;

  float min_sphere = half_band_world;
  float sum_w = 0.0f;
  float3 sum_pos = make_float3(0.0f, 0.0f, 0.0f);
  float sum_r = 0.0f;
  (void)sum_r;

  constexpr int ord1[3] = {0, -1, 1};
  const int n_span = (bin_search_rad << 1) + 1;
  for (int iz = 0; iz < n_span; ++iz) {
    const int dz = (bin_search_rad == 1) ? ord1[iz] : (iz - bin_search_rad);
    const int bz = bz0 + dz;
    const float bmin_z = float(bz) * bin_size;
    const float bmax_z = bmin_z + bin_size;
    const float dz_box = fmaxf(fmaxf(bmin_z - x.z, 0.0f), x.z - bmax_z);
    if (dz_box * dz_box > query_sq) {
      continue;
    }
    for (int iy = 0; iy < n_span; ++iy) {
      const int dy = (bin_search_rad == 1) ? ord1[iy] : (iy - bin_search_rad);
      const int by = by0 + dy;
      const float bmin_y = float(by) * bin_size;
      const float bmax_y = bmin_y + bin_size;
      const float dy_box = fmaxf(fmaxf(bmin_y - x.y, 0.0f), x.y - bmax_y);
      const float dyz_sq = dz_box * dz_box + dy_box * dy_box;
      if (dyz_sq > query_sq) {
        continue;
      }
      for (int ix = 0; ix < n_span; ++ix) {
        const int dx_i = (bin_search_rad == 1) ? ord1[ix] : (ix - bin_search_rad);
        const int bx = bx0 + dx_i;
        const float bmin_x = float(bx) * bin_size;
        const float bmax_x = bmin_x + bin_size;
        const float dx_box = fmaxf(fmaxf(bmin_x - x.x, 0.0f), x.x - bmax_x);
        if (dyz_sq + dx_box * dx_box > query_sq) {
          continue;
        }
        int s = 0;
        int e = 0;
        if (use_smem_bins && uint32_t(bx - bx_lo) < uint32_t(nbx) &&
            uint32_t(by - by_lo) < uint32_t(nby) && uint32_t(bz - bz_lo) < uint32_t(nbz))
        {
          const int slot = ((bz - bz_lo) * nby + (by - by_lo)) * nbx + (bx - bx_lo);
          s = s_bin_s[slot];
          e = s_bin_e[slot];
        }
        else {
          const int bid = surface_lookup_bin(
              bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
          if (bid < 0) {
            continue;
          }
          s = bin_starts[bid];
          e = s + bin_counts[bid];
        }
        for (int k = s; k < e; ++k) {
          const float3 p = sorted_pos[k];
          const float3 dvec = vsub(x, p);
          const float dsq = vlen_sq(dvec);
          if (dsq > query_sq) {
            continue;
          }
          const float r = sorted_rad[k];
          const float thresh = min_sphere + r;
          if (thresh > 0.0f && dsq < thresh * thresh) {
            const float dsph = sqrtf(dsq) - r;
            if (dsph < min_sphere) {
              min_sphere = dsph;
            }
          }
          if (method == 1 && dsq < R_sq) {
            const float u = 1.0f - dsq * inv_R_sq;
            const float wk = u * u * u;
            sum_w += wk;
            sum_pos = vmad(p, wk, sum_pos);
            sum_r += r * wk;
          }
        }
      }
    }
  }

  float phi = min_sphere;
  if (method == 1 && sum_w > 1.0e-6f) {
    const float inv_w = 1.0f / sum_w;
    const float3 x_bar = vmul(sum_pos, inv_w);
    const float r_bar = sum_r * inv_w;
    const float phi_avg = vlen(vsub(x, x_bar)) - zb_r_scale * r_bar;
    const float alpha = fclamp(sum_w, 0.0f, 1.0f);
    phi = (1.0f - alpha) * min_sphere + alpha * phi_avg;
  }

  phi = fclamp(phi, -half_band_world, half_band_world);
  out_phi_tiles[(tid << 9) | ovdb_loc] = phi;

  __shared__ uint32_t s_words32[16];
  __shared__ int s_any_band;
  __shared__ int s_any_interior;
  __shared__ int s_any_exterior;
  if (ovdb_loc < 16) {
    s_words32[ovdb_loc] = 0u;
  }
  if (ovdb_loc == 0) {
    s_any_band = 0;
    s_any_interior = 0;
    s_any_exterior = 0;
  }
  __syncthreads();

  const bool is_band = (phi > -half_band_world * 0.9999f) && (phi < half_band_world * 0.9999f);
  if (is_band) {
    atomicOr(&s_words32[ovdb_loc >> 5], 1u << (ovdb_loc & 31));
    s_any_band = 1;
  }
  else if (phi <= -half_band_world * 0.9999f) {
    s_any_interior = 1;
  }
  else {
    s_any_exterior = 1;
  }
  __syncthreads();

  if (ovdb_loc < 8) {
    const uint64_t lo = uint64_t(s_words32[ovdb_loc * 2]);
    const uint64_t hi = uint64_t(s_words32[ovdb_loc * 2 + 1]);
    out_active_masks[tid * 8 + ovdb_loc] = (hi << 32) | lo;
  }
  if (ovdb_loc == 0) {
    if (s_any_band != 0 || (s_any_interior != 0 && s_any_exterior != 0)) {
      out_tile_class[tid] = 1u; /* Active leaf. */
    }
    else if (s_any_interior != 0) {
      out_tile_class[tid] = 2u; /* Deep interior constant (-bg) tile. */
    }
    else {
      out_tile_class[tid] = 0u; /* Exterior (+bg), discard. */
    }
  }
}

__global__ void k_surface_mark_class_flags(const uint8_t *tile_class,
                                           const int num_tiles,
                                           int32_t *active_flags,
                                           int32_t *interior_flags)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < num_tiles) {
    const uint8_t c = tile_class[tid];
    active_flags[tid] = (c == 1u) ? 1 : 0;
    interior_flags[tid] = (c == 2u) ? 1 : 0;
  }
}

__global__ void k_surface_compact_tiles(const int3 *in_coords,
                                        const float *in_phi,
                                        const uint64_t *in_masks,
                                        const uint8_t *tile_class,
                                        const int32_t *active_offsets,
                                        const int32_t *interior_offsets,
                                        const int num_tiles,
                                        int3 *out_active_coords,
                                        float *out_active_phi,
                                        uint64_t *out_active_masks,
                                        int3 *out_interior_coords)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const int loc = threadIdx.x;
  const uint8_t c = tile_class[tid];
  if (c == 1u) {
    const int dst = active_offsets[tid];
    if (loc == 0) {
      out_active_coords[dst] = in_coords[tid];
    }
    if (loc < 8) {
      out_active_masks[dst * 8 + loc] = in_masks[tid * 8 + loc];
    }
    out_active_phi[(dst << 9) | loc] = in_phi[(tid << 9) | loc];
  }
  else if (c == 2u && loc == 0) {
    out_interior_coords[interior_offsets[tid]] = in_coords[tid];
  }
}

/* -------------------------------------------------------------------- */
/** \name GPU FLIP Surface CSG, Sparse Surface Nets & Attribute Transfer
 * \{ */

struct DeviceNbBox {
  int3 bmin;
  int3 bmax;
};

struct DeviceNbUnionView {
  bool enabled = false;
  bool same_grid = false;
  bool clip_domain = false;
  bool allow_interior_skip = true;
  bool deep_neg_valid = false;
  int num_leaves = 0;
  int num_neg_boxes = 0;
  float dx_sim = 0.05f;
  float inv_dx_sim = 20.0f;
  float nb_bg = 0.15f;
  float erosion_offset = 0.0f;
  float3 origin = {0.0f, 0.0f, 0.0f};
  float3 domain_min = {0.0f, 0.0f, 0.0f};
  float3 domain_max = {0.0f, 0.0f, 0.0f};
  const int3 *leaf_coords = nullptr;
  const float *leaf_phi = nullptr;
  const uint64_t *nb_hash_keys = nullptr;
  const int32_t *nb_hash_ids = nullptr;
  uint32_t nb_hash_mask = 0u;
  const DeviceNbBox *neg_boxes = nullptr;
};

__device__ __forceinline__ void insert_world_aabb_tiles(const float3 wmin,
                                                        const float3 wmax,
                                                        const float inv_dx_m,
                                                        uint64_t *hash_keys,
                                                        const uint32_t hash_mask)
{
  const int tx0 = floor_div8(floor_to_int(wmin.x * inv_dx_m));
  const int tx1 = floor_div8(floor_to_int(wmax.x * inv_dx_m));
  const int ty0 = floor_div8(floor_to_int(wmin.y * inv_dx_m));
  const int ty1 = floor_div8(floor_to_int(wmax.y * inv_dx_m));
  const int tz0 = floor_div8(floor_to_int(wmin.z * inv_dx_m));
  const int tz1 = floor_div8(floor_to_int(wmax.z * inv_dx_m));
  for (int tz = tz0; tz <= tz1; ++tz) {
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz));
      }
    }
  }
}

__device__ __forceinline__ void insert_world_slab_parallel(const int tx0,
                                                           const int tx1,
                                                           const int ty0,
                                                           const int ty1,
                                                           const int tz0,
                                                           const int tz1,
                                                           uint64_t *hash_keys,
                                                           const uint32_t hash_mask)
{
  if (tx1 < tx0 || ty1 < ty0 || tz1 < tz0) {
    return;
  }
  const int nx = tx1 - tx0 + 1;
  const int ny = ty1 - ty0 + 1;
  const int nz = tz1 - tz0 + 1;
  const int total = nx * ny * nz;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int ox = idx % nx;
    const int oy = (idx / nx) % ny;
    const int oz = idx / (nx * ny);
    insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx0 + ox, ty0 + oy, tz0 + oz));
  }
}

__global__ void k_surface_transpose_solver_phi(const float *solver_phi,
                                               const int num_tiles,
                                               float *vdb_leaf_phi)
{
  const int tid = blockIdx.x;
  const int loc = threadIdx.x;
  if (tid >= num_tiles || loc >= TILE_VOXELS) {
    return;
  }
  const int lx = loc & 7;
  const int ly = (loc >> 3) & 7;
  const int lz = (loc >> 6) & 7;
  const int vdb_loc = (lx << 6) | (ly << 3) | lz;
  vdb_leaf_phi[(tid << 9) | vdb_loc] = solver_phi[(tid << 9) | loc];
}

__global__ void k_surface_fill_nb_hash(const int3 *leaf_coords,
                                       const int num_leaves,
                                       uint64_t *hash_keys,
                                       int32_t *hash_ids,
                                       const uint32_t hash_mask)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_leaves) {
    return;
  }
  const int3 tc = leaf_coords[i];
  const uint64_t k = pack_tile_key(tc.x, tc.y, tc.z);
  uint32_t slot = static_cast<uint32_t>(hash_tile_key(k)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const unsigned long long prev = atomicCAS(
        reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
        static_cast<unsigned long long>(EMPTY_TILE_KEY),
        static_cast<unsigned long long>(k));
    if (prev == EMPTY_TILE_KEY || prev == k) {
      hash_ids[slot] = i;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

__global__ void k_surface_seed_nb_leaf_tiles(const DeviceNbUnionView nb,
                                             const float inv_dx_m,
                                             const float pad,
                                             uint64_t *hash_keys,
                                             const uint32_t hash_mask)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nb.num_leaves) {
    return;
  }
  const int3 lc = nb.leaf_coords[i];
  const float3 lmin = make_float3(nb.origin.x + float(lc.x << 3) * nb.dx_sim - pad,
                                  nb.origin.y + float(lc.y << 3) * nb.dx_sim - pad,
                                  nb.origin.z + float(lc.z << 3) * nb.dx_sim - pad);
  const float3 lmax = make_float3(nb.origin.x + float((lc.x << 3) + 7) * nb.dx_sim + pad,
                                  nb.origin.y + float((lc.y << 3) + 7) * nb.dx_sim + pad,
                                  nb.origin.z + float((lc.z << 3) + 7) * nb.dx_sim + pad);
  insert_world_aabb_tiles(lmin, lmax, inv_dx_m, hash_keys, hash_mask);
}

__global__ void k_surface_seed_nb_box_tiles(const DeviceNbUnionView nb,
                                            const float inv_dx_m,
                                            const float pad,
                                            const GpuMeshColliderView col,
                                            const float col_offset,
                                            const float hb_world,
                                            const bool clip_bounds,
                                            const float3 clip_min,
                                            const float3 clip_max,
                                            uint64_t *hash_keys,
                                            const uint32_t hash_mask)
{
  const int b = blockIdx.x;
  if (b >= nb.num_neg_boxes) {
    return;
  }
  const DeviceNbBox box = nb.neg_boxes[b];
  float3 bmin = make_float3(nb.origin.x + float(box.bmin.x) * nb.dx_sim,
                            nb.origin.y + float(box.bmin.y) * nb.dx_sim,
                            nb.origin.z + float(box.bmin.z) * nb.dx_sim);
  float3 bmax = make_float3(nb.origin.x + float(box.bmax.x) * nb.dx_sim,
                            nb.origin.y + float(box.bmax.y) * nb.dx_sim,
                            nb.origin.z + float(box.bmax.z) * nb.dx_sim);
  if (nb.clip_domain) {
    if (bmax.x < nb.domain_min.x - pad || bmin.x > nb.domain_max.x + pad ||
        bmax.y < nb.domain_min.y - pad || bmin.y > nb.domain_max.y + pad ||
        bmax.z < nb.domain_min.z - pad || bmin.z > nb.domain_max.z + pad)
    {
      return;
    }
    bmin.x = fmaxf(bmin.x, nb.domain_min.x - pad);
    bmin.y = fmaxf(bmin.y, nb.domain_min.y - pad);
    bmin.z = fmaxf(bmin.z, nb.domain_min.z - pad);
    bmax.x = fminf(bmax.x, nb.domain_max.x + pad);
    bmax.y = fminf(bmax.y, nb.domain_max.y + pad);
    bmax.z = fminf(bmax.z, nb.domain_max.z + pad);
  }

  auto seed_box = [&](const float3 rmin, const float3 rmax) {
    const int tx0 = floor_div8(floor_to_int(rmin.x * inv_dx_m));
    const int tx1 = floor_div8(floor_to_int(rmax.x * inv_dx_m));
    const int ty0 = floor_div8(floor_to_int(rmin.y * inv_dx_m));
    const int ty1 = floor_div8(floor_to_int(rmax.y * inv_dx_m));
    const int tz0 = floor_div8(floor_to_int(rmin.z * inv_dx_m));
    const int tz1 = floor_div8(floor_to_int(rmax.z * inv_dx_m));
    insert_world_slab_parallel(tx0, tx1, ty0, ty1, tz0, tz1, hash_keys, hash_mask);
  };

  auto seed_6_walls = [&](const float3 wmin, const float3 wmax, const float3 clamp_min, const float3 clamp_max) {
    const float3 pmin = make_float3(fmaxf(wmin.x, clamp_min.x) - pad,
                                    fmaxf(wmin.y, clamp_min.y) - pad,
                                    fmaxf(wmin.z, clamp_min.z) - pad);
    const float3 pmax = make_float3(fminf(wmax.x, clamp_max.x) + pad,
                                    fminf(wmax.y, clamp_max.y) + pad,
                                    fminf(wmax.z, clamp_max.z) + pad);
    if (pmin.x > pmax.x || pmin.y > pmax.y || pmin.z > pmax.z) {
      return;
    }
    seed_box(make_float3(wmin.x - pad, pmin.y, pmin.z), make_float3(wmin.x + pad, pmax.y, pmax.z));
    seed_box(make_float3(wmax.x - pad, pmin.y, pmin.z), make_float3(wmax.x + pad, pmax.y, pmax.z));
    seed_box(make_float3(pmin.x, wmin.y - pad, pmin.z), make_float3(pmax.x, wmin.y + pad, pmax.z));
    seed_box(make_float3(pmin.x, wmax.y - pad, pmin.z), make_float3(pmax.x, wmax.y + pad, pmax.z));
    seed_box(make_float3(pmin.x, pmin.y, wmin.z - pad), make_float3(pmax.x, pmax.y, wmin.z + pad));
    seed_box(make_float3(pmin.x, pmin.y, wmax.z - pad), make_float3(pmax.x, pmax.y, wmax.z + pad));
  };

  if (!nb.deep_neg_valid) {
    seed_box(make_float3(bmin.x - pad, bmin.y - pad, bmin.z - pad),
             make_float3(bmax.x + pad, bmax.y + pad, bmax.z + pad));
    return;
  }

  seed_6_walls(bmin, bmax, bmin, bmax);
  if (nb.clip_domain) {
    seed_6_walls(nb.domain_min, nb.domain_max, bmin, bmax);
  }
  if (clip_bounds) {
    seed_6_walls(clip_min, clip_max, bmin, bmax);
  }
  if (col.enabled) {
    float3 cmin, cmax;
    col.root_bounds(cmin, cmax);
    const float cpad = hb_world + fabsf(col_offset) + col.default_thickness + pad;
    const float3 imin = make_float3(fmaxf(bmin.x - pad, cmin.x - cpad),
                                    fmaxf(bmin.y - pad, cmin.y - cpad),
                                    fmaxf(bmin.z - pad, cmin.z - cpad));
    const float3 imax = make_float3(fminf(bmax.x + pad, cmax.x + cpad),
                                    fminf(bmax.y + pad, cmax.y + cpad),
                                    fminf(bmax.z + pad, cmax.z + cpad));
    if (imin.x <= imax.x && imin.y <= imax.y && imin.z <= imax.z) {
      seed_box(imin, imax);
    }
  }
}

__global__ void k_surface_eval_nb_union(const int3 *tile_coords,
                                        const int num_tiles,
                                        const float dx_m,
                                        const float hb_world,
                                        const DeviceNbUnionView nb,
                                        float *phi_tiles,
                                        uint8_t *tile_class)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const int loc = threadIdx.x;
  const int3 tc = tile_coords[tid];
  const float t_wmin_x = float(tc.x << 3) * dx_m;
  const float t_wmin_y = float(tc.y << 3) * dx_m;
  const float t_wmin_z = float(tc.z << 3) * dx_m;
  const float t_wmax_x = float((tc.x << 3) + 7) * dx_m;
  const float t_wmax_y = float((tc.y << 3) + 7) * dx_m;
  const float t_wmax_z = float((tc.z << 3) + 7) * dx_m;

  const int g_imin_x = floor_to_int((t_wmin_x - nb.origin.x) * nb.inv_dx_sim) - 1;
  const int g_imin_y = floor_to_int((t_wmin_y - nb.origin.y) * nb.inv_dx_sim) - 1;
  const int g_imin_z = floor_to_int((t_wmin_z - nb.origin.z) * nb.inv_dx_sim) - 1;
  const int g_imax_x = floor_to_int((t_wmax_x - nb.origin.x) * nb.inv_dx_sim) + 1;
  const int g_imax_y = floor_to_int((t_wmax_y - nb.origin.y) * nb.inv_dx_sim) + 1;
  const int g_imax_z = floor_to_int((t_wmax_z - nb.origin.z) * nb.inv_dx_sim) + 1;

  constexpr int MAX_TILE_NEG_BOXES = 32;
  __shared__ DeviceNbBox s_boxes[MAX_TILE_NEG_BOXES];
  __shared__ int s_num_boxes;
  __shared__ int s_box_overflow;
  __shared__ int s_any_neg;
  __shared__ int s_all_deep_int;
  if (loc == 0) {
    s_num_boxes = 0;
    s_box_overflow = 0;
    s_any_neg = 0;
    s_all_deep_int = nb.allow_interior_skip ? 1 : 0;
  }
  __syncthreads();

  for (int i = loc; i < nb.num_neg_boxes; i += 512) {
    const DeviceNbBox box = nb.neg_boxes[i];
    if (box.bmax.x >= g_imin_x && box.bmin.x <= g_imax_x &&
        box.bmax.y >= g_imin_y && box.bmin.y <= g_imax_y &&
        box.bmax.z >= g_imin_z && box.bmin.z <= g_imax_z)
    {
      const int slot = atomicAdd(&s_num_boxes, 1);
      if (slot < MAX_TILE_NEG_BOXES) {
        s_boxes[slot] = box;
      }
      else {
        s_box_overflow = 1;
      }
    }
  }
  __syncthreads();

  const int n_local_boxes = min(s_num_boxes, MAX_TILE_NEG_BOXES);
  auto lookup_nb_vox = [&](const int gx, const int gy, const int gz) -> float {
    const uint64_t key = pack_tile_key(floor_div8(gx), floor_div8(gy), floor_div8(gz));
    const int lid = surface_lookup_bin(nb.nb_hash_keys, nb.nb_hash_ids, nb.nb_hash_mask, key);
    if (lid >= 0) {
      return nb.leaf_phi[(lid << 9) | ((gx & 7) << 6) | ((gy & 7) << 3) | (gz & 7)];
    }
    if (s_box_overflow == 0) {
      for (int bi = 0; bi < n_local_boxes; ++bi) {
        const DeviceNbBox &b = s_boxes[bi];
        if (gx >= b.bmin.x && gx <= b.bmax.x && gy >= b.bmin.y && gy <= b.bmax.y &&
            gz >= b.bmin.z && gz <= b.bmax.z)
        {
          return -nb.nb_bg;
        }
      }
    }
    else {
      for (int bi = 0; bi < nb.num_neg_boxes; ++bi) {
        const DeviceNbBox &b = nb.neg_boxes[bi];
        if (gx >= b.bmin.x && gx <= b.bmax.x && gy >= b.bmin.y && gy <= b.bmax.y &&
            gz >= b.bmin.z && gz <= b.bmax.z)
        {
          return -nb.nb_bg;
        }
      }
    }
    return nb.nb_bg;
  };

  const int lx = (loc >> 6) & 7;
  const int ly = (loc >> 3) & 7;
  const int lz = loc & 7;
  const int gx_m = (tc.x << 3) + lx;
  const int gy_m = (tc.y << 3) + ly;
  const int gz_m = (tc.z << 3) + lz;
  const float3 world = make_float3(float(gx_m) * dx_m, float(gy_m) * dx_m, float(gz_m) * dx_m);

  float phi_nb = nb.nb_bg;
  if (nb.same_grid) {
    phi_nb = lookup_nb_vox(gx_m, gy_m, gz_m);
  }
  else {
    const float fi = (world.x - nb.origin.x) * nb.inv_dx_sim;
    const float fj = (world.y - nb.origin.y) * nb.inv_dx_sim;
    const float fk = (world.z - nb.origin.z) * nb.inv_dx_sim;
    const int i0 = floor_to_int(fi);
    const int j0 = floor_to_int(fj);
    const int k0 = floor_to_int(fk);
    const float tx = fi - float(i0);
    const float ty = fj - float(j0);
    const float tz = fk - float(k0);
    float c00 = fmix(lookup_nb_vox(i0, j0, k0), lookup_nb_vox(i0 + 1, j0, k0), tx);
    float c10 = fmix(lookup_nb_vox(i0, j0 + 1, k0), lookup_nb_vox(i0 + 1, j0 + 1, k0), tx);
    float c01 = fmix(lookup_nb_vox(i0, j0, k0 + 1), lookup_nb_vox(i0 + 1, j0, k0 + 1), tx);
    float c11 = fmix(lookup_nb_vox(i0, j0 + 1, k0 + 1), lookup_nb_vox(i0 + 1, j0 + 1, k0 + 1), tx);
    float c0 = fmix(c00, c10, ty);
    float c1 = fmix(c01, c11, ty);
    phi_nb = fmix(c0, c1, tz);
  }

  float phi_nb_c = fclamp(phi_nb + nb.erosion_offset, -hb_world, hb_world);
  if (nb.clip_domain) {
    const float box_phi = fmaxf(
        fmaxf(fmaxf(nb.domain_min.x - world.x, world.x - nb.domain_max.x),
              fmaxf(nb.domain_min.y - world.y, world.y - nb.domain_max.y)),
        fmaxf(nb.domain_min.z - world.z, world.z - nb.domain_max.z));
    phi_nb_c = fclamp(fmaxf(phi_nb_c, box_phi), -hb_world, hb_world);
  }

  const int idx = (tid << 9) | loc;
  const float phi_out = fminf(phi_tiles[idx], phi_nb_c);
  phi_tiles[idx] = phi_out;

  if (phi_out < hb_world * 0.99f) {
    s_any_neg = 1;
  }
  if (phi_out > -hb_world + 1.0e-5f) {
    s_all_deep_int = 0;
  }
  __syncthreads();

  if (loc == 0 && tile_class != nullptr) {
    if (s_any_neg == 0) {
      tile_class[tid] = 0u;
    }
    else if (nb.allow_interior_skip && s_all_deep_int != 0) {
      tile_class[tid] = 2u;
    }
    else {
      tile_class[tid] = 1u;
    }
  }
}

__global__ void k_surface_apply_collider_clip(const int3 *tile_coords,
                                              const int num_tiles,
                                              const float dx,
                                              const float hb_world,
                                              const GpuMeshColliderView col,
                                              const float col_offset,
                                              const bool clip_bounds,
                                              const float3 clip_min,
                                              const float3 clip_max,
                                              float *phi_tiles)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  const int3 tc = tile_coords[tid];
  const float t_bmin_x = float(tc.x << 3) * dx;
  const float t_bmin_y = float(tc.y << 3) * dx;
  const float t_bmin_z = float(tc.z << 3) * dx;
  const float tile_span = 8.0f * dx;

  bool need_col = false;
  float3 col_bmin, col_bmax;
  if (col.enabled) {
    col.root_bounds(col_bmin, col_bmax);
    const float pad = hb_world + fabsf(col_offset) + col.default_thickness + 2.0f * dx;
    need_col = (t_bmin_x + tile_span >= col_bmin.x - pad &&
                t_bmin_x <= col_bmax.x + pad &&
                t_bmin_y + tile_span >= col_bmin.y - pad &&
                t_bmin_y <= col_bmax.y + pad &&
                t_bmin_z + tile_span >= col_bmin.z - pad &&
                t_bmin_z <= col_bmax.z + pad);
  }
  bool need_clip = false;
  if (clip_bounds) {
    need_clip = (t_bmin_x < clip_min.x || t_bmin_x + tile_span > clip_max.x ||
                 t_bmin_y < clip_min.y || t_bmin_y + tile_span > clip_max.y ||
                 t_bmin_z < clip_min.z || t_bmin_z + tile_span > clip_max.z);
  }
  if (!need_col && !need_clip) {
    return;
  }

  const int ovdb_loc = threadIdx.x;
  const int lx = (ovdb_loc >> 6) & 7;
  const int ly = (ovdb_loc >> 3) & 7;
  const int lz = ovdb_loc & 7;
  const int idx = (tid << 9) | ovdb_loc;
  float phi = phi_tiles[idx];
  const float3 x = make_float3(float((tc.x << 3) + lx) * dx,
                               float((tc.y << 3) + ly) * dx,
                               float((tc.z << 3) + lz) * dx);

  if (need_col && phi < hb_world * 0.99f) {
    const float q_max = hb_world + fabsf(col_offset) + col.default_thickness + 2.0f * dx;
    const DeviceColliderHit ch = bvh_sample_mesh(col, x, q_max * q_max);
    if (ch.valid) {
      phi = fmaxf(phi, -(ch.phi - col_offset));
    }
  }
  if (need_clip) {
    const float box_phi = fmaxf(
        fmaxf(fmaxf(clip_min.x - x.x, x.x - clip_max.x),
              fmaxf(clip_min.y - x.y, x.y - clip_max.y)),
        fmaxf(clip_min.z - x.z, x.z - clip_max.z));
    phi = fmaxf(phi, box_phi);
  }
  phi_tiles[idx] = fclamp(phi, -hb_world, hb_world);
}

__global__ void k_surface_build_tile_nbrs(const int3 *tile_coords,
                                          const int num_tiles,
                                          const uint64_t *hash_keys,
                                          const int32_t *hash_ids,
                                          const uint32_t hash_mask,
                                          int32_t *out_nbrs,
                                          const DeviceNbUnionView nb = DeviceNbUnionView{},
                                          const float dx_m = 0.0f,
                                          const float hb_world = 0.0f,
                                          const GpuMeshColliderView col = GpuMeshColliderView{},
                                          const float col_offset = 0.0f,
                                          const bool clip_bounds = false,
                                          const float3 clip_min = make_float3(0, 0, 0),
                                          const float3 clip_max = make_float3(0, 0, 0))
{
  const int work = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = num_tiles * NBR_COUNT;
  if (work >= total) {
    return;
  }
  const int tid = work / NBR_COUNT;
  const int nidx = work - tid * NBR_COUNT;
  const int dtz = (nidx / 9) - 1;
  const int dty = ((nidx / 3) % 3) - 1;
  const int dtx = (nidx % 3) - 1;
  if (dtx == 0 && dty == 0 && dtz == 0) {
    out_nbrs[work] = tid;
    return;
  }
  const int3 tc = tile_coords[tid];
  const int nx = tc.x + dtx;
  const int ny = tc.y + dty;
  const int nz = tc.z + dtz;
  const uint64_t k = pack_tile_key(nx, ny, nz);
  int nbr_id = surface_lookup_bin(hash_keys, hash_ids, hash_mask, k);
  if (nbr_id < 0 && nb.enabled && nb.deep_neg_valid && nb.num_neg_boxes > 0) {
    const float3 tw_c = make_float3((float(nx << 3) + 3.5f) * dx_m,
                                    (float(ny << 3) + 3.5f) * dx_m,
                                    (float(nz << 3) + 3.5f) * dx_m);
    bool inside_dom = true;
    if (nb.clip_domain) {
      inside_dom = (tw_c.x >= nb.domain_min.x && tw_c.x <= nb.domain_max.x &&
                    tw_c.y >= nb.domain_min.y && tw_c.y <= nb.domain_max.y &&
                    tw_c.z >= nb.domain_min.z && tw_c.z <= nb.domain_max.z);
    }
    if (inside_dom && clip_bounds) {
      inside_dom = (tw_c.x >= clip_min.x && tw_c.x <= clip_max.x &&
                    tw_c.y >= clip_min.y && tw_c.y <= clip_max.y &&
                    tw_c.z >= clip_min.z && tw_c.z <= clip_max.z);
    }
    if (inside_dom && col.enabled) {
      float3 cmin, cmax;
      col.root_bounds(cmin, cmax);
      const float cpad = hb_world + fabsf(col_offset) + col.default_thickness + 4.0f * dx_m;
      if (tw_c.x >= cmin.x - cpad && tw_c.x <= cmax.x + cpad &&
          tw_c.y >= cmin.y - cpad && tw_c.y <= cmax.y + cpad &&
          tw_c.z >= cmin.z - cpad && tw_c.z <= cmax.z + cpad)
      {
        inside_dom = false;
      }
    }
    if (inside_dom) {
      const int gi = floor_to_int((tw_c.x - nb.origin.x) * nb.inv_dx_sim);
      const int gj = floor_to_int((tw_c.y - nb.origin.y) * nb.inv_dx_sim);
      const int gk = floor_to_int((tw_c.z - nb.origin.z) * nb.inv_dx_sim);
      for (int bi = 0; bi < nb.num_neg_boxes; ++bi) {
        const DeviceNbBox &b = nb.neg_boxes[bi];
        if (gi >= b.bmin.x && gi <= b.bmax.x && gj >= b.bmin.y && gj <= b.bmax.y &&
            gk >= b.bmin.z && gk <= b.bmax.z)
        {
          nbr_id = -2;
          break;
        }
      }
    }
  }
  out_nbrs[work] = nbr_id;
}

__device__ __forceinline__ float sn_read_phi(const float *s_phi,
                                             const int32_t *s_nbr,
                                             const float *phi_tiles,
                                             const float hb_world,
                                             const int nx,
                                             const int ny,
                                             const int nz)
{
  if (((nx | ny | nz) & ~7) == 0) {
    return s_phi[(nx << 6) | (ny << 3) | nz];
  }
  const int dtx = (nx < 0) ? -1 : ((nx >= 8) ? 1 : 0);
  const int dty = (ny < 0) ? -1 : ((ny >= 8) ? 1 : 0);
  const int dtz = (nz < 0) ? -1 : ((nz >= 8) ? 1 : 0);
  const int ntid = s_nbr[nbr27_index(dtx, dty, dtz)];
  if (ntid == -2) {
    return -hb_world;
  }
  if (ntid < 0) {
    return hb_world;
  }
  return phi_tiles[(ntid << 9) | ((nx & 7) << 6) | ((ny & 7) << 3) | (nz & 7)];
}

__device__ __forceinline__ int sn_read_vert_id(const int32_t *s_nbr,
                                               const int32_t *s_nbr_vert_off,
                                               const int32_t *cell_local_vert_id,
                                               const int nx,
                                               const int ny,
                                               const int nz)
{
  const int dtx = (nx < 0) ? -1 : ((nx >= 8) ? 1 : 0);
  const int dty = (ny < 0) ? -1 : ((ny >= 8) ? 1 : 0);
  const int dtz = (nz < 0) ? -1 : ((nz >= 8) ? 1 : 0);
  const int nidx = nbr27_index(dtx, dty, dtz);
  const int ntid = s_nbr[nidx];
  if (ntid < 0) {
    return -1;
  }
  const int loc_vid = cell_local_vert_id[(ntid << 9) | ((nx & 7) << 6) | ((ny & 7) << 3) |
                                         (nz & 7)];
  return (loc_vid >= 0) ? (s_nbr_vert_off[nidx] + loc_vid) : -1;
}

__device__ __forceinline__ bool sn_has_nbr(
    const int32_t *s_nbr, const int nx, const int ny, const int nz)
{
  const int dtx = (nx < 0) ? -1 : ((nx >= 8) ? 1 : 0);
  const int dty = (ny < 0) ? -1 : ((ny >= 8) ? 1 : 0);
  const int dtz = (nz < 0) ? -1 : ((nz >= 8) ? 1 : 0);
  return s_nbr[nbr27_index(dtx, dty, dtz)] >= 0;
}

__global__ void k_sn_mark_and_count(const int3 *tile_coords,
                                    const int num_tiles,
                                    const int32_t *tile_nbrs,
                                    const uint8_t *tile_class,
                                    const float *phi_tiles,
                                    const float dx,
                                    const float hb_world,
                                    const float iso,
                                    float3 *cell_vert_pos,
                                    int32_t *cell_local_vert_id,
                                    int32_t *edge_local_quad_off,
                                    int32_t *tile_vert_cnt,
                                    int32_t *tile_quad_cnt)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  using BlockScan = cub::BlockScan<uint32_t, TILE_VOXELS>;
  __shared__ float s_phi[TILE_VOXELS];
  __shared__ int32_t s_nbr[NBR_COUNT];
  __shared__ int s_skip;
  __shared__ typename BlockScan::TempStorage s_scan_temp;

  const int loc = threadIdx.x;
  if (loc < NBR_COUNT) {
    s_nbr[loc] = tile_nbrs[tid * NBR_COUNT + loc];
  }
  if (loc == 0) {
    s_skip = (tile_class != nullptr && tile_class[tid] != 1u) ? 1 : 0;
  }
  __syncthreads();

  if (tile_class != nullptr && s_skip != 0 && loc < NBR_COUNT) {
    const uint8_t my_c = tile_class[tid];
    const int ntid = s_nbr[loc];
    if (my_c == 0u) {
      if (ntid >= 0 && tile_class[ntid] != 0u) {
        s_skip = 0;
      }
    }
    else {
      if (ntid == -1 || (ntid >= 0 && tile_class[ntid] != 2u)) {
        s_skip = 0;
      }
    }
  }
  __syncthreads();

  const int v_idx = (tid << 9) | loc;
  if (s_skip != 0) {
    cell_local_vert_id[v_idx] = -1;
    if (loc == 0) {
      tile_vert_cnt[tid] = 0;
      tile_quad_cnt[tid] = 0;
    }
    return;
  }

  s_phi[loc] = phi_tiles[v_idx];
  __syncthreads();

  const int lx = (loc >> 6) & 7;
  const int ly = (loc >> 3) & 7;
  const int lz = loc & 7;

  float c_phi[8];
  uint8_t mask = 0;
  for (int cx = 0; cx < 2; ++cx) {
    for (int cy = 0; cy < 2; ++cy) {
      for (int cz = 0; cz < 2; ++cz) {
        const int ci = (cx << 2) | (cy << 1) | cz;
        const float pv = sn_read_phi(s_phi, s_nbr, phi_tiles, hb_world, lx + cx, ly + cy, lz + cz);
        c_phi[ci] = pv;
        if (pv <= iso) {
          mask |= uint8_t(1u << ci);
        }
      }
    }
  }

  const uint32_t v_flag = (mask != 0u && mask != 255u) ? 1u : 0u;
  if (v_flag != 0u) {
    constexpr int e_a[12] = {0, 1, 2, 3, 0, 1, 4, 5, 0, 2, 4, 6};
    constexpr int e_b[12] = {4, 5, 6, 7, 2, 3, 6, 7, 1, 3, 5, 7};
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    int cross_cnt = 0;
    for (int e = 0; e < 12; ++e) {
      const int a = e_a[e];
      const int b = e_b[e];
      if (((mask >> a) ^ (mask >> b)) & 1u) {
        const float pa = c_phi[a];
        const float pb = c_phi[b];
        const float denom = pb - pa;
        const float t = (fabsf(denom) > 1.0e-12f) ? fclamp((iso - pa) / denom, 0.0f, 1.0f) : 0.5f;
        const float3 va = make_float3(float((a >> 2) & 1), float((a >> 1) & 1), float(a & 1));
        const float3 vb = make_float3(float((b >> 2) & 1), float((b >> 1) & 1), float(b & 1));
        sum.x += va.x + (vb.x - va.x) * t;
        sum.y += va.y + (vb.y - va.y) * t;
        sum.z += va.z + (vb.z - va.z) * t;
        cross_cnt++;
      }
    }
    const float inv_c = 1.0f / float(max(cross_cnt, 1));
    const int3 tc = tile_coords[tid];
    cell_vert_pos[v_idx] = make_float3(float((tc.x << 3) + lx) * dx + sum.x * inv_c * dx,
                                       float((tc.y << 3) + ly) * dx + sum.y * inv_c * dx,
                                       float((tc.z << 3) + lz) * dx + sum.z * inv_c * dx);
  }

  /* Count valid quads owned by positive edges starting at (lx, ly, lz). */
  int q_cnt = 0;
  const bool s0 = (mask & 1u) != 0u;
  if (s0 != ((mask & (1u << 4)) != 0u)) {
    if (sn_has_nbr(s_nbr, lx, ly - 1, lz) && sn_has_nbr(s_nbr, lx, ly - 1, lz - 1) &&
        sn_has_nbr(s_nbr, lx, ly, lz - 1))
    {
      q_cnt++;
    }
  }
  if (s0 != ((mask & (1u << 2)) != 0u)) {
    if (sn_has_nbr(s_nbr, lx, ly, lz - 1) && sn_has_nbr(s_nbr, lx - 1, ly, lz - 1) &&
        sn_has_nbr(s_nbr, lx - 1, ly, lz))
    {
      q_cnt++;
    }
  }
  if (s0 != ((mask & (1u << 1)) != 0u)) {
    if (sn_has_nbr(s_nbr, lx - 1, ly, lz) && sn_has_nbr(s_nbr, lx - 1, ly - 1, lz) &&
        sn_has_nbr(s_nbr, lx, ly - 1, lz))
    {
      q_cnt++;
    }
  }

  const uint32_t packed = v_flag | (uint32_t(q_cnt) << 16);
  uint32_t packed_off = 0u;
  uint32_t packed_tot = 0u;
  BlockScan(s_scan_temp).ExclusiveSum(packed, packed_off, packed_tot);

  cell_local_vert_id[v_idx] = (v_flag != 0u) ? int32_t(packed_off & 0xFFFFu) : -1;
  edge_local_quad_off[v_idx] = int32_t(packed_off >> 16);
  if (loc == 0) {
    tile_vert_cnt[tid] = int32_t(packed_tot & 0xFFFFu);
    tile_quad_cnt[tid] = int32_t(packed_tot >> 16);
  }
}

__global__ void k_sn_emit_mesh(const int num_tiles,
                               const int32_t *tile_nbrs,
                               const uint8_t *tile_class,
                               const float *phi_tiles,
                               const float hb_world,
                               const float iso,
                               const float3 *cell_vert_pos,
                               const int32_t *cell_local_vert_id,
                               const int32_t *edge_local_quad_off,
                               const int32_t *tile_vert_cnt,
                               const int32_t *tile_quad_cnt,
                               const int32_t *tile_vert_off,
                               const int32_t *tile_quad_off,
                               float3 *out_verts,
                               int4 *out_quads,
                               int32_t *out_edge_flags,
                               int32_t *out_edge_other,
                               int32_t *out_corner_slots)
{
  const int tid = blockIdx.x;
  if (tid >= num_tiles) {
    return;
  }
  if (tile_vert_cnt[tid] == 0 && tile_quad_cnt[tid] == 0) {
    return;
  }
  __shared__ float s_phi[TILE_VOXELS];
  __shared__ int32_t s_nbr[NBR_COUNT];
  __shared__ int32_t s_nbr_vert_off[NBR_COUNT];
  __shared__ int s_skip;
  __shared__ int s_my_quad_off;

  const int loc = threadIdx.x;
  if (loc < NBR_COUNT) {
    const int ntid = tile_nbrs[tid * NBR_COUNT + loc];
    s_nbr[loc] = ntid;
    s_nbr_vert_off[loc] = (ntid >= 0) ? tile_vert_off[ntid] : 0;
  }
  if (loc == 0) {
    s_skip = (tile_class != nullptr && tile_class[tid] != 1u) ? 1 : 0;
    s_my_quad_off = tile_quad_off[tid];
  }
  __syncthreads();

  if (tile_class != nullptr && s_skip != 0 && loc < NBR_COUNT) {
    const uint8_t my_c = tile_class[tid];
    const int ntid = s_nbr[loc];
    if (my_c == 0u) {
      if (ntid >= 0 && tile_class[ntid] != 0u) {
        s_skip = 0;
      }
    }
    else {
      if (ntid == -1 || (ntid >= 0 && tile_class[ntid] != 2u)) {
        s_skip = 0;
      }
    }
  }
  __syncthreads();
  if (s_skip != 0) {
    return;
  }

  s_phi[loc] = phi_tiles[(tid << 9) | loc];
  __syncthreads();

  const int v_idx = (tid << 9) | loc;
  const int loc_vid = cell_local_vert_id[v_idx];
  const int my_vid = (loc_vid >= 0) ? (s_nbr_vert_off[nbr27_index(0, 0, 0)] + loc_vid) : -1;
  if (my_vid >= 0) {
    out_verts[my_vid] = cell_vert_pos[v_idx];
  }

  const int lx = (loc >> 6) & 7;
  const int ly = (loc >> 3) & 7;
  const int lz = loc & 7;

  const bool inside0 = (s_phi[loc] <= iso);
  const float px = sn_read_phi(s_phi, s_nbr, phi_tiles, hb_world, lx + 1, ly, lz);
  const float py = sn_read_phi(s_phi, s_nbr, phi_tiles, hb_world, lx, ly + 1, lz);
  const float pz = sn_read_phi(s_phi, s_nbr, phi_tiles, hb_world, lx, ly, lz + 1);

  int q_off = s_my_quad_off + edge_local_quad_off[v_idx];

  auto emit_quad = [&](const int q0,
                       const int q1,
                       const int q2,
                       const int q3,
                       const int ax1,
                       const int ax2) {
    const int qi = q_off++;
    const int s01 = q1 * 3 + ax1;
    const int s12 = q2 * 3 + ax2;
    const int s23 = q2 * 3 + ax1;
    const int s30 = q3 * 3 + ax2;
    if (inside0) {
      out_quads[qi] = make_int4(q0, q1, q2, q3);
      if (out_corner_slots != nullptr) {
        const int cbase = qi << 2;
        out_corner_slots[cbase + 0] = s01;
        out_corner_slots[cbase + 1] = s12;
        out_corner_slots[cbase + 2] = s23;
        out_corner_slots[cbase + 3] = s30;
      }
    }
    else {
      out_quads[qi] = make_int4(q0, q3, q2, q1);
      if (out_corner_slots != nullptr) {
        const int cbase = qi << 2;
        out_corner_slots[cbase + 0] = s30;
        out_corner_slots[cbase + 1] = s23;
        out_corner_slots[cbase + 2] = s12;
        out_corner_slots[cbase + 3] = s01;
      }
    }
    if (out_edge_flags != nullptr && out_edge_other != nullptr) {
      out_edge_flags[s01] = 1;
      out_edge_other[s01] = q0;
      out_edge_flags[s12] = 1;
      out_edge_other[s12] = q1;
      out_edge_flags[s23] = 1;
      out_edge_other[s23] = q3;
      out_edge_flags[s30] = 1;
      out_edge_other[s30] = q0;
    }
  };

  /* X-edge */
  if (inside0 != (px <= iso)) {
    const int q0 = my_vid;
    const int q1 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx, ly - 1, lz);
    const int q2 = sn_read_vert_id(
        s_nbr, s_nbr_vert_off, cell_local_vert_id, lx, ly - 1, lz - 1);
    const int q3 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx, ly, lz - 1);
    if (q0 >= 0 && q1 >= 0 && q2 >= 0 && q3 >= 0) {
      emit_quad(q0, q1, q2, q3, 1, 2);
    }
  }
  /* Y-edge */
  if (inside0 != (py <= iso)) {
    const int q0 = my_vid;
    const int q1 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx, ly, lz - 1);
    const int q2 = sn_read_vert_id(
        s_nbr, s_nbr_vert_off, cell_local_vert_id, lx - 1, ly, lz - 1);
    const int q3 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx - 1, ly, lz);
    if (q0 >= 0 && q1 >= 0 && q2 >= 0 && q3 >= 0) {
      emit_quad(q0, q1, q2, q3, 2, 0);
    }
  }
  /* Z-edge */
  if (inside0 != (pz <= iso)) {
    const int q0 = my_vid;
    const int q1 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx - 1, ly, lz);
    const int q2 = sn_read_vert_id(
        s_nbr, s_nbr_vert_off, cell_local_vert_id, lx - 1, ly - 1, lz);
    const int q3 = sn_read_vert_id(s_nbr, s_nbr_vert_off, cell_local_vert_id, lx, ly - 1, lz);
    if (q0 >= 0 && q1 >= 0 && q2 >= 0 && q3 >= 0) {
      emit_quad(q0, q1, q2, q3, 0, 1);
    }
  }
}

__global__ void k_sn_write_unique_edges_direct(const int num_verts,
                                               const int32_t *edge_flags,
                                               const int32_t *edge_inc_ids,
                                               const int32_t *edge_other,
                                               int2 *out_edges)
{
  const int vid = blockIdx.x * blockDim.x + threadIdx.x;
  if (vid >= num_verts) {
    return;
  }
  const int base = vid * 3;
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    const int slot = base + axis;
    if (edge_flags[slot] != 0) {
      const int eid = edge_inc_ids[slot] - 1;
      const int nbr = edge_other[slot];
      out_edges[eid] = (vid < nbr) ? make_int2(vid, nbr) : make_int2(nbr, vid);
    }
  }
}

__global__ void k_sn_remap_corner_edges(const int num_corners,
                                        const int32_t *edge_inc_ids,
                                        int32_t *corner_edges)
{
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= num_corners) {
    return;
  }
  corner_edges[c] = edge_inc_ids[corner_edges[c]] - 1;
}

__global__ void k_sn_fill_half_edges(const int4 *quads,
                                     const int num_quads,
                                     const bool compact_42bit,
                                     uint64_t *half_keys,
                                     int32_t *half_corners)
{
  const int qi = blockIdx.x * blockDim.x + threadIdx.x;
  if (qi >= num_quads) {
    return;
  }
  const int4 q = quads[qi];
  const int base = qi << 2;
  const int v0 = q.x, v1 = q.y, v2 = q.z, v3 = q.w;
  const int a[4] = {v0, v1, v2, v3};
  const int b[4] = {v1, v2, v3, v0};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int u = min(a[c], b[c]);
    const int v = max(a[c], b[c]);
    half_keys[base + c] = compact_42bit ? ((uint64_t(uint32_t(u)) << 21) | uint64_t(uint32_t(v))) :
                                          ((uint64_t(uint32_t(u)) << 32) | uint64_t(uint32_t(v)));
    half_corners[base + c] = base + c;
  }
}

__global__ void k_sn_mark_unique_edges(const uint64_t *sorted_keys,
                                       const int num_half,
                                       int32_t *edge_flags)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_half) {
    return;
  }
  edge_flags[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1 : 0;
}

__global__ void k_sn_scatter_edges_and_corners(const uint64_t *sorted_keys,
                                               const int32_t *sorted_corners,
                                               const int32_t *edge_flags,
                                               const int32_t *edge_inc_ids,
                                               const int num_half,
                                               const bool compact_42bit,
                                               int2 *out_edges,
                                               int32_t *out_corner_edges)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_half) {
    return;
  }
  const int eid = edge_inc_ids[i] - 1;
  out_corner_edges[sorted_corners[i]] = eid;
  if (edge_flags[i] != 0) {
    const uint64_t k = sorted_keys[i];
    const int u = compact_42bit ? int(k >> 21) : int(k >> 32);
    const int v = compact_42bit ? int(k & 0x1FFFFFULL) : int(k & 0xFFFFFFFFULL);
    out_edges[eid] = make_int2(u, v);
  }
}

__device__ __forceinline__ void sn_add_smooth_nbr(float *accum_xyz,
                                                    float *accum_cnt,
                                                    const int dst_v,
                                                    const float3 &nbr_p)
{
  atomicAdd(&accum_xyz[dst_v * 3 + 0], nbr_p.x);
  atomicAdd(&accum_xyz[dst_v * 3 + 1], nbr_p.y);
  atomicAdd(&accum_xyz[dst_v * 3 + 2], nbr_p.z);
  atomicAdd(&accum_cnt[dst_v], 1.0f);
}

__global__ void k_sn_smooth_accumulate(const float3 *verts,
                                       const int4 *quads,
                                       const int num_quads,
                                       float *accum_xyz,
                                       float *accum_cnt)
{
  const int qi = blockIdx.x * blockDim.x + threadIdx.x;
  if (qi >= num_quads) {
    return;
  }
  const int4 q = quads[qi];
  const float3 p0 = verts[q.x];
  const float3 p1 = verts[q.y];
  const float3 p2 = verts[q.z];
  const float3 p3 = verts[q.w];

  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.x, p1);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.x, p3);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.y, p0);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.y, p2);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.z, p1);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.z, p3);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.w, p2);
  sn_add_smooth_nbr(accum_xyz, accum_cnt, q.w, p0);
}

__global__ void k_sn_smooth_apply(const int num_verts,
                                  const float *accum_xyz,
                                  const float *accum_cnt,
                                  const float lambda,
                                  float3 *verts)
{
  const int vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float cnt = accum_cnt[vi];
  if (cnt <= 0.0f) {
    return;
  }
  const float inv_c = 1.0f / cnt;
  const float3 p = verts[vi];
  const float3 avg = make_float3(
      accum_xyz[vi * 3 + 0] * inv_c, accum_xyz[vi * 3 + 1] * inv_c, accum_xyz[vi * 3 + 2] * inv_c);
  verts[vi] = make_float3(p.x + (avg.x - p.x) * lambda,
                          p.y + (avg.y - p.y) * lambda,
                          p.z + (avg.z - p.z) * lambda);
}

__global__ void k_surface_gather_sorted_vec3(const int32_t *sorted_indices,
                                             const float3 *in_vec,
                                             const int count,
                                             float3 *out_vec_sorted)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out_vec_sorted[i] = in_vec[sorted_indices[i]];
  }
}

__global__ void k_surface_transfer_vel_elendt(const float3 *verts,
                                              const int num_verts,
                                              const float radius,
                                              const float bin_size,
                                              const float inv_bin_size,
                                              const float3 *sorted_pos,
                                              const float3 *sorted_vel,
                                              const uint64_t *bin_hash_keys,
                                              const int32_t *bin_hash_ids,
                                              const uint32_t bin_hash_mask,
                                              const int32_t *bin_starts,
                                              const int32_t *bin_counts,
                                              float3 *out_vel)
{
  const int vi = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (vi < num_verts);
  const float3 x = valid ? verts[vi] : make_float3(0.0f, 0.0f, 0.0f);
  const float R = fmaxf(radius, 1.0e-5f);
  const float R_sq = R * R;
  const float inv_R_sq = 1.0f / R_sq;
  const int search = max(1, min(3, int(ceilf(R * inv_bin_size))));

  const int bx0 = valid ? floor_to_int(x.x * inv_bin_size) : 0;
  const int by0 = valid ? floor_to_int(x.y * inv_bin_size) : 0;
  const int bz0 = valid ? floor_to_int(x.z * inv_bin_size) : 0;

  const int lane = threadIdx.x & 31;
  const uint32_t val_mask = __ballot_sync(0xFFFFFFFFu, valid);
  if (val_mask == 0u) {
    return;
  }
  const int leader = __ffs(val_mask) - 1;
  const int lb_x = __shfl_sync(0xFFFFFFFFu, bx0, leader);
  const int lb_y = __shfl_sync(0xFFFFFFFFu, by0, leader);
  const int lb_z = __shfl_sync(0xFFFFFFFFu, bz0, leader);
  const bool warp_same_bin =
      (search <= 2) &&
      (__ballot_sync(0xFFFFFFFFu, !valid || (bx0 == lb_x && by0 == lb_y && bz0 == lb_z)) ==
       0xFFFFFFFFu);

  __shared__ int2 s_w_bins[8][125];
  const int warp_id = threadIdx.x >> 5;
  const int w_span = (search << 1) + 1;
  if (warp_same_bin) {
    const int w_cubed = w_span * w_span * w_span;
    for (int bidx = lane; bidx < w_cubed; bidx += 32) {
      const int lx = (bidx % w_span) - search;
      const int ly = ((bidx / w_span) % w_span) - search;
      const int lz = (bidx / (w_span * w_span)) - search;
      const int bid = surface_lookup_bin(
          bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(lb_x + lx, lb_y + ly, lb_z + lz));
      if (bid >= 0) {
        const int st = bin_starts[bid];
        s_w_bins[warp_id][bidx] = make_int2(st, st + bin_counts[bid]);
      }
      else {
        s_w_bins[warp_id][bidx] = make_int2(0, 0);
      }
    }
  }
  __syncwarp();
  if (!valid) {
    return;
  }

  float w_sum = 0.0f;
  float3 v_sum = make_float3(0.0f, 0.0f, 0.0f);
  float best_dsq = 1.0e30f;
  float3 best_vel = make_float3(0.0f, 0.0f, 0.0f);

  for (int dz = -search; dz <= search; ++dz) {
    const int bz = bz0 + dz;
    const float dz_box = fmaxf(fmaxf(float(bz) * bin_size - x.z, 0.0f), x.z - float(bz + 1) * bin_size);
    if (dz_box * dz_box > R_sq) continue;
    for (int dy = -search; dy <= search; ++dy) {
      const int by = by0 + dy;
      const float dy_box = fmaxf(fmaxf(float(by) * bin_size - x.y, 0.0f), x.y - float(by + 1) * bin_size);
      const float dyz = dz_box * dz_box + dy_box * dy_box;
      if (dyz > R_sq) continue;
      for (int dx_i = -search; dx_i <= search; ++dx_i) {
        const int bx = bx0 + dx_i;
        const float dx_box = fmaxf(fmaxf(float(bx) * bin_size - x.x, 0.0f), x.x - float(bx + 1) * bin_size);
        if (dyz + dx_box * dx_box > R_sq) continue;
        int s = 0, e = 0;
        if (warp_same_bin) {
          const int bidx = ((dz + search) * w_span + (dy + search)) * w_span + (dx_i + search);
          const int2 rng = s_w_bins[warp_id][bidx];
          s = rng.x;
          e = rng.y;
          if (s >= e) continue;
        }
        else {
          const int bid = surface_lookup_bin(
              bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
          if (bid < 0) continue;
          s = bin_starts[bid];
          e = s + bin_counts[bid];
        }
        for (int k = s; k < e; ++k) {
          const float3 p = sorted_pos[k];
          const float dsq = vlen_sq(vsub(x, p));
          const float3 pv = sorted_vel[k];
          if (dsq < best_dsq) {
            best_dsq = dsq;
            best_vel = pv;
          }
          if (dsq < R_sq) {
            const float u = 1.0f - dsq * inv_R_sq;
            const float w = u * u * u;
            w_sum += w;
            v_sum = vmad(pv, w, v_sum);
          }
        }
      }
    }
  }

  out_vel[vi] = (w_sum > 1.0e-7f) ? vmul(v_sum, 1.0f / w_sum) : best_vel;
}

__global__ void k_surface_gather_sorted_float(const int32_t *sorted_indices,
                                              const float *in_vals,
                                              const int count,
                                              float *out_sorted_vals)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out_sorted_vals[i] = in_vals[sorted_indices[i]];
  }
}

__global__ void k_surface_transfer_float_elendt(const float3 *verts,
                                                const int num_verts,
                                                const float radius,
                                                const float bin_size,
                                                const float inv_bin_size,
                                                const float3 *sorted_pos,
                                                const float *sorted_val,
                                                const uint64_t *bin_hash_keys,
                                                const int32_t *bin_hash_ids,
                                                const uint32_t bin_hash_mask,
                                                const int32_t *bin_starts,
                                                const int32_t *bin_counts,
                                                float *out_val)
{
  const int vi = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (vi < num_verts);
  const float3 x = valid ? verts[vi] : make_float3(0.0f, 0.0f, 0.0f);
  const float R = fmaxf(radius, 1.0e-5f);
  const float R_sq = R * R;
  const float inv_R_sq = 1.0f / R_sq;
  const int search = max(1, min(3, int(ceilf(R * inv_bin_size))));

  const int bx0 = valid ? floor_to_int(x.x * inv_bin_size) : 0;
  const int by0 = valid ? floor_to_int(x.y * inv_bin_size) : 0;
  const int bz0 = valid ? floor_to_int(x.z * inv_bin_size) : 0;

  const int lane = threadIdx.x & 31;
  const uint32_t val_mask = __ballot_sync(0xFFFFFFFFu, valid);
  if (val_mask == 0u) {
    return;
  }
  const int leader = __ffs(val_mask) - 1;
  const int lb_x = __shfl_sync(0xFFFFFFFFu, bx0, leader);
  const int lb_y = __shfl_sync(0xFFFFFFFFu, by0, leader);
  const int lb_z = __shfl_sync(0xFFFFFFFFu, bz0, leader);
  const bool warp_same_bin =
      (search <= 2) &&
      (__ballot_sync(0xFFFFFFFFu, !valid || (bx0 == lb_x && by0 == lb_y && bz0 == lb_z)) ==
       0xFFFFFFFFu);

  __shared__ int2 s_w_bins[8][125];
  const int warp_id = threadIdx.x >> 5;
  const int w_span = (search << 1) + 1;
  if (warp_same_bin) {
    const int w_cubed = w_span * w_span * w_span;
    for (int bidx = lane; bidx < w_cubed; bidx += 32) {
      const int lx = (bidx % w_span) - search;
      const int ly = ((bidx / w_span) % w_span) - search;
      const int lz = (bidx / (w_span * w_span)) - search;
      const int bid = surface_lookup_bin(
          bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(lb_x + lx, lb_y + ly, lb_z + lz));
      if (bid >= 0) {
        const int st = bin_starts[bid];
        s_w_bins[warp_id][bidx] = make_int2(st, st + bin_counts[bid]);
      }
      else {
        s_w_bins[warp_id][bidx] = make_int2(0, 0);
      }
    }
  }
  __syncwarp();
  if (!valid) {
    return;
  }

  float w_sum = 0.0f;
  float v_sum = 0.0f;
  float best_dsq = 1.0e30f;
  float best_val = 0.0f;

  for (int dz = -search; dz <= search; ++dz) {
    const int bz = bz0 + dz;
    const float dz_box = fmaxf(fmaxf(float(bz) * bin_size - x.z, 0.0f), x.z - float(bz + 1) * bin_size);
    if (dz_box * dz_box > R_sq) continue;
    for (int dy = -search; dy <= search; ++dy) {
      const int by = by0 + dy;
      const float dy_box = fmaxf(fmaxf(float(by) * bin_size - x.y, 0.0f), x.y - float(by + 1) * bin_size);
      const float dyz = dz_box * dz_box + dy_box * dy_box;
      if (dyz > R_sq) continue;
      for (int dx_i = -search; dx_i <= search; ++dx_i) {
        const int bx = bx0 + dx_i;
        const float dx_box = fmaxf(fmaxf(float(bx) * bin_size - x.x, 0.0f), x.x - float(bx + 1) * bin_size);
        if (dyz + dx_box * dx_box > R_sq) continue;
        int s = 0, e = 0;
        if (warp_same_bin) {
          const int bidx = ((dz + search) * w_span + (dy + search)) * w_span + (dx_i + search);
          const int2 rng = s_w_bins[warp_id][bidx];
          s = rng.x;
          e = rng.y;
          if (s >= e) continue;
        }
        else {
          const int bid = surface_lookup_bin(
              bin_hash_keys, bin_hash_ids, bin_hash_mask, pack_tile_key(bx, by, bz));
          if (bid < 0) continue;
          s = bin_starts[bid];
          e = s + bin_counts[bid];
        }
        for (int k = s; k < e; ++k) {
          const float3 p = sorted_pos[k];
          const float dsq = vlen_sq(vsub(x, p));
          const float pv = sorted_val[k];
          if (dsq < best_dsq) {
            best_dsq = dsq;
            best_val = pv;
          }
          if (dsq < R_sq) {
            const float u = 1.0f - dsq * inv_R_sq;
            const float w = u * u * u;
            w_sum += w;
            v_sum = fmaf(pv, w, v_sum);
          }
        }
      }
    }
  }

  out_val[vi] = (w_sum > 1.0e-7f) ? (v_sum / w_sum) : best_val;
}

/* -------------------------------------------------------------------- */
/** \name Zero-Copy CUDA Screen-Space Smooth Fluid & Particle Viewport Renderer
 * \{ */

struct DeviceFlipViewportCam {
  int w;
  int h;
  float view_mat[16];
  float proj_mat[16];
  float inv_proj_mat[16];
  float3 sun_dir_view;
  float3 sun_color;
  float3 ambient_color;
  float3 base_color;
  float roughness;
  float transmission;
  float ior;
  float particle_radius;
  float viscosity;
  int has_material_override;
  int alpha_is_transmittance;
  int reversed_z;
  int smooth_surface;
};

__device__ __forceinline__ uint2 vp_pack_rgba16f(const float4 a)
{
  const __half2 h0 = __floats2half2_rn(a.x, a.y);
  const __half2 h1 = __floats2half2_rn(a.z, a.w);
  const uint32_t p0 = uint32_t(__half_as_ushort(h0.x)) | (uint32_t(__half_as_ushort(h0.y)) << 16);
  const uint32_t p1 = uint32_t(__half_as_ushort(h1.x)) | (uint32_t(__half_as_ushort(h1.y)) << 16);
  return make_uint2(p0, p1);
}

__device__ __forceinline__ void vp_write_color(const cudaSurfaceObject_t surf,
                                               const int bits,
                                               float4 *cpu_rgba,
                                               const int w,
                                               const int u,
                                               const int v,
                                               const float4 rgba)
{
  if (surf != 0) {
    if (bits == 16) {
      surf2Dwrite(vp_pack_rgba16f(rgba), surf, u * 8, v);
    }
    else {
      surf2Dwrite(rgba, surf, u * 16, v);
    }
  }
  if (cpu_rgba != nullptr) {
    cpu_rgba[v * w + u] = rgba;
  }
}

__device__ __forceinline__ float3 vp_normalize(const float3 v)
{
  const float l = vlen(v);
  return (l > 1.0e-7f) ? vmul(v, 1.0f / l) : make_float3(0.0f, 0.0f, 1.0f);
}

__device__ __forceinline__ float3 vp_unproject_view(const float *inv_p,
                                                    const float nx,
                                                    const float ny,
                                                    const float nz)
{
  const float x = inv_p[0] * nx + inv_p[4] * ny + inv_p[8] * nz + inv_p[12];
  const float y = inv_p[1] * nx + inv_p[5] * ny + inv_p[9] * nz + inv_p[13];
  const float z = inv_p[2] * nx + inv_p[6] * ny + inv_p[10] * nz + inv_p[14];
  const float w = inv_p[3] * nx + inv_p[7] * ny + inv_p[11] * nz + inv_p[15];
  const float iw = 1.0f / (fabsf(w) < 1.0e-7f ? (w < 0.0f ? -1.0e-7f : 1.0e-7f) : w);
  return make_float3(x * iw, y * iw, z * iw);
}

__device__ __forceinline__ float3 vp_view_pos_from_eye_z(const DeviceFlipViewportCam &cam,
                                                         const int u,
                                                         const int v,
                                                         const float eye_z)
{
  const float nx = (2.0f * float(u) + 1.0f) / float(cam.w) - 1.0f;
  const float ny = (2.0f * float(v) + 1.0f) / float(cam.h) - 1.0f;
  const float vz = -eye_z;
  const float cz = cam.proj_mat[10] * vz + cam.proj_mat[14];
  const float cw = cam.proj_mat[11] * vz + cam.proj_mat[15];
  const float nz = cz / (fabsf(cw) < 1.0e-7f ? (cw < 0.0f ? -1.0e-7f : 1.0e-7f) : cw);
  return vp_unproject_view(cam.inv_proj_mat, nx, ny, nz);
}

__global__ void k_flip_viewport_clear_and_depth(const DeviceFlipViewportCam cam,
                                                const cudaSurfaceObject_t scene_depth_surf,
                                                const int has_scene_depth,
                                                uint32_t *d_depth_u32,
                                                float *d_thick,
                                                float *d_vel,
                                                float *d_wsum,
                                                float *d_scene_eye_z)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= cam.w || v >= cam.h) {
    return;
  }
  const int idx = v * cam.w + u;
  d_depth_u32[idx] = 0x7F800000u; /* +inf */
  d_thick[idx] = 0.0f;
  d_vel[idx] = 0.0f;
  d_wsum[idx] = 0.0f;

  float scene_z = 1.0e30f;
  if (has_scene_depth && scene_depth_surf != 0) {
    float z_raw = cam.reversed_z ? 0.0f : 1.0f;
    surf2Dread(&z_raw, scene_depth_surf, u * 4, v);
    const bool has_hit = cam.reversed_z ? (z_raw > 1.0e-7f) : (z_raw < 0.9999999f);
    if (has_hit) {
      const float nx = (2.0f * float(u) + 1.0f) / float(cam.w) - 1.0f;
      const float ny = (2.0f * float(v) + 1.0f) / float(cam.h) - 1.0f;
      const float nz = cam.reversed_z ? (1.0f - 2.0f * z_raw) : (2.0f * z_raw - 1.0f);
      const float3 pv = vp_unproject_view(cam.inv_proj_mat, nx, ny, nz);
      scene_z = -pv.z;
    }
  }
  d_scene_eye_z[idx] = scene_z;
}

__global__ void k_flip_viewport_splat_particles(const DeviceFlipViewportCam cam,
                                                const float3 *pos,
                                                const float3 *vel,
                                                const float *rad,
                                                const int count,
                                                const float *d_scene_eye_z,
                                                uint32_t *d_depth_u32,
                                                float *d_thick,
                                                float *d_vel,
                                                float *d_wsum)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const float3 pw = pos[p];
  const float vx = cam.view_mat[0] * pw.x + cam.view_mat[4] * pw.y + cam.view_mat[8] * pw.z +
                   cam.view_mat[12];
  const float vy = cam.view_mat[1] * pw.x + cam.view_mat[5] * pw.y + cam.view_mat[9] * pw.z +
                   cam.view_mat[13];
  const float vz = cam.view_mat[2] * pw.x + cam.view_mat[6] * pw.y + cam.view_mat[10] * pw.z +
                   cam.view_mat[14];

  const bool is_persp = fabsf(cam.proj_mat[11]) > 0.5f;
  const float eye_z = -vz;
  if (is_persp && eye_z <= 1.0e-3f) {
    return;
  }

  const float cx = cam.proj_mat[0] * vx + cam.proj_mat[4] * vy + cam.proj_mat[8] * vz +
                   cam.proj_mat[12];
  const float cy = cam.proj_mat[1] * vx + cam.proj_mat[5] * vy + cam.proj_mat[9] * vz +
                   cam.proj_mat[13];
  const float cw = cam.proj_mat[3] * vx + cam.proj_mat[7] * vy + cam.proj_mat[11] * vz +
                   cam.proj_mat[15];
  if (fabsf(cw) < 1.0e-6f) {
    return;
  }
  const float inv_cw = 1.0f / cw;
  const float ndc_x = cx * inv_cw;
  const float ndc_y = cy * inv_cw;
  if (ndc_x < -1.15f || ndc_x > 1.15f || ndc_y < -1.15f || ndc_y > 1.15f) {
    return;
  }

  const float raw_r = (rad != nullptr && rad[p] > 1.0e-6f) ? rad[p] : cam.particle_radius;
  const float r_splat = raw_r * (cam.smooth_surface ? 1.38f : 0.92f);

  const float sx = (ndc_x * 0.5f + 0.5f) * float(cam.w);
  const float sy = (ndc_y * 0.5f + 0.5f) * float(cam.h);
  const float r_px_x = fclamp(
      r_splat * fabsf(cam.proj_mat[0]) * (0.5f * float(cam.w)) * fabsf(inv_cw), 0.65f, 18.0f);
  const float r_px_y = fclamp(
      r_splat * fabsf(cam.proj_mat[5]) * (0.5f * float(cam.h)) * fabsf(inv_cw), 0.65f, 18.0f);

  const int x0 = max(0, int(floorf(sx - r_px_x)));
  const int x1 = min(cam.w - 1, int(ceilf(sx + r_px_x)));
  const int y0 = max(0, int(floorf(sy - r_px_y)));
  const int y1 = min(cam.h - 1, int(ceilf(sy + r_px_y)));
  if (x0 > x1 || y0 > y1) {
    return;
  }

  const float inv_rx = 1.0f / r_px_x;
  const float inv_ry = 1.0f / r_px_y;
  const float speed = (vel != nullptr) ? vlen(vel[p]) : 0.0f;
  const float z_bias = is_persp ? 0.0f : 1.0e4f;
  /* Compute exact Beer-Lambert optical saturation cap where exp(-sigma * thick) < 3e-4
   * across all RGB channels, avoiding redundant thickness atomics on deeply opaque pixels. */
  const bool viscous_def = (!cam.has_material_override && cam.viscosity >= 10.0f);
  const float max_c = viscous_def ? 0.92f :
                                    fmaxf(fmaxf(cam.base_color.x, cam.base_color.y), cam.base_color.z);
  const float min_sig = fmaxf(0.05f, 1.0f - max_c) * (viscous_def ? 6.0f : 3.2f);
  const float thick_cap = 8.5f / min_sig;

  for (int py = y0; py <= y1; ++py) {
    const float dy = (float(py) + 0.5f - sy) * inv_ry;
    const float dy2 = dy * dy;
    if (dy2 > 1.0f) {
      continue;
    }
    const int row = py * cam.w;
    for (int px = x0; px <= x1; ++px) {
      const float dx = (float(px) + 0.5f - sx) * inv_rx;
      const float d2 = dx * dx + dy2;
      if (d2 > 1.0f) {
        continue;
      }
      const float h_sph = sqrtf(fmaxf(0.0f, 1.0f - d2));
      const float z_sph = eye_z - r_splat * h_sph;
      if (is_persp && z_sph <= 1.0e-3f) {
        continue;
      }
      const int pix = row + px;
      if (z_sph > d_scene_eye_z[pix]) {
        continue;
      }
      const float z_key = z_sph + z_bias;
      if (z_key <= 0.0f) {
        continue;
      }
      const uint32_t key_u32 = __float_as_uint(z_key);
      /* Early-Z non-atomic pre-check eliminates >90% of atomicMin contention on deep interior
       * particles while guaranteeing bit-exact minimum depth. */
      const uint32_t existing_u32 = d_depth_u32[pix];
      uint32_t old_u32 = existing_u32;
      if (key_u32 < existing_u32) {
        old_u32 = atomicMin(&d_depth_u32[pix], key_u32);
      }
      if (d_thick[pix] < thick_cap) {
        atomicAdd(&d_thick[pix], 2.0f * r_splat * h_sph);
      }
      const float cur_min = (old_u32 == 0x7F800000u) ? 1.0e30f : __uint_as_float(old_u32);
      if (z_key <= cur_min + 2.5f * r_splat) {
        atomicAdd(&d_vel[pix], speed * h_sph);
        atomicAdd(&d_wsum[pix], h_sph);
      }
    }
  }
}

__global__ void k_flip_viewport_unpack_depth(const DeviceFlipViewportCam cam,
                                             const uint32_t *d_depth_u32,
                                             float *d_depth_out)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = cam.w * cam.h;
  if (idx >= n) {
    return;
  }
  const uint32_t u = d_depth_u32[idx];
  if (u == 0x7F800000u) {
    d_depth_out[idx] = 1.0e30f;
    return;
  }
  const bool is_persp = fabsf(cam.proj_mat[11]) > 0.5f;
  d_depth_out[idx] = __uint_as_float(u) - (is_persp ? 0.0f : 1.0e4f);
}

/** Narrow-Range Separable Bilateral depth & thickness filter (Truong & Yuksel, i3D 2018). */
template<int AXIS>
__global__ void k_flip_viewport_bilateral_1d(const DeviceFlipViewportCam cam,
                                             const float *depth_in,
                                             const float *thick_in,
                                             float *depth_out,
                                             float *thick_out)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= cam.w || v >= cam.h) {
    return;
  }
  const int idx = v * cam.w + u;
  const float center_z = depth_in[idx];
  if (center_z > 1.0e20f) {
    depth_out[idx] = 1.0e30f;
    thick_out[idx] = 0.0f;
    return;
  }

  const bool is_persp = fabsf(cam.proj_mat[11]) > 0.5f;
  const float r_splat = cam.particle_radius * 1.38f;
  const float r_px = fclamp(
      r_splat * fabsf(cam.proj_mat[5]) * (0.5f * float(cam.h)) /
          (is_persp ? fmaxf(center_z, 1.0e-3f) : 1.0f),
      1.0f,
      8.0f);
  const int R = max(2, min(7, int(roundf(r_px * 1.45f))));
  const float sigma_s = fmaxf(1.2f, float(R) * 0.55f);
  const float inv_2ss = 0.5f / (sigma_s * sigma_s);
  const float sigma_r = fmaxf(1.0e-4f, r_splat * 1.85f);
  const float inv_2sr = 0.5f / (sigma_r * sigma_r);
  const float max_diff = r_splat * 4.2f;

  float z_sum = center_z;
  float t_sum = thick_in[idx];
  float w_sum = 1.0f;
  float wt_sum = 1.0f;

  for (int k = -R; k <= R; ++k) {
    if (k == 0) {
      continue;
    }
    const int nu = (AXIS == 0) ? (u + k) : u;
    const int nv = (AXIS == 1) ? (v + k) : v;
    if (nu < 0 || nu >= cam.w || nv < 0 || nv >= cam.h) {
      continue;
    }
    const int nidx = nv * cam.w + nu;
    const float nz = depth_in[nidx];
    const float ws = expf(-float(k * k) * inv_2ss);
    if (nz > 1.0e20f) {
      continue;
    }
    t_sum += ws * thick_in[nidx];
    wt_sum += ws;
    const float dz = nz - center_z;
    if (fabsf(dz) > max_diff) {
      continue;
    }
    const float wr = expf(-(dz * dz) * inv_2sr);
    const float w = ws * wr;
    z_sum += w * nz;
    w_sum += w;
  }

  depth_out[idx] = z_sum / w_sum;
  thick_out[idx] = t_sum / wt_sum;
}

__global__ void k_flip_viewport_shade_composite(const DeviceFlipViewportCam cam,
                                                const float *d_depth,
                                                const float *d_thick,
                                                const float *d_vel,
                                                const float *d_wsum,
                                                const float *d_scene_eye_z,
                                                const cudaSurfaceObject_t color_surf,
                                                const int color_bits,
                                                float4 *cpu_rgba)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= cam.w || v >= cam.h) {
    return;
  }
  const float empty_a = cam.alpha_is_transmittance ? 1.0f : 0.0f;
  const int idx = v * cam.w + u;
  const float z_eye = d_depth[idx];
  if (z_eye > 1.0e20f || z_eye > d_scene_eye_z[idx]) {
    vp_write_color(
        color_surf, color_bits, cpu_rgba, cam.w, u, v, make_float4(0.0f, 0.0f, 0.0f, empty_a));
    return;
  }

  const float3 P = vp_view_pos_from_eye_z(cam, u, v, z_eye);

  /* Edge-aware finite-difference normal reconstruction (prevents dark silhouette halos). */
  const float zr = (u + 1 < cam.w) ? d_depth[idx + 1] : 1.0e30f;
  const float zl = (u > 0) ? d_depth[idx - 1] : 1.0e30f;
  const float zu = (v + 1 < cam.h) ? d_depth[idx + cam.w] : 1.0e30f;
  const float zd = (v > 0) ? d_depth[idx - cam.w] : 1.0e30f;

  float3 dpdx = make_float3(1.0f, 0.0f, 0.0f);
  const bool ok_r = (zr < 1.0e20f);
  const bool ok_l = (zl < 1.0e20f);
  if (ok_r && ok_l) {
    const float3 pr = vp_view_pos_from_eye_z(cam, u + 1, v, zr);
    const float3 pl = vp_view_pos_from_eye_z(cam, u - 1, v, zl);
    dpdx = (fabsf(zr - z_eye) < fabsf(z_eye - zl)) ? vsub(pr, P) : vsub(P, pl);
  }
  else if (ok_r) {
    dpdx = vsub(vp_view_pos_from_eye_z(cam, u + 1, v, zr), P);
  }
  else if (ok_l) {
    dpdx = vsub(P, vp_view_pos_from_eye_z(cam, u - 1, v, zl));
  }

  float3 dpdy = make_float3(0.0f, 1.0f, 0.0f);
  const bool ok_u = (zu < 1.0e20f);
  const bool ok_d = (zd < 1.0e20f);
  if (ok_u && ok_d) {
    const float3 pu = vp_view_pos_from_eye_z(cam, u, v + 1, zu);
    const float3 pd = vp_view_pos_from_eye_z(cam, u, v - 1, zd);
    dpdy = (fabsf(zu - z_eye) < fabsf(z_eye - zd)) ? vsub(pu, P) : vsub(P, pd);
  }
  else if (ok_u) {
    dpdy = vsub(vp_view_pos_from_eye_z(cam, u, v + 1, zu), P);
  }
  else if (ok_d) {
    dpdy = vsub(P, vp_view_pos_from_eye_z(cam, u, v - 1, zd));
  }

  float3 N = vcross(dpdx, dpdy);
  const float nlen = vlen(N);
  N = (nlen > 1.0e-12f) ? vmul(N, 1.0f / nlen) : make_float3(0.0f, 0.0f, 1.0f);
  if (N.z < 0.0f) {
    N = vmul(N, -1.0f);
  }

  const bool is_persp = fabsf(cam.proj_mat[11]) > 0.5f;
  const float3 V = is_persp ? vp_normalize(vmul(P, -1.0f)) : make_float3(0.0f, 0.0f, 1.0f);
  const float3 L = vp_normalize(cam.sun_dir_view);
  const float NdotV = fclamp(vdot(N, V), 0.0f, 1.0f);
  const float NdotL = fclamp(vdot(N, L), 0.0f, 1.0f);
  const float wrap_diff = fclamp((vdot(N, L) + 0.35f) / 1.35f, 0.0f, 1.0f);

  const bool viscous_default = (!cam.has_material_override && cam.viscosity >= 10.0f);
  float3 base_col = cam.base_color;
  float rough = fclamp(cam.roughness, 0.03f, 0.85f);
  float trans_w = fclamp(cam.transmission, 0.0f, 1.0f);
  float ior = fmaxf(cam.ior, 1.05f);
  if (viscous_default) {
    /* Rich golden translucent honey default when Viscosity >= 10 and no material assigned. */
    base_col = make_float3(0.92f, 0.56f, 0.06f);
    rough = 0.09f;
    trans_w = 0.55f;
    ior = 1.49f;
  }

  const float thick = fmaxf(0.0f, d_thick[idx]);
  const float avg_speed = (d_wsum[idx] > 1.0e-5f) ? (d_vel[idx] / d_wsum[idx]) : 0.0f;

  /* Beer-Lambert optical absorption through fluid thickness. */
  const float absorb_scale = viscous_default ? 6.0f : 3.2f;
  const float3 sigma = make_float3(
      fmaxf(0.05f, 1.0f - base_col.x) * absorb_scale,
      fmaxf(0.05f, 1.0f - base_col.y) * absorb_scale,
      fmaxf(0.05f, 1.0f - base_col.z) * absorb_scale);
  const float3 atten = make_float3(
      expf(-sigma.x * thick), expf(-sigma.y * thick), expf(-sigma.z * thick));

  /* Analytical studio sky/horizon environment reflection for crisp liquid read. */
  const float3 R = vsub(vmul(N, 2.0f * NdotV), V);
  const float sky_t = fclamp(R.y * 0.5f + 0.5f, 0.0f, 1.0f);
  const float3 env_low = make_float3(0.09f, 0.12f, 0.16f);
  const float3 env_mid = make_float3(0.42f, 0.48f, 0.56f);
  const float3 env_top = make_float3(0.78f, 0.86f, 0.96f);
  float3 env_col = (sky_t < 0.5f) ?
                       vadd(vmul(env_low, 1.0f - sky_t * 2.0f), vmul(env_mid, sky_t * 2.0f)) :
                       vadd(vmul(env_mid, 1.0f - (sky_t - 0.5f) * 2.0f),
                            vmul(env_top, (sky_t - 0.5f) * 2.0f));
  env_col = vmul(env_col, 1.0f - 0.45f * rough);

  /* Schlick Fresnel & GGX-style specular highlight. */
  const float f0_s = (ior - 1.0f) / (ior + 1.0f);
  const float f0 = f0_s * f0_s;
  const float fresnel = f0 + (1.0f - f0) * powf(1.0f - NdotV, 5.0f);

  const float3 H = vp_normalize(vadd(L, V));
  const float NdotH = fclamp(vdot(N, H), 0.0f, 1.0f);
  const float a2 = rough * rough * rough * rough;
  const float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
  const float ggx = a2 / fmaxf(3.14159265f * denom * denom, 1.0e-5f);
  const float spec_val = fminf(ggx * (0.25f + 0.75f * NdotL) * 0.35f, 4.0f);
  const float3 spec_col = vmul(cam.sun_color, spec_val);

  /* Subtle velocity whitewater foam on energetic water crests (disabled for viscous liquids). */
  const float foam = (!viscous_default && cam.viscosity < 5.0f) ?
                         fclamp((avg_speed - 2.2f) * 0.18f, 0.0f, 0.55f) *
                             fclamp(0.4f + 0.6f * (1.0f - atten.x), 0.0f, 1.0f) :
                         0.0f;

  /* Subsurface / transmitted body color + direct & ambient lighting. */
  const float3 body_lit = make_float3(
      base_col.x * (cam.ambient_color.x + cam.sun_color.x * wrap_diff * 0.85f),
      base_col.y * (cam.ambient_color.y + cam.sun_color.y * wrap_diff * 0.85f),
      base_col.z * (cam.ambient_color.z + cam.sun_color.z * wrap_diff * 0.85f));
  const float3 deep_col = make_float3(
      body_lit.x * (0.35f + 0.65f * atten.x),
      body_lit.y * (0.35f + 0.65f * atten.y),
      body_lit.z * (0.35f + 0.65f * atten.z));

  float3 col = vadd(vmul(deep_col, 1.0f - fresnel), vmul(env_col, fresnel));
  col = vadd(col, spec_col);
  if (foam > 1.0e-4f) {
    const float3 foam_col = make_float3(0.92f, 0.96f, 1.0f);
    col = vadd(vmul(col, 1.0f - foam), vmul(foam_col, foam));
  }

  const float thick_cov = 1.0f - expf(-thick * (viscous_default ? 5.5f : 4.2f));
  const float base_alpha = (trans_w > 0.5f && !viscous_default) ?
                               (0.72f + 0.28f * thick_cov) :
                               (0.90f + 0.10f * thick_cov);
  const float alpha = fclamp(base_alpha + fresnel * 0.30f + foam * 0.30f, 0.72f, 1.0f);

  const float out_a = cam.alpha_is_transmittance ? (1.0f - alpha) : alpha;
  const float4 out_rgba = make_float4(col.x * alpha, col.y * alpha, col.z * alpha, out_a);
  vp_write_color(color_surf, color_bits, cpu_rgba, cam.w, u, v, out_rgba);
}

/* -------------------------------------------------------------------- */
/** \name Multi-Physics 2-Way Coupling Kernels (RBD Wrenches, Porous, Pyro)
 * \{ */

struct DeviceForeignFieldView {
  int32_t num_tiles = 0;
  float dx = 0.05f;
  float inv_dx = 20.0f;
  float3 origin = {0.0f, 0.0f, 0.0f};
  float fluid_density = 1.225f;
  bool vel_is_mac = true;
  const int32_t *tile_coords = nullptr;
  const float *vel_x = nullptr;
  const float *vel_y = nullptr;
  const float *vel_z = nullptr;
  const float *pressure = nullptr;
  const float *temperature = nullptr;
  const float *density = nullptr;
  uint32_t hash_mask = 0u;
  const uint64_t *hash_keys = nullptr;
  const int32_t *hash_ids = nullptr;
};

__global__ void k_build_foreign_tile_hash(const int32_t *tile_coords,
                                          const int32_t num_tiles,
                                          const uint32_t hash_mask,
                                          uint64_t *hash_keys,
                                          int32_t *hash_ids)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tiles) {
    return;
  }
  const int tx = tile_coords[t * 3 + 0];
  const int ty = tile_coords[t * 3 + 1];
  const int tz = tile_coords[t * 3 + 2];
  const uint64_t key = pack_tile_key(tx, ty, tz);
  uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const unsigned long long old = atomicCAS(
        reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
        static_cast<unsigned long long>(EMPTY_TILE_KEY),
        static_cast<unsigned long long>(key));
    if (old == static_cast<unsigned long long>(EMPTY_TILE_KEY) ||
        old == static_cast<unsigned long long>(key))
    {
      hash_ids[slot] = t;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

__device__ __forceinline__ int32_t d_foreign_find_tile(const DeviceForeignFieldView &fv,
                                                       const int tx,
                                                       const int ty,
                                                       const int tz)
{
  if (fv.num_tiles <= 0 || fv.hash_keys == nullptr) {
    return -1;
  }
  const uint64_t key = pack_tile_key(tx, ty, tz);
  uint32_t slot = uint32_t(hash_tile_key(key)) & fv.hash_mask;
  const uint32_t max_probe = (fv.hash_mask < 256u) ? fv.hash_mask : 256u;
  for (uint32_t probe = 0; probe <= max_probe; ++probe) {
    const uint64_t k = fv.hash_keys[slot];
    if (k == key) {
      return fv.hash_ids[slot];
    }
    if (k == EMPTY_TILE_KEY) {
      return -1;
    }
    slot = (slot + 1u) & fv.hash_mask;
  }
  return -1;
}

__device__ __forceinline__ float d_foreign_fetch(const DeviceForeignFieldView &fv,
                                                 const float *ch,
                                                 const int gx,
                                                 const int gy,
                                                 const int gz,
                                                 const float bg)
{
  if (ch == nullptr) {
    return bg;
  }
  const int32_t tid = d_foreign_find_tile(fv, floor_div8(gx), floor_div8(gy), floor_div8(gz));
  if (tid < 0) {
    return bg;
  }
  const float v = ch[(tid << 9) | local_linear_index(mod8(gx), mod8(gy), mod8(gz))];
  return isfinite(v) ? v : bg;
}

__device__ __forceinline__ float d_foreign_trilinear(const DeviceForeignFieldView &fv,
                                                     const float *ch,
                                                     const float gx,
                                                     const float gy,
                                                     const float gz,
                                                     const float bg)
{
  if (ch == nullptr) {
    return bg;
  }
  const int i0 = int(floorf(gx));
  const int j0 = int(floorf(gy));
  const int k0 = int(floorf(gz));
  const float fx = gx - float(i0);
  const float fy = gy - float(j0);
  const float fz = gz - float(k0);
  const float c000 = d_foreign_fetch(fv, ch, i0, j0, k0, bg);
  const float c100 = d_foreign_fetch(fv, ch, i0 + 1, j0, k0, bg);
  const float c010 = d_foreign_fetch(fv, ch, i0, j0 + 1, k0, bg);
  const float c110 = d_foreign_fetch(fv, ch, i0 + 1, j0 + 1, k0, bg);
  const float c001 = d_foreign_fetch(fv, ch, i0, j0, k0 + 1, bg);
  const float c101 = d_foreign_fetch(fv, ch, i0 + 1, j0, k0 + 1, bg);
  const float c011 = d_foreign_fetch(fv, ch, i0, j0 + 1, k0 + 1, bg);
  const float c111 = d_foreign_fetch(fv, ch, i0 + 1, j0 + 1, k0 + 1, bg);
  const float c00 = c000 + fx * (c100 - c000);
  const float c10 = c010 + fx * (c110 - c010);
  const float c01 = c001 + fx * (c101 - c001);
  const float c11 = c011 + fx * (c111 - c011);
  const float c0 = c00 + fy * (c10 - c00);
  const float c1 = c01 + fy * (c11 - c01);
  return c0 + fz * (c1 - c0);
}

/**
 * Direct GPU-to-GPU Pyro -> FLIP blast, aerodynamic wind drag, and optional thermal evaporation.
 */
__global__ void k_apply_pyro_to_flip_particles(const DeviceGridTopo topo,
                                               DeviceParticlesView pt,
                                               const float *phi_surface,
                                               const DeviceForeignFieldView pyro,
                                               const float flip_density,
                                               const float default_radius,
                                               const float blast_scale,
                                               const float evap_rate,
                                               const float dt_sub,
                                               const float *d_dt_sub,
                                               coupling::CouplingMomentumDeposit *d_evap_out,
                                               int32_t *d_evap_count,
                                               const int32_t max_evap,
                                               int32_t *has_dead_out)
{
  const float dt_eff = (d_dt_sub != nullptr) ? *d_dt_sub : dt_sub;
  if (dt_eff <= 1.0e-7f) {
    return;
  }
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int act_n = pt.active_count();
  if (p >= act_n || (pt.alive != nullptr && pt.alive[p] == 0u)) {
    return;
  }
  const float3 pos = pt.pos[p];
  const float ix = (pos.x - pyro.origin.x) * pyro.inv_dx;
  const float iy = (pos.y - pyro.origin.y) * pyro.inv_dx;
  const float iz = (pos.z - pyro.origin.z) * pyro.inv_dx;
  const float cx = ix - 0.5f;
  const float cy = iy - 0.5f;
  const float cz = iz - 0.5f;

  /* Quick tile presence check before trilinear sampling. */
  const int32_t ptid = d_foreign_find_tile(
      pyro, floor_div8(int(floorf(ix))), floor_div8(int(floorf(iy))), floor_div8(int(floorf(iz))));
  if (ptid < 0) {
    return;
  }

  float3 v_pyro;
  if (pyro.vel_is_mac) {
    v_pyro.x = d_foreign_trilinear(pyro, pyro.vel_x, ix, cy, cz, 0.0f);
    v_pyro.y = d_foreign_trilinear(pyro, pyro.vel_y, cx, iy, cz, 0.0f);
    v_pyro.z = d_foreign_trilinear(pyro, pyro.vel_z, cx, cy, iz, 0.0f);
  }
  else {
    v_pyro.x = d_foreign_trilinear(pyro, pyro.vel_x, cx, cy, cz, 0.0f);
    v_pyro.y = d_foreign_trilinear(pyro, pyro.vel_y, cx, cy, cz, 0.0f);
    v_pyro.z = d_foreign_trilinear(pyro, pyro.vel_z, cx, cy, cz, 0.0f);
  }

  const float rho_f = fmaxf(flip_density, 1.0f);
  const float rho_p = fmaxf(pyro.fluid_density, 0.1f);
  const float rp = (pt.radius != nullptr && pt.radius[p] > 1.0e-5f) ? pt.radius[p] :
                                                                      fmaxf(default_radius, 0.005f);
  const float phi_s = (phi_surface != nullptr) ?
                          topo.sample_cell_scalar(phi_surface, pos, topo.sdf_background) :
                          0.0f;
  const float surf_w = 0.25f + 0.75f * fclamp(1.0f + phi_s / (2.0f * topo.dx), 0.0f, 1.0f);

  float3 dv = make_float3(0.0f, 0.0f, 0.0f);

  /* Blast impulse from Pyro -grad(p). */
  if (blast_scale > 0.0f && pyro.pressure != nullptr) {
    const float inv_2h = 0.5f * pyro.inv_dx;
    const float gx = (d_foreign_trilinear(pyro, pyro.pressure, cx + 1.0f, cy, cz, 0.0f) -
                      d_foreign_trilinear(pyro, pyro.pressure, cx - 1.0f, cy, cz, 0.0f)) *
                     inv_2h;
    const float gy = (d_foreign_trilinear(pyro, pyro.pressure, cx, cy + 1.0f, cz, 0.0f) -
                      d_foreign_trilinear(pyro, pyro.pressure, cx, cy - 1.0f, cz, 0.0f)) *
                     inv_2h;
    const float gz = (d_foreign_trilinear(pyro, pyro.pressure, cx, cy, cz + 1.0f, 0.0f) -
                      d_foreign_trilinear(pyro, pyro.pressure, cx, cy, cz - 1.0f, 0.0f)) *
                     inv_2h;
    /* Pyro pressure is velocity-potential p_phys * dt / rho_p -> scale by blast_scale * surf_w. */
    const float blast_k = -blast_scale * surf_w * (rho_p / rho_f) * 25.0f;
    dv.x += gx * blast_k;
    dv.y += gy * blast_k;
    dv.z += gz * blast_k;
  }

  /* Aerodynamic wind drag from Pyro velocity. */
  const float3 v_rel = vsub(v_pyro, pt.vel[p]);
  const float speed = vlen(v_rel);
  if (speed > 1.0e-4f) {
    const float drag_k = fminf(0.5f, 0.375f * (rho_p / (rho_f * rp)) * speed * dt_eff * surf_w *
                                         fmaxf(blast_scale, 0.5f));
    dv.x += v_rel.x * drag_k;
    dv.y += v_rel.y * drag_k;
    dv.z += v_rel.z * drag_k;
  }

  const float dv_len = vlen(dv);
  const float max_dv = 20.0f;
  if (dv_len > max_dv) {
    dv = vmul(dv, max_dv / dv_len);
  }
  pt.vel[p] = vadd(pt.vel[p], dv);

  /* Optional thermal evaporation on hot Pyro contact near liquid free surface. */
  if (evap_rate > 0.0f && pyro.temperature != nullptr && phi_s > -1.5f * topo.dx) {
    const float temp = d_foreign_trilinear(pyro, pyro.temperature, cx, cy, cz, 0.0f);
    if (temp > 1.0f) {
      const float prob = fclamp((temp - 1.0f) * evap_rate * dt_eff, 0.0f, 0.5f);
      const uint32_t rng = hash_u32(uint32_t(p) * 747796405u + uint32_t(temp * 1000.0f));
      if (rand_float01(rng) < prob) {
        if (d_evap_out != nullptr && d_evap_count != nullptr) {
          const int32_t slot = atomicAdd(d_evap_count, 1);
          if (slot < max_evap) {
            coupling::CouplingMomentumDeposit dep{};
            dep.pos = {pos.x, pos.y, pos.z};
            dep.impulse = {0.0f, 0.0f, 0.5f};
            dep.radius = 2.0f * topo.dx;
            dep.heat_emit = -0.35f;
            dep.smoke_emit = 0.8f;
            dep.fuel_emit = 0.0f;
            d_evap_out[slot] = dep;
          }
        }
        if (pt.alive != nullptr) {
          pt.alive[p] = 0u;
          if (has_dead_out != nullptr) {
            *has_dead_out = 1;
          }
        }
      }
    }
  }
}

/**
 * Scatter Vellum/XPBD porous equal-and-opposite momentum deposits into FLIP MAC velocity grid.
 */
__global__ void k_apply_flip_porous_deposits(const DeviceGridTopo topo,
                                             const coupling::CouplingMomentumDeposit *deposits,
                                             const int32_t num_deposits,
                                             const float fluid_density,
                                             const float sub_weight,
                                             const float *phi_solid,
                                             const bool has_thin_col,
                                             float *vel_u,
                                             float *vel_v,
                                             float *vel_w)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_deposits) {
    return;
  }
  const coupling::CouplingMomentumDeposit dep = deposits[idx];
  const float cell_mass = fmaxf(fluid_density * topo.dx * topo.dx * topo.dx, 1.0e-5f);
  float3 dv = make_float3((dep.impulse.x * sub_weight) / cell_mass,
                          (dep.impulse.y * sub_weight) / cell_mass,
                          (dep.impulse.z * sub_weight) / cell_mass);
  if (has_thin_col) {
    /* Impermeable thin-shell colliders (e.g. Vellum cloth) already enforce normal contact &
     * cut-cell pressure; strip any solid-normal kick so pooled water never bounces upward. */
    if (phi_solid == nullptr) {
      return;
    }
    const float3 g_phi = topo.sample_cell_gradient(phi_solid,
                                                   make_float3(dep.pos.x, dep.pos.y, dep.pos.z),
                                                   topo.sdf_background);
    const float g_len = vlen(g_phi);
    if (g_len <= 1.0e-4f) {
      return;
    }
    const float3 n = vmul(g_phi, 1.0f / g_len);
    dv = vmul(vsub(dv, vmul(n, vdot(dv, n))), 0.15f);
  }
  const float dv_len = vlen(dv);
  if (dv_len < 1.0e-7f || !isfinite(dv.x) || !isfinite(dv.y) || !isfinite(dv.z)) {
    return;
  }
  const float dv_cap = has_thin_col ? 1.0f : 25.0f;
  if (dv_len > dv_cap) {
    dv = vmul(dv, dv_cap / dv_len);
  }
  const float rad = fmaxf(dep.radius, topo.dx);
  const int r_cells = min(2, max(0, int(ceilf(rad * topo.inv_dx))));
  const int ci = int(floorf((dep.pos.x - topo.origin.x) * topo.inv_dx));
  const int cj = int(floorf((dep.pos.y - topo.origin.y) * topo.inv_dx));
  const int ck = int(floorf((dep.pos.z - topo.origin.z) * topo.inv_dx));

  float w_sum = 0.0f;
  for (int dz = -r_cells; dz <= r_cells; ++dz) {
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      for (int dx_i = -r_cells; dx_i <= r_cells; ++dx_i) {
        const float d = sqrtf(float(dx_i * dx_i + dy * dy + dz * dz)) * topo.dx;
        const float w = fmaxf(0.0f, 1.0f - d / (rad + 1.0e-5f));
        w_sum += w;
      }
    }
  }
  const float inv_w = (w_sum > 1.0e-6f) ? (1.0f / w_sum) : 1.0f;

  for (int dz = -r_cells; dz <= r_cells; ++dz) {
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      for (int dx_i = -r_cells; dx_i <= r_cells; ++dx_i) {
        const int v = topo.find_voxel(ci + dx_i, cj + dy, ck + dz);
        if (v < 0) {
          continue;
        }
        const float d = sqrtf(float(dx_i * dx_i + dy * dy + dz * dz)) * topo.dx;
        const float w = fmaxf(0.0f, 1.0f - d / (rad + 1.0e-5f)) * inv_w;
        if (w <= 0.0f) {
          continue;
        }
        atomicAdd(&vel_u[v], dv.x * w);
        atomicAdd(&vel_v[v], dv.y * w);
        atomicAdd(&vel_w[v], dv.z * w);
      }
    }
  }
}

/**
 * 2-Way FLIP -> RBD GPU wrench reduction: integrates exact physical cut-cell pressure force
 * `-int(p_Pa * n_s dA)` (Archimedes buoyancy + dynamic wave impact), quadratic hydrodynamic
 * drag `-0.5 * rho_f * Cd * dA * |v_rel| * v_rel`, and added-mass damping (`m_added = 0.5 * rho_f * V_sub`)
 * per `collider_id` into `d_wrench_accum[0..num_bodies-1]`.
 */
__global__ void k_reduce_flip_collider_wrenches(const DeviceGridTopo topo,
                                                const float *pressure,
                                                const float *phi_surface,
                                                const float *phi_solid,
                                                const int32_t *solid_collider_id,
                                                const float *open_u,
                                                const float *open_v,
                                                const float *open_w,
                                                const float *vel_u,
                                                const float *vel_v,
                                                const float *vel_w,
                                                const float3 *solid_vel_cell,
                                                const float3 *collider_coms,
                                                const int32_t num_bodies,
                                                const float fluid_density,
                                                const float total_dt,
                                                const float sub_weight,
                                                const float *d_dt_sub,
                                                DeviceWrenchAccum *wrench_accum)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles || num_bodies <= 0) {
    return;
  }
  const float inv_total_dt = 1.0f / fmaxf(total_dt, 1.0e-6f);
  const float sub_w = (d_dt_sub != nullptr) ? ((*d_dt_sub) * inv_total_dt) : sub_weight;
  if (sub_w <= 0.0f) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const float ps_c = phi_solid[v];
  const float pf_c = phi_surface[v];
  const int32_t cid_c = solid_collider_id[v];
  const bool solid_c = (ps_c <= 0.0f) && (cid_c >= 0) && (cid_c < num_bodies);
  const bool fluid_c = (ps_c > 0.0f) && ((pf_c < 0.0f) || (pressure[v] > 0.0f));

  const float face_area = topo.dx * topo.dx;
  const float p_c = fmaxf(0.0f, pressure[v]);
  const float rho_f = fmaxf(fluid_density, 1.0f);
  constexpr float kDragCoeff = 1.05f;
  const float tau_am = fmaxf(4.0f * total_dt, 0.08f);

  auto sample_cell_vel = [&](const int cell_idx) -> float3 {
    const int t_f = cell_idx >> 9;
    const int l_f = cell_idx & 511;
    const int ux = topo.upper_face(0, t_f, l_f);
    const int uy = topo.upper_face(1, t_f, l_f);
    const int uz = topo.upper_face(2, t_f, l_f);
    const float u = 0.5f * (vel_u[cell_idx] + ((ux >= 0) ? vel_u[ux] : vel_u[cell_idx]));
    const float vv = 0.5f * (vel_v[cell_idx] + ((uy >= 0) ? vel_v[uy] : vel_v[cell_idx]));
    const float w = 0.5f * (vel_w[cell_idx] + ((uz >= 0) ? vel_w[uz] : vel_w[cell_idx]));
    return make_float3(isfinite(u) ? u : 0.0f, isfinite(vv) ? vv : 0.0f, isfinite(w) ? w : 0.0f);
  };

  const int nbrs[3] = {topo.neighbor_voxel(tid, local, -1, 0, 0),
                       topo.neighbor_voxel(tid, local, 0, -1, 0),
                       topo.neighbor_voxel(tid, local, 0, 0, -1)};
  (void)open_u;
  (void)open_v;
  (void)open_w;

  for (int a = 0; a < 3; ++a) {
    const int n = nbrs[a];
    if (n < 0) {
      continue;
    }
    const float ps_n = phi_solid[n];
    const float pf_n = phi_surface[n];
    const int32_t cid_n = solid_collider_id[n];
    const bool solid_n = (ps_n <= 0.0f) && (cid_n >= 0) && (cid_n < num_bodies);
    const bool fluid_n = (ps_n > 0.0f) && ((pf_n < 0.0f) || (pressure[n] > 0.0f));

    int32_t target_cid = -1;
    int solid_idx = -1;
    int fluid_idx = -1;
    float signed_p = 0.0f;
    /* Full cell-face area on closed voxelized solid boundary ensures exact Archimedes integral. */
    const float dA = face_area;
    if (dA <= 1.0e-8f) {
      continue;
    }

    if (solid_c && fluid_n) {
      /* Solid at c, fluid at c - e_a => outward solid normal is -e_a => force is +p * dA * e_a. */
      const float p_n = fmaxf(0.0f, pressure[n]);
      target_cid = cid_c;
      solid_idx = v;
      fluid_idx = n;
      signed_p = isfinite(p_n) ? (p_n * dA * sub_w) : 0.0f;
    }
    else if (solid_n && fluid_c) {
      /* Solid at c - e_a, fluid at c => outward solid normal is +e_a => force is -p * dA * e_a. */
      target_cid = cid_n;
      solid_idx = n;
      fluid_idx = v;
      signed_p = isfinite(p_c) ? (-p_c * dA * sub_w) : 0.0f;
    }

    if (target_cid >= 0) {
      float3 F = make_float3((a == 0) ? signed_p : 0.0f,
                             (a == 1) ? signed_p : 0.0f,
                             (a == 2) ? signed_p : 0.0f);

      /* Quadratic hydrodynamic drag + added-mass damping at wetted cut-cell interface. */
      const float3 v_f = sample_cell_vel(fluid_idx);
      const float3 v_s = (solid_vel_cell != nullptr) ? solid_vel_cell[solid_idx] :
                                                       make_float3(0.0f, 0.0f, 0.0f);
      const float3 v_rel = make_float3(
          (isfinite(v_f.x) ? v_f.x : 0.0f) - (isfinite(v_s.x) ? v_s.x : 0.0f),
          (isfinite(v_f.y) ? v_f.y : 0.0f) - (isfinite(v_s.y) ? v_s.y : 0.0f),
          (isfinite(v_f.z) ? v_f.z : 0.0f) - (isfinite(v_s.z) ? v_s.z : 0.0f));
      const float v_rel_mag = vlen(v_rel);
      const float m_added_face = 0.25f * rho_f * (topo.dx * dA);
      const float k_quad = 0.5f * rho_f * kDragCoeff * dA * v_rel_mag * sub_w;
      const float k_am = (m_added_face / tau_am) * sub_w;
      const float k_tot = k_quad + k_am;
      F.x += v_rel.x * k_tot;
      F.y += v_rel.y * k_tot;
      F.z += v_rel.z * k_tot;

      if (vlen_sq(F) > 1.0e-12f && isfinite(F.x) && isfinite(F.y) && isfinite(F.z)) {
        const float3 fpos = topo.face_pos_world(a, tid, local);
        const float3 com = (collider_coms != nullptr) ? collider_coms[target_cid] :
                                                        make_float3(0.0f, 0.0f, 0.0f);
        const float3 T = vcross(vsub(fpos, com), F);
        atomicAdd(&wrench_accum[target_cid].fx, F.x);
        atomicAdd(&wrench_accum[target_cid].fy, F.y);
        atomicAdd(&wrench_accum[target_cid].fz, F.z);
        atomicAdd(&wrench_accum[target_cid].tx, isfinite(T.x) ? T.x : 0.0f);
        atomicAdd(&wrench_accum[target_cid].ty, isfinite(T.y) ? T.y : 0.0f);
        atomicAdd(&wrench_accum[target_cid].tz, isfinite(T.z) ? T.z : 0.0f);
        atomicAdd(&wrench_accum[target_cid].contacts, 1);
      }
    }
  }
}

__global__ void k_finalize_flip_wrenches(const DeviceWrenchAccum *accum,
                                         const float3 *collider_coms,
                                         const int32_t num_bodies,
                                         coupling::CouplingBodyWrench *out_wrenches)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_bodies) {
    return;
  }
  const DeviceWrenchAccum a = accum[b];
  const float3 com = (collider_coms != nullptr) ? collider_coms[b] : make_float3(0.0f, 0.0f, 0.0f);
  coupling::CouplingBodyWrench w{};
  w.collider_id = b;
  w.contact_count = a.contacts;
  w.com = {isfinite(com.x) ? com.x : 0.0f, isfinite(com.y) ? com.y : 0.0f,
           isfinite(com.z) ? com.z : 0.0f};
  auto clamp_f = [](const float val) -> float {
    return isfinite(val) ? fclamp(val, -1.0e5f, 1.0e5f) : 0.0f;
  };
  w.force = {clamp_f(a.fx), clamp_f(a.fy), clamp_f(a.fz)};
  w.torque = {clamp_f(a.tx), clamp_f(a.ty), clamp_f(a.tz)};
  out_wrenches[b] = w;
}

__global__ void k_collect_flip_spray_emissions(const DeviceGridTopo topo,
                                               const DeviceParticlesView pt,
                                               const float *phi_surface,
                                               const float particle_mass,
                                               const float min_speed_sq,
                                               coupling::CouplingMomentumDeposit *out_deposits,
                                               int32_t *out_count,
                                               const int32_t max_deposits)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int act_n = pt.active_count();
  if (p >= act_n || (pt.alive != nullptr && pt.alive[p] == 0u)) {
    return;
  }
  const float3 v = pt.vel[p];
  const float spd_sq = vlen_sq(v);
  if (spd_sq < min_speed_sq) {
    return;
  }
  const float3 pos = pt.pos[p];
  const bool is_drop = (pt.droplet != nullptr && pt.droplet[p] > 0.5f);
  if (!is_drop && phi_surface != nullptr) {
    const float phi = topo.sample_cell_scalar(phi_surface, pos, topo.sdf_background);
    if (phi < -1.0f * topo.dx) {
      return;
    }
  }
  const int32_t slot = atomicAdd(out_count, 1);
  if (slot < max_deposits) {
    coupling::CouplingMomentumDeposit dep{};
    dep.pos = {pos.x, pos.y, pos.z};
    dep.impulse = {v.x * particle_mass, v.y * particle_mass, v.z * particle_mass};
    dep.radius = 2.0f * topo.dx;
    dep.heat_emit = -0.05f;
    dep.smoke_emit = 0.12f;
    dep.fuel_emit = 0.0f;
    out_deposits[slot] = dep;
  }
}

/** \} */

/** \} */

/** \} */

/** \} */

}  // namespace blender::geometry::cuda::detail
