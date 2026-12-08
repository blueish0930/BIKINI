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
      return box_domain_sdf(cell_center_world(tid, local_idx));
    }
    return phi_domain[(tid << 9) | local_idx];
  }
};

/* -------------------------------------------------------------------- */
/** \name GPU Binary BVH & Swept Mesh Collider Primitives
 * \{ */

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
  int num_nodes = 0;
  int num_tris = 0;
  int num_verts = 0;
  float default_thickness = 0.0f;
  float default_friction = 0.0f;
  float default_bounce = 0.0f;
  float default_stick = 0.0f;
  bool default_kill = false;
  float3 bounds_min = {0.0f, 0.0f, 0.0f};
  float3 bounds_max = {0.0f, 0.0f, 0.0f};

  const GpuBvhNode *nodes = nullptr;
  const float3 *verts = nullptr;
  const float3 *vert_vels = nullptr;
  const int3 *tris = nullptr;

  const float *tri_friction = nullptr;
  const float *tri_bounce = nullptr;
  const float *tri_stick = nullptr;
  const float *tri_thickness = nullptr;
  const uint8_t *tri_kill = nullptr;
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
  float3 normal = {0.0f, 0.0f, 1.0f};
  float3 velocity = {0.0f, 0.0f, 0.0f};
  float3 closest = {0.0f, 0.0f, 0.0f};
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill = false;
};

__device__ __forceinline__ DeviceColliderHit bvh_sample_mesh(const GpuMeshColliderView &col,
                                                             const float3 pos,
                                                             const float max_dist_sq)
{
  DeviceColliderHit res;
  if (!col.enabled || col.num_nodes <= 0 || col.num_tris <= 0) {
    return res;
  }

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

  const bool outside_bounds = pos.x < col.bounds_min.x || pos.x > col.bounds_max.x ||
                              pos.y < col.bounds_min.y || pos.y > col.bounds_max.y ||
                              pos.z < col.bounds_min.z || pos.z > col.bounds_max.z;
  bool inside = false;
  if (!outside_bounds) {
    /* Antipodal ray-pair parity test: both +rd and -rd must cross an odd number of faces,
     * preventing open thin-shell meshes (e.g. tilted ramps) from classifying half-spaces solid. */
    const float3 rd_pos = vnorm_safe(make_float3(1.0f, 0.0137f, 0.0079f));
    const float3 dirs[2] = {rd_pos, vmul(rd_pos, -1.0f)};
    int odd_count = 0;
    for (int r = 0; r < 2; ++r) {
      const float3 rd = dirs[r];
      const float3 inv_rd = make_float3(1.0f / rd.x, 1.0f / rd.y, 1.0f / rd.z);
      int hits = 0;
      sp = 0;
      stack[sp++] = 0;
      while (sp > 0) {
        const int ni = stack[--sp];
        const GpuBvhNode node = col.nodes[ni];
        if (!ray_aabb_hit(pos, inv_rd, 1.0e20f, node.bmin, node.bmax)) {
          continue;
        }
        if (node.right < 0) {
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
    inside = (odd_count == 2);
  }

  const int3 tri = col.tris[best_tri];
  const float thickness = (col.tri_thickness != nullptr) ? col.tri_thickness[best_tri] :
                                                           col.default_thickness;
  const float udist = sqrtf(fmaxf(best_dist_sq, 0.0f));
  res.phi = (inside ? -udist : udist) - thickness;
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
  res.valid = true;
  return res;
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
                                                      bool &out_kill)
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
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Particle SoA View & Sparse Tile Hash-Table Kernels
 * \{ */

struct DeviceParticlesView {
  int count = 0;
  float3 *pos = nullptr;
  float3 *vel = nullptr;
  float3 *vel_ballistic = nullptr;
  int64_t *id = nullptr;
  int32_t *source_index = nullptr;

  float3 *apic_cx = nullptr;
  float3 *apic_cy = nullptr;
  float3 *apic_cz = nullptr;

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
};

__device__ __forceinline__ void insert_tile_key_atomic(uint64_t *hash_keys,
                                                       const uint32_t hash_mask,
                                                       const uint64_t key)
{
  uint32_t slot = uint32_t(hash_tile_key(key)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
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
                                        const int count,
                                        const float3 origin,
                                        const float inv_dx,
                                        const float dt_sub,
                                        const bool clamp_to_box,
                                        const int3 min_tile,
                                        const int3 max_tile,
                                        uint64_t *hash_keys,
                                        const uint32_t hash_mask)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const float3 x0 = pos[p];
  const float3 x1 = vmad(vel[p], dt_sub, x0);
  const float3 pts[2] = {x0, x1};
  for (int k = 0; k < 2; ++k) {
    const int ci = floor_to_int((pts[k].x - origin.x) * inv_dx);
    const int cj = floor_to_int((pts[k].y - origin.y) * inv_dx);
    const int ck = floor_to_int((pts[k].z - origin.z) * inv_dx);
    int tx = floor_div8(ci);
    int ty = floor_div8(cj);
    int tz = floor_div8(ck);
    if (clamp_to_box) {
      if (tx < min_tile.x || tx > max_tile.x || ty < min_tile.y || ty > max_tile.y ||
          tz < min_tile.z || tz > max_tile.z)
      {
        continue;
      }
    }
    insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz));
  }
}

__global__ void k_insert_tile_coords(const int3 *coords,
                                     const int num_coords,
                                     const bool clamp_to_box,
                                     const int3 min_tile,
                                     const int3 max_tile,
                                     uint64_t *hash_keys,
                                     const uint32_t hash_mask)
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
  insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tc.x, tc.y, tc.z));
}

__global__ void k_insert_active_fluid_tiles(const int3 *prev_coords,
                                            const float *prev_phi_surface,
                                            const int prev_num_tiles,
                                            const float keep_threshold,
                                            const bool implicit_box,
                                            const int3 dom_min_cell,
                                            const int3 dom_max_cell,
                                            uint64_t *hash_keys,
                                            const uint32_t hash_mask)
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
    insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tc.x, tc.y, tc.z));
  }
}

__global__ void k_insert_box_tiles(const int3 min_tile,
                                   const int3 max_tile,
                                   uint64_t *hash_keys,
                                   const uint32_t hash_mask)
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
  insert_tile_key_atomic(hash_keys, hash_mask, pack_tile_key(tx, ty, tz));
}

__global__ void k_dilate_hash_tiles(const uint64_t *src_keys,
                                    const uint32_t src_cap,
                                    const int radius,
                                    const bool clamp_to_box,
                                    const int3 min_tile,
                                    const int3 max_tile,
                                    uint64_t *dst_keys,
                                    const uint32_t dst_mask)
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
        insert_tile_key_atomic(dst_keys, dst_mask, pack_tile_key(nx, ny, nz));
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
                                         const bool dual_rest)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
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
                                             const int count,
                                             int32_t *keys,
                                             int32_t *indices,
                                             int32_t *particle_voxel)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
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
  const uint64_t pk = pack_tile_key(cx, cy, cz);
  bucket_keys[p] = uint32_t(hash_tile_key(pk)) & table_mask;
  indices[p] = p;
}

__global__ void k_build_sep_bucket_ranges(const uint32_t *sorted_keys,
                                          const int count,
                                          int32_t *bucket_start,
                                          int32_t *bucket_end)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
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

__global__ void k_separate_particles_jacobi(const float3 *pos_in,
                                            float3 *pos_out,
                                            const int count,
                                            const int32_t *sorted_indices,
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
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
    return;
  }
  const float3 xp = pos_in[p];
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
            uint32_t(hash_tile_key(pack_tile_key(cx + dx, cy + dy, cz + dz))) & table_mask;
        const int s = bucket_start[b];
        const int e = bucket_end[b];
        if (s < 0) {
          continue;
        }
        const int limit = min(e, s + 64);
        for (int k = s; k < limit; ++k) {
          const int q = sorted_indices[k];
          if (q == p) {
            continue;
          }
          const float3 diff = vsub(xp, pos_in[q]);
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
                                                  const float dt_sub)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count) {
    return;
  }
  if (enable_age && pt.age != nullptr) {
    const float new_age = pt.age[p] + dt_sub;
    pt.age[p] = new_age;
    if (reap_expired && pt.life != nullptr && new_age >= pt.life[p]) {
      pt.alive[p] = 0u;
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
  const float damp = 1.0f / (1.0f + fmaxf(drag, 0.0f) * dt_sub);
  pt.vel[p] = vmul(vmad(acc, dt_sub, pt.vel[p]), damp);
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
                                                 const float dt_sub)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float damp = 1.0f / (1.0f + fmaxf(drag, 0.0f) * dt_sub);

  float *vels[3] = {vel_u, vel_v, vel_w};
  const float g_comp[3] = {gravity.x, gravity.y, gravity.z};

  for (int axis = 0; axis < 3; ++axis) {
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
      vels[axis][v] = (vels[axis][v] + acc * dt_sub) * damp;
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
                                   const float default_radius,
                                   const float min_sdf_radius,
                                   float *phi_particles)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float3 xc = topo.cell_center_world(tid, local);
  float best_phi = topo.sdf_background;

  /* Search 3x3x3 neighboring grid cells via O(1) tile_neighbors LUT. */
  for (int dk = -1; dk <= 1; ++dk) {
    for (int dj = -1; dj <= 1; ++dj) {
      for (int di = -1; di <= 1; ++di) {
        const int nv = topo.neighbor_voxel(tid, local, di, dj, dk);
        if (nv < 0) {
          continue;
        }
        const int s = cell_start[nv];
        if (s < 0) {
          continue;
        }
        const int e = cell_end[nv];
        for (int k = s; k < e; ++k) {
          const int p = sorted_indices[k];
          const float dist = vlen(vsub(xc, pos[p]));
          const float rp = (radii != nullptr) ? radii[p] : default_radius;
          const float r_eff = fmaxf(rp, min_sdf_radius);
          best_phi = fminf(best_phi, dist - r_eff);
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

__global__ void k_mirror_closed_wall_phi(const DeviceGridTopo topo,
                                         const float *phi_in,
                                         float *phi_out)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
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
    phi_out[v] = (cv >= 0) ? phi_in[cv] : phi_in[v];
  }
  else {
    phi_out[v] = phi_in[v];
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
  const float p0 = phi_in[v];
  const float sgn = (p0 < 0.0f) ? -1.0f : 1.0f;

  const int axis_dirs[3][2][3] = {
      {{-1, 0, 0}, {1, 0, 0}},
      {{0, -1, 0}, {0, 1, 0}},
      {{0, 0, -1}, {0, 0, 1}},
  };
  float inv_d2 = 0.0f;
  for (int axis = 0; axis < 3; ++axis) {
    bool axis_cross = false;
    float axis_dist = topo.dx;
    for (int side = 0; side < 2; ++side) {
      const int nv = topo.neighbor_voxel(
          tid, local, axis_dirs[axis][side][0], axis_dirs[axis][side][1], axis_dirs[axis][side][2]);
      if (nv < 0) {
        continue;
      }
      const float pn = phi_in[nv];
      if ((p0 < 0.0f && pn >= 0.0f) || (p0 >= 0.0f && pn < 0.0f)) {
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
    const float anchor_d = fclamp(1.0f / sqrtf(inv_d2), 1.0e-5f * topo.dx, topo.dx);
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

/** 10x10x10 shared-memory halo FIM Eikonal sweep (512 threads = 8x8x8 tile). */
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
  __shared__ float s_abs[10 * 10 * 10];
  const int local = threadIdx.x;
  int lx, ly, lz;
  unpack_local_index(local, lx, ly, lz);

  const int v = (tid << 9) | local;
  const float p0 = phi_in[v];
  s_abs[(lz + 1) * 100 + (ly + 1) * 10 + (lx + 1)] = fabsf(p0);

  /* Load 6 halo faces into shared memory. */
  if (lx == 0) {
    const int nv = topo.neighbor_voxel(tid, local, -1, 0, 0);
    s_abs[(lz + 1) * 100 + (ly + 1) * 10 + 0] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  if (lx == 7) {
    const int nv = topo.neighbor_voxel(tid, local, 1, 0, 0);
    s_abs[(lz + 1) * 100 + (ly + 1) * 10 + 9] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  if (ly == 0) {
    const int nv = topo.neighbor_voxel(tid, local, 0, -1, 0);
    s_abs[(lz + 1) * 100 + 0 * 10 + (lx + 1)] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  if (ly == 7) {
    const int nv = topo.neighbor_voxel(tid, local, 0, 1, 0);
    s_abs[(lz + 1) * 100 + 9 * 10 + (lx + 1)] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  if (lz == 0) {
    const int nv = topo.neighbor_voxel(tid, local, 0, 0, -1);
    s_abs[0 * 100 + (ly + 1) * 10 + (lx + 1)] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  if (lz == 7) {
    const int nv = topo.neighbor_voxel(tid, local, 0, 0, 1);
    s_abs[9 * 100 + (ly + 1) * 10 + (lx + 1)] = (nv >= 0) ? fabsf(phi_in[nv]) : band_dist;
  }
  __syncthreads();

  if (is_anchor[v] != 0u) {
    phi_out[v] = p0;
    return;
  }
  const int sx = lx + 1;
  const int sy = ly + 1;
  const int sz = lz + 1;
  const float ax = fminf(s_abs[sz * 100 + sy * 10 + (sx - 1)],
                         s_abs[sz * 100 + sy * 10 + (sx + 1)]);
  const float ay = fminf(s_abs[sz * 100 + (sy - 1) * 10 + sx],
                         s_abs[sz * 100 + (sy + 1) * 10 + sx]);
  const float az = fminf(s_abs[(sz - 1) * 100 + sy * 10 + sx],
                         s_abs[(sz + 1) * 100 + sy * 10 + sx]);
  const float solved = fminf(band_dist, solve_eikonal_3d(ax, ay, az, topo.dx));
  const float sgn = (p0 < 0.0f) ? -1.0f : 1.0f;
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
                                        const float alpha)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  out_pos[i] = vmix(prev_pos[i], curr_pos[i], alpha);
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
    const float3 lmin = nodes[l].bmin;
    const float3 lmax = nodes[l].bmax;
    const float3 rmin = nodes[r].bmin;
    const float3 rmax = nodes[r].bmax;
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
                                            float3 *solid_vel_cell)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  float phi = (phi_solid_vdb != nullptr) ? phi_solid_vdb[v] : topo.sdf_background;
  float3 svel = (solid_vel_vdb != nullptr) ? solid_vel_vdb[v] : make_float3(0.0f, 0.0f, 0.0f);

  if (mesh_col.enabled && mesh_col.num_tris > 0) {
    const int3 tc = topo.tile_coords[tid];
    const float3 tmin = make_float3(topo.origin.x + float(tc.x << 3) * topo.dx,
                                    topo.origin.y + float(tc.y << 3) * topo.dx,
                                    topo.origin.z + float(tc.z << 3) * topo.dx);
    const float3 tmax = vadd(tmin, make_float3(8.0f * topo.dx, 8.0f * topo.dx, 8.0f * topo.dx));
    const bool tile_overlaps = !(tmax.x < mesh_col.bounds_min.x - pad_dist ||
                                 tmin.x > mesh_col.bounds_max.x + pad_dist ||
                                 tmax.y < mesh_col.bounds_min.y - pad_dist ||
                                 tmin.y > mesh_col.bounds_max.y + pad_dist ||
                                 tmax.z < mesh_col.bounds_min.z - pad_dist ||
                                 tmin.z > mesh_col.bounds_max.z + pad_dist);
    if (tile_overlaps) {
      const float3 pos = topo.cell_center_world(tid, local);
      const DeviceColliderHit hit = bvh_sample_mesh(mesh_col, pos, pad_dist * pad_dist);
      if (hit.valid && hit.phi < phi) {
        phi = hit.phi;
        svel = hit.velocity;
      }
    }
  }

  phi_solid[v] = phi;
  solid_vel_cell[v] = svel;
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

__global__ void k_p2g_scatter_mac(const DeviceGridTopo topo,
                                  const DeviceParticlesView pt,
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
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count) {
    return;
  }
  const float3 xp = pt.pos[p];
  const float3 vp = pt.vel[p];
  const float mp = (varying_density && pt.density != nullptr) ? fmaxf(pt.density[p], 1.0e-3f) : 1.0f;
  const float3 c_rows[3] = {
      (use_apic && pt.apic_cx != nullptr) ? pt.apic_cx[p] : make_float3(0, 0, 0),
      (use_apic && pt.apic_cy != nullptr) ? pt.apic_cy[p] : make_float3(0, 0, 0),
      (use_apic && pt.apic_cz != nullptr) ? pt.apic_cz[p] : make_float3(0, 0, 0),
  };

  float *v_dst[3] = {vel_u, vel_v, vel_w};
  float *w_dst[3] = {w_u, w_v, w_w};

  /* MAC velocity scatter for each axis. */
  for (int axis = 0; axis < 3; ++axis) {
    const float fx = (xp.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (xp.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (xp.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);
    const float v_axis = vcomp(vp, axis);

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
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            float u_contrib = v_axis;
            if (use_apic) {
              u_contrib += vdot(c_rows[axis], make_float3(dx_w, dy_w, dz_w));
            }
            const float mw = mp * w;
            atomicAdd(&v_dst[axis][v], mw * u_contrib);
            atomicAdd(&w_dst[axis][v], mw);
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
      for (int oz = 0; oz < 2; ++oz) {
        const float dz_w = (float(bz + oz) - fz) * topo.dx;
        for (int oy = 0; oy < 2; ++oy) {
          const float wyz = wy[oy] * wz[oz];
          const float dy_w = (float(by + oy) - fy) * topo.dx;
          for (int ox = 0; ox < 2; ++ox) {
            const float w = wx[ox] * wyz;
            if (w <= 0.0f) continue;
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float dx_w = (float(bx + ox) - fx) * topo.dx;
            float u_contrib = v_axis;
            if (use_apic) {
              u_contrib += vdot(c_rows[axis], make_float3(dx_w, dy_w, dz_w));
            }
            const float mw = mp * w;
            atomicAdd(&v_dst[axis][v], mw * u_contrib);
            atomicAdd(&w_dst[axis][v], mw);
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
    const int bx = floor_to_int(fx);
    const int by = floor_to_int(fy);
    const int bz = floor_to_int(fz);
    const float tx = fx - float(bx);
    const float ty = fy - float(by);
    const float tz = fz - float(bz);
    const float wx[2] = {1.0f - tx, tx};
    const float wy[2] = {1.0f - ty, ty};
    const float wz[2] = {1.0f - tz, tz};
    const float p_rho = (varying_density && pt.density != nullptr) ? pt.density[p] : default_density;
    const float p_visc = (varying_viscosity && pt.viscosity != nullptr) ? pt.viscosity[p] : default_viscosity;
    const float p_div = (has_divergence && pt.divergence != nullptr) ? pt.divergence[p] : 0.0f;

    for (int oz = 0; oz < 2; ++oz) {
      for (int oy = 0; oy < 2; ++oy) {
        const float wyz = wy[oy] * wz[oz];
        for (int ox = 0; ox < 2; ++ox) {
          const float w = wx[ox] * wyz;
          if (w <= 0.0f) continue;
          const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
          if (v < 0) continue;
          atomicAdd(&scalar_weight[v], w);
          if (varying_density && density_num != nullptr) {
            atomicAdd(&density_num[v], w * p_rho);
          }
          if (varying_viscosity && viscosity_num != nullptr) {
            atomicAdd(&viscosity_num[v], w * p_visc);
          }
          if (has_divergence && divergence_num != nullptr) {
            atomicAdd(&divergence_num[v], w * p_div);
          }
        }
      }
    }
  }
}

__global__ void k_p2g_scatter_paired_float(const DeviceGridTopo topo,
                                           const float3 *pos,
                                           const float *p_vals,
                                           const int count,
                                           float *grid_num,
                                           float *grid_weight)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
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
                                          const float3 *p_vals,
                                          const int count,
                                          float *grid_num_x,
                                          float *grid_num_y,
                                          float *grid_num_z,
                                          float *grid_weight)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count) {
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
                                              float *vel_w)
{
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
    return vmul(vcross(N, curl_cell[cv]), strength * topo.dx * dt_sub);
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

  float *opens[3] = {open_u, open_v, open_w};
  float *surfs[3] = {surf_u, surf_v, surf_w};
  const float offsets[3] = {-1.0f / 3.0f, 0.0f, 1.0f / 3.0f};

  for (int axis = 0; axis < 3; ++axis) {
    const bool closed_dom = topo.is_closed_domain_face(axis, gi, gj, gk);
    const float3 fc = topo.face_pos_world(axis, tid, local);
    const int ax1 = (axis + 1) % 3;
    const int ax2 = (axis + 2) % 3;

    float open_sum = 0.0f;
    float surf_sum = 0.0f;

    for (int m = 0; m < 3; ++m) {
      for (int n = 0; n < 3; ++n) {
        float3 q = fc;
        set_vcomp(q, ax1, vcomp(q, ax1) + offsets[m] * topo.dx);
        set_vcomp(q, ax2, vcomp(q, ax2) + offsets[n] * topo.dx);

        const float ps = (phi_solid != nullptr) ?
                             topo.sample_cell_scalar(phi_solid, q, topo.sdf_background) :
                             topo.sdf_background;
        float pd = topo.domain_sdf_at_world(phi_domain, q);
        const float eff_solid = topo.implicit_box_domain ? ps : fminf(ps, -pd);
        open_sum += heaviside_smooth(eff_solid, topo.inv_dx);

        float pf = topo.sample_cell_scalar(phi_surface, q, topo.sdf_background);
        if (surface_extrapolation > 0.0f && ps < 0.0f) {
          pf -= surface_extrapolation * topo.dx * fclamp(-ps * topo.inv_dx, 0.0f, 1.0f);
        }
        surf_sum += (pf < 0.0f) ? fclamp(-pf * topo.inv_dx, 0.0f, 1.0f) : 0.0f;
      }
    }

    float beta = closed_dom ? 0.0f : (open_sum * (1.0f / 9.0f));
    /* Houdini threshold_collision_weights floor: clamp < 0.025 to 0.0. */
    if (beta < 0.025f) {
      beta = 0.0f;
    }
    float sw = surf_sum * (1.0f / 9.0f);
    if (sw > 0.0f && sw < 0.01f) {
      sw = 0.01f;
    }
    opens[axis][v] = beta;
    surfs[axis][v] = sw;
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
  const float h = 0.5f * topo.inv_dx;
  const float gx = (((px >= 0) ? phi_surface[px] : p0) - ((mx >= 0) ? phi_surface[mx] : p0)) * h;
  const float gy = (((py >= 0) ? phi_surface[py] : p0) - ((my >= 0) ? phi_surface[my] : p0)) * h;
  const float gz = (((pz >= 0) ? phi_surface[pz] : p0) - ((mz >= 0) ? phi_surface[mz] : p0)) * h;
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
    const float beta = opens[axis][v];
    if (closed_dom) {
      vels[axis][v] = 0.0f;
      if (valids[axis] != nullptr) {
        valids[axis][v] = 1u;
      }
      continue;
    }
    if (enforce_variational_solid && beta <= 0.0f) {
      vels[axis][v] = solids[axis][v];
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

  auto cell_vol = [&](const int cv) -> float {
    if (cv < 0) {
      return 0.0f;
    }
    const float pf = phi_surface[cv];
    if (pf >= 0.0f) {
      return 0.0f;
    }
    const float vf = fclamp(-pf * topo.inv_dx, 0.0f, 1.0f);
    const float vs = (phi_solid != nullptr) ? heaviside_smooth(phi_solid[cv], topo.inv_dx) : 1.0f;
    const float val = vf * vs;
    return (val >= 0.01f) ? val : 0.0f;
  };
  auto cell_mu = [&](const int cv) -> float {
    if (cv < 0) {
      return 0.0f;
    }
    return varying_viscosity ? fmaxf(viscosity_cell[cv], 0.0f) : fmaxf(default_viscosity, 0.0f);
  };
  auto eval_edge_mv = [&](const int n0, const int n1, const int n2, const int n3) -> float {
    if (n1 < 0 || n2 < 0 || n3 < 0) {
      return 0.0f;
    }
    const float phi_e =
        0.25f * (phi_surface[n0] + phi_surface[n1] + phi_surface[n2] + phi_surface[n3]);
    if (phi_e >= 0.0f) {
      return 0.0f;
    }
    const float vf = fclamp(-phi_e * topo.inv_dx, 0.0f, 1.0f);
    float vs = 1.0f;
    if (phi_solid != nullptr) {
      const float ps_e = 0.25f * (phi_solid[n0] + phi_solid[n1] + phi_solid[n2] + phi_solid[n3]);
      vs = heaviside_smooth(ps_e, topo.inv_dx);
    }
    const float ve = vf * vs;
    if (ve < 0.01f) {
      return 0.0f;
    }
    const float me = 0.25f * (cell_mu(n0) + cell_mu(n1) + cell_mu(n2) + cell_mu(n3));
    return me * ve;
  };

  vol_c[v] = cell_vol(v);
  mu_c[v] = cell_mu(v);

  /* Edge xy at (i-1/2, j-1/2, k). */
  mu_vol_xy[v] = eval_edge_mv(v,
                              topo.neighbor_voxel(tid, local, -1, 0, 0),
                              topo.neighbor_voxel(tid, local, 0, -1, 0),
                              topo.neighbor_voxel(tid, local, -1, -1, 0));
  /* Edge xz at (i-1/2, j, k-1/2). */
  mu_vol_xz[v] = eval_edge_mv(v,
                              topo.neighbor_voxel(tid, local, -1, 0, 0),
                              topo.neighbor_voxel(tid, local, 0, 0, -1),
                              topo.neighbor_voxel(tid, local, -1, 0, -1));
  /* Edge yz at (i, j-1/2, k-1/2). */
  mu_vol_yz[v] = eval_edge_mv(v,
                              topo.neighbor_voxel(tid, local, 0, -1, 0),
                              topo.neighbor_voxel(tid, local, 0, 0, -1),
                              topo.neighbor_voxel(tid, local, 0, -1, -1));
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
                                         float *x_w)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const float *opens[3] = {open_u, open_v, open_w};
  const float *surfs[3] = {surf_u, surf_v, surf_w};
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
    const float face_mass = rho * fmaxf(vf, 1.0e-4f);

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
                                               dt_inv_dx2,
                                               s_diag);
    const float total_diag = face_mass + s_diag;
    if (beta > 0.0f && total_diag > 1.0e-8f && (vf > 0.0f || s_diag > 1.0e-8f)) {
      actives[axis][v] = 1u;
      masses[axis][v] = face_mass;
      inv_diags[axis][v] = 1.0f / total_diag;
      rhss[axis][v] = face_mass * vels[axis][v] - bc_stress;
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
                                 float *apw)
{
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
                                            dt_inv_dx2,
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

__global__ void k_pressure_build_proj_sdf(const DeviceGridTopo topo,
                                          const float *phi_surface,
                                          const float *phi_solid,
                                          const float *phi_domain,
                                          const float *phi_pressuresurface,
                                          const uint8_t *wall_detached,
                                          const float surface_extrapolation,
                                          float *phi_proj)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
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
                                                float *div_max_out)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;

  const float phi_i = phi_proj[v];
  const int ux_p = topo.upper_face(0, tid, local);
  const int vy_p = topo.upper_face(1, tid, local);
  const int wz_p = topo.upper_face(2, tid, local);

  const float b_mx = open_u[v];
  const float b_px = (ux_p >= 0) ? open_u[ux_p] : 0.0f;
  const float b_my = open_v[v];
  const float b_py = (vy_p >= 0) ? open_v[vy_p] : 0.0f;
  const float b_mz = open_w[v];
  const float b_pz = (wz_p >= 0) ? open_w[wz_p] : 0.0f;

  const bool has_open = (b_mx + b_px + b_my + b_py + b_mz + b_pz) > 0.0f;
  const bool active = (phi_i < 0.0f) && has_open;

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
    return;
  }

  const float rho0 = fmaxf(default_density, 1.0e-3f);
  const float rho_i = varying_density ? fmaxf(density_cell[v], 1.0e-3f) : rho0;
  const float ps_i = (surface_pressure != nullptr) ? surface_pressure[v] : 0.0f;

  const int nbrs[6] = {
      topo.neighbor_voxel(tid, local, -1, 0, 0),
      ux_p,
      topo.neighbor_voxel(tid, local, 0, -1, 0),
      vy_p,
      topo.neighbor_voxel(tid, local, 0, 0, -1),
      wz_p,
  };
  const float betas[6] = {b_mx, b_px, b_my, b_py, b_mz, b_pz};
  const float signs[6] = {-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f};
  const float u_faces[6] = {
      vel_u[v],
      (ux_p >= 0) ? vel_u[ux_p] : 0.0f,
      vel_v[v],
      (vy_p >= 0) ? vel_v[vy_p] : 0.0f,
      vel_w[v],
      (wz_p >= 0) ? vel_w[wz_p] : 0.0f,
  };
  const float us_faces[6] = {
      solid_u[v],
      (ux_p >= 0) ? solid_u[ux_p] : 0.0f,
      solid_v[v],
      (vy_p >= 0) ? solid_v[vy_p] : 0.0f,
      solid_w[v],
      (wz_p >= 0) ? solid_w[wz_p] : 0.0f,
  };

  float diag = 0.0f;
  float dir_excess = 0.0f;
  float off_p[3] = {0.0f, 0.0f, 0.0f};
  float div_flux = 0.0f;
  float rhs_bc = 0.0f;
  bool wall_adj = false;

  for (int f = 0; f < 6; ++f) {
    const float beta = betas[f];
    if (beta < 0.999f) {
      wall_adj = true;
    }
    div_flux += signs[f] * (beta * u_faces[f] + (1.0f - beta) * us_faces[f]);
    if (beta <= 0.0f) {
      continue;
    }

    const int j = nbrs[f];
    const float rho_j = (varying_density && j >= 0) ? fmaxf(density_cell[j], 1.0e-3f) : rho0;
    const float eta = fclamp(rho0 / (0.5f * (rho_i + rho_j)), 0.01f, 100.0f);
    const float phi_j = (j >= 0) ? phi_proj[j] : topo.sdf_background;

    if (j >= 0 && phi_j < 0.0f) {
      /* Fluid-Fluid interior coupling. */
      const float w = beta * eta;
      diag += w;
      if ((f & 1) == 1) {
        off_p[f >> 1] = w;
      }
    }
    else {
      /* Fluid-Dirichlet coupling (GFM free surface or boundary_pressure at theta-interface). */
      const float denom = fabsf(phi_i) + fabsf(phi_j);
      const float theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_i) / denom) : 1.0f, 0.05f, 1.0f);
      float p_bc = 0.0f;
      if (j >= 0 && phi_pressuresurface != nullptr && phi_pressuresurface[j] < 0.0f &&
          boundary_pressure != nullptr)
      {
        p_bc = (1.0f - theta) * boundary_pressure[v] + theta * boundary_pressure[j];
      }
      else if (surface_pressure != nullptr) {
        const float ps_j = (j >= 0) ? surface_pressure[j] : ps_i;
        p_bc = (1.0f - theta) * ps_i + theta * ps_j;
      }
      const float w_dir = (beta * eta) / theta;
      diag += w_dir;
      dir_excess += w_dir;
      rhs_bc += w_dir * (p_scale * p_bc);
    }
  }

  const float goal_d = (goal_div != nullptr) ? goal_div[v] : 0.0f;
  const float b_val = -div_flux + topo.dx * goal_d + rhs_bc;

  a_diag[v] = diag;
  a_dir_excess[v] = dir_excess;
  a_px[v] = off_p[0];
  a_py[v] = off_p[1];
  a_pz[v] = off_p[2];
  a_inv_diag[v] = (diag > 1.0e-12f) ? (1.0f / diag) : 0.0f;
  rhs[v] = b_val;
  is_dof[v] = 1u;
  touches_wall[v] = wall_adj ? 1u : 0u;

  /* Accumulate pre-projection divergence diagnostics. */
  const float abs_div = fabsf(div_flux * topo.inv_dx);
  if (fluid_count_out != nullptr) {
    atomicAdd(fluid_count_out, 1);
  }
  if (div_sum_out != nullptr) {
    atomicAdd(div_sum_out, double(abs_div));
  }
  if (div_max_out != nullptr) {
    atomicMaxFloat(div_max_out, abs_div);
  }
}

/** Pin one DOF inside sealed zero-Dirichlet pockets so the SPD system has a unique solution. */
__global__ void k_pressure_pin_sealed_check(const int total_voxels,
                                            const uint8_t *is_dof,
                                            const float *a_dir_excess,
                                            int32_t *first_dof_out,
                                            int32_t *has_dirichlet_out)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels || is_dof[v] == 0u) {
    return;
  }
  atomicMin(first_dof_out, v);
  if (a_dir_excess[v] > 1.0e-9f) {
    *has_dirichlet_out = 1;
  }
}

__global__ void k_pressure_apply_pin(const int32_t *first_dof,
                                     const int32_t *has_dirichlet,
                                     float *a_diag,
                                     float *a_dir_excess,
                                     float *a_inv_diag)
{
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

__global__ void k_pressure_wall_separation(const int total_voxels,
                                           const uint8_t *is_dof,
                                           const uint8_t *touches_wall,
                                           const float *p_scaled,
                                           const float neg_threshold,
                                           uint8_t *wall_detached,
                                           int32_t *detached_count)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_voxels) {
    return;
  }
  if (is_dof[v] != 0u && touches_wall[v] != 0u && wall_detached[v] == 0u &&
      p_scaled[v] < -neg_threshold)
  {
    wall_detached[v] = 1u;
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

  /* Recover physical pressure p = (rho0 * dx / dt_sub) * p_scaled. */
  const float p_phys = (is_dof[v] != 0u) ? (p_scaled[v] * inv_p_scale) : 0.0f;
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
      vels[axis][v] -= eta * (p_scaled[c_plus] - p_scaled[c_minus]);
    }
    else if (fluid_m) {
      /* Minus is fluid, Plus is Dirichlet (interpolate BC at theta-crossing interface). */
      const float denom = fabsf(phi_m) + fabsf(phi_p);
      const float theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_m) / denom) : 1.0f, 0.05f, 1.0f);
      float p_bc = 0.0f;
      if (phi_pressuresurface != nullptr && phi_pressuresurface[c_plus] < 0.0f &&
          boundary_pressure != nullptr)
      {
        p_bc = (1.0f - theta) * boundary_pressure[c_minus] + theta * boundary_pressure[c_plus];
      }
      else if (surface_pressure != nullptr) {
        p_bc = (1.0f - theta) * surface_pressure[c_minus] + theta * surface_pressure[c_plus];
      }
      vels[axis][v] -= (eta / theta) * (p_scale * p_bc - p_scaled[c_minus]);
    }
    else {
      /* Plus is fluid, Minus is Dirichlet (interpolate BC at theta-crossing interface). */
      const float denom = fabsf(phi_p) + fabsf(phi_m);
      const float theta = fclamp((denom > 1.0e-12f) ? (fabsf(phi_p) / denom) : 1.0f, 0.05f, 1.0f);
      float p_bc = 0.0f;
      if (c_minus >= 0 && phi_pressuresurface != nullptr && phi_pressuresurface[c_minus] < 0.0f &&
          boundary_pressure != nullptr)
      {
        p_bc = (1.0f - theta) * boundary_pressure[c_plus] + theta * boundary_pressure[c_minus];
      }
      else if (surface_pressure != nullptr) {
        const float psm = (c_minus >= 0) ? surface_pressure[c_minus] : surface_pressure[c_plus];
        p_bc = (1.0f - theta) * surface_pressure[c_plus] + theta * psm;
      }
      vels[axis][v] -= (eta / theta) * (p_scaled[c_plus] - p_scale * p_bc);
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

  const float *srcs[3] = {src_u, src_v, src_w};
  const float *sdlt[3] = {src_dlt_u, src_dlt_v, src_dlt_w};
  const uint8_t *vins[3] = {valid_in_u, valid_in_v, valid_in_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  float *ddlt[3] = {dst_dlt_u, dst_dlt_v, dst_dlt_w};
  uint8_t *vouts[3] = {valid_out_u, valid_out_v, valid_out_w};
  const bool do_delta = (src_dlt_u != nullptr && dst_dlt_u != nullptr);

  const int dirs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

  for (int axis = 0; axis < 3; ++axis) {
    if (vins[axis][v] != 0u) {
      dsts[axis][v] = srcs[axis][v];
      if (do_delta) {
        ddlt[axis][v] = sdlt[axis][v];
      }
      vouts[axis][v] = 1u;
      continue;
    }
    if (into_solids_only && phi_solid != nullptr) {
      const int nbr_c = topo.lower_cell_across_face(axis, tid, local);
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
    for (int d = 0; d < 6; ++d) {
      const int nv = topo.neighbor_voxel(tid, local, dirs[d][0], dirs[d][1], dirs[d][2]);
      if (nv >= 0 && vins[axis][nv] != 0u) {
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
                                                int32_t *culled_out)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count || pt.alive[p] == 0u) {
    return;
  }
  const float3 xp = pt.pos[p];
  if (phi_sink != nullptr) {
    if (topo.sample_cell_scalar(phi_sink, xp, topo.sdf_background) < 0.0f) {
      pt.alive[p] = 0u;
      atomicAdd(killed_sink_out, 1);
      return;
    }
  }
  if (kill_outside_domain) {
    if (topo.domain_sdf_at_world(phi_domain, xp) > 0.0f) {
      pt.alive[p] = 0u;
      atomicAdd(killed_domain_out, 1);
      return;
    }
  }
  if (enable_nb && phi_surface != nullptr) {
    const float pf = topo.sample_cell_scalar(phi_surface, xp, topo.sdf_background);
    if (pf < -(nb_width + 0.5f) * topo.dx) {
      pt.alive[p] = 0u;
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
                                             int32_t *nb_cell_count_out)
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
  if (is_source) {
    goal = max(1, target_ppc);
  }
  else if (is_fluid_cell) {
    const bool in_surface_band = (pf >= -oversampling_band * topo.dx);
    goal = in_surface_band ? max(1, int(ceilf(float(target_ppc) * surface_oversampling))) :
                             max(1, target_ppc);
  }

  const int s = cell_start[v];
  const int e = cell_end[v];
  int alive_cnt = 0;
  if (s >= 0 && e > s) {
    for (int k = s; k < e; ++k) {
      const int p = sorted_indices[k];
      if (pt.alive[p] != 0u) {
        alive_cnt++;
      }
    }
  }

  /* Deterministic culling of over-populated cells down to `cull_limit` (protecting droplets). */
  const int cull_limit = max(max_ppc, int(floorf(1.5f * float(max(goal, 1)))));
  if (enable_reseeding && goal > 0 && alive_cnt > cull_limit && s >= 0) {
    const int to_cull = alive_cnt - cull_limit;
    int gi, gj, gk;
    topo.global_coord(tid, local, gi, gj, gk);
    const uint32_t chash = hash_u32(uint32_t(gi * 73856093) ^ uint32_t(gj * 19349663) ^
                                    uint32_t(gk * 83492791) ^ step_seed);
    int culled = 0;
    /* Cull highest hash-ranked non-droplet particles first. */
    for (int iter = 0; iter < to_cull; ++iter) {
      uint32_t best_rank = 0u;
      int best_p = -1;
      for (int k = s; k < e; ++k) {
        const int p = sorted_indices[k];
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
    alive_cnt -= culled;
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

__global__ void k_extract_alive_flags(const uint8_t *alive, int32_t *flags, const int count)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < count) {
    flags[p] = (alive[p] != 0u) ? 1 : 0;
  }
}

__global__ void k_compact_particles(const DeviceParticlesView src,
                                    DeviceParticlesView dst,
                                    const int32_t *offsets)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= src.count || src.alive[p] == 0u) {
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
                                        int32_t *seeded_out)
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
  const int off = spawn_offsets[v];
  const uint8_t src_mode = spawn_is_source[v];
  int gi, gj, gk;
  topo.global_coord(tid, local, gi, gj, gk);
  const float3 cell_min = make_float3(topo.origin.x + float(gi) * topo.dx,
                                      topo.origin.y + float(gj) * topo.dx,
                                      topo.origin.z + float(gk) * topo.dx);

  /* Find a parent source_index from this cell or its 3x3x3 neighbors if any exist. */
  int parent_src_idx = -1;
  if (old_pt.count > 0 && old_pt.source_index != nullptr) {
    const int cs = old_cell_start[v];
    if (cs >= 0 && old_cell_end[v] > cs) {
      parent_src_idx = old_pt.source_index[sorted_old_indices[cs]];
    }
    else {
      for (int dk = -1; dk <= 1 && parent_src_idx < 0; ++dk) {
        for (int dj = -1; dj <= 1 && parent_src_idx < 0; ++dj) {
          for (int di = -1; di <= 1 && parent_src_idx < 0; ++di) {
            const int nv = topo.neighbor_voxel(tid, local, di, dj, dk);
            if (nv >= 0 && old_cell_start[nv] >= 0 && old_cell_end[nv] > old_cell_start[nv]) {
              parent_src_idx = old_pt.source_index[sorted_old_indices[old_cell_start[nv]]];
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
    const int dst_p = base_dst_offset + off + s;
    if (dst_p >= max_total_particles) {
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
          const int op = sorted_old_indices[k];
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
    if (dst_pt.id) dst_pt.id[dst_p] = next_id_base + int64_t(off + s);
    if (dst_pt.source_index) dst_pt.source_index[dst_p] = parent_src_idx;
    if (dst_pt.apic_cx) dst_pt.apic_cx[dst_p] = make_float3(0, 0, 0);
    if (dst_pt.apic_cy) dst_pt.apic_cy[dst_p] = make_float3(0, 0, 0);
    if (dst_pt.apic_cz) dst_pt.apic_cz[dst_p] = make_float3(0, 0, 0);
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
                                            float *p_vals)
{
  const int p = start_p + blockIdx.x * blockDim.x + threadIdx.x;
  if (p < end_p) {
    p_vals[p] = (grid_field != nullptr) ? topo.sample_cell_scalar(grid_field, pos[p], 0.0f) : 0.0f;
  }
}

__global__ void k_init_emitted_paired_vec3(const DeviceGridTopo topo,
                                           const float3 *pos,
                                           const int start_p,
                                           const int end_p,
                                           const float3 *grid_field,
                                           float3 *p_vals)
{
  const int p = start_p + blockIdx.x * blockDim.x + threadIdx.x;
  if (p < end_p) {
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
  const int v = (tid << 9) | threadIdx.x;
  const int s = cell_start[v];
  const int e = cell_end[v];
  int cnt = 0;
  if (s >= 0 && e > s) {
    for (int k = s; k < e; ++k) {
      const int p = sorted_indices[k];
      if (pt.alive[p] != 0u && (pt.droplet == nullptr || pt.droplet[p] < 0.5f)) {
        cnt++;
      }
    }
  }
  rel_density_cell[v] = float(cnt) / fmaxf(norm_ppc, 1.0f);
}

/** Bootstrap-only G2P affine matrix sampling (`apic_cx/cy/cz` only; `pt.vel` untouched). */
__global__ void k_g2p_apic_affines_only(const DeviceGridTopo topo,
                                        DeviceParticlesView pt,
                                        const float *vel_u,
                                        const float *vel_v,
                                        const float *vel_w,
                                        const bool use_bspline)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count || pt.alive[p] == 0u) {
    return;
  }
  const float3 xp = pt.pos[p];
  const float *vels[3] = {vel_u, vel_v, vel_w};
  float3 *c_dst[3] = {pt.apic_cx, pt.apic_cy, pt.apic_cz};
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
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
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
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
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
    c_dst[axis][p] = c_acc;
  }
}

__global__ void k_g2p_and_attributes(const DeviceGridTopo topo,
                                     DeviceParticlesView pt,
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
                                     const bool use_apic,
                                     const bool use_bspline,
                                     const float alpha_pic,
                                     const bool detect_droplets,
                                     const float droplet_min_density,
                                     const float droplet_max_density,
                                     const int8_t droplet_behavior,
                                     const bool enable_vorticity,
                                     const float dt_sub,
                                     int32_t *droplet_count_out,
                                     int32_t *killed_droplet_out)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count || pt.alive[p] == 0u) {
    return;
  }
  const float3 xp = pt.pos[p];
  const float3 v_prev = pt.vel[p];
  if (pt.vel_ballistic != nullptr) {
    pt.vel_ballistic[p] = v_prev;
  }

  /* Droplet detection & behavior. */
  float d_val = 0.0f;
  if (detect_droplets && rel_density_cell != nullptr) {
    const float prev_d = (pt.droplet != nullptr) ? pt.droplet[p] : 0.0f;
    const float rdens = topo.sample_cell_scalar(rel_density_cell, xp, 0.0f);
    d_val = 1.0f - fsmoothstep(droplet_min_density, droplet_max_density, rdens);
    if (pt.droplet != nullptr) {
      pt.droplet[p] = d_val;
    }
    if (d_val >= 0.999f) {
      atomicAdd(droplet_count_out, 1);
      if (droplet_behavior == 1) {
        pt.alive[p] = 0u;
        atomicAdd(killed_droplet_out, 1);
        return;
      }
    }
    if (droplet_behavior == 2 && prev_d >= 0.999f && d_val < 0.5f) {
      pt.alive[p] = 0u;
      atomicAdd(killed_droplet_out, 1);
      return;
    }
  }

  /* G2P transfer for each axis + underresolved check. */
  const float *vels[3] = {vel_u, vel_v, vel_w};
  const float *olds[3] = {old_u, old_v, old_w};
  const uint8_t *valids[3] = {valid_u, valid_v, valid_w};

  float3 v_pic = make_float3(0, 0, 0);
  float3 v_old_sample = make_float3(0, 0, 0);
  float3 c_new[3] = {make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};
  float min_valid_w = 1.0f;
  const float inv_dx2_4 = 4.0f * topo.inv_dx * topo.inv_dx;

  for (int axis = 0; axis < 3; ++axis) {
    const float fx = (xp.x - topo.origin.x) * topo.inv_dx - ((axis == 0) ? 0.0f : 0.5f);
    const float fy = (xp.y - topo.origin.y) * topo.inv_dx - ((axis == 1) ? 0.0f : 0.5f);
    const float fz = (xp.z - topo.origin.z) * topo.inv_dx - ((axis == 2) ? 0.0f : 0.5f);

    float u_sum = 0.0f;
    float u_old_sum = 0.0f;
    float w_sum = 0.0f;
    float w_valid_sum = 0.0f;
    float3 c_acc = make_float3(0, 0, 0);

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
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float u_val = vels[axis][v];
            u_sum += w * u_val;
            w_sum += w;
            if (!use_apic && olds[axis] != nullptr) {
              u_old_sum += w * olds[axis][v];
            }
            if (valids[axis][v] != 0u) {
              w_valid_sum += w;
            }
            if (use_apic) {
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
            const int v = topo.find_voxel(bx + ox, by + oy, bz + oz);
            if (v < 0) continue;
            const float u_val = vels[axis][v];
            u_sum += w * u_val;
            w_sum += w;
            if (!use_apic && olds[axis] != nullptr) {
              u_old_sum += w * olds[axis][v];
            }
            if (valids[axis][v] != 0u) {
              w_valid_sum += w;
            }
            if (use_apic) {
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
      if (use_apic && use_bspline) {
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
    if (use_apic) {
      const float clen = vlen(c_acc);
      if (clen > 1.0e4f) {
        c_acc = vmul(c_acc, 1.0e4f / clen);
      }
      c_new[axis] = c_acc;
    }
  }

  const float underres = fclamp(1.0f - min_valid_w, 0.0f, 1.0f);
  if (pt.underresolved != nullptr) {
    pt.underresolved[p] = underres;
  }

  const float b = fclamp(
      fmaxf((pt.ballistic != nullptr) ? pt.ballistic[p] : 0.0f, fmaxf(d_val, underres)),
      0.0f,
      1.0f);

  float3 v_solved;
  if (use_apic) {
    v_solved = v_pic;
    const float c_scale = (d_val >= 0.999f) ? 0.0f : (1.0f - b);
    if (pt.apic_cx != nullptr) pt.apic_cx[p] = vmul(c_new[0], c_scale);
    if (pt.apic_cy != nullptr) pt.apic_cy[p] = vmul(c_new[1], c_scale);
    if (pt.apic_cz != nullptr) pt.apic_cz[p] = vmul(c_new[2], c_scale);
  }
  else {
    const float3 v_flip = vadd(v_prev, vsub(v_pic, v_old_sample));
    v_solved = vmix(v_flip, v_pic, alpha_pic);
  }
  float3 v_new = vmix(v_solved, v_prev, b);

  /* Guiding surface override. */
  if (phi_guidingsurface != nullptr && boundary_vel != nullptr &&
      topo.sample_cell_scalar(phi_guidingsurface, xp, topo.dx) < 0.0f)
  {
    v_new = topo.sample_cell_vec3(boundary_vel, xp, v_new);
  }

  /* Override newly sourced particles inside velocity boundaries with boundary_vel. */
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

  pt.vel[p] = v_new;

  if (enable_vorticity && pt.vorticity != nullptr && curl_mag_cell != nullptr) {
    const float w_cur = topo.sample_cell_scalar(curl_mag_cell, xp, 0.0f);
    const float blend = fclamp(5.0f * dt_sub, 0.0f, 1.0f);
    pt.vorticity[p] = fmix(pt.vorticity[p], w_cur, blend);
  }
}

__global__ void k_advect_particles_rk3_collide(const DeviceGridTopo topo,
                                               DeviceParticlesView pt,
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
                                               const float default_friction,
                                               const float default_bounce,
                                               const float default_stick,
                                               const bool default_kill,
                                               const float padding,
                                               const bool kill_outside_domain,
                                               const float dt_sub,
                                               int32_t *projected_out,
                                               int32_t *killed_domain_out,
                                               int32_t *killed_sink_out)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pt.count || pt.alive[p] == 0u) {
    return;
  }
  const float3 x0 = pt.pos[p];
  const float3 v_dyn = pt.vel[p];
  const float3 v_bal = (pt.vel_ballistic != nullptr) ? pt.vel_ballistic[p] : v_dyn;

  /* Ralston RK3 streamline trace with particle_cfl sub-traces (up to 16). */
  const float3 u0 = topo.sample_mac_vel(vel_u, vel_v, vel_w, x0);
  const float speed0 = vlen(u0);
  const float cfl_denom = fmaxf(particle_cfl, 0.05f) * topo.dx;
  const int M = min(16, max(1, int(ceilf((speed0 * dt_sub) / cfl_denom))));
  const float ht = dt_sub / float(M);
  float3 y = x0;
  for (int m = 0; m < M; ++m) {
    const float3 k1 = topo.sample_mac_vel(vel_u, vel_v, vel_w, y);
    const float3 k2 = topo.sample_mac_vel(vel_u, vel_v, vel_w, vmad(k1, 0.5f * ht, y));
    const float3 k3 = topo.sample_mac_vel(vel_u, vel_v, vel_w, vmad(k2, 0.75f * ht, y));
    y = vmad(vadd(vadd(vmul(k1, 2.0f / 9.0f), vmul(k2, 3.0f / 9.0f)), vmul(k3, 4.0f / 9.0f)),
             ht,
             y);
  }
  const float3 v_trace = (dt_sub > 1.0e-12f) ? vmul(vsub(y, x0), 1.0f / dt_sub) : u0;

  /* Ballistic blend. */
  float b = 0.0f;
  if (pt.ballistic != nullptr) b = fmaxf(b, pt.ballistic[p]);
  if (pt.droplet != nullptr) b = fmaxf(b, pt.droplet[p]);
  if (pt.underresolved != nullptr) b = fmaxf(b, pt.underresolved[p]);
  b = fclamp(b, 0.0f, 1.0f);

  const float3 v_move = vmix(v_trace, v_bal, b);
  float3 x_new = vmad(v_move, dt_sub, x0);
  /* Ballistic blend `b` was already applied to `v_dyn` in Stage 04c G2P. */
  float3 v_final = v_dyn;

  const float margin = 0.02f * topo.dx;
  bool hit_collider = false;

  /* 1. Swept mesh BVH triangle contact (when SweptMeshAndSDF mode and mesh present). */
  if (collision_mode == 1 && mesh_col.enabled && mesh_col.num_tris > 0) {
    float hit_t;
    float3 hit_n, hit_vel;
    float hit_fric, hit_bounce, hit_stick;
    bool hit_kill;
    if (bvh_swept_segment_hit(
            mesh_col, x0, x_new, hit_t, hit_n, hit_vel, hit_fric, hit_bounce, hit_stick, hit_kill))
    {
      if (hit_kill) {
        pt.alive[p] = 0u;
        return;
      }
      const float3 hit_pos = vmix(x0, x_new, fclamp(hit_t, 0.0f, 1.0f));
      x_new = vmad(hit_n, margin, hit_pos);
      const float3 v_rel = vsub(v_final, hit_vel);
      const float vn = vdot(v_rel, hit_n);
      if (vn < 0.0f) {
        const float3 vn_vec = vmul(hit_n, -hit_bounce * vn);
        const float3 vt_vec = vsub(v_rel, vmul(hit_n, vn));
        const float vt_len = vlen(vt_vec);
        const float fric_scale =
            (1.0f - fclamp(hit_stick, 0.0f, 1.0f)) *
            fmaxf(0.0f, 1.0f - hit_fric * (1.0f + hit_bounce) * fabsf(vn) / (vt_len + 1.0e-8f));
        v_final = vadd(hit_vel, vadd(vn_vec, vmul(vt_vec, fric_scale)));
      }
      hit_collider = true;
    }
    /* Also check nearest mesh proximity for fast-moving sweeping colliders. */
    const float check_r = margin + mesh_col.default_thickness + 0.5f * topo.dx;
    const DeviceColliderHit near_hit = bvh_sample_mesh(mesh_col, x_new, check_r * check_r);
    if (near_hit.valid && near_hit.phi < margin) {
      if (near_hit.kill) {
        pt.alive[p] = 0u;
        return;
      }
      x_new = vmad(near_hit.normal, margin - near_hit.phi, x_new);
      const float3 v_rel = vsub(v_final, near_hit.velocity);
      const float vn = vdot(v_rel, near_hit.normal);
      if (vn < 0.0f) {
        const float3 vn_vec = vmul(near_hit.normal, -near_hit.bounce * vn);
        const float3 vt_vec = vsub(v_rel, vmul(near_hit.normal, vn));
        const float vt_len = vlen(vt_vec);
        const float fric_scale =
            (1.0f - fclamp(near_hit.stick, 0.0f, 1.0f)) *
            fmaxf(0.0f,
                  1.0f - near_hit.friction * (1.0f + near_hit.bounce) * fabsf(vn) /
                             (vt_len + 1.0e-8f));
        v_final = vadd(near_hit.velocity, vadd(vn_vec, vmul(vt_vec, fric_scale)));
      }
      hit_collider = true;
    }
  }

  /* 2. Volume SDF `movetoiso` push-out (up to 3 Newton steps). */
  if (phi_solid != nullptr) {
    for (int it = 0; it < 3; ++it) {
      const float ps = topo.sample_cell_scalar(phi_solid, x_new, topo.sdf_background);
      if (ps >= margin) {
        break;
      }
      if (default_kill) {
        pt.alive[p] = 0u;
        return;
      }
      const float3 n = vnorm_safe(topo.sample_cell_gradient(phi_solid, x_new, topo.sdf_background));
      x_new = vmad(n, margin - ps, x_new);
      const float3 u_sol = (solid_vel_cell != nullptr) ?
                               topo.sample_cell_vec3(solid_vel_cell, x_new, make_float3(0, 0, 0)) :
                               make_float3(0, 0, 0);
      const float3 v_rel = vsub(v_final, u_sol);
      const float vn = vdot(v_rel, n);
      if (vn < 0.0f) {
        const float3 vn_vec = vmul(n, -default_bounce * vn);
        const float3 vt_vec = vsub(v_rel, vmul(n, vn));
        const float vt_len = vlen(vt_vec);
        const float fric_scale =
            (1.0f - fclamp(default_stick, 0.0f, 1.0f)) *
            fmaxf(0.0f,
                  1.0f - default_friction * (1.0f + default_bounce) * fabsf(vn) /
                             (vt_len + 1.0e-8f));
        v_final = vadd(u_sol, vadd(vn_vec, vmul(vt_vec, fric_scale)));
      }
      hit_collider = true;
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
        atomicAdd(killed_domain_out, 1);
        return;
      }
    }
  }
  else if (phi_domain != nullptr) {
    const float pd = topo.domain_sdf_at_world(phi_domain, x_new);
    if (pd > 0.0f) {
      if (kill_outside_domain) {
        pt.alive[p] = 0u;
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

  /* 4. Post-advection sink kill (prevents particles advected into sinks surviving to frame output). */
  if (phi_sink != nullptr &&
      topo.sample_cell_scalar(phi_sink, x_new, topo.sdf_background) < 0.0f)
  {
    pt.alive[p] = 0u;
    if (killed_sink_out != nullptr) {
      atomicAdd(killed_sink_out, 1);
    }
    return;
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
                                        const float dt)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt);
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
                                                  const float dt)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt);
  float phi_hat, vmin, vmax;
  topo.sample_cell_scalar_minmax(src_orig, x_back, background, phi_hat, vmin, vmax);

  /* Forward trace from x0 by +dt to estimate backward error on fwd_sl. */
  const float3 x_fwd = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, -dt);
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
                                      const float dt)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float3 x0 = topo.cell_center_world(tid, local);
  const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, x0, dt);
  dst[v] = topo.sample_cell_vec3(src, x_back, make_float3(0, 0, 0));
}

__global__ void k_advect_mac_vel_sl(const DeviceGridTopo topo,
                                    const float *vel_u,
                                    const float *vel_v,
                                    const float *vel_w,
                                    float *dst_u,
                                    float *dst_v,
                                    float *dst_w,
                                    const float dt)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float *srcs[3] = {vel_u, vel_v, vel_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  for (int axis = 0; axis < 3; ++axis) {
    const float3 xf = topo.face_pos_world(axis, tid, local);
    const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, dt);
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
                                          const float dt)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int local = threadIdx.x;
  const int v = (tid << 9) | local;
  const float *srcs[3] = {vel_u, vel_v, vel_w};
  const float *fwds[3] = {fwd_u, fwd_v, fwd_w};
  float *dsts[3] = {dst_u, dst_v, dst_w};
  for (int axis = 0; axis < 3; ++axis) {
    const float3 xf = topo.face_pos_world(axis, tid, local);
    const float3 x_back = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, dt);
    float val_hat, vmin, vmax;
    topo.sample_mac_axis_minmax(axis, srcs[axis], x_back, val_hat, vmin, vmax);
    const float3 x_fwd = backtrace_midpoint(topo, vel_u, vel_v, vel_w, xf, -dt);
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
                                            const int count,
                                            float *max_speed_out)
{
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp;
  float local_max = 0.0f;
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < count; p += gridDim.x * blockDim.x) {
    local_max = fmaxf(local_max, vlen(vel[p]));
  }
  const float block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
  if (threadIdx.x == 0 && block_max > 0.0f) {
    atomicMaxFloat(max_speed_out, block_max);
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
    const float spd = sqrtf(vel_u[v] * vel_u[v] + vel_v[v] * vel_v[v] + vel_w[v] * vel_w[v]);
    local_max = fmaxf(local_max, spd);
  }
  const float block_max = BlockReduce(temp).Reduce(local_max, cub::Max());
  if (threadIdx.x == 0 && block_max > 0.0f) {
    atomicMaxFloat(max_speed_out, block_max);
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

__global__ void k_scale_float(const float *src, float *dst, const int count, const float s)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = src[i] * s;
  }
}

/** \} */

}  // namespace blender::geometry::cuda::detail
