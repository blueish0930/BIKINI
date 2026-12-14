/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * CUDA 12.8 kernels for the shared 8x8x8 Block-Sparse Pyro3D Engine (`sm_89`).
 */

#pragma once

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "pyro_cuda.hh"

namespace blender::geometry {

namespace cg = cooperative_groups;

constexpr int PYRO_DEV_TILE_V = 512;
constexpr int PYRO_DEV_NBR27 = 27;
constexpr uint64_t PYRO_DEV_EMPTY_KEY = 0ULL;

struct DevicePyroTopo {
  int num_tiles = 0;
  float dx = 0.05f;
  float inv_dx = 20.0f;
  float3 origin = make_float3(0.0f, 0.0f, 0.0f);
  int3 dom_min_cell = make_int3(0, 0, 0);
  int3 dom_max_cell = make_int3(0, 0, 0);
  uint8_t closed_mask = 0;
  bool clip_to_domain = true;
  bool ground_collision = false;
  int ground_axis = 2;
  float ground_height = 0.0f;

  const int3 *tile_coords = nullptr;
  const int32_t *tile_nbr27 = nullptr;
  uint32_t hash_mask = 0;
  const uint64_t *hash_keys = nullptr;
  const int32_t *hash_vals = nullptr;
};

struct DevicePyroFields {
  float *density = nullptr;
  float *temperature = nullptr;
  float *fuel = nullptr;
  float *flame = nullptr;
  float *divergence = nullptr;
  float *pressure = nullptr;
  float *phi_solid = nullptr;
  float *vel_x = nullptr;
  float *vel_y = nullptr;
  float *vel_z = nullptr;
  float *open_x = nullptr;
  float *open_y = nullptr;
  float *open_z = nullptr;
  float *svel_x = nullptr;
  float *svel_y = nullptr;
  float *svel_z = nullptr;
};

struct DevicePyroMgLevel {
  int dim = 8;   /* 8, 4, 2, 1 */
  int voxels = 512;
  uint8_t *tile_uniform = nullptr; /* optional per-tile uniform interior fast-path flag (L0) */
  float *diag = nullptr;
  float *dir_excess = nullptr;
  float *px = nullptr;
  float *py = nullptr;
  float *pz = nullptr;
  float *rhs = nullptr;
  float *x = nullptr;
  float *r = nullptr;
};

struct DevicePyroFlatMgLevel {
  int capacity = 0;
  int *d_counts = nullptr;      /* [0]=red_count, [1]=black_count */
  int32_t *red_cids = nullptr;  /* [capacity] */
  int32_t *black_cids = nullptr;/* [capacity] */
  float *red_inv_diag = nullptr;
  float *black_inv_diag = nullptr;
  int32_t *red_nbr6 = nullptr;  /* [capacity * 6] */
  int32_t *black_nbr6 = nullptr;/* [capacity * 6] */
  float *red_w6 = nullptr;      /* [capacity * 6] */
  float *black_w6 = nullptr;    /* [capacity * 6] */
};

struct DevicePyroBvhData {
  int num_tris = 0;
  int num_nodes = 0;
  float solid_offset = 0.0f;
  float friction = 0.0f;
  bool animated = false;
  const float4 *tri_v0 = nullptr; /* xyz + pad */
  const float4 *tri_v1 = nullptr;
  const float4 *tri_v2 = nullptr;
  const float4 *tri_vel0 = nullptr;
  const float4 *tri_vel1 = nullptr;
  const float4 *tri_vel2 = nullptr;
  const float4 *node_bmin = nullptr; /* xyz + left_or_start (as int bits in w, wait: separate int2) */
  const float4 *node_bmax = nullptr;
  const int2 *node_links = nullptr; /* x = left (>0 interior, <0 leaf -(start+1)), y = right or count */
};

struct DevicePyroVolColliderData {
  int nx = 0;
  int ny = 0;
  int nz = 0;
  float w2i00 = 0.0f, w2i01 = 0.0f, w2i02 = 0.0f, w2i03 = 0.0f;
  float w2i10 = 0.0f, w2i11 = 0.0f, w2i12 = 0.0f, w2i13 = 0.0f;
  float w2i20 = 0.0f, w2i21 = 0.0f, w2i22 = 0.0f, w2i23 = 0.0f;
  float bg_phi = 1.0f;
  float voxel_size = 0.05f;
  float solid_offset = 0.0f;
  float friction = 0.0f;
  bool has_vel = false;
  const float *sdf = nullptr;
  const float *vel = nullptr;
};

/* -------------------------------------------------------------------- */
/* Device Helpers: Tile Lookup, Math, Simplex Curl Noise, Samplers      */
/* -------------------------------------------------------------------- */

__device__ __forceinline__ int d_floor_div8(const int i)
{
  return i >> 3;
}

__device__ __forceinline__ int d_mod8(const int i)
{
  return i & 7;
}

__device__ __forceinline__ int d_loc_idx(const int lx, const int ly, const int lz)
{
  return (lz << 6) | (ly << 3) | lx;
}

__device__ __forceinline__ int d_nbr27_idx(const int dx, const int dy, const int dz)
{
  return (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1);
}

__device__ __forceinline__ uint64_t d_pack_tile_key(const int tx, const int ty, const int tz)
{
  constexpr int64_t bias = 1 << 19;
  const uint64_t ux = uint64_t(int64_t(tx) + bias) & 0xFFFFFULL;
  const uint64_t uy = uint64_t(int64_t(ty) + bias) & 0xFFFFFULL;
  const uint64_t uz = uint64_t(int64_t(tz) + bias) & 0xFFFFFULL;
  return (1ULL << 63) | ux | (uy << 20) | (uz << 40);
}

__device__ __forceinline__ int3 d_unpack_tile_key(const uint64_t key)
{
  constexpr int64_t bias = 1 << 19;
  const int tx = int(int64_t(key & 0xFFFFFULL) - bias);
  const int ty = int(int64_t((key >> 20) & 0xFFFFFULL) - bias);
  const int tz = int(int64_t((key >> 40) & 0xFFFFFULL) - bias);
  return make_int3(tx, ty, tz);
}

__device__ __forceinline__ uint64_t d_hash_u64(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

__device__ __forceinline__ int d_find_tile(const DevicePyroTopo &topo,
                                           const int tx,
                                           const int ty,
                                           const int tz)
{
  if (topo.num_tiles <= 0 || topo.hash_keys == nullptr) {
    return -1;
  }
  const uint64_t key = d_pack_tile_key(tx, ty, tz);
  uint32_t slot = uint32_t(d_hash_u64(key)) & topo.hash_mask;
  for (uint32_t probe = 0; probe <= topo.hash_mask; ++probe) {
    const uint64_t k = __ldg(&topo.hash_keys[slot]);
    if (k == key) {
      return __ldg(&topo.hash_vals[slot]);
    }
    if (k == PYRO_DEV_EMPTY_KEY) {
      return -1;
    }
    slot = (slot + 1u) & topo.hash_mask;
  }
  return -1;
}

__device__ __forceinline__ int d_find_voxel(const DevicePyroTopo &topo,
                                            const int gx,
                                            const int gy,
                                            const int gz)
{
  const int tid = d_find_tile(topo, d_floor_div8(gx), d_floor_div8(gy), d_floor_div8(gz));
  if (tid < 0) {
    return -1;
  }
  return (tid << 9) | d_loc_idx(d_mod8(gx), d_mod8(gy), d_mod8(gz));
}

__device__ __forceinline__ int d_find_tile_fast(const DevicePyroTopo &topo,
                                                const int3 ref_tc,
                                                const int *s_nbr27,
                                                const int tx,
                                                const int ty,
                                                const int tz)
{
  if (s_nbr27 != nullptr) {
    const int dx = tx - ref_tc.x;
    const int dy = ty - ref_tc.y;
    const int dz = tz - ref_tc.z;
    if ((unsigned(dx + 1) <= 2u) && (unsigned(dy + 1) <= 2u) && (unsigned(dz + 1) <= 2u)) {
      return s_nbr27[(dz + 1) * 9 + (dy + 1) * 3 + (dx + 1)];
    }
  }
  return d_find_tile(topo, tx, ty, tz);
}

__device__ __forceinline__ int d_find_voxel_fast(const DevicePyroTopo &topo,
                                                 const int3 ref_tc,
                                                 const int *s_nbr27,
                                                 const int gx,
                                                 const int gy,
                                                 const int gz)
{
  const int tid = d_find_tile_fast(
      topo, ref_tc, s_nbr27, d_floor_div8(gx), d_floor_div8(gy), d_floor_div8(gz));
  if (tid < 0) {
    return -1;
  }
  return (tid << 9) | d_loc_idx(d_mod8(gx), d_mod8(gy), d_mod8(gz));
}

__device__ __forceinline__ int d_nbr_voxel(const DevicePyroTopo &topo,
                                           const int tid,
                                           const int lx,
                                           const int ly,
                                           const int lz,
                                           const int dx,
                                           const int dy,
                                           const int dz)
{
  const int nx = lx + dx;
  const int ny = ly + dy;
  const int nz = lz + dz;
  const int dtx = d_floor_div8(nx);
  const int dty = d_floor_div8(ny);
  const int dtz = d_floor_div8(nz);
  int nbr_tid = tid;
  if (dtx != 0 || dty != 0 || dtz != 0) {
    nbr_tid = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(dtx, dty, dtz)]);
    if (nbr_tid < 0) {
      return -1;
    }
  }
  return (nbr_tid << 9) | d_loc_idx(d_mod8(nx), d_mod8(ny), d_mod8(nz));
}

__device__ __forceinline__ bool d_cell_in_domain(const DevicePyroTopo &topo,
                                                 const int gx,
                                                 const int gy,
                                                 const int gz)
{
  if (!topo.clip_to_domain) {
    return true;
  }
  return gx >= topo.dom_min_cell.x && gx < topo.dom_max_cell.x && gy >= topo.dom_min_cell.y &&
         gy < topo.dom_max_cell.y && gz >= topo.dom_min_cell.z && gz < topo.dom_max_cell.z;
}

__device__ __forceinline__ float d_ground_phi_cell(const DevicePyroTopo &topo,
                                                   const int gx,
                                                   const int gy,
                                                   const int gz)
{
  if (!topo.ground_collision) {
    return 1.0e6f;
  }
  const int coord = (topo.ground_axis == 1) ? gy : ((topo.ground_axis == 0) ? gx : gz);
  const float orig = (topo.ground_axis == 1) ? topo.origin.y :
                     ((topo.ground_axis == 0) ? topo.origin.x : topo.origin.z);
  const float pos = orig + (float(coord) + 0.5f) * topo.dx;
  return pos - topo.ground_height;
}

__device__ __forceinline__ float d_smoothstep(const float edge0, const float edge1, const float x)
{
  const float den = fmaxf(edge1 - edge0, 1.0e-6f);
  const float t = fminf(fmaxf((x - edge0) / den, 0.0f), 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/* Fast deterministic 3D gradient noise for Pyro curl turbulence / disturbance / source noise. */
__device__ __forceinline__ uint32_t d_hash3(int x, int y, int z, uint32_t seed)
{
  uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + uint32_t(z) * 2147483647u +
               seed * 1597334677u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ float d_grad_dot(uint32_t h, float x, float y, float z)
{
  const uint32_t b = h & 15u;
  const float u = (b < 8u) ? x : y;
  const float v = (b < 4u) ? y : ((b == 12u || b == 14u) ? x : z);
  return (((b & 1u) == 0u) ? u : -u) + (((b & 2u) == 0u) ? v : -v);
}

__device__ __forceinline__ float d_fade(const float t)
{
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ __forceinline__ float d_dfade(const float t)
{
  return 30.0f * t * t * (t * (t - 2.0f) + 1.0f);
}

__device__ __forceinline__ float3 d_grad_vec(const uint32_t h)
{
  const uint32_t b = h & 15u;
  const float s0 = ((b & 1u) == 0u) ? 1.0f : -1.0f;
  const float s1 = ((b & 2u) == 0u) ? 1.0f : -1.0f;
  if (b < 4u) {
    return make_float3(s0, s1, 0.0f);
  }
  if (b < 8u) {
    return make_float3(s0, 0.0f, s1);
  }
  if (b < 12u) {
    return make_float3(0.0f, s0, s1);
  }
  return make_float3((b == 12u) ? 1.0f : -1.0f, (b < 14u) ? 1.0f : -1.0f, 0.0f);
}

__device__ __forceinline__ float3 d_noise3_grad(const float x,
                                                const float y,
                                                const float z,
                                                const uint32_t seed)
{
  const int ix = int(floorf(x));
  const int iy = int(floorf(y));
  const int iz = int(floorf(z));
  const float fx = x - float(ix);
  const float fy = y - float(iy);
  const float fz = z - float(iz);
  const float u = d_fade(fx);
  const float v = d_fade(fy);
  const float w = d_fade(fz);
  const float du = d_dfade(fx);
  const float dv = d_dfade(fy);
  const float dw = d_dfade(fz);

  const float3 g000 = d_grad_vec(d_hash3(ix, iy, iz, seed));
  const float3 g100 = d_grad_vec(d_hash3(ix + 1, iy, iz, seed));
  const float3 g010 = d_grad_vec(d_hash3(ix, iy + 1, iz, seed));
  const float3 g110 = d_grad_vec(d_hash3(ix + 1, iy + 1, iz, seed));
  const float3 g001 = d_grad_vec(d_hash3(ix, iy, iz + 1, seed));
  const float3 g101 = d_grad_vec(d_hash3(ix + 1, iy, iz + 1, seed));
  const float3 g011 = d_grad_vec(d_hash3(ix, iy + 1, iz + 1, seed));
  const float3 g111 = d_grad_vec(d_hash3(ix + 1, iy + 1, iz + 1, seed));

  const float c000 = g000.x * fx + g000.y * fy + g000.z * fz;
  const float c100 = g100.x * (fx - 1.0f) + g100.y * fy + g100.z * fz;
  const float c010 = g010.x * fx + g010.y * (fy - 1.0f) + g010.z * fz;
  const float c110 = g110.x * (fx - 1.0f) + g110.y * (fy - 1.0f) + g110.z * fz;
  const float c001 = g001.x * fx + g001.y * fy + g001.z * (fz - 1.0f);
  const float c101 = g101.x * (fx - 1.0f) + g101.y * fy + g101.z * (fz - 1.0f);
  const float c011 = g011.x * fx + g011.y * (fy - 1.0f) + g011.z * (fz - 1.0f);
  const float c111 = g111.x * (fx - 1.0f) + g111.y * (fy - 1.0f) + g111.z * (fz - 1.0f);

  const float gx00x = g000.x + u * (g100.x - g000.x);
  const float gx00y = g000.y + u * (g100.y - g000.y);
  const float gx00z = g000.z + u * (g100.z - g000.z);
  const float gx10x = g010.x + u * (g110.x - g010.x);
  const float gx10y = g010.y + u * (g110.y - g010.y);
  const float gx10z = g010.z + u * (g110.z - g010.z);
  const float gx01x = g001.x + u * (g101.x - g001.x);
  const float gx01y = g001.y + u * (g101.y - g001.y);
  const float gx01z = g001.z + u * (g101.z - g001.z);
  const float gx11x = g011.x + u * (g111.x - g011.x);
  const float gx11y = g011.y + u * (g111.y - g011.y);
  const float gx11z = g011.z + u * (g111.z - g011.z);

  const float gx0x = gx00x + v * (gx10x - gx00x);
  const float gx0y = gx00y + v * (gx10y - gx00y);
  const float gx0z = gx00z + v * (gx10z - gx00z);
  const float gx1x = gx01x + v * (gx11x - gx01x);
  const float gx1y = gx01y + v * (gx11y - gx01y);
  const float gx1z = gx01z + v * (gx11z - gx01z);

  const float k0 = c100 - c000;
  const float k1 = c010 - c000;
  const float k2 = c001 - c000;
  const float k3 = c000 - c100 - c010 + c110;
  const float k4 = c000 - c010 - c001 + c011;
  const float k5 = c000 - c100 - c001 + c101;
  const float k6 = -c000 + c100 + c010 - c110 + c001 - c101 - c011 + c111;

  return make_float3((gx0x + w * (gx1x - gx0x)) + (k0 + v * k3 + w * k5 + v * w * k6) * du,
                     (gx0y + w * (gx1y - gx0y)) + (k1 + u * k3 + w * k4 + u * w * k6) * dv,
                     (gx0z + w * (gx1z - gx0z)) + (k2 + v * k4 + u * k5 + u * v * k6) * dw);
}

__device__ __forceinline__ float d_noise3(float x, float y, float z, uint32_t seed)
{
  const int ix = int(floorf(x));
  const int iy = int(floorf(y));
  const int iz = int(floorf(z));
  const float fx = x - float(ix);
  const float fy = y - float(iy);
  const float fz = z - float(iz);
  const float u = d_fade(fx);
  const float v = d_fade(fy);
  const float w = d_fade(fz);

  const float c000 = d_grad_dot(d_hash3(ix, iy, iz, seed), fx, fy, fz);
  const float c100 = d_grad_dot(d_hash3(ix + 1, iy, iz, seed), fx - 1.0f, fy, fz);
  const float c010 = d_grad_dot(d_hash3(ix, iy + 1, iz, seed), fx, fy - 1.0f, fz);
  const float c110 = d_grad_dot(d_hash3(ix + 1, iy + 1, iz, seed), fx - 1.0f, fy - 1.0f, fz);
  const float c001 = d_grad_dot(d_hash3(ix, iy, iz + 1, seed), fx, fy, fz - 1.0f);
  const float c101 = d_grad_dot(d_hash3(ix + 1, iy, iz + 1, seed), fx - 1.0f, fy, fz - 1.0f);
  const float c011 = d_grad_dot(d_hash3(ix, iy + 1, iz + 1, seed), fx, fy - 1.0f, fz - 1.0f);
  const float c111 = d_grad_dot(
      d_hash3(ix + 1, iy + 1, iz + 1, seed), fx - 1.0f, fy - 1.0f, fz - 1.0f);

  const float x00 = c000 + u * (c100 - c000);
  const float x10 = c010 + u * (c110 - c010);
  const float x01 = c001 + u * (c101 - c001);
  const float x11 = c011 + u * (c111 - c011);
  const float y0 = x00 + v * (x10 - x00);
  const float y1 = x01 + v * (x11 - x01);
  return y0 + w * (y1 - y0);
}

__device__ __forceinline__ float d_fbm3(
    float x, float y, float z, int octaves, float roughness, uint32_t seed)
{
  float sum = 0.0f;
  float amp = 1.0f;
  float freq = 1.0f;
  float norm = 0.0f;
  for (int i = 0; i < octaves; ++i) {
    sum += amp * d_noise3(x * freq, y * freq, z * freq, seed + uint32_t(i) * 97u);
    norm += amp;
    amp *= roughness;
    freq *= 2.03f;
  }
  return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

__device__ __forceinline__ float3 d_curl_noise3_scaled(const float3 world_pos,
                                                       const float base_scale,
                                                       const float phase,
                                                       const int octaves,
                                                       const float roughness,
                                                       const float dx)
{
  const float eff_scale = fmaxf(base_scale, 1.0e-4f);
  const float f_nyq = (dx > 0.0f) ? (0.40f / fmaxf(dx, 1.0e-5f)) : 1.0e9f;
  float freq = eff_scale;
  float3 p_base = make_float3(
      world_pos.x * eff_scale, world_pos.y * eff_scale, world_pos.z * eff_scale);
  float3 shift = make_float3(0.0f, 0.0f, 0.0f);

  const float inv49 = 1.0f / 49.0f;
  const float3 s0 = make_float3(9.0f * inv49, -36.0f * inv49, 32.0f * inv49);
  const float3 s1 = make_float3(-4.0f * inv49, -33.0f * inv49, -36.0f * inv49);
  const float3 s2 = make_float3(48.0f * inv49, 4.0f * inv49, -9.0f * inv49);
  float3 r0 = make_float3(1.0f, 0.0f, 0.0f);
  float3 r1 = make_float3(0.0f, 1.0f, 0.0f);
  float3 r2 = make_float3(0.0f, 0.0f, 1.0f);

  float3 curl_acc = make_float3(0.0f, 0.0f, 0.0f);
  float amp = 1.0f;
  float norm2_sum = 0.0f;
  const float r_clamped = fminf(fmaxf(roughness, 0.0f), 0.90f);

  for (int i = 0; i < octaves; ++i) {
    const float nyq_fade = (dx > 0.0f) ? (1.0f - d_smoothstep(f_nyq * 0.72f, f_nyq, freq)) : 1.0f;
    if (nyq_fade <= 1.0e-4f) {
      break;
    }
    const float w = amp * nyq_fade;
    const float3 p_oct = make_float3(
        r0.x * p_base.x + r0.y * p_base.y + r0.z * p_base.z + shift.x,
        r1.x * p_base.x + r1.y * p_base.y + r1.z * p_base.z + shift.y,
        r2.x * p_base.x + r2.y * p_base.y + r2.z * p_base.z + shift.z);
    const uint32_t oct_off = uint32_t(i) * 97u;
    const float3 dPx = d_noise3_grad(p_oct.x, p_oct.y, p_oct.z + phase, 101u + oct_off);
    const float3 dPy = d_noise3_grad(
        p_oct.x + 17.3f, p_oct.y - 9.1f, p_oct.z + 5.7f - phase, 203u + oct_off);
    const float3 dPz = d_noise3_grad(
        p_oct.x - 11.4f, p_oct.y + 23.8f, p_oct.z - 13.2f + 0.7f * phase, 307u + oct_off);

    const float3 c_raw = make_float3(dPz.y - dPy.z, dPx.z - dPz.x, dPy.x - dPx.y);
    curl_acc.x += (r0.x * c_raw.x + r1.x * c_raw.y + r2.x * c_raw.z) * w;
    curl_acc.y += (r0.y * c_raw.x + r1.y * c_raw.y + r2.y * c_raw.z) * w;
    curl_acc.z += (r0.z * c_raw.x + r1.z * c_raw.y + r2.z * c_raw.z) * w;
    norm2_sum += w * w;

    p_base.x *= 1.90f;
    p_base.y *= 1.90f;
    p_base.z *= 1.90f;
    const float sh_x = s0.x * shift.x + s0.y * shift.y + s0.z * shift.z;
    const float sh_y = s1.x * shift.x + s1.y * shift.y + s1.z * shift.z;
    const float sh_z = s2.x * shift.x + s2.y * shift.y + s2.z * shift.z;
    shift.x = sh_x * 1.90f + 11.3f;
    shift.y = sh_y * 1.90f + 23.7f;
    shift.z = sh_z * 1.90f + 37.9f;

    const float3 nr0 = make_float3(s0.x * r0.x + s0.y * r1.x + s0.z * r2.x,
                                   s0.x * r0.y + s0.y * r1.y + s0.z * r2.y,
                                   s0.x * r0.z + s0.y * r1.z + s0.z * r2.z);
    const float3 nr1 = make_float3(s1.x * r0.x + s1.y * r1.x + s1.z * r2.x,
                                   s1.x * r0.y + s1.y * r1.y + s1.z * r2.y,
                                   s1.x * r0.z + s1.y * r1.z + s1.z * r2.z);
    const float3 nr2 = make_float3(s2.x * r0.x + s2.y * r1.x + s2.z * r2.x,
                                   s2.x * r0.y + s2.y * r1.y + s2.z * r2.y,
                                   s2.x * r0.z + s2.y * r1.z + s2.z * r2.z);
    r0 = nr0;
    r1 = nr1;
    r2 = nr2;
    freq *= 1.90f;
    amp *= r_clamped;
  }

  if (norm2_sum > 1.0e-8f) {
    const float inv_rms = rsqrtf(norm2_sum) * 0.65f;
    curl_acc.x *= inv_rms;
    curl_acc.y *= inv_rms;
    curl_acc.z *= inv_rms;
  }
  return curl_acc;
}

__device__ __forceinline__ float3 d_curl_noise3(
    const float3 p, const float phase, const int octaves, const float roughness)
{
  return d_curl_noise3_scaled(p, 1.0f, phase, octaves, roughness, 0.0f);
}

__device__ __forceinline__ void d_load_nbr27_smem(const DevicePyroTopo &topo,
                                                 const int tid,
                                                 int s_nbr27[PYRO_DEV_NBR27])
{
  if (threadIdx.x < PYRO_DEV_NBR27) {
    s_nbr27[threadIdx.x] = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + threadIdx.x]);
  }
}

__device__ __forceinline__ float3 d_cell_center_vel_smem(const DevicePyroFields &f,
                                                         const int s_nbr27[PYRO_DEV_NBR27],
                                                         const int64_t cid,
                                                         const int lx,
                                                         const int ly,
                                                         const int lz)
{
  const int xp_tid = s_nbr27[d_nbr27_idx(1, 0, 0)];
  const int yp_tid = s_nbr27[d_nbr27_idx(0, 1, 0)];
  const int zp_tid = s_nbr27[d_nbr27_idx(0, 0, 1)];
  const int cxp = (lx < 7) ? int(cid + 1) :
                             ((xp_tid >= 0) ? ((xp_tid << 9) | (lz << 6) | (ly << 3)) : -1);
  const int cyp = (ly < 7) ? int(cid + 8) :
                             ((yp_tid >= 0) ? ((yp_tid << 9) | (lz << 6) | lx) : -1);
  const int czp = (lz < 7) ? int(cid + 64) :
                             ((zp_tid >= 0) ? ((zp_tid << 9) | (ly << 3) | lx) : -1);
  return make_float3(0.5f * (f.vel_x[cid] + ((cxp >= 0) ? f.vel_x[cxp] : 0.0f)),
                     0.5f * (f.vel_y[cid] + ((cyp >= 0) ? f.vel_y[cyp] : 0.0f)),
                     0.5f * (f.vel_z[cid] + ((czp >= 0) ? f.vel_z[czp] : 0.0f)));
}

__device__ __forceinline__ int d_read_nbr27_tile(const DevicePyroTopo &topo,
                                                 const int base_tid,
                                                 const int *s_nbr27,
                                                 const int nbr_idx)
{
  if (s_nbr27 != nullptr && base_tid == s_nbr27[13]) {
    return s_nbr27[nbr_idx];
  }
  return __ldg(&topo.tile_nbr27[base_tid * PYRO_DEV_NBR27 + nbr_idx]);
}

/* Trilinear sampling on cell-centered array (`idx_space` = `(world - origin) / dx - 0.5`). */
__device__ __forceinline__ float d_sample_cell_scalar(const DevicePyroTopo &topo,
                                                      const float *field,
                                                      const float *phi_solid,
                                                      const float3 idx_pos,
                                                      float &r_min,
                                                      float &r_max,
                                                      const int3 ref_tc = make_int3(0, 0, 0),
                                                      const int *s_nbr27 = nullptr)
{
  const float px = idx_pos.x - 0.5f;
  const float py = idx_pos.y - 0.5f;
  const float pz = idx_pos.z - 0.5f;
  const int i0 = int(floorf(px));
  const int j0 = int(floorf(py));
  const int k0 = int(floorf(pz));
  const float tx = px - float(i0);
  const float ty = py - float(j0);
  const float tz = pz - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  float sum = 0.0f;
  float w_sum = 0.0f;
  float vmin = FLT_MAX;
  float vmax = -FLT_MAX;

  const int base_cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, i0, j0, k0);
  if (base_cid >= 0) {
    const int base_tid = base_cid >> 9;
    const int base_loc = base_cid & 511;
    const int lx = base_loc & 7;
    const int ly = (base_loc >> 3) & 7;
    const int lz = (base_loc >> 6) & 7;
    const bool same_tile = (lx < 7) && (ly < 7) && (lz < 7);
#pragma unroll
    for (int dk = 0; dk <= 1; ++dk) {
#pragma unroll
      for (int dj = 0; dj <= 1; ++dj) {
#pragma unroll
        for (int di = 0; di <= 1; ++di) {
          int cid;
          if (same_tile) {
            cid = base_cid + (dk << 6) + (dj << 3) + di;
          }
          else if (di == 0 && dj == 0 && dk == 0) {
            cid = base_cid;
          }
          else {
            const int nx = lx + di, ny = ly + dj, nz = lz + dk;
            const int dtx = nx >> 3, dty = ny >> 3, dtz = nz >> 3;
            const int ntid = (dtx | dty | dtz) ?
                                 d_read_nbr27_tile(
                                     topo, base_tid, s_nbr27, d_nbr27_idx(dtx, dty, dtz)) :
                                 base_tid;
            cid = (ntid >= 0) ? ((ntid << 9) | ((nz & 7) << 6) | ((ny & 7) << 3) | (nx & 7)) : -1;
          }
          const int gx = i0 + di;
          const int gy = j0 + dj;
          const int gz = k0 + dk;
          const bool in_d = d_cell_in_domain(topo, gx, gy, gz);
          if (phi_solid != nullptr && cid >= 0 && in_d && phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float v = (cid >= 0 && in_d) ? field[cid] : 0.0f;
          const float w = wx[di] * wy[dj] * wz[dk];
          vmin = fminf(vmin, v);
          vmax = fmaxf(vmax, v);
          sum += w * v;
          w_sum += w;
        }
      }
    }
  }
  else {
#pragma unroll
    for (int dk = 0; dk <= 1; ++dk) {
#pragma unroll
      for (int dj = 0; dj <= 1; ++dj) {
#pragma unroll
        for (int di = 0; di <= 1; ++di) {
          const int gx = i0 + di;
          const int gy = j0 + dj;
          const int gz = k0 + dk;
          const bool in_d = d_cell_in_domain(topo, gx, gy, gz);
          const int cid = in_d ? d_find_voxel_fast(topo, ref_tc, s_nbr27, gx, gy, gz) : -1;
          if (phi_solid != nullptr && cid >= 0 && in_d && phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float v = (cid >= 0 && in_d) ? field[cid] : 0.0f;
          const float w = wx[di] * wy[dj] * wz[dk];
          vmin = fminf(vmin, v);
          vmax = fmaxf(vmax, v);
          sum += w * v;
          w_sum += w;
        }
      }
    }
  }
  r_min = (vmin <= vmax) ? vmin : 0.0f;
  r_max = (vmin <= vmax) ? vmax : 0.0f;
  return (w_sum > 1.0e-5f) ? (sum / w_sum) : 0.0f;
}

__device__ __forceinline__ void d_sample_cell_4scalars_fast(const DevicePyroTopo &topo,
                                                            const int3 ref_tc,
                                                            const int *s_nbr27,
                                                            const float *f0,
                                                            const float *f1,
                                                            const float *f2,
                                                            const float *f3,
                                                            const float *phi_solid,
                                                            const float3 idx_pos,
                                                            float out_val[4],
                                                            float out_min[4],
                                                            float out_max[4])
{
  const float px = idx_pos.x - 0.5f;
  const float py = idx_pos.y - 0.5f;
  const float pz = idx_pos.z - 0.5f;
  const int i0 = int(floorf(px));
  const int j0 = int(floorf(py));
  const int k0 = int(floorf(pz));
  const float tx = px - float(i0);
  const float ty = py - float(j0);
  const float tz = pz - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, w_sum = 0.0f;
  float mn0 = FLT_MAX, mn1 = FLT_MAX, mn2 = FLT_MAX, mn3 = FLT_MAX;
  float mx0 = -FLT_MAX, mx1 = -FLT_MAX, mx2 = -FLT_MAX, mx3 = -FLT_MAX;

  const int base_cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, i0, j0, k0);
  const int base_tid = (base_cid >= 0) ? (base_cid >> 9) : -1;
  const int base_loc = (base_cid >= 0) ? (base_cid & 511) : 0;
  const int lx = base_loc & 7;
  const int ly = (base_loc >> 3) & 7;
  const int lz = (base_loc >> 6) & 7;
  const bool same_tile = (base_cid >= 0) && (lx < 7) && (ly < 7) && (lz < 7);

#pragma unroll
  for (int dk = 0; dk <= 1; ++dk) {
#pragma unroll
    for (int dj = 0; dj <= 1; ++dj) {
#pragma unroll
      for (int di = 0; di <= 1; ++di) {
        const int gx = i0 + di;
        const int gy = j0 + dj;
        const int gz = k0 + dk;
        const bool in_d = d_cell_in_domain(topo, gx, gy, gz);
        int cid = -1;
        if (in_d) {
          if (same_tile) {
            cid = base_cid + (dk << 6) + (dj << 3) + di;
          }
          else if (base_cid >= 0) {
            if (di == 0 && dj == 0 && dk == 0) {
              cid = base_cid;
            }
            else {
              const int nx = lx + di, ny = ly + dj, nz = lz + dk;
              const int dtx = nx >> 3, dty = ny >> 3, dtz = nz >> 3;
              const int ntid = (dtx | dty | dtz) ?
                                   d_read_nbr27_tile(
                                       topo, base_tid, s_nbr27, d_nbr27_idx(dtx, dty, dtz)) :
                                   base_tid;
              cid = (ntid >= 0) ? ((ntid << 9) | ((nz & 7) << 6) | ((ny & 7) << 3) | (nx & 7)) : -1;
            }
          }
          else {
            cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, gx, gy, gz);
          }
        }
        if (phi_solid != nullptr && cid >= 0 && phi_solid[cid] <= 0.0f) {
          continue;
        }
        const float w = wx[di] * wy[dj] * wz[dk];
        const float v0 = (cid >= 0) ? f0[cid] : 0.0f;
        const float v1 = (cid >= 0) ? f1[cid] : 0.0f;
        const float v2 = (cid >= 0) ? f2[cid] : 0.0f;
        const float v3 = (cid >= 0) ? f3[cid] : 0.0f;
        mn0 = fminf(mn0, v0);
        mx0 = fmaxf(mx0, v0);
        mn1 = fminf(mn1, v1);
        mx1 = fmaxf(mx1, v1);
        mn2 = fminf(mn2, v2);
        mx2 = fmaxf(mx2, v2);
        mn3 = fminf(mn3, v3);
        mx3 = fmaxf(mx3, v3);
        sum0 += w * v0;
        sum1 += w * v1;
        sum2 += w * v2;
        sum3 += w * v3;
        w_sum += w;
      }
    }
  }
  const float inv_w = (w_sum > 1.0e-5f) ? (1.0f / w_sum) : 0.0f;
  out_val[0] = sum0 * inv_w;
  out_val[1] = sum1 * inv_w;
  out_val[2] = sum2 * inv_w;
  out_val[3] = sum3 * inv_w;
  const bool valid_mm = (mn0 <= mx0);
  out_min[0] = valid_mm ? mn0 : 0.0f;
  out_max[0] = valid_mm ? mx0 : 0.0f;
  out_min[1] = valid_mm ? mn1 : 0.0f;
  out_max[1] = valid_mm ? mx1 : 0.0f;
  out_min[2] = valid_mm ? mn2 : 0.0f;
  out_max[2] = valid_mm ? mx2 : 0.0f;
  out_min[3] = valid_mm ? mn3 : 0.0f;
  out_max[3] = valid_mm ? mx3 : 0.0f;
}

__device__ __forceinline__ float d_sample_face_scalar(const DevicePyroTopo &topo,
                                                      const float *face_arr,
                                                      const float *open_arr,
                                                      const float *phi_solid,
                                                      const int axis,
                                                      const float3 idx_pos,
                                                      float &r_min,
                                                      float &r_max,
                                                      const int3 ref_tc = make_int3(0, 0, 0),
                                                      const int *s_nbr27 = nullptr)
{
  const float px = idx_pos.x - ((axis == 0) ? 0.0f : 0.5f);
  const float py = idx_pos.y - ((axis == 1) ? 0.0f : 0.5f);
  const float pz = idx_pos.z - ((axis == 2) ? 0.0f : 0.5f);
  const int i0 = int(floorf(px));
  const int j0 = int(floorf(py));
  const int k0 = int(floorf(pz));
  const float tx = px - float(i0);
  const float ty = py - float(j0);
  const float tz = pz - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};
  const int ddx = (axis == 0) ? -1 : 0;
  const int ddy = (axis == 1) ? -1 : 0;
  const int ddz = (axis == 2) ? -1 : 0;

  float sum = 0.0f;
  float w_sum = 0.0f;
  float vmin = FLT_MAX;
  float vmax = -FLT_MAX;

  const int base_cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, i0, j0, k0);
  if (base_cid >= 0) {
    const int base_tid = base_cid >> 9;
    const int base_loc = base_cid & 511;
    const int lx = base_loc & 7;
    const int ly = (base_loc >> 3) & 7;
    const int lz = (base_loc >> 6) & 7;
    const bool same_tile = (lx < 7) && (ly < 7) && (lz < 7);
#pragma unroll
    for (int dk = 0; dk <= 1; ++dk) {
#pragma unroll
      for (int dj = 0; dj <= 1; ++dj) {
#pragma unroll
        for (int di = 0; di <= 1; ++di) {
          int cid;
          if (same_tile) {
            cid = base_cid + (dk << 6) + (dj << 3) + di;
          }
          else if (di == 0 && dj == 0 && dk == 0) {
            cid = base_cid;
          }
          else {
            const int nx = lx + di, ny = ly + dj, nz = lz + dk;
            const int dtx = nx >> 3, dty = ny >> 3, dtz = nz >> 3;
            const int ntid = (dtx | dty | dtz) ?
                                 d_read_nbr27_tile(
                                     topo, base_tid, s_nbr27, d_nbr27_idx(dtx, dty, dtz)) :
                                 base_tid;
            cid = (ntid >= 0) ? ((ntid << 9) | ((nz & 7) << 6) | ((ny & 7) << 3) | (nx & 7)) : -1;
          }
          if (cid >= 0 && open_arr != nullptr && phi_solid != nullptr && open_arr[cid] <= 0.0f) {
            const int fx = i0 + di;
            const int fy = j0 + dj;
            const int fz = k0 + dk;
            const int nx = lx + di + ddx, ny = ly + dj + ddy, nz = lz + dk + ddz;
            int nid = -1;
            if ((nx | ny | nz) >= 0 && nx < 8 && ny < 8 && nz < 8) {
              nid = (base_tid << 9) | (nz << 6) | (ny << 3) | nx;
            }
            else {
              const int dtx = nx >> 3, dty = ny >> 3, dtz = nz >> 3;
              const int ntid = d_read_nbr27_tile(
                  topo, base_tid, s_nbr27, d_nbr27_idx(dtx, dty, dtz));
              if (ntid >= 0) {
                nid = (ntid << 9) | ((nz & 7) << 6) | ((ny & 7) << 3) | (nx & 7);
              }
            }
            const bool cs = d_cell_in_domain(topo, fx, fy, fz) && (phi_solid[cid] <= 0.0f);
            const bool ns = (nid >= 0) &&
                            d_cell_in_domain(topo, fx + ddx, fy + ddy, fz + ddz) &&
                            (phi_solid[nid] <= 0.0f);
            if (cs && ns) {
              continue;
            }
          }
          const float v = (cid >= 0) ? face_arr[cid] : 0.0f;
          const float w = wx[di] * wy[dj] * wz[dk];
          vmin = fminf(vmin, v);
          vmax = fmaxf(vmax, v);
          sum += w * v;
          w_sum += w;
        }
      }
    }
  }
  else {
#pragma unroll
    for (int dk = 0; dk <= 1; ++dk) {
#pragma unroll
      for (int dj = 0; dj <= 1; ++dj) {
#pragma unroll
        for (int di = 0; di <= 1; ++di) {
          const int fx = i0 + di;
          const int fy = j0 + dj;
          const int fz = k0 + dk;
          const int cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, fx, fy, fz);
          if (cid >= 0 && open_arr != nullptr && phi_solid != nullptr && open_arr[cid] <= 0.0f) {
            const int nid = d_find_voxel_fast(topo, ref_tc, s_nbr27, fx + ddx, fy + ddy, fz + ddz);
            const bool cs = d_cell_in_domain(topo, fx, fy, fz) && (phi_solid[cid] <= 0.0f);
            const bool ns = (nid >= 0) &&
                            d_cell_in_domain(topo, fx + ddx, fy + ddy, fz + ddz) &&
                            (phi_solid[nid] <= 0.0f);
            if (cs && ns) {
              continue;
            }
          }
          const float v = (cid >= 0) ? face_arr[cid] : 0.0f;
          const float w = wx[di] * wy[dj] * wz[dk];
          vmin = fminf(vmin, v);
          vmax = fmaxf(vmax, v);
          sum += w * v;
          w_sum += w;
        }
      }
    }
  }
  r_min = (vmin <= vmax) ? vmin : 0.0f;
  r_max = (vmin <= vmax) ? vmax : 0.0f;
  return (w_sum > 1.0e-5f) ? (sum / w_sum) : 0.0f;
}

__device__ __forceinline__ float3 d_sample_mac_vel(const DevicePyroTopo &topo,
                                                   const DevicePyroFields &f,
                                                   const float3 idx_pos,
                                                   const int3 ref_tc = make_int3(0, 0, 0),
                                                   const int *s_nbr27 = nullptr)
{
  float mn, mx;
  const float ux = d_sample_face_scalar(
      topo, f.vel_x, f.open_x, f.phi_solid, 0, idx_pos, mn, mx, ref_tc, s_nbr27);
  const float vy = d_sample_face_scalar(
      topo, f.vel_y, f.open_y, f.phi_solid, 1, idx_pos, mn, mx, ref_tc, s_nbr27);
  const float wz = d_sample_face_scalar(
      topo, f.vel_z, f.open_z, f.phi_solid, 2, idx_pos, mn, mx, ref_tc, s_nbr27);
  return make_float3(ux, vy, wz);
}

__device__ __forceinline__ float3 d_clamp_backtrace_idx(const DevicePyroTopo &topo,
                                                        const float *phi_solid,
                                                        float3 idx_pos,
                                                        const int3 ref_tc = make_int3(0, 0, 0),
                                                        const int *s_nbr27 = nullptr)
{
  if (topo.clip_to_domain) {
    if (topo.closed_mask & 1) {
      idx_pos.x = fmaxf(idx_pos.x, float(topo.dom_min_cell.x) + 0.5f);
    }
    if (topo.closed_mask & 2) {
      idx_pos.x = fminf(idx_pos.x, float(topo.dom_max_cell.x) - 0.5f);
    }
    if (topo.closed_mask & 4) {
      idx_pos.y = fmaxf(idx_pos.y, float(topo.dom_min_cell.y) + 0.5f);
    }
    if (topo.closed_mask & 8) {
      idx_pos.y = fminf(idx_pos.y, float(topo.dom_max_cell.y) - 0.5f);
    }
    if (topo.closed_mask & 16) {
      idx_pos.z = fmaxf(idx_pos.z, float(topo.dom_min_cell.z) + 0.5f);
    }
    if (topo.closed_mask & 32) {
      idx_pos.z = fminf(idx_pos.z, float(topo.dom_max_cell.z) - 0.5f);
    }
  }
  if (topo.ground_collision) {
    const float gh_idx = (topo.ground_height -
                          ((topo.ground_axis == 1) ? topo.origin.y :
                           ((topo.ground_axis == 0) ? topo.origin.x : topo.origin.z))) *
                             topo.inv_dx +
                         0.25f;
    if (topo.ground_axis == 1) {
      idx_pos.y = fmaxf(idx_pos.y, gh_idx);
    }
    else if (topo.ground_axis == 0) {
      idx_pos.x = fmaxf(idx_pos.x, gh_idx);
    }
    else {
      idx_pos.z = fmaxf(idx_pos.z, gh_idx);
    }
  }
  if (phi_solid != nullptr) {
    const float fallback_phi = topo.dx;
    auto sample_phi_node = [&](const int ix, const int iy, const int iz, bool &valid) -> float {
      const int cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, ix, iy, iz);
      if (cid >= 0) {
        valid = true;
        return phi_solid[cid];
      }
      return fallback_phi;
    };
    for (int it = 0; it < 2; ++it) {
      const float sx = idx_pos.x - 0.5f;
      const float sy = idx_pos.y - 0.5f;
      const float sz = idx_pos.z - 0.5f;
      const int x0 = int(floorf(sx));
      const int y0 = int(floorf(sy));
      const int z0 = int(floorf(sz));
      const float fx = sx - float(x0);
      const float fy = sy - float(y0);
      const float fz = sz - float(z0);

      bool any_valid = false;
      float p000, p100, p010, p110, p001, p101, p011, p111;
      const int base_cid = d_find_voxel_fast(topo, ref_tc, s_nbr27, x0, y0, z0);
      if (base_cid >= 0 && (x0 & 7) < 7 && (y0 & 7) < 7 && (z0 & 7) < 7) {
        any_valid = true;
        p000 = phi_solid[base_cid];
        p100 = phi_solid[base_cid + 1];
        p010 = phi_solid[base_cid + 8];
        p110 = phi_solid[base_cid + 9];
        p001 = phi_solid[base_cid + 64];
        p101 = phi_solid[base_cid + 65];
        p011 = phi_solid[base_cid + 72];
        p111 = phi_solid[base_cid + 73];
        const float min_phi = fminf(fminf(fminf(p000, p100), fminf(p010, p110)),
                                    fminf(fminf(p001, p101), fminf(p011, p111)));
        if (min_phi > 1.0e-4f * topo.dx) {
          break;
        }
      }
      else {
        p000 = sample_phi_node(x0, y0, z0, any_valid);
        p100 = sample_phi_node(x0 + 1, y0, z0, any_valid);
        p010 = sample_phi_node(x0, y0 + 1, z0, any_valid);
        p110 = sample_phi_node(x0 + 1, y0 + 1, z0, any_valid);
        p001 = sample_phi_node(x0, y0, z0 + 1, any_valid);
        p101 = sample_phi_node(x0 + 1, y0, z0 + 1, any_valid);
        p011 = sample_phi_node(x0, y0 + 1, z0 + 1, any_valid);
        p111 = sample_phi_node(x0 + 1, y0 + 1, z0 + 1, any_valid);
      }
      if (!any_valid) {
        break;
      }

      const float p00 = p000 + fx * (p100 - p000);
      const float p10 = p010 + fx * (p110 - p010);
      const float p01 = p001 + fx * (p101 - p001);
      const float p11 = p011 + fx * (p111 - p011);
      const float p0 = p00 + fy * (p10 - p00);
      const float p1 = p01 + fy * (p11 - p01);
      const float phi = p0 + fz * (p1 - p0);
      if (phi > 1.0e-4f * topo.dx) {
        break;
      }

      const float gpx = ((p100 - p000) * (1.0f - fy) + (p110 - p010) * fy) * (1.0f - fz) +
                        ((p101 - p001) * (1.0f - fy) + (p111 - p011) * fy) * fz;
      const float gpy = ((p010 - p000) * (1.0f - fx) + (p110 - p100) * fx) * (1.0f - fz) +
                        ((p011 - p001) * (1.0f - fx) + (p111 - p101) * fx) * fz;
      const float gpz = (p01 - p00) * (1.0f - fy) + (p11 - p10) * fy;
      const float glen = sqrtf(gpx * gpx + gpy * gpy + gpz * gpz);
      if (glen < 1.0e-6f * topo.dx) {
        break;
      }
      const float step_vox = fminf(fmaxf((0.02f * topo.dx - phi) / glen, 0.0f), 1.5f);
      const float scale = step_vox / glen;
      idx_pos.x += gpx * scale;
      idx_pos.y += gpy * scale;
      idx_pos.z += gpz * scale;
    }
    if (topo.clip_to_domain) {
      if (topo.closed_mask & 1) {
        idx_pos.x = fmaxf(idx_pos.x, float(topo.dom_min_cell.x) + 0.5f);
      }
      if (topo.closed_mask & 2) {
        idx_pos.x = fminf(idx_pos.x, float(topo.dom_max_cell.x) - 0.5f);
      }
      if (topo.closed_mask & 4) {
        idx_pos.y = fmaxf(idx_pos.y, float(topo.dom_min_cell.y) + 0.5f);
      }
      if (topo.closed_mask & 8) {
        idx_pos.y = fminf(idx_pos.y, float(topo.dom_max_cell.y) - 0.5f);
      }
      if (topo.closed_mask & 16) {
        idx_pos.z = fmaxf(idx_pos.z, float(topo.dom_min_cell.z) + 0.5f);
      }
      if (topo.closed_mask & 32) {
        idx_pos.z = fminf(idx_pos.z, float(topo.dom_max_cell.z) - 0.5f);
      }
    }
    if (topo.ground_collision) {
      const float gh_idx = (topo.ground_height -
                            ((topo.ground_axis == 1) ? topo.origin.y :
                             ((topo.ground_axis == 0) ? topo.origin.x : topo.origin.z))) *
                               topo.inv_dx +
                           0.25f;
      if (topo.ground_axis == 1) {
        idx_pos.y = fmaxf(idx_pos.y, gh_idx);
      }
      else if (topo.ground_axis == 0) {
        idx_pos.x = fmaxf(idx_pos.x, gh_idx);
      }
      else {
        idx_pos.z = fmaxf(idx_pos.z, gh_idx);
      }
    }
  }
  return idx_pos;
}

/* -------------------------------------------------------------------- */
/* Tile Remap, Activity Scan, BVH Collider, Sources                     */
/* -------------------------------------------------------------------- */

__global__ void k_pyro_remap_copy(const int num_new_tiles,
                                  const int32_t *new_to_old_tile,
                                  const DevicePyroFields old_f,
                                  DevicePyroFields new_f)
{
  const int tid = blockIdx.x;
  if (tid >= num_new_tiles) {
    return;
  }
  const int old_tid = new_to_old_tile[tid];
  const int64_t new_base = int64_t(tid) << 9;
  const int64_t old_base = (old_tid >= 0) ? (int64_t(old_tid) << 9) : 0LL;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t dst = new_base + loc;
    if (old_tid >= 0) {
      const int64_t src = old_base + loc;
      new_f.density[dst] = old_f.density[src];
      new_f.temperature[dst] = old_f.temperature[src];
      new_f.fuel[dst] = old_f.fuel[src];
      new_f.flame[dst] = old_f.flame[src];
      new_f.divergence[dst] = old_f.divergence[src];
      new_f.pressure[dst] = old_f.pressure[src];
      new_f.vel_x[dst] = old_f.vel_x[src];
      new_f.vel_y[dst] = old_f.vel_y[src];
      new_f.vel_z[dst] = old_f.vel_z[src];
      new_f.phi_solid[dst] = old_f.phi_solid[src];
      new_f.open_x[dst] = old_f.open_x[src];
      new_f.open_y[dst] = old_f.open_y[src];
      new_f.open_z[dst] = old_f.open_z[src];
      new_f.svel_x[dst] = old_f.svel_x[src];
      new_f.svel_y[dst] = old_f.svel_y[src];
      new_f.svel_z[dst] = old_f.svel_z[src];
    }
    else {
      new_f.density[dst] = 0.0f;
      new_f.temperature[dst] = 0.0f;
      new_f.fuel[dst] = 0.0f;
      new_f.flame[dst] = 0.0f;
      new_f.divergence[dst] = 0.0f;
      new_f.pressure[dst] = 0.0f;
      new_f.vel_x[dst] = 0.0f;
      new_f.vel_y[dst] = 0.0f;
      new_f.vel_z[dst] = 0.0f;
      new_f.phi_solid[dst] = 1.0e6f;
      new_f.open_x[dst] = 1.0f;
      new_f.open_y[dst] = 1.0f;
      new_f.open_z[dst] = 1.0f;
      new_f.svel_x[dst] = 0.0f;
      new_f.svel_y[dst] = 0.0f;
      new_f.svel_z[dst] = 0.0f;
    }
  }
}

__global__ void k_pyro_scan_activity(const DevicePyroTopo topo,
                                     const DevicePyroFields f,
                                     const float d_eps,
                                     const float t_eps,
                                     const float fu_eps,
                                     const float fl_eps,
                                     const float v_eps,
                                     uint8_t *out_active)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ unsigned int s_any;
  if (threadIdx.x == 0) {
    s_any = 0u;
  }
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  unsigned int local_hit = 0u;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t cid = base + loc;
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const bool in_dom = d_cell_in_domain(topo, gx, gy, gz);
    const float spd = fmaxf(fabsf(f.vel_x[cid]), fmaxf(fabsf(f.vel_y[cid]), fabsf(f.vel_z[cid])));
    const float v_keep_eps = v_eps;
    const float v_dilate_eps = fmaxf(v_eps, 5.0e-2f);
    if (in_dom) {
      const bool scalar_hit = fabsf(f.density[cid]) > d_eps || fabsf(f.temperature[cid]) > t_eps ||
                              fabsf(f.fuel[cid]) > fu_eps || fabsf(f.flame[cid]) > fl_eps ||
                              fabsf(f.divergence[cid]) > 1.0e-4f;
      if (scalar_hit || spd > v_dilate_eps) {
        local_hit |= 3u;
      }
      else if (spd > v_keep_eps) {
        local_hit |= 1u;
      }
    }
    else if (spd > v_keep_eps) {
      /* Preserve outflow boundary face velocity adjacent to active domain edge. */
      if (topo.clip_to_domain &&
          ((gx == topo.dom_max_cell.x && gy >= topo.dom_min_cell.y && gy < topo.dom_max_cell.y &&
            gz >= topo.dom_min_cell.z && gz < topo.dom_max_cell.z) ||
           (gy == topo.dom_max_cell.y && gx >= topo.dom_min_cell.x && gx < topo.dom_max_cell.x &&
            gz >= topo.dom_min_cell.z && gz < topo.dom_max_cell.z) ||
           (gz == topo.dom_max_cell.z && gx >= topo.dom_min_cell.x && gx < topo.dom_max_cell.x &&
            gy >= topo.dom_min_cell.y && gy < topo.dom_max_cell.y)))
      {
        local_hit |= 1u;
      }
    }
  }
  if (local_hit != 0u) {
    atomicOr(&s_any, local_hit);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    out_active[tid] = uint8_t(s_any & 3u);
  }
}

struct DevicePyroTileDom {
  int dom_tx0 = 0;
  int dom_ty0 = 0;
  int dom_tz0 = 0;
  int x_hi = 0;
  int y_hi = 0;
  int z_hi = 0;
  bool clip_to_domain = true;
};

__device__ __forceinline__ bool d_in_dom_tiles(const DevicePyroTileDom &dom,
                                               const int tx,
                                               const int ty,
                                               const int tz)
{
  if (!dom.clip_to_domain) {
    return true;
  }
  return tx >= dom.dom_tx0 && tx <= dom.x_hi && ty >= dom.dom_ty0 && ty <= dom.y_hi &&
         tz >= dom.dom_tz0 && tz <= dom.z_hi;
}

__global__ void k_pyro_topo_check_seeds(const DevicePyroTopo topo,
                                        const DevicePyroTileDom dom,
                                        const int3 *d_seeds,
                                        const int num_seeds,
                                        const int dil,
                                        uint8_t *d_tile_keep,
                                        int *d_dirty)
{
  const int dil_side = 2 * dil + 1;
  const int dil_vol = dil_side * dil_side * dil_side;
  const int total = num_seeds * dil_vol;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int s = idx / dil_vol;
  const int rem = idx - s * dil_vol;
  const int dx = (rem % dil_side) - dil;
  const int dy = ((rem / dil_side) % dil_side) - dil;
  const int dz = (rem / (dil_side * dil_side)) - dil;
  const int3 sc = d_seeds[s];
  const int nx = sc.x + dx;
  const int ny = sc.y + dy;
  const int nz = sc.z + dz;
  if (!d_in_dom_tiles(dom, nx, ny, nz)) {
    return;
  }
  const int tid = d_find_tile(topo, nx, ny, nz);
  if (tid < 0) {
    *d_dirty = 1;
  }
  else {
    d_tile_keep[tid] = 1u;
  }
}

__global__ void k_pyro_topo_check_existing(const DevicePyroTopo topo,
                                           const DevicePyroTileDom dom,
                                           const bool scan_existing,
                                           const int dil,
                                           const uint8_t *d_tile_active,
                                           uint8_t *d_tile_keep,
                                           int *d_dirty)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  if (!scan_existing) {
    d_tile_keep[tid] = 1u;
    return;
  }
  const uint8_t act = d_tile_active[tid];
  if ((act & 1u) == 0u) {
    return;
  }
  if (dil <= 0 || (act & 2u) == 0u) {
    d_tile_keep[tid] = 1u;
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  if (dil == 1) {
    const int32_t *nbrs = &topo.tile_nbr27[tid * PYRO_DEV_NBR27];
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (d_in_dom_tiles(dom, tc.x + dx, tc.y + dy, tc.z + dz)) {
            const int nb = nbrs[d_nbr27_idx(dx, dy, dz)];
            if (nb < 0) {
              *d_dirty = 1;
            }
            else {
              d_tile_keep[nb] = 1u;
            }
          }
        }
      }
    }
  }
  else {
    for (int dz = -dil; dz <= dil; ++dz) {
      for (int dy = -dil; dy <= dil; ++dy) {
        for (int dx = -dil; dx <= dil; ++dx) {
          if (d_in_dom_tiles(dom, tc.x + dx, tc.y + dy, tc.z + dz)) {
            const int nb = d_find_tile(topo, tc.x + dx, tc.y + dy, tc.z + dz);
            if (nb < 0) {
              *d_dirty = 1;
            }
            else {
              d_tile_keep[nb] = 1u;
            }
          }
        }
      }
    }
  }
}

__global__ void k_pyro_topo_check_prune(const int num_tiles,
                                        const uint8_t *d_tile_keep,
                                        int *d_dirty)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < num_tiles && d_tile_keep[tid] == 0u) {
    *d_dirty = 1;
  }
}

__device__ __forceinline__ void d_insert_unique_tile_key(const uint64_t key,
                                                         const uint32_t cand_mask,
                                                         uint64_t *d_cand_keys,
                                                         const int out_cap,
                                                         uint64_t *d_unsorted_keys,
                                                         int *d_new_nt)
{
  uint32_t slot = uint32_t(d_hash_u64(key)) & cand_mask;
  for (uint32_t p = 0; p <= cand_mask; ++p) {
    unsigned long long *ptr = reinterpret_cast<unsigned long long *>(&d_cand_keys[slot]);
    const unsigned long long prev = atomicCAS(ptr, 0ULL, (unsigned long long)(key));
    if (prev == 0ULL) {
      const int idx = atomicAdd(d_new_nt, 1);
      if (idx < out_cap) {
        d_unsorted_keys[idx] = key;
      }
      return;
    }
    if (prev == (unsigned long long)(key)) {
      return;
    }
    slot = (slot + 1u) & cand_mask;
  }
}

__global__ void k_pyro_gpu_collect_existing(const DevicePyroTopo old_topo,
                                            const DevicePyroTileDom dom,
                                            const bool scan_existing,
                                            const int old_dil,
                                            const uint8_t *d_tile_active,
                                            const uint32_t cand_mask,
                                            uint64_t *d_cand_keys,
                                            const int out_cap,
                                            uint64_t *d_unsorted_keys,
                                            int *d_new_nt)
{
  const int dil_side = 2 * old_dil + 1;
  const int dil_vol = dil_side * dil_side * dil_side;
  const int total = old_topo.num_tiles * dil_vol;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int tid = idx / dil_vol;
  const uint8_t act = scan_existing ? d_tile_active[tid] : 1u;
  if ((act & 1u) == 0u) {
    return;
  }
  const int rem = idx - tid * dil_vol;
  const int dx = (rem % dil_side) - old_dil;
  const int dy = ((rem / dil_side) % dil_side) - old_dil;
  const int dz = (rem / (dil_side * dil_side)) - old_dil;
  if ((dx != 0 || dy != 0 || dz != 0) && (act & 2u) == 0u) {
    return;
  }
  const int3 tc = old_topo.tile_coords[tid];
  const int nx = tc.x + dx;
  const int ny = tc.y + dy;
  const int nz = tc.z + dz;
  if (!d_in_dom_tiles(dom, nx, ny, nz)) {
    return;
  }
  d_insert_unique_tile_key(
      d_pack_tile_key(nx, ny, nz), cand_mask, d_cand_keys, out_cap, d_unsorted_keys, d_new_nt);
}

__global__ void k_pyro_gpu_collect_seeds(const DevicePyroTileDom dom,
                                         const int3 *d_seeds,
                                         const int num_seeds,
                                         const int seed_dil,
                                         const uint32_t cand_mask,
                                         uint64_t *d_cand_keys,
                                         const int out_cap,
                                         uint64_t *d_unsorted_keys,
                                         int *d_new_nt)
{
  const int dil_side = 2 * seed_dil + 1;
  const int dil_vol = dil_side * dil_side * dil_side;
  const int total = num_seeds * dil_vol;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int s = idx / dil_vol;
  const int rem = idx - s * dil_vol;
  const int dx = (rem % dil_side) - seed_dil;
  const int dy = ((rem / dil_side) % dil_side) - seed_dil;
  const int dz = (rem / (dil_side * dil_side)) - seed_dil;
  const int3 sc = d_seeds[s];
  const int nx = sc.x + dx;
  const int ny = sc.y + dy;
  const int nz = sc.z + dz;
  if (!d_in_dom_tiles(dom, nx, ny, nz)) {
    return;
  }
  d_insert_unique_tile_key(
      d_pack_tile_key(nx, ny, nz), cand_mask, d_cand_keys, out_cap, d_unsorted_keys, d_new_nt);
}

__global__ void k_pyro_gpu_build_hash_coords_remap(const int new_nt,
                                                   const uint64_t *d_sorted_keys,
                                                   const DevicePyroTopo old_topo,
                                                   const bool has_old_state,
                                                   const uint32_t new_hash_mask,
                                                   uint64_t *d_new_hash_keys,
                                                   int32_t *d_new_hash_vals,
                                                   int3 *d_new_coords,
                                                   int32_t *d_new_to_old)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= new_nt) {
    return;
  }
  const uint64_t k = d_sorted_keys[t];
  const int3 tc = d_unpack_tile_key(k);
  d_new_coords[t] = tc;
  d_new_to_old[t] = has_old_state ? d_find_tile(old_topo, tc.x, tc.y, tc.z) : -1;

  uint32_t slot = uint32_t(d_hash_u64(k)) & new_hash_mask;
  for (uint32_t p = 0; p <= new_hash_mask; ++p) {
    unsigned long long *ptr = reinterpret_cast<unsigned long long *>(&d_new_hash_keys[slot]);
    const unsigned long long prev = atomicCAS(ptr, 0ULL, (unsigned long long)(k));
    if (prev == 0ULL) {
      d_new_hash_vals[slot] = int32_t(t);
      return;
    }
    slot = (slot + 1u) & new_hash_mask;
  }
}

__global__ void k_pyro_gpu_build_nbr27(const int new_nt,
                                       const DevicePyroTopo new_topo,
                                       int32_t *d_new_nbr27)
{
  const int tid = blockIdx.x;
  const int lane = threadIdx.x;
  if (tid >= new_nt || lane >= PYRO_DEV_NBR27) {
    return;
  }
  const int dx = (lane % 3) - 1;
  const int dy = ((lane / 3) % 3) - 1;
  const int dz = (lane / 9) - 1;
  if (dx == 0 && dy == 0 && dz == 0) {
    d_new_nbr27[tid * PYRO_DEV_NBR27 + lane] = tid;
  }
  else {
    const int3 tc = new_topo.tile_coords[tid];
    d_new_nbr27[tid * PYRO_DEV_NBR27 + lane] =
        d_find_tile(new_topo, tc.x + dx, tc.y + dy, tc.z + dz);
  }
}

__global__ void k_pyro_scatter_host_tiles(const DevicePyroTopo topo,
                                          const int host_nt,
                                          const int3 *d_host_coords,
                                          const float *h_d,
                                          const float *h_t,
                                          const float *h_fu,
                                          const float *h_fl,
                                          const float *h_div,
                                          const float *h_pr,
                                          const float *h_vx,
                                          const float *h_vy,
                                          const float *h_vz,
                                          DevicePyroFields f)
{
  const int ht = blockIdx.x;
  if (ht >= host_nt) {
    return;
  }
  const int3 tc = d_host_coords[ht];
  const int dst_tid = d_find_tile(topo, tc.x, tc.y, tc.z);
  if (dst_tid < 0) {
    return;
  }
  const int64_t src_base = int64_t(ht) << 9;
  const int64_t dst_base = int64_t(dst_tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t s = src_base + loc;
    const int64_t d = dst_base + loc;
    if (h_d) f.density[d] = h_d[s];
    if (h_t) f.temperature[d] = h_t[s];
    if (h_fu) f.fuel[d] = h_fu[s];
    if (h_fl) f.flame[d] = h_fl[s];
    if (h_div) f.divergence[d] = h_div[s];
    if (h_pr) f.pressure[d] = h_pr[s];
    if (h_vx) f.vel_x[d] = h_vx[s];
    if (h_vy) f.vel_y[d] = h_vy[s];
    if (h_vz) f.vel_z[d] = h_vz[s];
  }
}

/* Closest point on triangle and ray parity signed distance on GPU BVH. */
__device__ __forceinline__ float3 d_closest_pt_tri(const float3 p,
                                                   const float3 a,
                                                   const float3 b,
                                                   const float3 c,
                                                   float3 &r_bary)
{
  const float3 ab = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
  const float3 ac = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
  const float3 ap = make_float3(p.x - a.x, p.y - a.y, p.z - a.z);

  const float d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
  const float d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = make_float3(1.0f, 0.0f, 0.0f);
    return a;
  }

  const float3 bp = make_float3(p.x - b.x, p.y - b.y, p.z - b.z);
  const float d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z;
  const float d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
  if (d3 >= 0.0f && d4 <= d3) {
    r_bary = make_float3(0.0f, 1.0f, 0.0f);
    return b;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / fmaxf(d1 - d3, 1.0e-12f);
    r_bary = make_float3(1.0f - v, v, 0.0f);
    return make_float3(a.x + v * ab.x, a.y + v * ab.y, a.z + v * ab.z);
  }

  const float3 cp = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
  const float d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
  const float d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
  if (d6 >= 0.0f && d5 <= d6) {
    r_bary = make_float3(0.0f, 0.0f, 1.0f);
    return c;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / fmaxf(d2 - d6, 1.0e-12f);
    r_bary = make_float3(1.0f - w, 0.0f, w);
    return make_float3(a.x + w * ac.x, a.y + w * ac.y, a.z + w * ac.z);
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1.0e-12f);
    r_bary = make_float3(0.0f, 1.0f - w, w);
    return make_float3(b.x + w * (c.x - b.x), b.y + w * (c.y - b.y), b.z + w * (c.z - b.z));
  }

  const float denom = 1.0f / fmaxf(va + vb + vc, 1.0e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = make_float3(1.0f - v - w, v, w);
  return make_float3(
      a.x + ab.x * v + ac.x * w, a.y + ab.y * v + ac.y * w, a.z + ab.z * v + ac.z * w);
}

__device__ __forceinline__ float d_aabb_dist_sq(const float3 p, const float4 bmin, const float4 bmax)
{
  const float dx = fmaxf(0.0f, fmaxf(bmin.x - p.x, p.x - bmax.x));
  const float dy = fmaxf(0.0f, fmaxf(bmin.y - p.y, p.y - bmax.y));
  const float dz = fmaxf(0.0f, fmaxf(bmin.z - p.z, p.z - bmax.z));
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ bool d_ray_hit_aabb_dir(
    const float3 orig, const float3 inv_dir, const float4 bmin, const float4 bmax)
{
  const float tx1 = (bmin.x - orig.x) * inv_dir.x;
  const float tx2 = (bmax.x - orig.x) * inv_dir.x;
  float tmin = fminf(tx1, tx2);
  float tmax = fmaxf(tx1, tx2);

  const float ty1 = (bmin.y - orig.y) * inv_dir.y;
  const float ty2 = (bmax.y - orig.y) * inv_dir.y;
  tmin = fmaxf(tmin, fminf(ty1, ty2));
  tmax = fminf(tmax, fmaxf(ty1, ty2));

  const float tz1 = (bmin.z - orig.z) * inv_dir.z;
  const float tz2 = (bmax.z - orig.z) * inv_dir.z;
  tmin = fmaxf(tmin, fminf(tz1, tz2));
  tmax = fminf(tmax, fmaxf(tz1, tz2));

  return tmax >= fmaxf(tmin, 0.0f);
}

__device__ __forceinline__ bool d_ray_tri_hit(
    const float3 orig, const float3 dir, const float3 a, const float3 b, const float3 c)
{
  const float3 e1 = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
  const float3 e2 = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
  const float3 pvec = make_float3(
      dir.y * e2.z - dir.z * e2.y, dir.z * e2.x - dir.x * e2.z, dir.x * e2.y - dir.y * e2.x);
  const float det = e1.x * pvec.x + e1.y * pvec.y + e1.z * pvec.z;
  if (fabsf(det) < 1.0e-10f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  const float3 tvec = make_float3(orig.x - a.x, orig.y - a.y, orig.z - a.z);
  const float u = (tvec.x * pvec.x + tvec.y * pvec.y + tvec.z * pvec.z) * inv_det;
  if (u < 0.0f || u > 1.0f) {
    return false;
  }
  const float3 qvec = make_float3(tvec.y * e1.z - tvec.z * e1.y,
                                  tvec.z * e1.x - tvec.x * e1.z,
                                  tvec.x * e1.y - tvec.y * e1.x);
  const float v = (dir.x * qvec.x + dir.y * qvec.y + dir.z * qvec.z) * inv_det;
  if (v < 0.0f || (u + v) > 1.0f) {
    return false;
  }
  const float t = (e2.x * qvec.x + e2.y * qvec.y + e2.z * qvec.z) * inv_det;
  return t > 0.0f;
}

__device__ __forceinline__ int d_ray_parity_bvh(const DevicePyroBvhData &bvh,
                                                const float3 orig,
                                                const float3 dir)
{
  const float3 inv_dir = make_float3(fabsf(dir.x) > 1.0e-9f ? 1.0f / dir.x : 1.0e9f,
                                     fabsf(dir.y) > 1.0e-9f ? 1.0f / dir.y : 1.0e9f,
                                     fabsf(dir.z) > 1.0e-9f ? 1.0f / dir.z : 1.0e9f);
  int stack[64];
  int sp = 0;
  stack[sp++] = 0;
  int hits = 0;

  while (sp > 0) {
    const int node = stack[--sp];
    const float4 bmin = __ldg(&bvh.node_bmin[node]);
    const float4 bmax = __ldg(&bvh.node_bmax[node]);
    if (!d_ray_hit_aabb_dir(orig, inv_dir, bmin, bmax)) {
      continue;
    }
    const int2 lnk = __ldg(&bvh.node_links[node]);
    if (lnk.x < 0) {
      const int start = -lnk.x - 1;
      const int count = lnk.y;
      for (int i = 0; i < count; ++i) {
        const float4 v0 = __ldg(&bvh.tri_v0[start + i]);
        const float4 v1 = __ldg(&bvh.tri_v1[start + i]);
        const float4 v2 = __ldg(&bvh.tri_v2[start + i]);
        if (d_ray_tri_hit(orig,
                          dir,
                          make_float3(v0.x, v0.y, v0.z),
                          make_float3(v1.x, v1.y, v1.z),
                          make_float3(v2.x, v2.y, v2.z)))
        {
          hits++;
        }
      }
    }
    else {
      if (sp < 62) {
        stack[sp++] = lnk.x;
        stack[sp++] = lnk.y;
      }
    }
  }
  return hits & 1;
}

__device__ __forceinline__ float d_bvh_signed_dist_and_vel(const DevicePyroBvhData &bvh,
                                                           const float3 p,
                                                           float3 &r_vel)
{
  r_vel = make_float3(0.0f, 0.0f, 0.0f);
  if (bvh.num_nodes <= 0 || bvh.num_tris <= 0) {
    return 1.0e6f;
  }
  const float4 root_min = __ldg(&bvh.node_bmin[0]);
  const float4 root_max = __ldg(&bvh.node_bmax[0]);
  const float pad = bvh.solid_offset + 0.5f;
  if (p.x < root_min.x - pad || p.x > root_max.x + pad || p.y < root_min.y - pad ||
      p.y > root_max.y + pad || p.z < root_min.z - pad || p.z > root_max.z + pad)
  {
    const float d = sqrtf(d_aabb_dist_sq(p, root_min, root_max));
    return d - bvh.solid_offset;
  }

  float best_dist_sq = FLT_MAX;
  int best_tri = -1;
  float3 best_bary = make_float3(1.0f, 0.0f, 0.0f);

  int stack[64];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const int node = stack[--sp];
    const int2 lnk = __ldg(&bvh.node_links[node]);
    if (lnk.x < 0) {
      const int start = -lnk.x - 1;
      const int count = lnk.y;
      for (int i = 0; i < count; ++i) {
        const float4 v0 = __ldg(&bvh.tri_v0[start + i]);
        const float4 v1 = __ldg(&bvh.tri_v1[start + i]);
        const float4 v2 = __ldg(&bvh.tri_v2[start + i]);
        float3 bary;
        const float3 q = d_closest_pt_tri(p,
                                          make_float3(v0.x, v0.y, v0.z),
                                          make_float3(v1.x, v1.y, v1.z),
                                          make_float3(v2.x, v2.y, v2.z),
                                          bary);
        const float dx = p.x - q.x;
        const float dy = p.y - q.y;
        const float dz = p.z - q.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_dist_sq) {
          best_dist_sq = d2;
          best_tri = start + i;
          best_bary = bary;
        }
      }
    }
    else {
      const int left = lnk.x;
      const int right = lnk.y;
      const float dl = d_aabb_dist_sq(p, __ldg(&bvh.node_bmin[left]), __ldg(&bvh.node_bmax[left]));
      const float dr = d_aabb_dist_sq(
          p, __ldg(&bvh.node_bmin[right]), __ldg(&bvh.node_bmax[right]));
      if (dl < dr) {
        if (dr < best_dist_sq && sp < 63) {
          stack[sp++] = right;
        }
        if (dl < best_dist_sq && sp < 63) {
          stack[sp++] = left;
        }
      }
      else {
        if (dl < best_dist_sq && sp < 63) {
          stack[sp++] = left;
        }
        if (dr < best_dist_sq && sp < 63) {
          stack[sp++] = right;
        }
      }
    }
  }

  float dist = sqrtf(fmaxf(best_dist_sq, 0.0f));
  const bool strictly_inside_root =
      (p.x >= root_min.x && p.x <= root_max.x && p.y >= root_min.y && p.y <= root_max.y &&
       p.z >= root_min.z && p.z <= root_max.z);
  if (strictly_inside_root) {
    /* 3-ray majority vote eliminates vertex/edge coplanar parity glitches. */
    const int p0 = d_ray_parity_bvh(bvh, p, make_float3(1.0f, 0.137f, 0.293f));
    const int p1 = d_ray_parity_bvh(bvh, p, make_float3(-0.311f, 1.0f, -0.179f));
    const int p2 = d_ray_parity_bvh(bvh, p, make_float3(0.217f, -0.251f, 1.0f));
    if ((p0 + p1 + p2) >= 2) {
      dist = -dist;
    }
  }

  if (bvh.animated && best_tri >= 0 && bvh.tri_vel0 != nullptr) {
    const float4 vv0 = __ldg(&bvh.tri_vel0[best_tri]);
    const float4 vv1 = __ldg(&bvh.tri_vel1[best_tri]);
    const float4 vv2 = __ldg(&bvh.tri_vel2[best_tri]);
    r_vel.x = best_bary.x * vv0.x + best_bary.y * vv1.x + best_bary.z * vv2.x;
    r_vel.y = best_bary.x * vv0.y + best_bary.y * vv1.y + best_bary.z * vv2.y;
    r_vel.z = best_bary.x * vv0.z + best_bary.y * vv1.z + best_bary.z * vv2.z;
  }
  return dist - bvh.solid_offset;
}

__global__ void k_pyro_collider_init(const DevicePyroTopo topo, DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const float phi_g = d_ground_phi_cell(topo, gx, gy, gz);
    const int64_t cid = base + loc;
    f.phi_solid[cid] = phi_g;
    f.svel_x[cid] = 0.0f;
    f.svel_y[cid] = 0.0f;
    f.svel_z[cid] = 0.0f;
  }
}

__global__ void k_pyro_collider_bvh(const DevicePyroTopo topo,
                                    const DevicePyroBvhData bvh,
                                    DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const float3 pos = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                   topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                   topo.origin.z + (float(gz) + 0.5f) * topo.dx);
    float3 cv;
    const float phi = d_bvh_signed_dist_and_vel(bvh, pos, cv);
    const int64_t cid = base + loc;
    if (phi < f.phi_solid[cid]) {
      f.phi_solid[cid] = phi;
      if (phi < topo.dx * 1.5f) {
        f.svel_x[cid] = cv.x;
        f.svel_y[cid] = cv.y;
        f.svel_z[cid] = cv.z;
      }
      else {
        f.svel_x[cid] = 0.0f;
        f.svel_y[cid] = 0.0f;
        f.svel_z[cid] = 0.0f;
      }
    }
  }
}

__global__ void k_pyro_collider_vol(const DevicePyroTopo topo,
                                    const DevicePyroVolColliderData vc,
                                    DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles || vc.nx < 2 || vc.ny < 2 || vc.nz < 2 || vc.sdf == nullptr) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const float3 pos = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                   topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                   topo.origin.z + (float(gz) + 0.5f) * topo.dx);

    const float fx = vc.w2i00 * pos.x + vc.w2i01 * pos.y + vc.w2i02 * pos.z + vc.w2i03;
    const float fy = vc.w2i10 * pos.x + vc.w2i11 * pos.y + vc.w2i12 * pos.z + vc.w2i13;
    const float fz = vc.w2i20 * pos.x + vc.w2i21 * pos.y + vc.w2i22 * pos.z + vc.w2i23;

    const float mx = float(vc.nx - 1);
    const float my = float(vc.ny - 1);
    const float mz = float(vc.nz - 1);

    float phi;
    float3 cv = make_float3(0.0f, 0.0f, 0.0f);
    if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx > mx || fy > my || fz > mz) {
      const float dx_out = (fx < 0.0f) ? -fx : ((fx > mx) ? (fx - mx) : 0.0f);
      const float dy_out = (fy < 0.0f) ? -fy : ((fy > my) ? (fy - my) : 0.0f);
      const float dz_out = (fz < 0.0f) ? -fz : ((fz > mz) ? (fz - mz) : 0.0f);
      const float dist_vox = sqrtf(dx_out * dx_out + dy_out * dy_out + dz_out * dz_out);
      phi = vc.bg_phi + dist_vox * vc.voxel_size - vc.solid_offset;
    }
    else {
      const int ix0 = min(max(int(floorf(fx)), 0), vc.nx - 2);
      const int iy0 = min(max(int(floorf(fy)), 0), vc.ny - 2);
      const int iz0 = min(max(int(floorf(fz)), 0), vc.nz - 2);
      const float tx = fminf(fmaxf(fx - float(ix0), 0.0f), 1.0f);
      const float ty = fminf(fmaxf(fy - float(iy0), 0.0f), 1.0f);
      const float tz = fminf(fmaxf(fz - float(iz0), 0.0f), 1.0f);

      const int stride_y = vc.nx;
      const int stride_z = vc.nx * vc.ny;
      const int i000 = iz0 * stride_z + iy0 * stride_y + ix0;
      const int i100 = i000 + 1;
      const int i010 = i000 + stride_y;
      const int i110 = i010 + 1;
      const int i001 = i000 + stride_z;
      const int i101 = i001 + 1;
      const int i011 = i001 + stride_y;
      const int i111 = i011 + 1;

      const float c00 = __ldg(&vc.sdf[i000]) * (1.0f - tx) + __ldg(&vc.sdf[i100]) * tx;
      const float c10 = __ldg(&vc.sdf[i010]) * (1.0f - tx) + __ldg(&vc.sdf[i110]) * tx;
      const float c01 = __ldg(&vc.sdf[i001]) * (1.0f - tx) + __ldg(&vc.sdf[i101]) * tx;
      const float c11 = __ldg(&vc.sdf[i011]) * (1.0f - tx) + __ldg(&vc.sdf[i111]) * tx;
      const float c0 = c00 * (1.0f - ty) + c10 * ty;
      const float c1 = c01 * (1.0f - ty) + c11 * ty;
      phi = (c0 * (1.0f - tz) + c1 * tz) - vc.solid_offset;

      if (vc.has_vel && vc.vel != nullptr && phi < topo.dx * 1.5f) {
        auto trilerp_comp = [&](int comp) {
          const float v00 = __ldg(&vc.vel[i000 * 3 + comp]) * (1.0f - tx) +
                            __ldg(&vc.vel[i100 * 3 + comp]) * tx;
          const float v10 = __ldg(&vc.vel[i010 * 3 + comp]) * (1.0f - tx) +
                            __ldg(&vc.vel[i110 * 3 + comp]) * tx;
          const float v01 = __ldg(&vc.vel[i001 * 3 + comp]) * (1.0f - tx) +
                            __ldg(&vc.vel[i101 * 3 + comp]) * tx;
          const float v11 = __ldg(&vc.vel[i011 * 3 + comp]) * (1.0f - tx) +
                            __ldg(&vc.vel[i111 * 3 + comp]) * tx;
          return (v00 * (1.0f - ty) + v10 * ty) * (1.0f - tz) +
                 (v01 * (1.0f - ty) + v11 * ty) * tz;
        };
        cv = make_float3(trilerp_comp(0), trilerp_comp(1), trilerp_comp(2));
      }
    }

    const int64_t cid = base + loc;
    if (phi < f.phi_solid[cid]) {
      f.phi_solid[cid] = phi;
      if (phi < topo.dx * 1.5f) {
        f.svel_x[cid] = cv.x;
        f.svel_y[cid] = cv.y;
        f.svel_z[cid] = cv.z;
      }
      else {
        f.svel_x[cid] = 0.0f;
        f.svel_y[cid] = 0.0f;
        f.svel_z[cid] = 0.0f;
      }
    }
  }
}

__global__ void k_pyro_collider_finalize_faces(const DevicePyroTopo topo,
                                               DevicePyroFields f,
                                               const float friction_blend)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const float phi_c = f.phi_solid[cid];
    const bool in_c = d_cell_in_domain(topo, gx, gy, gz);
    const bool solid_c = (!in_c) ? false : (phi_c <= 0.0f);

    if (solid_c) {
      f.density[cid] = 0.0f;
      f.temperature[cid] = 0.0f;
      f.fuel[cid] = 0.0f;
      f.flame[cid] = 0.0f;
      f.divergence[cid] = 0.0f;
    }

    const int nbr_ids[3] = {d_nbr_voxel(topo, tid, lx, ly, lz, -1, 0, 0),
                            d_nbr_voxel(topo, tid, lx, ly, lz, 0, -1, 0),
                            d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, -1)};
    const int ncoords[3][3] = {{gx - 1, gy, gz}, {gx, gy - 1, gz}, {gx, gy, gz - 1}};
    const bool closed_neg[3] = {topo.clip_to_domain && ((topo.closed_mask & 1) != 0) &&
                                    (gx == topo.dom_min_cell.x),
                                topo.clip_to_domain && ((topo.closed_mask & 4) != 0) &&
                                    (gy == topo.dom_min_cell.y),
                                topo.clip_to_domain && ((topo.closed_mask & 16) != 0) &&
                                    (gz == topo.dom_min_cell.z)};
    const bool closed_pos[3] = {topo.clip_to_domain && ((topo.closed_mask & 2) != 0) &&
                                    (gx == topo.dom_max_cell.x),
                                topo.clip_to_domain && ((topo.closed_mask & 8) != 0) &&
                                    (gy == topo.dom_max_cell.y),
                                topo.clip_to_domain && ((topo.closed_mask & 32) != 0) &&
                                    (gz == topo.dom_max_cell.z)};

    float *open_ptrs[3] = {f.open_x, f.open_y, f.open_z};
    float *vel_ptrs[3] = {f.vel_x, f.vel_y, f.vel_z};
    float *svel_ptrs[3] = {f.svel_x, f.svel_y, f.svel_z};

    for (int axis = 0; axis < 3; ++axis) {
      const int nid = nbr_ids[axis];
      const int ngx = ncoords[axis][0];
      const int ngy = ncoords[axis][1];
      const int ngz = ncoords[axis][2];
      const bool in_n = d_cell_in_domain(topo, ngx, ngy, ngz);
      const float phi_n = (nid >= 0) ? f.phi_solid[nid] : d_ground_phi_cell(topo, ngx, ngy, ngz);
      const bool solid_n = (!in_n) ? false : (phi_n <= 0.0f);

      bool is_open = true;
      if (!in_c && !in_n) {
        is_open = false;
      }
      else if (closed_neg[axis] || closed_pos[axis]) {
        is_open = false;
      }
      else if (solid_c || solid_n || phi_c <= 0.0f || phi_n <= 0.0f) {
        is_open = false;
      }

      if (!is_open) {
        open_ptrs[axis][cid] = 0.0f;
        const float sv = (closed_neg[axis] || closed_pos[axis] || (!in_c && !in_n)) ?
                             0.0f :
                             ((phi_c <= 0.0f && nid >= 0) ?
                                  svel_ptrs[axis][cid] :
                                  ((nid >= 0 && phi_n <= 0.0f) ? svel_ptrs[axis][nid] : 0.0f));
        svel_ptrs[axis][cid] = sv;
        vel_ptrs[axis][cid] = sv;
      }
      else {
        open_ptrs[axis][cid] = 1.0f;
        if (friction_blend > 0.0f && (phi_c < topo.dx || phi_n < topo.dx)) {
          const float sv = 0.5f * (svel_ptrs[axis][cid] + ((nid >= 0) ? svel_ptrs[axis][nid] : 0.0f));
          vel_ptrs[axis][cid] += (sv - vel_ptrs[axis][cid]) * friction_blend;
        }
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/* Sourcing: Parametric Sphere/Box + Evaluated Batch                    */
/* -------------------------------------------------------------------- */

__global__ void k_pyro_apply_param_source(const DevicePyroTopo topo,
                                          const PyroCudaParamSource src,
                                          const float dt,
                                          DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float inv_rx = 1.0f / fmaxf(src.radius.x, 1.0e-5f);
  const float inv_ry = 1.0f / fmaxf(src.radius.y, 1.0e-5f);
  const float inv_rz = 1.0f / fmaxf(src.radius.z, 1.0e-5f);
  const float fo = fminf(fmaxf(src.falloff, 0.01f), 0.99f);
  const float edge0 = 1.0f - fo;
  const uint32_t seed_u = uint32_t(int(src.seed * 131.0f) + 17);

  auto eval_src_at = [&](const float3 pos, float &out_w, float3 &out_rdir) -> bool {
    const float dx = pos.x - src.center.x;
    const float dy = pos.y - src.center.y;
    const float dz = pos.z - src.center.z;
    const float nx = dx * inv_rx;
    const float ny = dy * inv_ry;
    const float nz = dz * inv_rz;

    const float d_norm = (src.shape == 1) ? fmaxf(fabsf(nx), fmaxf(fabsf(ny), fabsf(nz))) :
                                            sqrtf(nx * nx + ny * ny + nz * nz);
    if (d_norm >= 1.0f) {
      return false;
    }

    float w = 1.0f - d_smoothstep(edge0, 1.0f, d_norm);
    if (src.noise_amount > 0.0f) {
      const float n = d_fbm3(pos.x * src.noise_scale + src.sim_time * src.noise_speed,
                             pos.y * src.noise_scale,
                             pos.z * src.noise_scale,
                             3,
                             0.5f,
                             seed_u);
      const float mod_w = fmaxf(0.0f, 1.0f + src.noise_amount * (2.0f * n));
      w *= mod_w;
    }
    if (w <= 1.0e-5f) {
      return false;
    }
    const float len_r = sqrtf(dx * dx + dy * dy + dz * dz);
    out_rdir = (len_r > 1.0e-5f) ? make_float3(dx / len_r, dy / len_r, dz / len_r) :
                                   make_float3(0.0f, 0.0f, 0.0f);
    out_w = w;
    return true;
  };

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const int64_t cid = base + loc;

    if (d_cell_in_domain(topo, gx, gy, gz) && f.phi_solid[cid] > 0.0f) {
      const float3 pos = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                     topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                     topo.origin.z + (float(gz) + 0.5f) * topo.dx);
      float w = 0.0f;
      float3 rdir;
      if (eval_src_at(pos, w, rdir)) {
        const float sd = src.density * w;
        const float st = src.temperature * w;
        const float sfu = src.fuel * w;
        const float sfl = src.flame * w;
        const float sdiv = src.divergence * w;

        if (src.mode == 0) {
          f.density[cid] += sd * dt;
          f.temperature[cid] += st * dt;
          f.fuel[cid] += sfu * dt;
          f.flame[cid] += sfl * dt;
          f.divergence[cid] += sdiv;
        }
        else if (src.mode == 1) {
          f.density[cid] = fmaxf(f.density[cid], sd);
          f.temperature[cid] = fmaxf(f.temperature[cid], st);
          f.fuel[cid] = fmaxf(f.fuel[cid], sfu);
          f.flame[cid] = fmaxf(f.flame[cid], sfl);
          f.divergence[cid] += sdiv;
        }
        else {
          f.density[cid] = f.density[cid] * (1.0f - w) + sd;
          f.temperature[cid] = f.temperature[cid] * (1.0f - w) + st;
          f.fuel[cid] = f.fuel[cid] * (1.0f - w) + sfu;
          f.flame[cid] = f.flame[cid] * (1.0f - w) + sfl;
          f.divergence[cid] += sdiv;
        }
      }
    }

    /* Race-free per-face MAC velocity emission (each thread owns strictly vel_x/y/z[cid]). */
    const float vel_blend = (src.mode == 0) ? fminf(dt * 4.0f, 1.0f) : 1.0f;
    auto apply_face_cid = [&](float *v_arr, const float *o_arr, const int axis) {
      if (o_arr[cid] <= 0.0f) {
        return;
      }
      const float3 fpos = make_float3(
          topo.origin.x + (float(gx) + ((axis == 0) ? 0.0f : 0.5f)) * topo.dx,
          topo.origin.y + (float(gy) + ((axis == 1) ? 0.0f : 0.5f)) * topo.dx,
          topo.origin.z + (float(gz) + ((axis == 2) ? 0.0f : 0.5f)) * topo.dx);
      float fw = 0.0f;
      float3 frdir;
      if (!eval_src_at(fpos, fw, frdir)) {
        return;
      }
      const float comp_vel = ((axis == 0) ? (src.velocity.x + frdir.x * src.radial_speed) :
                              ((axis == 1) ? (src.velocity.y + frdir.y * src.radial_speed) :
                                             (src.velocity.z + frdir.z * src.radial_speed))) *
                             fw;
      if (src.mode == 0) {
        v_arr[cid] += comp_vel * dt;
      }
      else if (src.mode == 1) {
        if (fabsf(comp_vel) > fabsf(v_arr[cid])) {
          v_arr[cid] = comp_vel;
        }
      }
      else {
        v_arr[cid] = v_arr[cid] * (1.0f - fw * vel_blend) + comp_vel * vel_blend;
      }
    };
    apply_face_cid(f.vel_x, f.open_x, 0);
    apply_face_cid(f.vel_y, f.open_y, 1);
    apply_face_cid(f.vel_z, f.open_z, 2);
  }
}

__global__ void k_pyro_apply_dense_batch(const DevicePyroTopo topo,
                                         const int count,
                                         const int mode,
                                         const float dt,
                                         const int32_t *bx,
                                         const int32_t *by,
                                         const int32_t *bz,
                                         const float *bd,
                                         const float *bt,
                                         const float *bfu,
                                         const float *bfl,
                                         const float *bdiv,
                                         const float *bvx,
                                         const float *bvy,
                                         const float *bvz,
                                         DevicePyroFields f,
                                         float *acc_vx,
                                         float *acc_vy,
                                         float *acc_vz,
                                         float *acc_mask)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int gx = bx[idx];
  const int gy = by[idx];
  const int gz = bz[idx];
  if (!d_cell_in_domain(topo, gx, gy, gz)) {
    return;
  }
  const int cid = d_find_voxel(topo, gx, gy, gz);
  if (cid < 0 || f.phi_solid[cid] <= 0.0f) {
    return;
  }
  const float sd = bd ? bd[idx] : 0.0f;
  const float st = bt ? bt[idx] : 0.0f;
  const float sfu = bfu ? bfu[idx] : 0.0f;
  const float sfl = bfl ? bfl[idx] : 0.0f;
  const float sdiv = bdiv ? bdiv[idx] : 0.0f;
  const float svx = bvx ? bvx[idx] : 0.0f;
  const float svy = bvy ? bvy[idx] : 0.0f;
  const float svz = bvz ? bvz[idx] : 0.0f;

  if (mode == 0) {
    f.density[cid] += sd * dt;
    f.temperature[cid] += st * dt;
    f.fuel[cid] += sfu * dt;
    f.flame[cid] += sfl * dt;
    f.divergence[cid] += sdiv;
    if (acc_vx != nullptr) {
      atomicAdd(&acc_vx[cid], svx);
      atomicAdd(&acc_vy[cid], svy);
      atomicAdd(&acc_vz[cid], svz);
      acc_mask[cid] = 1.0f;
    }
  }
  else if (mode == 1) {
    f.density[cid] = fmaxf(f.density[cid], sd);
    f.temperature[cid] = fmaxf(f.temperature[cid], st);
    f.fuel[cid] = fmaxf(f.fuel[cid], sfu);
    f.flame[cid] = fmaxf(f.flame[cid], sfl);
    f.divergence[cid] += sdiv;
    if (acc_vx != nullptr) {
      if (acc_mask[cid] <= 0.0f || fabsf(svx) > fabsf(acc_vx[cid])) {
        acc_vx[cid] = svx;
      }
      if (acc_mask[cid] <= 0.0f || fabsf(svy) > fabsf(acc_vy[cid])) {
        acc_vy[cid] = svy;
      }
      if (acc_mask[cid] <= 0.0f || fabsf(svz) > fabsf(acc_vz[cid])) {
        acc_vz[cid] = svz;
      }
      acc_mask[cid] = 1.0f;
    }
  }
  else {
    f.density[cid] = sd;
    f.temperature[cid] = st;
    f.fuel[cid] = sfu;
    f.flame[cid] = sfl;
    f.divergence[cid] += sdiv;
    if (acc_vx != nullptr) {
      acc_vx[cid] = svx;
      acc_vy[cid] = svy;
      acc_vz[cid] = svz;
      acc_mask[cid] = 1.0f;
    }
  }
}

__global__ void k_pyro_apply_dense_vel_to_faces(const DevicePyroTopo topo,
                                                const int mode,
                                                const float dt,
                                                const float *acc_vx,
                                                const float *acc_vy,
                                                const float *acc_vz,
                                                const float *acc_mask,
                                                DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int64_t cid = base + loc;
    const bool h_c = (acc_mask[cid] > 0.0f);

    auto apply_axis = [&](float *v_arr,
                          const float *o_arr,
                          const float *src_arr,
                          const int ddx,
                          const int ddy,
                          const int ddz) {
      if (o_arr[cid] <= 0.0f) {
        return;
      }
      const int nid = d_nbr_voxel(topo, tid, lx, ly, lz, ddx, ddy, ddz);
      const bool h_n = (nid >= 0) && (acc_mask[nid] > 0.0f);
      if (!h_c && !h_n) {
        return;
      }
      if (mode == 0) {
        const float vc = h_c ? src_arr[cid] : 0.0f;
        const float vn = h_n ? src_arr[nid] : 0.0f;
        v_arr[cid] += 0.5f * (vc + vn) * dt;
      }
      else {
        const float sv = (h_c && h_n) ? 0.5f * (src_arr[cid] + src_arr[nid]) :
                                        (h_c ? src_arr[cid] : src_arr[nid]);
        if (mode == 1) {
          if (fabsf(sv) > fabsf(v_arr[cid])) {
            v_arr[cid] = sv;
          }
        }
        else {
          v_arr[cid] = sv;
        }
      }
    };

    apply_axis(f.vel_x, f.open_x, acc_vx, -1, 0, 0);
    apply_axis(f.vel_y, f.open_y, acc_vy, 0, -1, 0);
    apply_axis(f.vel_z, f.open_z, acc_vz, 0, 0, -1);
  }
}

/* -------------------------------------------------------------------- */
/* Physics Kernels: Combustion, Buoyancy, Curl Vorticity, Turb, Disturb */
/* -------------------------------------------------------------------- */

__global__ void k_pyro_combustion(const DevicePyroTopo topo,
                                  const PyroCudaCombustion comb,
                                  const float dt,
                                  DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float dt_safe = fmaxf(dt, 1.0e-5f);
  const float burn_frac = 1.0f - expf(-fmaxf(comb.burn_rate, 0.0f) * dt_safe);
  const float flame_decay_f = expf(-fmaxf(comb.flame_decay, 0.0f) * dt_safe);
  const float cool_f = expf(-fmaxf(comb.cooling_rate, 0.0f) * dt_safe);

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const int64_t cid = base + loc;
    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      continue;
    }

    float dens = fmaxf(f.density[cid], 0.0f);
    float temp = fmaxf(f.temperature[cid], 0.0f);
    float fuel = fmaxf(f.fuel[cid], 0.0f);
    float flame = fmaxf(f.flame[cid], 0.0f);

    float burned = 0.0f;
    if (comb.enabled && fuel > 1.0e-6f && temp >= comb.ignition_temp) {
      const float gate = comb.gte_flame_rule ?
                             d_smoothstep(comb.ignition_temp, comb.ignition_temp + 0.25f, temp) :
                             d_smoothstep(comb.ignition_temp, comb.ignition_temp + 0.1f, temp);
      const float eff = comb.gte_flame_rule ? 1.0f : fmaxf(comb.burn_efficiency, 0.0f);
      burned = fminf(fuel, fuel * burn_frac * fmaxf(gate, 0.05f) * eff);
      const float loss = fminf(fuel, burned * (1.0f + fmaxf(comb.fuel_inefficiency, 0.0f)));
      fuel = fmaxf(fuel - loss, 0.0f);
      dens += burned * fmaxf(comb.smoke_emit, 0.0f);
      temp += burned * fmaxf(comb.heat_emit, 0.0f);
      f.divergence[cid] += (burned / dt_safe) * comb.expansion_rate * comb.div_scale;
    }

    flame *= flame_decay_f;
    if (comb.gte_flame_rule) {
      flame = fmaxf(flame, (burned / dt_safe) * 0.18f);
    }
    else {
      flame += burned * fmaxf(comb.flame_emit, 0.0f);
    }

    temp = comb.ambient_temp + (temp - comb.ambient_temp) * cool_f;

    f.density[cid] = dens;
    f.temperature[cid] = temp;
    f.fuel[cid] = fuel;
    f.flame[cid] = flame;
  }
}

__global__ void k_pyro_buoyancy(const DevicePyroTopo topo,
                                const PyroCudaShaping sh,
                                const float dt,
                                DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const bool in_c = d_cell_in_domain(topo, gx, gy, gz) && (f.phi_solid[cid] > 0.0f);
    const float fc = in_c ? (sh.buoyancy_lift * (f.temperature[cid] - sh.ambient_temp) -
                             sh.density_weight * f.density[cid]) :
                            0.0f;

    auto apply_axis = [&](float *vel_arr,
                          const float *open_arr,
                          const int ddx,
                          const int ddy,
                          const int ddz,
                          const float axis_comp) {
      if (fabsf(axis_comp) < 1.0e-6f || open_arr[cid] <= 0.0f) {
        return;
      }
      const int nid = d_nbr_voxel(topo, tid, lx, ly, lz, ddx, ddy, ddz);
      const bool in_n = (nid >= 0) &&
                        d_cell_in_domain(topo, gx + ddx, gy + ddy, gz + ddz) &&
                        (f.phi_solid[nid] > 0.0f);
      if (!in_c && !in_n) {
        return;
      }
      const float fn = in_n ? (sh.buoyancy_lift * (f.temperature[nid] - sh.ambient_temp) -
                               sh.density_weight * f.density[nid]) :
                              fc;
      const float f_avg = (in_c && in_n) ? (0.5f * (fc + fn)) : (in_c ? fc : fn);
      vel_arr[cid] += axis_comp * f_avg * dt;
    };

    apply_axis(f.vel_x, f.open_x, -1, 0, 0, sh.up_axis.x);
    apply_axis(f.vel_y, f.open_y, 0, -1, 0, sh.up_axis.y);
    apply_axis(f.vel_z, f.open_z, 0, 0, -1, sh.up_axis.z);
  }
}

__global__ void k_pyro_compute_curl(const DevicePyroTopo topo,
                                    const DevicePyroFields f,
                                    float *curl_x,
                                    float *curl_y,
                                    float *curl_z,
                                    float *curl_mag)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    auto cell_vel_of = [&](const int c0) -> float3 {
      const int t0 = c0 >> 9;
      const int l0 = c0 & 511;
      const int l0x = l0 & 7, l0y = (l0 >> 3) & 7, l0z = (l0 >> 6) & 7;
      const int cxp = d_nbr_voxel(topo, t0, l0x, l0y, l0z, 1, 0, 0);
      const int cyp = d_nbr_voxel(topo, t0, l0x, l0y, l0z, 0, 1, 0);
      const int czp = d_nbr_voxel(topo, t0, l0x, l0y, l0z, 0, 0, 1);
      const float ux = 0.5f * (f.vel_x[c0] + ((cxp >= 0) ? f.vel_x[cxp] : f.vel_x[c0]));
      const float vy = 0.5f * (f.vel_y[c0] + ((cyp >= 0) ? f.vel_y[cyp] : f.vel_y[c0]));
      const float wz = 0.5f * (f.vel_z[c0] + ((czp >= 0) ? f.vel_z[czp] : f.vel_z[c0]));
      return make_float3(ux, vy, wz);
    };

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      curl_x[cid] = 0.0f;
      curl_y[cid] = 0.0f;
      curl_z[cid] = 0.0f;
      curl_mag[cid] = 0.0f;
      continue;
    }

    const float3 vc = cell_vel_of(int(cid));
    auto axis_deriv = [&](const int ddx, const int ddy, const int ddz) -> float3 {
      const int cp = d_nbr_voxel(topo, tid, lx, ly, lz, ddx, ddy, ddz);
      const int cm = d_nbr_voxel(topo, tid, lx, ly, lz, -ddx, -ddy, -ddz);
      const bool ok_p = (cp >= 0) &&
                        d_cell_in_domain(topo, gx + ddx, gy + ddy, gz + ddz) &&
                        (f.phi_solid[cp] > 0.0f);
      const bool ok_m = (cm >= 0) &&
                        d_cell_in_domain(topo, gx - ddx, gy - ddy, gz - ddz) &&
                        (f.phi_solid[cm] > 0.0f);
      if (ok_p && ok_m) {
        const float3 vp = cell_vel_of(cp);
        const float3 vm = cell_vel_of(cm);
        const float h = 0.5f * topo.inv_dx;
        return make_float3((vp.x - vm.x) * h, (vp.y - vm.y) * h, (vp.z - vm.z) * h);
      }
      if (ok_p) {
        const float3 vp = cell_vel_of(cp);
        return make_float3(
            (vp.x - vc.x) * topo.inv_dx, (vp.y - vc.y) * topo.inv_dx, (vp.z - vc.z) * topo.inv_dx);
      }
      if (ok_m) {
        const float3 vm = cell_vel_of(cm);
        return make_float3(
            (vc.x - vm.x) * topo.inv_dx, (vc.y - vm.y) * topo.inv_dx, (vc.z - vm.z) * topo.inv_dx);
      }
      return make_float3(0.0f, 0.0f, 0.0f);
    };

    const float3 dv_dx = axis_deriv(1, 0, 0);
    const float3 dv_dy = axis_deriv(0, 1, 0);
    const float3 dv_dz = axis_deriv(0, 0, 1);

    const float ox = dv_dy.z - dv_dz.y;
    const float oy = dv_dz.x - dv_dx.z;
    const float oz = dv_dx.y - dv_dy.x;
    curl_x[cid] = ox;
    curl_y[cid] = oy;
    curl_z[cid] = oz;
    curl_mag[cid] = sqrtf(ox * ox + oy * oy + oz * oz);
  }
}

__global__ void k_pyro_vorticity_apply(const DevicePyroTopo topo,
                                       const DevicePyroFields f,
                                       const float vorticity_strength,
                                       const float dt,
                                       const float *curl_x,
                                       const float *curl_y,
                                       const float *curl_z,
                                       const float *curl_mag,
                                       float *force_x,
                                       float *force_y,
                                       float *force_z)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      force_x[cid] = 0.0f;
      force_y[cid] = 0.0f;
      force_z[cid] = 0.0f;
      continue;
    }

    const float cm_c = curl_mag[cid];
    auto axis_grad_mag = [&](const int ddx, const int ddy, const int ddz) -> float {
      const int cp = d_nbr_voxel(topo, tid, lx, ly, lz, ddx, ddy, ddz);
      const int cm = d_nbr_voxel(topo, tid, lx, ly, lz, -ddx, -ddy, -ddz);
      const bool ok_p = (cp >= 0) &&
                        d_cell_in_domain(topo, gx + ddx, gy + ddy, gz + ddz) &&
                        (f.phi_solid[cp] > 0.0f);
      const bool ok_m = (cm >= 0) &&
                        d_cell_in_domain(topo, gx - ddx, gy - ddy, gz - ddz) &&
                        (f.phi_solid[cm] > 0.0f);
      if (ok_p && ok_m) {
        return (curl_mag[cp] - curl_mag[cm]) * (0.5f * topo.inv_dx);
      }
      if (ok_p) {
        return (curl_mag[cp] - cm_c) * topo.inv_dx;
      }
      if (ok_m) {
        return (cm_c - curl_mag[cm]) * topo.inv_dx;
      }
      return 0.0f;
    };

    const float gmx = axis_grad_mag(1, 0, 0);
    const float gmy = axis_grad_mag(0, 1, 0);
    const float gmz = axis_grad_mag(0, 0, 1);
    const float len = sqrtf(gmx * gmx + gmy * gmy + gmz * gmz);
    if (len > 1.0e-6f) {
      const float inv = 1.0f / len;
      const float Nx = gmx * inv;
      const float Ny = gmy * inv;
      const float Nz = gmz * inv;
      const float ox = curl_x[cid];
      const float oy = curl_y[cid];
      const float oz = curl_z[cid];
      const float scale = vorticity_strength * topo.dx * dt;
      float fx = (Ny * oz - Nz * oy) * scale;
      float fy = (Nz * ox - Nx * oz) * scale;
      float fz = (Nx * oy - Ny * ox) * scale;

      const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
      const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
      const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);
      const float vx_c = 0.5f * (f.vel_x[cid] + ((cxp >= 0) ? f.vel_x[cxp] : f.vel_x[cid]));
      const float vy_c = 0.5f * (f.vel_y[cid] + ((cyp >= 0) ? f.vel_y[cyp] : f.vel_y[cid]));
      const float vz_c = 0.5f * (f.vel_z[cid] + ((czp >= 0) ? f.vel_z[czp] : f.vel_z[cid]));
      const float v_mag = sqrtf(vx_c * vx_c + vy_c * vy_c + vz_c * vz_c);
      const float f_cap = fminf(0.35f * v_mag + 0.12f, 0.85f);
      const float f_len = sqrtf(fx * fx + fy * fy + fz * fz);
      if (f_len > f_cap && f_len > 1.0e-8f) {
        const float cs = f_cap / f_len;
        fx *= cs;
        fy *= cs;
        fz *= cs;
      }
      force_x[cid] = fx;
      force_y[cid] = fy;
      force_z[cid] = fz;
    }
    else {
      force_x[cid] = 0.0f;
      force_y[cid] = 0.0f;
      force_z[cid] = 0.0f;
    }
  }
}

__global__ void k_pyro_add_cell_force_to_faces(const DevicePyroTopo topo,
                                               const float *force_x,
                                               const float *force_y,
                                               const float *force_z,
                                               DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int64_t cid = base + loc;

    if (f.open_x[cid] > 0.0f) {
      const int nx = d_nbr_voxel(topo, tid, lx, ly, lz, -1, 0, 0);
      f.vel_x[cid] += 0.5f * (force_x[cid] + ((nx >= 0) ? force_x[nx] : force_x[cid]));
    }
    if (f.open_y[cid] > 0.0f) {
      const int ny = d_nbr_voxel(topo, tid, lx, ly, lz, 0, -1, 0);
      f.vel_y[cid] += 0.5f * (force_y[cid] + ((ny >= 0) ? force_y[ny] : force_y[cid]));
    }
    if (f.open_z[cid] > 0.0f) {
      const int nz = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, -1);
      f.vel_z[cid] += 0.5f * (force_z[cid] + ((nz >= 0) ? force_z[nz] : force_z[cid]));
    }
  }
}

__global__ void k_pyro_turbulence(const DevicePyroTopo topo,
                                  const PyroCudaShaping sh,
                                  const float sim_time,
                                  const float dt,
                                  DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const int oct = max(1, min(sh.turbulence_octaves, 6));
  const float rough = fminf(fmaxf(sh.turbulence_roughness, 0.1f), 0.95f);
  const float phase = sim_time * sh.turbulence_speed;

  auto cell_turb_mask = [&](const int c, const int cx, const int cy, const int cz) -> float {
    if (c < 0 || !d_cell_in_domain(topo, cx, cy, cz) || f.phi_solid[c] <= 0.0f) {
      return 0.0f;
    }
    const float d = f.density[c];
    const float t = f.temperature[c];
    const float act = fmaxf(d, fmaxf(t, fmaxf(f.fuel[c], f.flame[c])));
    if (act <= 1.0e-3f) {
      return 0.0f;
    }
    float m = d_smoothstep(1.0e-3f, 0.02f, act);
    if (sh.turbulence_influence_temp > 0.0f) {
      m *= d_smoothstep(0.0f, sh.turbulence_influence_temp, t);
    }
    if (sh.turbulence_influence_density > 0.0f) {
      m *= d_smoothstep(0.0f, sh.turbulence_influence_density, d);
    }
    return m;
  };

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const float mc = cell_turb_mask(int(cid), gx, gy, gz);

    if (f.open_x[cid] > 0.0f) {
      const int cxm = d_nbr_voxel(topo, tid, lx, ly, lz, -1, 0, 0);
      const float mxm = cell_turb_mask(cxm, gx - 1, gy, gz);
      const float mfx = 0.5f * (mc + mxm);
      if (mfx > 1.0e-4f) {
        const float3 fwp = make_float3(topo.origin.x + float(gx) * topo.dx,
                                       topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                       topo.origin.z + (float(gz) + 0.5f) * topo.dx);
        const float3 cn = d_curl_noise3_scaled(
            fwp, sh.turbulence_scale, phase, oct, rough, topo.dx);
        f.vel_x[cid] += cn.x * (sh.turbulence_strength * mfx * dt);
      }
    }

    if (f.open_y[cid] > 0.0f) {
      const int cym = d_nbr_voxel(topo, tid, lx, ly, lz, 0, -1, 0);
      const float mym = cell_turb_mask(cym, gx, gy - 1, gz);
      const float mfy = 0.5f * (mc + mym);
      if (mfy > 1.0e-4f) {
        const float3 fwp = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                       topo.origin.y + float(gy) * topo.dx,
                                       topo.origin.z + (float(gz) + 0.5f) * topo.dx);
        const float3 cn = d_curl_noise3_scaled(
            fwp, sh.turbulence_scale, phase, oct, rough, topo.dx);
        f.vel_y[cid] += cn.y * (sh.turbulence_strength * mfy * dt);
      }
    }

    if (f.open_z[cid] > 0.0f) {
      const int czm = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, -1);
      const float mzm = cell_turb_mask(czm, gx, gy, gz - 1);
      const float mfz = 0.5f * (mc + mzm);
      if (mfz > 1.0e-4f) {
        const float3 fwp = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                       topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                       topo.origin.z + float(gz) * topo.dx);
        const float3 cn = d_curl_noise3_scaled(
            fwp, sh.turbulence_scale, phase, oct, rough, topo.dx);
        f.vel_z[cid] += cn.z * (sh.turbulence_strength * mfz * dt);
      }
    }
  }
}

__global__ void k_pyro_disturbance(const DevicePyroTopo topo,
                                   const PyroCudaShaping sh,
                                   const float sim_time,
                                   const float dt,
                                   DevicePyroFields f,
                                   float *tmp_vx,
                                   float *tmp_vy,
                                   float *tmp_vz)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const int oct = max(1, min(sh.disturbance_octaves, 5));
  const float phase = sim_time * 0.6f;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    float add_x = 0.0f, add_y = 0.0f, add_z = 0.0f;
    if (d_cell_in_domain(topo, gx, gy, gz) && f.phi_solid[cid] > 0.0f) {
      const float activity = fmaxf(f.density[cid], fmaxf(f.temperature[cid] * 0.25f, f.flame[cid]));
      if (activity > sh.disturbance_threshold) {
        const float3 wp = make_float3(topo.origin.x + (float(gx) + 0.5f) * topo.dx,
                                      topo.origin.y + (float(gy) + 0.5f) * topo.dx,
                                      topo.origin.z + (float(gz) + 0.5f) * topo.dx);
        const float3 d = d_curl_noise3_scaled(
            wp, sh.disturbance_scale, phase, oct, 0.55f, topo.dx);
        const float dlen = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
        if (dlen > 1.0e-5f) {
          const float gate = d_smoothstep(
              sh.disturbance_threshold, sh.disturbance_threshold * 3.0f + 0.02f, activity);
          if (sh.disturbance_rotate_only) {
            /* Houdini Pyro `toHat` rotation: rotate existing velocity vector around d/||d||. */
            const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
            const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
            const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);
            const float vx = 0.5f * (f.vel_x[cid] + ((cxp >= 0) ? f.vel_x[cxp] : f.vel_x[cid]));
            const float vy = 0.5f * (f.vel_y[cid] + ((cyp >= 0) ? f.vel_y[cyp] : f.vel_y[cid]));
            const float vz = 0.5f * (f.vel_z[cid] + ((czp >= 0) ? f.vel_z[czp] : f.vel_z[cid]));
            const float invd = 1.0f / dlen;
            const float kx = d.x * invd;
            const float ky = d.y * invd;
            const float kz = d.z * invd;
            const float theta = fminf(fmaxf(sh.disturbance_strength * dlen * gate * dt, -0.75f),
                                      0.75f);
            const float ct = cosf(theta);
            const float st = sinf(theta);
            const float kdv = kx * vx + ky * vy + kz * vz;
            const float rx = vx * ct + (ky * vz - kz * vy) * st + kx * kdv * (1.0f - ct);
            const float ry = vy * ct + (kz * vx - kx * vz) * st + ky * kdv * (1.0f - ct);
            const float rz = vz * ct + (kx * vy - ky * vx) * st + kz * kdv * (1.0f - ct);
            add_x = rx - vx;
            add_y = ry - vy;
            add_z = rz - vz;
          }
          else {
            const float sc = sh.disturbance_strength * gate * dt;
            add_x = d.x * sc;
            add_y = d.y * sc;
            add_z = d.z * sc;
          }
        }
      }
    }
    tmp_vx[cid] = add_x;
    tmp_vy[cid] = add_y;
    tmp_vz[cid] = add_z;
  }
}

__global__ void k_pyro_dissipate(const DevicePyroTopo topo,
                                 const PyroCudaShaping sh,
                                 const float dt,
                                 DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const float fd = expf(-fmaxf(sh.density_dissipation, 0.0f) * dt);
  const float ft = expf(-fmaxf(sh.temperature_dissipation, 0.0f) * dt);
  const float ffu = expf(-fmaxf(sh.fuel_dissipation, 0.0f) * dt);
  const float ffl = expf(-fmaxf(sh.flame_dissipation, 0.0f) * dt);
  const float fv = expf(-fmaxf(sh.velocity_dissipation, 0.0f) * dt);
  const int64_t base = int64_t(tid) << 9;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t cid = base + loc;
    f.density[cid] *= fd;
    f.temperature[cid] = sh.ambient_temp + (f.temperature[cid] - sh.ambient_temp) * ft;
    f.fuel[cid] *= ffu;
    f.flame[cid] *= ffl;
    if (f.open_x[cid] > 0.0f) {
      f.vel_x[cid] *= fv;
    }
    if (f.open_y[cid] > 0.0f) {
      f.vel_y[cid] *= fv;
    }
    if (f.open_z[cid] > 0.0f) {
      f.vel_z[cid] *= fv;
    }
  }
}

/* -------------------------------------------------------------------- */
/* Advection: Clamped 2nd-Order MacCormack & RK2 Semi-Lagrangian        */
/* -------------------------------------------------------------------- */

__global__ void k_pyro_copy_4fields(const int n,
                                      const float *s0,
                                      const float *s1,
                                      const float *s2,
                                      const float *s3,
                                      float *d0,
                                      float *d1,
                                      float *d2,
                                      float *d3)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    d0[i] = s0[i];
    d1[i] = s1[i];
    d2[i] = s2[i];
    d3[i] = s3[i];
  }
}

__global__ void k_pyro_copy_3fields(const int n,
                                      const float *s0,
                                      const float *s1,
                                      const float *s2,
                                      float *d0,
                                      float *d1,
                                      float *d2)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    d0[i] = s0[i];
    d1[i] = s1[i];
    d2[i] = s2[i];
  }
}

__global__ void k_pyro_advect_4scalars_sl(const DevicePyroTopo topo,
                                          const DevicePyroFields f,
                                          const float dt_sign,
                                          const float dt,
                                          float *dst_d,
                                          float *dst_t,
                                          float *dst_fu,
                                          float *dst_fl)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt_sign * dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      dst_d[cid] = 0.0f;
      dst_t[cid] = 0.0f;
      dst_fu[cid] = 0.0f;
      dst_fl[cid] = 0.0f;
      continue;
    }
    const float3 p0 = make_float3(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
    const float3 v0 = d_cell_center_vel_smem(f, s_nbr27, cid, lx, ly, lz);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);

    float val4[4], mn4[4], mx4[4];
    d_sample_cell_4scalars_fast(topo,
                                tc,
                                s_nbr27,
                                f.density,
                                f.temperature,
                                f.fuel,
                                f.flame,
                                f.phi_solid,
                                p_back,
                                val4,
                                mn4,
                                mx4);
    dst_d[cid] = fmaxf(val4[0], 0.0f);
    dst_t[cid] = fmaxf(val4[1], 0.0f);
    dst_fu[cid] = fmaxf(val4[2], 0.0f);
    dst_fl[cid] = fmaxf(val4[3], 0.0f);
  }
}

__global__ void k_pyro_advect_4scalars_mc(const DevicePyroTopo topo,
                                          const DevicePyroFields f,
                                          const float *fwd_d,
                                          const float *fwd_t,
                                          const float *fwd_fu,
                                          const float *fwd_fl,
                                          const float dt,
                                          float *dst_d,
                                          float *dst_t,
                                          float *dst_fu,
                                          float *dst_fl)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      dst_d[cid] = 0.0f;
      dst_t[cid] = 0.0f;
      dst_fu[cid] = 0.0f;
      dst_fl[cid] = 0.0f;
      continue;
    }

    const float3 p0 = make_float3(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
    const float3 v0 = d_cell_center_vel_smem(f, s_nbr27, cid, lx, ly, lz);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);

    float sl4[4], vmin4[4], vmax4[4];
    d_sample_cell_4scalars_fast(topo,
                                tc,
                                s_nbr27,
                                f.density,
                                f.temperature,
                                f.fuel,
                                f.flame,
                                f.phi_solid,
                                p_back,
                                sl4,
                                vmin4,
                                vmax4);

    const float3 p_fwd_mid = make_float3(p0.x + 0.5f * step_idx * v0.x,
                                         p0.y + 0.5f * step_idx * v0.y,
                                         p0.z + 0.5f * step_idx * v0.z);
    const float3 v_fwd_mid = d_sample_mac_vel(topo, f, p_fwd_mid, tc, s_nbr27);
    float3 p_fwd = make_float3(p0.x + step_idx * v_fwd_mid.x,
                               p0.y + step_idx * v_fwd_mid.y,
                               p0.z + step_idx * v_fwd_mid.z);
    p_fwd = d_clamp_backtrace_idx(topo, f.phi_solid, p_fwd, tc, s_nbr27);

    float hat4[4], fmn4[4], fmx4[4];
    d_sample_cell_4scalars_fast(
        topo, tc, s_nbr27, fwd_d, fwd_t, fwd_fu, fwd_fl, f.phi_solid, p_fwd, hat4, fmn4, fmx4);

    auto finish_mc = [](const float sl_raw, const float orig_v, const float hat_v, const float mn, const float mx) {
      const float val_sl = fmaxf(sl_raw, 0.0f);
      const float val_mc = val_sl + 0.5f * (orig_v - hat_v);
      return (val_mc >= mn && val_mc <= mx) ? fmaxf(val_mc, 0.0f) : val_sl;
    };
    dst_d[cid] = finish_mc(sl4[0], f.density[cid], hat4[0], vmin4[0], vmax4[0]);
    dst_t[cid] = finish_mc(sl4[1], f.temperature[cid], hat4[1], vmin4[1], vmax4[1]);
    dst_fu[cid] = finish_mc(sl4[2], f.fuel[cid], hat4[2], vmin4[2], vmax4[2]);
    dst_fl[cid] = finish_mc(sl4[3], f.flame[cid], hat4[3], vmin4[3], vmax4[3]);
  }
}

__global__ void k_pyro_advect_cell_sl(const DevicePyroTopo topo,
                                      const DevicePyroFields f,
                                      const float *src,
                                      const float dt_sign,
                                      const float dt,
                                      float *dst)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt_sign * dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      dst[cid] = 0.0f;
      continue;
    }
    const float3 p0 = make_float3(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
    const float3 v0 = d_cell_center_vel_smem(f, s_nbr27, cid, lx, ly, lz);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);
    float mn, mx;
    dst[cid] = fmaxf(
        d_sample_cell_scalar(topo, src, f.phi_solid, p_back, mn, mx, tc, s_nbr27), 0.0f);
  }
}

__global__ void k_pyro_advect_cell_maccormack_correct(const DevicePyroTopo topo,
                                                      const DevicePyroFields f,
                                                      const float *orig_src,
                                                      const float *phi_fwd,
                                                      const float dt,
                                                      float *dst)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
      dst[cid] = 0.0f;
      continue;
    }

    const float3 p0 = make_float3(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
    const float3 v0 = d_cell_center_vel_smem(f, s_nbr27, cid, lx, ly, lz);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);

    float vmin, vmax;
    const float val_sl = fmaxf(
        d_sample_cell_scalar(topo, orig_src, f.phi_solid, p_back, vmin, vmax, tc, s_nbr27), 0.0f);

    /* Forward reverse trace from p0 using forward RK2 midpoint velocity to sample phi_fwd. */
    const float3 p_fwd_mid = make_float3(p0.x + 0.5f * step_idx * v0.x,
                                         p0.y + 0.5f * step_idx * v0.y,
                                         p0.z + 0.5f * step_idx * v0.z);
    const float3 v_fwd_mid = d_sample_mac_vel(topo, f, p_fwd_mid, tc, s_nbr27);
    float3 p_fwd = make_float3(p0.x + step_idx * v_fwd_mid.x,
                               p0.y + step_idx * v_fwd_mid.y,
                               p0.z + step_idx * v_fwd_mid.z);
    p_fwd = d_clamp_backtrace_idx(topo, f.phi_solid, p_fwd, tc, s_nbr27);
    float fmn, fmx;
    const float val_hat = d_sample_cell_scalar(
        topo, phi_fwd, f.phi_solid, p_fwd, fmn, fmx, tc, s_nbr27);
    const float val_mc = val_sl + 0.5f * (orig_src[cid] - val_hat);
    dst[cid] = (val_mc >= vmin && val_mc <= vmax) ? fmaxf(val_mc, 0.0f) : val_sl;
  }
}

__global__ void k_pyro_advect_face_sl(const DevicePyroTopo topo,
                                      const DevicePyroFields f,
                                      const int axis,
                                      const float *src_face,
                                      const float *open_face,
                                      const float *svel_face,
                                      const float dt_sign,
                                      const float dt,
                                      float *dst_face)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt_sign * dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const int64_t cid = base + loc;

    if (open_face[cid] <= 0.0f) {
      dst_face[cid] = svel_face[cid];
      continue;
    }
    const float3 p0 = make_float3(float(gx) + ((axis == 0) ? 0.0f : 0.5f),
                                  float(gy) + ((axis == 1) ? 0.0f : 0.5f),
                                  float(gz) + ((axis == 2) ? 0.0f : 0.5f));
    const float3 v0 = d_sample_mac_vel(topo, f, p0, tc, s_nbr27);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);
    float mn, mx;
    dst_face[cid] = d_sample_face_scalar(
        topo, src_face, open_face, f.phi_solid, axis, p_back, mn, mx, tc, s_nbr27);
  }
}

__global__ void k_pyro_advect_face_maccormack_correct(const DevicePyroTopo topo,
                                                      const DevicePyroFields f,
                                                      const int axis,
                                                      const float *orig_face,
                                                      const float *fwd_face,
                                                      const float *open_face,
                                                      const float *svel_face,
                                                      const float dt,
                                                      float *dst_face)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr27[PYRO_DEV_NBR27];
  d_load_nbr27_smem(topo, tid, s_nbr27);
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float step_idx = dt * topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    const int64_t cid = base + loc;

    if (open_face[cid] <= 0.0f) {
      dst_face[cid] = svel_face[cid];
      continue;
    }

    const float3 p0 = make_float3(float(gx) + ((axis == 0) ? 0.0f : 0.5f),
                                  float(gy) + ((axis == 1) ? 0.0f : 0.5f),
                                  float(gz) + ((axis == 2) ? 0.0f : 0.5f));
    const float3 v0 = d_sample_mac_vel(topo, f, p0, tc, s_nbr27);
    const float3 p_mid = make_float3(p0.x - 0.5f * step_idx * v0.x,
                                     p0.y - 0.5f * step_idx * v0.y,
                                     p0.z - 0.5f * step_idx * v0.z);
    const float3 v_mid = d_sample_mac_vel(topo, f, p_mid, tc, s_nbr27);
    float3 p_back = make_float3(p0.x - step_idx * v_mid.x,
                                p0.y - step_idx * v_mid.y,
                                p0.z - step_idx * v_mid.z);
    p_back = d_clamp_backtrace_idx(topo, f.phi_solid, p_back, tc, s_nbr27);

    float vmin, vmax;
    const float val_sl = d_sample_face_scalar(
        topo, orig_face, open_face, f.phi_solid, axis, p_back, vmin, vmax, tc, s_nbr27);

    const float3 p_fwd_mid = make_float3(p0.x + 0.5f * step_idx * v0.x,
                                         p0.y + 0.5f * step_idx * v0.y,
                                         p0.z + 0.5f * step_idx * v0.z);
    const float3 v_fwd_mid = d_sample_mac_vel(topo, f, p_fwd_mid, tc, s_nbr27);
    float3 p_fwd = make_float3(p0.x + step_idx * v_fwd_mid.x,
                               p0.y + step_idx * v_fwd_mid.y,
                               p0.z + step_idx * v_fwd_mid.z);
    p_fwd = d_clamp_backtrace_idx(topo, f.phi_solid, p_fwd, tc, s_nbr27);
    float fmn, fmx;
    const float val_hat = d_sample_face_scalar(
        topo, fwd_face, open_face, f.phi_solid, axis, p_fwd, fmn, fmx, tc, s_nbr27);
    const float val_mc = val_sl + 0.5f * (orig_face[cid] - val_hat);
    dst_face[cid] = (val_mc >= vmin && val_mc <= vmax) ? val_mc : val_sl;
  }
}

__global__ void k_pyro_reflect_vel(const DevicePyroTopo topo,
                                   const float reflect_coef,
                                   const DevicePyroFields f_proj,
                                   DevicePyroFields f_tilde_to_ref)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int64_t base = int64_t(tid) << 9;
  const float wall_band = 2.5f * fmaxf(topo.dx, 1.0e-5f);
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t cid = base + loc;
    const float r = reflect_coef * d_smoothstep(0.0f, wall_band, f_proj.phi_solid[cid]);
    const float one_plus_r = 1.0f + r;
    f_tilde_to_ref.vel_x[cid] =
        (f_proj.open_x[cid] > 0.0f) ?
            (one_plus_r * f_proj.vel_x[cid] - r * f_tilde_to_ref.vel_x[cid]) :
            f_proj.svel_x[cid];
    f_tilde_to_ref.vel_y[cid] =
        (f_proj.open_y[cid] > 0.0f) ?
            (one_plus_r * f_proj.vel_y[cid] - r * f_tilde_to_ref.vel_y[cid]) :
            f_proj.svel_y[cid];
    f_tilde_to_ref.vel_z[cid] =
        (f_proj.open_z[cid] > 0.0f) ?
            (one_plus_r * f_proj.vel_z[cid] - r * f_tilde_to_ref.vel_z[cid]) :
            f_proj.svel_z[cid];
  }
}

/* -------------------------------------------------------------------- */
/* 4-Level Tile Galerkin MG-PCG Pressure Projection (FP32 + FP64 dots)  */
/* -------------------------------------------------------------------- */

__global__ void k_pyro_pressure_assemble(const DevicePyroTopo topo,
                                         const DevicePyroFields f,
                                         const bool use_target_div,
                                         DevicePyroMgLevel l0,
                                         uint64_t *d_has_dirichlet_count,
                                         int32_t *d_first_active_cell)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float dx2 = topo.dx * topo.dx;
  unsigned int local_dir = 0u;
  int local_first = INT_MAX;
  int local_unif = 1;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const bool active_c = d_cell_in_domain(topo, gx, gy, gz) && (f.phi_solid[cid] > 0.0f);
    if (!active_c) {
      local_unif = 0;
      l0.diag[cid] = 0.0f;
      l0.dir_excess[cid] = 0.0f;
      l0.px[cid] = 0.0f;
      l0.py[cid] = 0.0f;
      l0.pz[cid] = 0.0f;
      l0.rhs[cid] = 0.0f;
      l0.x[cid] = 0.0f;
      l0.r[cid] = 0.0f;
      continue;
    }

    const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
    const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
    const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);
    const int cxm = d_nbr_voxel(topo, tid, lx, ly, lz, -1, 0, 0);
    const int cym = d_nbr_voxel(topo, tid, lx, ly, lz, 0, -1, 0);
    const int czm = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, -1);

    const float ox_m = f.open_x[cid];
    const float oy_m = f.open_y[cid];
    const float oz_m = f.open_z[cid];
    const float ox_p = (cxp >= 0) ? f.open_x[cxp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 2) != 0) &&
                                      (gx + 1 == topo.dom_max_cell.x)) ?
                                         0.0f :
                                         1.0f);
    const float oy_p = (cyp >= 0) ? f.open_y[cyp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 8) != 0) &&
                                      (gy + 1 == topo.dom_max_cell.y)) ?
                                         0.0f :
                                         1.0f);
    const float oz_p = (czp >= 0) ? f.open_z[czp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 32) != 0) &&
                                      (gz + 1 == topo.dom_max_cell.z)) ?
                                         0.0f :
                                         1.0f);

    const bool n_xm_act = (cxm >= 0) && d_cell_in_domain(topo, gx - 1, gy, gz) &&
                          (f.phi_solid[cxm] > 0.0f);
    const bool n_ym_act = (cym >= 0) && d_cell_in_domain(topo, gx, gy - 1, gz) &&
                          (f.phi_solid[cym] > 0.0f);
    const bool n_zm_act = (czm >= 0) && d_cell_in_domain(topo, gx, gy, gz - 1) &&
                          (f.phi_solid[czm] > 0.0f);
    const bool n_xp_act = (cxp >= 0) && d_cell_in_domain(topo, gx + 1, gy, gz) &&
                          (f.phi_solid[cxp] > 0.0f);
    const bool n_yp_act = (cyp >= 0) && d_cell_in_domain(topo, gx, gy + 1, gz) &&
                          (f.phi_solid[cyp] > 0.0f);
    const bool n_zp_act = (czp >= 0) && d_cell_in_domain(topo, gx, gy, gz + 1) &&
                          (f.phi_solid[czp] > 0.0f);

    float dir = 0.0f;
    if (!n_xm_act) {
      dir += ox_m;
    }
    if (!n_ym_act) {
      dir += oy_m;
    }
    if (!n_zm_act) {
      dir += oz_m;
    }
    if (!n_xp_act) {
      dir += ox_p;
    }
    if (!n_yp_act) {
      dir += oy_p;
    }
    if (!n_zp_act) {
      dir += oz_p;
    }

    const float px_val = n_xp_act ? ox_p : 0.0f;
    const float py_val = n_yp_act ? oy_p : 0.0f;
    const float pz_val = n_zp_act ? oz_p : 0.0f;
    const float diag_val = ox_m + oy_m + oz_m + ox_p + oy_p + oz_p;

    const float u_m = ox_m * f.vel_x[cid] + (1.0f - ox_m) * f.svel_x[cid];
    const float v_m = oy_m * f.vel_y[cid] + (1.0f - oy_m) * f.svel_y[cid];
    const float w_m = oz_m * f.vel_z[cid] + (1.0f - oz_m) * f.svel_z[cid];
    const float u_p = (cxp >= 0) ? (ox_p * f.vel_x[cxp] + (1.0f - ox_p) * f.svel_x[cxp]) : 0.0f;
    const float v_p = (cyp >= 0) ? (oy_p * f.vel_y[cyp] + (1.0f - oy_p) * f.svel_y[cyp]) : 0.0f;
    const float w_p = (czp >= 0) ? (oz_p * f.vel_z[czp] + (1.0f - oz_p) * f.svel_z[czp]) : 0.0f;

    const float div_u = ((u_p - u_m) + (v_p - v_m) + (w_p - w_m)) * topo.inv_dx;
    l0.rhs[cid] = ((use_target_div ? f.divergence[cid] : 0.0f) - div_u) * dx2;
    l0.diag[cid] = diag_val;
    l0.dir_excess[cid] = dir;
    l0.px[cid] = px_val;
    l0.py[cid] = py_val;
    l0.pz[cid] = pz_val;
    l0.x[cid] = (diag_val > 0.0f) ? f.pressure[cid] : 0.0f;

    if (!(diag_val == 6.0f && px_val == 1.0f && py_val == 1.0f && pz_val == 1.0f && n_xm_act &&
          n_ym_act && n_zm_act && ox_m == 1.0f && oy_m == 1.0f && oz_m == 1.0f))
    {
      local_unif = 0;
    }

    if (dir > 0.0f) {
      local_dir = 1u;
    }
    if (diag_val > 0.0f) {
      local_first = min(local_first, int(cid));
    }
  }

  const int all_unif = __syncthreads_and(local_unif);
  if (threadIdx.x == 0 && l0.tile_uniform != nullptr) {
    l0.tile_uniform[tid] = uint8_t(all_unif ? 1 : 0);
  }

  if (local_dir != 0u) {
    atomicAdd(reinterpret_cast<unsigned long long *>(d_has_dirichlet_count), 1ULL);
  }
  if (local_first < INT_MAX) {
    atomicMin(d_first_active_cell, local_first);
  }
}

__global__ void k_pyro_apply_pin(DevicePyroMgLevel l0,
                                 const uint64_t *d_has_dirichlet_count,
                                 const int32_t *d_first_active_cell)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (*d_has_dirichlet_count == 0ULL && *d_first_active_cell >= 0 &&
        *d_first_active_cell < INT_MAX)
    {
      const int pin = *d_first_active_cell;
      l0.dir_excess[pin] += 1.0f;
      l0.diag[pin] += 1.0f;
      if (l0.tile_uniform != nullptr) {
        l0.tile_uniform[pin >> 9] = 0u;
      }
    }
  }
}

__global__ void k_pyro_pressure_rhs_only(const DevicePyroTopo topo,
                                         const DevicePyroFields f,
                                         const bool use_target_div,
                                         const bool warm_start,
                                         DevicePyroMgLevel l0)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_xp, s_yp, s_zp;
  if (threadIdx.x == 0) {
    s_xp = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(1, 0, 0)]);
    s_yp = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 1, 0)]);
    s_zp = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, 1)]);
  }
  __syncthreads();

  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float dx2 = topo.dx * topo.dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int64_t cid = base + loc;
    if (l0.diag[cid] <= 0.0f) {
      l0.rhs[cid] = 0.0f;
      l0.x[cid] = 0.0f;
      continue;
    }
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;

    const int cxp = (lx < 7) ? int(cid + 1) :
                               ((s_xp >= 0) ? ((s_xp << 9) | (lz << 6) | (ly << 3)) : -1);
    const int cyp = (ly < 7) ? int(cid + 8) :
                               ((s_yp >= 0) ? ((s_yp << 9) | (lz << 6) | lx) : -1);
    const int czp = (lz < 7) ? int(cid + 64) :
                               ((s_zp >= 0) ? ((s_zp << 9) | (ly << 3) | lx) : -1);

    const float ox_m = f.open_x[cid];
    const float oy_m = f.open_y[cid];
    const float oz_m = f.open_z[cid];
    const float ox_p = (cxp >= 0) ? f.open_x[cxp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 2) != 0) &&
                                      (gx + 1 == topo.dom_max_cell.x)) ?
                                         0.0f :
                                         1.0f);
    const float oy_p = (cyp >= 0) ? f.open_y[cyp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 8) != 0) &&
                                      (gy + 1 == topo.dom_max_cell.y)) ?
                                         0.0f :
                                         1.0f);
    const float oz_p = (czp >= 0) ? f.open_z[czp] :
                                    ((topo.clip_to_domain && ((topo.closed_mask & 32) != 0) &&
                                      (gz + 1 == topo.dom_max_cell.z)) ?
                                         0.0f :
                                         1.0f);

    const float u_m = ox_m * f.vel_x[cid] + (1.0f - ox_m) * f.svel_x[cid];
    const float v_m = oy_m * f.vel_y[cid] + (1.0f - oy_m) * f.svel_y[cid];
    const float w_m = oz_m * f.vel_z[cid] + (1.0f - oz_m) * f.svel_z[cid];
    const float u_p = (cxp >= 0) ? (ox_p * f.vel_x[cxp] + (1.0f - ox_p) * f.svel_x[cxp]) : 0.0f;
    const float v_p = (cyp >= 0) ? (oy_p * f.vel_y[cyp] + (1.0f - oy_p) * f.svel_y[cyp]) : 0.0f;
    const float w_p = (czp >= 0) ? (oz_p * f.vel_z[czp] + (1.0f - oz_p) * f.svel_z[czp]) : 0.0f;

    const float div_u = ((u_p - u_m) + (v_p - v_m) + (w_p - w_m)) * topo.inv_dx;
    l0.rhs[cid] = ((use_target_div ? f.divergence[cid] : 0.0f) - div_u) * dx2;
    l0.x[cid] = warm_start ? f.pressure[cid] : 0.0f;
  }
}

__global__ void k_pyro_mg_coarsen_level(const DevicePyroTopo topo,
                                        const DevicePyroMgLevel fine,
                                        DevicePyroMgLevel coarse)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int fd = fine.dim;
  const int cd = coarse.dim;
  const int64_t f_base = int64_t(tid) * fine.voxels;
  const int64_t c_base = int64_t(tid) * coarse.voxels;

  auto f_loc = [&](const int x, const int y, const int z) { return (z * fd + y) * fd + x; };

  for (int c_idx = threadIdx.x; c_idx < coarse.voxels; c_idx += blockDim.x) {
    const int cx = c_idx % cd;
    const int cy = (c_idx / cd) % cd;
    const int cz = c_idx / (cd * cd);
    const int fx0 = cx * 2;
    const int fy0 = cy * 2;
    const int fz0 = cz * 2;

    float dir_sum = 0.0f;
    float px_sum = 0.0f;
    float py_sum = 0.0f;
    float pz_sum = 0.0f;

    for (int dk = 0; dk < 2; ++dk) {
      for (int dj = 0; dj < 2; ++dj) {
        for (int di = 0; di < 2; ++di) {
          const int64_t fid = f_base + f_loc(fx0 + di, fy0 + dj, fz0 + dk);
          dir_sum += fine.dir_excess[fid];
          if (di == 1) {
            px_sum += fine.px[fid];
          }
          if (dj == 1) {
            py_sum += fine.py[fid];
          }
          if (dk == 1) {
            pz_sum += fine.pz[fid];
          }
        }
      }
    }

    const int64_t cid = c_base + c_idx;
    coarse.dir_excess[cid] = dir_sum;
    coarse.px[cid] = px_sum;
    coarse.py[cid] = py_sum;
    coarse.pz[cid] = pz_sum;
    coarse.rhs[cid] = 0.0f;
    coarse.x[cid] = 0.0f;
    coarse.r[cid] = 0.0f;
  }
}

__global__ void k_pyro_mg_finalize_coarse_diag(const DevicePyroTopo topo, DevicePyroMgLevel lvl)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int d = lvl.dim;
  const int64_t base = int64_t(tid) * lvl.voxels;

  for (int idx = threadIdx.x; idx < lvl.voxels; idx += blockDim.x) {
    const int cx = idx % d;
    const int cy = (idx / d) % d;
    const int cz = idx / (d * d);
    const int64_t cid = base + idx;

    float diag = lvl.dir_excess[cid] + lvl.px[cid] + lvl.py[cid] + lvl.pz[cid];
    if (cx > 0) {
      diag += lvl.px[base + (cz * d + cy) * d + (cx - 1)];
    }
    else {
      const int nx = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(-1, 0, 0)]);
      if (nx >= 0) {
        diag += lvl.px[int64_t(nx) * lvl.voxels + (cz * d + cy) * d + (d - 1)];
      }
    }
    if (cy > 0) {
      diag += lvl.py[base + (cz * d + (cy - 1)) * d + cx];
    }
    else {
      const int ny = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, -1, 0)]);
      if (ny >= 0) {
        diag += lvl.py[int64_t(ny) * lvl.voxels + (cz * d + (d - 1)) * d + cx];
      }
    }
    if (cz > 0) {
      diag += lvl.pz[base + ((cz - 1) * d + cy) * d + cx];
    }
    else {
      const int nz = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, -1)]);
      if (nz >= 0) {
        diag += lvl.pz[int64_t(nz) * lvl.voxels + ((d - 1) * d + cy) * d + cx];
      }
    }
    lvl.diag[cid] = diag;
  }
}

__global__ void k_pyro_mg_build_flat_rb(const DevicePyroTopo topo,
                                      const DevicePyroMgLevel lvl,
                                      DevicePyroFlatMgLevel flat)
{
  const int64_t total = int64_t(topo.num_tiles) * lvl.voxels;
  const int64_t gid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total) {
    return;
  }
  const float diag = lvl.diag[gid];
  if (diag <= 0.0f) {
    return;
  }
  const int d = lvl.dim;
  const int tid = int(gid / lvl.voxels);
  const int idx = int(gid - int64_t(tid) * lvl.voxels);
  const int cx = idx % d;
  const int cy = (idx / d) % d;
  const int cz = idx / (d * d);
  const int3 tc = topo.tile_coords[tid];
  const int base_parity = (d == 1) ? ((tc.x ^ tc.y ^ tc.z) & 1) : 0;
  const int par = (base_parity ^ cx ^ cy ^ cz) & 1;

  int32_t nb[6];
  float w[6];

  auto resolve_pos = [&](const float pw, const int cond, const int64_t inside_nid,
                         const int ox, const int oy, const int oz, const int b_off,
                         int32_t &r_nb, float &r_w) {
    if (pw > 0.0f) {
      int64_t nid = -1;
      if (cond) {
        nid = inside_nid;
      }
      else {
        const int nt = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(ox, oy, oz)]);
        if (nt >= 0) {
          nid = int64_t(nt) * lvl.voxels + b_off;
        }
      }
      if (nid >= 0) {
        r_nb = int32_t(nid);
        r_w = pw;
        return;
      }
    }
    r_nb = -1;
    r_w = 0.0f;
  };

  auto resolve_neg = [&](const float *arr, const int cond, const int64_t inside_nid,
                         const int ox, const int oy, const int oz, const int b_off,
                         int32_t &r_nb, float &r_w) {
    int64_t nid = -1;
    if (cond) {
      nid = inside_nid;
    }
    else {
      const int nt = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(ox, oy, oz)]);
      if (nt >= 0) {
        nid = int64_t(nt) * lvl.voxels + b_off;
      }
    }
    if (nid >= 0) {
      const float pw = arr[nid];
      if (pw > 0.0f) {
        r_nb = int32_t(nid);
        r_w = pw;
        return;
      }
    }
    r_nb = -1;
    r_w = 0.0f;
  };

  resolve_pos(lvl.px[gid], cx + 1 < d, gid + 1, 1, 0, 0, (cz * d + cy) * d, nb[0], w[0]);
  resolve_pos(lvl.py[gid], cy + 1 < d, gid + d, 0, 1, 0, (cz * d) * d + cx, nb[1], w[1]);
  resolve_pos(lvl.pz[gid], cz + 1 < d, gid + d * d, 0, 0, 1, cy * d + cx, nb[2], w[2]);
  resolve_neg(lvl.px, cx > 0, gid - 1, -1, 0, 0, (cz * d + cy) * d + (d - 1), nb[3], w[3]);
  resolve_neg(lvl.py, cy > 0, gid - d, 0, -1, 0, (cz * d + (d - 1)) * d + cx, nb[4], w[4]);
  resolve_neg(lvl.pz, cz > 0, gid - d * d, 0, 0, -1, ((d - 1) * d + cy) * d + cx, nb[5], w[5]);

  const int slot = atomicAdd(&flat.d_counts[par], 1);
  if (slot >= flat.capacity) {
    return;
  }
  int32_t *cids = (par == 0) ? flat.red_cids : flat.black_cids;
  float *inv_d = (par == 0) ? flat.red_inv_diag : flat.black_inv_diag;
  int32_t *nbr6 = (par == 0) ? flat.red_nbr6 : flat.black_nbr6;
  float *w6 = (par == 0) ? flat.red_w6 : flat.black_w6;

  cids[slot] = int32_t(gid);
  inv_d[slot] = 1.0f / diag;
  const int64_t b6 = int64_t(slot) * 6;
  for (int k = 0; k < 6; ++k) {
    nbr6[b6 + k] = nb[k];
    w6[b6 + k] = w[k];
  }
}

/* Shared-memory 10x10x10 L0 tile brick loader (512 interior + 384 halo floats). */
__device__ __forceinline__ void d_mg_l0_load_smem10(const float *vec,
                                                    const int64_t base,
                                                    const int s_nbr6[6],
                                                    float s_v[1000])
{
  for (int loc = threadIdx.x; loc < 512; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = loc >> 6;
    s_v[(lz + 1) * 100 + (ly + 1) * 10 + (lx + 1)] = __ldg(&vec[base + loc]);
  }
  for (int k = threadIdx.x; k < 384; k += blockDim.x) {
    const int face = k >> 6;
    const int sub = k & 63;
    const int u = sub & 7;
    const int v = sub >> 3;
    const int nbr = s_nbr6[face];
    int sidx = 0;
    int loff = 0;
    if (face == 0) {
      sidx = (v + 1) * 100 + (u + 1) * 10;
      loff = (v << 6) | (u << 3) | 7;
    }
    else if (face == 1) {
      sidx = (v + 1) * 100 + (u + 1) * 10 + 9;
      loff = (v << 6) | (u << 3);
    }
    else if (face == 2) {
      sidx = (v + 1) * 100 + (u + 1);
      loff = (v << 6) | (7 << 3) | u;
    }
    else if (face == 3) {
      sidx = (v + 1) * 100 + 90 + (u + 1);
      loff = (v << 6) | u;
    }
    else if (face == 4) {
      sidx = (v + 1) * 10 + (u + 1);
      loff = (7 << 6) | (v << 3) | u;
    }
    else {
      sidx = 900 + (v + 1) * 10 + (u + 1);
      loff = (v << 3) | u;
    }
    s_v[sidx] = (nbr >= 0) ? __ldg(&vec[(int64_t(nbr) << 9) + loff]) : 0.0f;
  }
}

__device__ __forceinline__ float d_mg_l0_smem_flux_sum(const DevicePyroMgLevel &l0,
                                                       const float s_v[1000],
                                                       const int s_nbr6[6],
                                                       const int64_t cid,
                                                       const int sc,
                                                       const int lx,
                                                       const int ly,
                                                       const int lz)
{
  float sum = 0.0f;
  const float wxp = l0.px[cid];
  if (wxp > 0.0f) {
    sum += wxp * s_v[sc + 1];
  }
  const float wyp = l0.py[cid];
  if (wyp > 0.0f) {
    sum += wyp * s_v[sc + 10];
  }
  const float wzp = l0.pz[cid];
  if (wzp > 0.0f) {
    sum += wzp * s_v[sc + 100];
  }
  {
    const int64_t nid = (lx > 0) ? (cid - 1) :
                                   ((s_nbr6[0] >= 0) ? ((int64_t(s_nbr6[0]) << 9) | (lz << 6) | (ly << 3) | 7) : -1);
    if (nid >= 0) {
      const float wxm = l0.px[nid];
      if (wxm > 0.0f) {
        sum += wxm * s_v[sc - 1];
      }
    }
  }
  {
    const int64_t nid = (ly > 0) ? (cid - 8) :
                                   ((s_nbr6[2] >= 0) ? ((int64_t(s_nbr6[2]) << 9) | (lz << 6) | (7 << 3) | lx) : -1);
    if (nid >= 0) {
      const float wym = l0.py[nid];
      if (wym > 0.0f) {
        sum += wym * s_v[sc - 10];
      }
    }
  }
  {
    const int64_t nid = (lz > 0) ? (cid - 64) :
                                   ((s_nbr6[4] >= 0) ? ((int64_t(s_nbr6[4]) << 9) | (7 << 6) | (ly << 3) | lx) : -1);
    if (nid >= 0) {
      const float wzm = l0.pz[nid];
      if (wzm > 0.0f) {
        sum += wzm * s_v[sc - 100];
      }
    }
  }
  return sum;
}

/* Direct-offset + shared tile-neighbor helper for L0 (dim = 8, 512 voxels/tile). */
__device__ __forceinline__ float d_mg_l0_neighbor_flux_sum(const DevicePyroMgLevel &l0,
                                                            const float *vec,
                                                            const int s_nbr6[6],
                                                            const int64_t cid,
                                                            const int lx,
                                                            const int ly,
                                                            const int lz)
{
  float sum = 0.0f;
  const float wxp = l0.px[cid];
  if (wxp > 0.0f) {
    const int64_t nid = (lx < 7) ? (cid + 1) :
                                   ((s_nbr6[1] >= 0) ? ((int64_t(s_nbr6[1]) << 9) | (lz << 6) | (ly << 3)) : -1);
    if (nid >= 0) {
      sum += wxp * vec[nid];
    }
  }
  const float wyp = l0.py[cid];
  if (wyp > 0.0f) {
    const int64_t nid = (ly < 7) ? (cid + 8) :
                                   ((s_nbr6[3] >= 0) ? ((int64_t(s_nbr6[3]) << 9) | (lz << 6) | lx) : -1);
    if (nid >= 0) {
      sum += wyp * vec[nid];
    }
  }
  const float wzp = l0.pz[cid];
  if (wzp > 0.0f) {
    const int64_t nid = (lz < 7) ? (cid + 64) :
                                   ((s_nbr6[5] >= 0) ? ((int64_t(s_nbr6[5]) << 9) | (ly << 3) | lx) : -1);
    if (nid >= 0) {
      sum += wzp * vec[nid];
    }
  }
  {
    const int64_t nid = (lx > 0) ? (cid - 1) :
                                   ((s_nbr6[0] >= 0) ? ((int64_t(s_nbr6[0]) << 9) | (lz << 6) | (ly << 3) | 7) : -1);
    if (nid >= 0) {
      const float wxm = l0.px[nid];
      if (wxm > 0.0f) {
        sum += wxm * vec[nid];
      }
    }
  }
  {
    const int64_t nid = (ly > 0) ? (cid - 8) :
                                   ((s_nbr6[2] >= 0) ? ((int64_t(s_nbr6[2]) << 9) | (lz << 6) | (7 << 3) | lx) : -1);
    if (nid >= 0) {
      const float wym = l0.py[nid];
      if (wym > 0.0f) {
        sum += wym * vec[nid];
      }
    }
  }
  {
    const int64_t nid = (lz > 0) ? (cid - 64) :
                                   ((s_nbr6[4] >= 0) ? ((int64_t(s_nbr6[4]) << 9) | (7 << 6) | (ly << 3) | lx) : -1);
    if (nid >= 0) {
      const float wzm = l0.pz[nid];
      if (wzm > 0.0f) {
        sum += wzm * vec[nid];
      }
    }
  }
  return sum;
}

/* Generic stencil access helper for any MG level (dim = 8, 4, 2, 1). */
__device__ __forceinline__ float d_mg_neighbor_flux_sum(const DevicePyroTopo &topo,
                                                        const DevicePyroMgLevel &lvl,
                                                        const float *vec,
                                                        const int tid,
                                                        const int cx,
                                                        const int cy,
                                                        const int cz)
{
  const int d = lvl.dim;
  const int64_t base = int64_t(tid) * lvl.voxels;
  const int64_t cid = base + (cz * d + cy) * d + cx;

  float sum = 0.0f;

  /* +X, +Y, +Z */
  if (lvl.px[cid] > 0.0f) {
    const int64_t nid = (cx + 1 < d) ? (cid + 1) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(1, 0, 0)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(1, 0, 0)])) *
                                     lvl.voxels +
                                 (cz * d + cy) * d :
                             -1);
    if (nid >= 0) {
      sum += lvl.px[cid] * vec[nid];
    }
  }
  if (lvl.py[cid] > 0.0f) {
    const int64_t nid = (cy + 1 < d) ? (cid + d) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 1, 0)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 1, 0)])) *
                                     lvl.voxels +
                                 (cz * d) * d + cx :
                             -1);
    if (nid >= 0) {
      sum += lvl.py[cid] * vec[nid];
    }
  }
  if (lvl.pz[cid] > 0.0f) {
    const int64_t nid = (cz + 1 < d) ? (cid + d * d) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, 1)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, 1)])) *
                                     lvl.voxels +
                                 cy * d + cx :
                             -1);
    if (nid >= 0) {
      sum += lvl.pz[cid] * vec[nid];
    }
  }

  /* -X, -Y, -Z */
  {
    const int64_t nid = (cx > 0) ? (cid - 1) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(-1, 0, 0)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(-1, 0, 0)])) *
                                     lvl.voxels +
                                 (cz * d + cy) * d + (d - 1) :
                             -1);
    if (nid >= 0 && lvl.px[nid] > 0.0f) {
      sum += lvl.px[nid] * vec[nid];
    }
  }
  {
    const int64_t nid = (cy > 0) ? (cid - d) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, -1, 0)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, -1, 0)])) *
                                     lvl.voxels +
                                 (cz * d + (d - 1)) * d + cx :
                             -1);
    if (nid >= 0 && lvl.py[nid] > 0.0f) {
      sum += lvl.py[nid] * vec[nid];
    }
  }
  {
    const int64_t nid = (cz > 0) ? (cid - d * d) :
                        ((__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, -1)]) >= 0) ?
                             int64_t(__ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, -1)])) *
                                     lvl.voxels +
                                 ((d - 1) * d + cy) * d + cx :
                             -1);
    if (nid >= 0 && lvl.pz[nid] > 0.0f) {
      sum += lvl.pz[nid] * vec[nid];
    }
  }
  return sum;
}

__device__ __forceinline__ void d_mg_spmv_range(const DevicePyroTopo &topo,
                                                const DevicePyroMgLevel &lvl,
                                                const float *in_vec,
                                                float *out_vec,
                                                const int start_tid,
                                                const int stride_tid)
{
  const int d = lvl.dim;
  if (d == 8) {
    __shared__ int s_nbr6[6];
    __shared__ int s_unif;
    __shared__ float s_v[1000];
    for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
      if (threadIdx.x < 6) {
        const int off[6] = {d_nbr27_idx(-1, 0, 0),
                            d_nbr27_idx(1, 0, 0),
                            d_nbr27_idx(0, -1, 0),
                            d_nbr27_idx(0, 1, 0),
                            d_nbr27_idx(0, 0, -1),
                            d_nbr27_idx(0, 0, 1)};
        s_nbr6[threadIdx.x] = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + off[threadIdx.x]]);
      }
      if (threadIdx.x == 0) {
        s_unif = (lvl.tile_uniform != nullptr && lvl.tile_uniform[tid] != 0) ? 1 : 0;
      }
      __syncthreads();
      const int64_t base = int64_t(tid) << 9;
      d_mg_l0_load_smem10(in_vec, base, s_nbr6, s_v);
      __syncthreads();
      if (s_unif) {
        for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
          const int lx = idx & 7;
          const int ly = (idx >> 3) & 7;
          const int lz = idx >> 6;
          const int sc = (lz + 1) * 100 + (ly + 1) * 10 + (lx + 1);
          const float nsum = s_v[sc - 1] + s_v[sc + 1] + s_v[sc - 10] + s_v[sc + 10] +
                             s_v[sc - 100] + s_v[sc + 100];
          out_vec[base + idx] = 6.0f * s_v[sc] - nsum;
        }
      }
      else {
        for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
          const int64_t cid = base + idx;
          const float diag = lvl.diag[cid];
          if (diag <= 0.0f) {
            out_vec[cid] = 0.0f;
            continue;
          }
          const int lx = idx & 7;
          const int ly = (idx >> 3) & 7;
          const int lz = idx >> 6;
          const int sc = (lz + 1) * 100 + (ly + 1) * 10 + (lx + 1);
          const float nsum = d_mg_l0_smem_flux_sum(lvl, s_v, s_nbr6, cid, sc, lx, ly, lz);
          out_vec[cid] = diag * s_v[sc] - nsum;
        }
      }
      __syncthreads();
    }
    return;
  }
  for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
    const int64_t base = int64_t(tid) * lvl.voxels;
    for (int idx = threadIdx.x; idx < lvl.voxels; idx += blockDim.x) {
      const int64_t cid = base + idx;
      const float diag = lvl.diag[cid];
      if (diag <= 0.0f) {
        out_vec[cid] = 0.0f;
        continue;
      }
      const int cx = idx % d;
      const int cy = (idx / d) % d;
      const int cz = idx / (d * d);
      const float nsum = d_mg_neighbor_flux_sum(topo, lvl, in_vec, tid, cx, cy, cz);
      out_vec[cid] = diag * in_vec[cid] - nsum;
    }
  }
}

__device__ __forceinline__ void d_mg_rbgs_color_range(const DevicePyroTopo &topo,
                                                      const DevicePyroMgLevel &lvl,
                                                      float *x_vec,
                                                      const float *rhs_vec,
                                                      const int color,
                                                      const float omega,
                                                      const int start_tid,
                                                      const int stride_tid)
{
  const int d = lvl.dim;
  if (d == 8) {
    __shared__ int s_nbr6[6];
    __shared__ int s_unif;
    __shared__ float s_v[1000];
    for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
      if (threadIdx.x < 6) {
        const int off[6] = {d_nbr27_idx(-1, 0, 0),
                            d_nbr27_idx(1, 0, 0),
                            d_nbr27_idx(0, -1, 0),
                            d_nbr27_idx(0, 1, 0),
                            d_nbr27_idx(0, 0, -1),
                            d_nbr27_idx(0, 0, 1)};
        s_nbr6[threadIdx.x] = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + off[threadIdx.x]]);
      }
      if (threadIdx.x == 0) {
        s_unif = (lvl.tile_uniform != nullptr && lvl.tile_uniform[tid] != 0) ? 1 : 0;
      }
      __syncthreads();
      const int64_t base = int64_t(tid) << 9;
      d_mg_l0_load_smem10(x_vec, base, s_nbr6, s_v);
      __syncthreads();
      if (s_unif) {
        for (int k = threadIdx.x; k < 256; k += blockDim.x) {
          const int ly = (k >> 2) & 7;
          const int lz = (k >> 5) & 7;
          const int lx = ((k & 3) << 1) | ((ly ^ lz ^ color) & 1);
          const int sc = (lz + 1) * 100 + (ly + 1) * 10 + (lx + 1);
          const int64_t cid = base + ((lz << 6) | (ly << 3) | lx);
          const float nsum = s_v[sc - 1] + s_v[sc + 1] + s_v[sc - 10] + s_v[sc + 10] +
                             s_v[sc - 100] + s_v[sc + 100];
          const float x_gs = (rhs_vec[cid] + nsum) * (1.0f / 6.0f);
          x_vec[cid] = (omega == 1.0f) ? x_gs : (s_v[sc] + omega * (x_gs - s_v[sc]));
        }
      }
      else {
        for (int k = threadIdx.x; k < 256; k += blockDim.x) {
          const int ly = (k >> 2) & 7;
          const int lz = (k >> 5) & 7;
          const int lx = ((k & 3) << 1) | ((ly ^ lz ^ color) & 1);
          const int sc = (lz + 1) * 100 + (ly + 1) * 10 + (lx + 1);
          const int64_t cid = base + ((lz << 6) | (ly << 3) | lx);
          const float diag = lvl.diag[cid];
          if (diag <= 0.0f) {
            x_vec[cid] = 0.0f;
            continue;
          }
          const float nsum = d_mg_l0_smem_flux_sum(lvl, s_v, s_nbr6, cid, sc, lx, ly, lz);
          const float x_gs = (rhs_vec[cid] + nsum) / diag;
          x_vec[cid] = (omega == 1.0f) ? x_gs : (s_v[sc] + omega * (x_gs - s_v[sc]));
        }
      }
      __syncthreads();
    }
    return;
  }
  for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
    const int3 tc = topo.tile_coords[tid];
    const int base_parity = (d == 1) ? ((tc.x ^ tc.y ^ tc.z) & 1) : 0;
    const int64_t base = int64_t(tid) * lvl.voxels;
    for (int idx = threadIdx.x; idx < lvl.voxels; idx += blockDim.x) {
      const int cx = idx % d;
      const int cy = (idx / d) % d;
      const int cz = idx / (d * d);
      const int par = (base_parity ^ cx ^ cy ^ cz) & 1;
      if (par != color) {
        continue;
      }
      const int64_t cid = base + idx;
      const float diag = lvl.diag[cid];
      if (diag <= 0.0f) {
        x_vec[cid] = 0.0f;
        continue;
      }
      const float nsum = d_mg_neighbor_flux_sum(topo, lvl, x_vec, tid, cx, cy, cz);
      const float x_gs = (rhs_vec[cid] + nsum) / diag;
      x_vec[cid] = (omega == 1.0f) ? x_gs : (x_vec[cid] + omega * (x_gs - x_vec[cid]));
    }
  }
}

__device__ __forceinline__ void d_mg_flat_rbgs_color(const DevicePyroFlatMgLevel &flat,
                                                     float *x_vec,
                                                     const float *rhs_vec,
                                                     const int color,
                                                     const float omega)
{
  const int g_tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int g_stride = int(gridDim.x) * int(blockDim.x);
  const int count = min(flat.d_counts[color], flat.capacity);
  const int32_t *cids = (color == 0) ? flat.red_cids : flat.black_cids;
  const float *inv_d = (color == 0) ? flat.red_inv_diag : flat.black_inv_diag;
  const int32_t *nbrs = (color == 0) ? flat.red_nbr6 : flat.black_nbr6;
  const float *ws = (color == 0) ? flat.red_w6 : flat.black_w6;

  for (int k = g_tid; k < count; k += g_stride) {
    const int32_t cid = cids[k];
    float sum = rhs_vec[cid];
    const int64_t b6 = int64_t(k) * 6;
#pragma unroll
    for (int d = 0; d < 6; ++d) {
      const int32_t nb = nbrs[b6 + d];
      if (nb >= 0) {
        sum += ws[b6 + d] * x_vec[nb];
      }
    }
    const float x_gs = sum * inv_d[k];
    x_vec[cid] = (omega == 1.0f) ? x_gs : (x_vec[cid] + omega * (x_gs - x_vec[cid]));
  }
}

__device__ __forceinline__ void d_mg_restrict_flat(const DevicePyroTopo &topo,
                                                   const DevicePyroMgLevel &fine,
                                                   DevicePyroMgLevel &coarse,
                                                   const float *x_fine,
                                                   const float *rhs_fine)
{
  const int fd = fine.dim;
  const int cd = coarse.dim;
  const int total_c = topo.num_tiles * coarse.voxels;
  const int g_tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int g_stride = int(gridDim.x) * int(blockDim.x);

  for (int c_gid = g_tid; c_gid < total_c; c_gid += g_stride) {
    const int tid = c_gid / coarse.voxels;
    const int c_idx = c_gid - tid * coarse.voxels;
    const int cx = c_idx % cd;
    const int cy = (c_idx / cd) % cd;
    const int cz = c_idx / (cd * cd);
    const int fx0 = cx * 2;
    const int fy0 = cy * 2;
    const int fz0 = cz * 2;
    const int64_t f_base = int64_t(tid) * fine.voxels;

    int nbr6_local[6];
    if (fd == 8) {
      nbr6_local[0] = (fx0 == 0) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(-1, 0, 0)]) : -2;
      nbr6_local[1] = (fx0 + 1 == 7) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(1, 0, 0)]) : -2;
      nbr6_local[2] = (fy0 == 0) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, -1, 0)]) : -2;
      nbr6_local[3] = (fy0 + 1 == 7) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 1, 0)]) : -2;
      nbr6_local[4] = (fz0 == 0) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, -1)]) : -2;
      nbr6_local[5] = (fz0 + 1 == 7) ? __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + d_nbr27_idx(0, 0, 1)]) : -2;
    }

    float r_sum = 0.0f;
    for (int dk = 0; dk < 2; ++dk) {
      for (int dj = 0; dj < 2; ++dj) {
        for (int di = 0; di < 2; ++di) {
          const int fx = fx0 + di;
          const int fy = fy0 + dj;
          const int fz = fz0 + dk;
          const int64_t fid = f_base + (fz * fd + fy) * fd + fx;
          const float diag = fine.diag[fid];
          if (diag > 0.0f) {
            const float nsum = (fd == 8) ?
                                   d_mg_l0_neighbor_flux_sum(fine, x_fine, nbr6_local, fid, fx, fy, fz) :
                                   d_mg_neighbor_flux_sum(topo, fine, x_fine, tid, fx, fy, fz);
            r_sum += rhs_fine[fid] - (diag * x_fine[fid] - nsum);
          }
        }
      }
    }
    coarse.rhs[c_gid] = r_sum;
    coarse.x[c_gid] = 0.0f;
  }
}

__device__ __forceinline__ void d_mg_prolongate_add_flat(const DevicePyroTopo &topo,
                                                         const DevicePyroMgLevel &coarse,
                                                         const DevicePyroMgLevel &fine,
                                                         float *x_fine)
{
  const int fd = fine.dim;
  const int cd = coarse.dim;
  const int total_f = topo.num_tiles * fine.voxels;
  const int g_tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int g_stride = int(gridDim.x) * int(blockDim.x);

  for (int f_gid = g_tid; f_gid < total_f; f_gid += g_stride) {
    if (fine.diag[f_gid] <= 0.0f) {
      continue;
    }
    const int tid = f_gid / fine.voxels;
    const int f_idx = f_gid - tid * fine.voxels;
    const int fx = f_idx % fd;
    const int fy = (f_idx / fd) % fd;
    const int fz = f_idx / (fd * fd);
    const int cx = fx >> 1;
    const int cy = fy >> 1;
    const int cz = fz >> 1;
    const int64_t cid = int64_t(tid) * coarse.voxels + (cz * cd + cy) * cd + cx;
    x_fine[f_gid] += coarse.x[cid];
  }
}

__device__ __forceinline__ void d_mg_residual_and_restrict_range(const DevicePyroTopo &topo,
                                                                 const DevicePyroMgLevel &fine,
                                                                 DevicePyroMgLevel &coarse,
                                                                 const float *x_fine,
                                                                 const float *rhs_fine,
                                                                 const int start_tid,
                                                                 const int stride_tid)
{
  const int fd = fine.dim;
  const int cd = coarse.dim;
  for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
    const int64_t f_base = int64_t(tid) * fine.voxels;
    const int64_t c_base = int64_t(tid) * coarse.voxels;
    for (int c_idx = threadIdx.x; c_idx < coarse.voxels; c_idx += blockDim.x) {
      const int cx = c_idx % cd;
      const int cy = (c_idx / cd) % cd;
      const int cz = c_idx / (cd * cd);
      const int fx0 = cx * 2;
      const int fy0 = cy * 2;
      const int fz0 = cz * 2;

      float r_sum = 0.0f;
      for (int dk = 0; dk < 2; ++dk) {
        for (int dj = 0; dj < 2; ++dj) {
          for (int di = 0; di < 2; ++di) {
            const int fx = fx0 + di;
            const int fy = fy0 + dj;
            const int fz = fz0 + dk;
            const int64_t fid = f_base + (fz * fd + fy) * fd + fx;
            const float diag = fine.diag[fid];
            if (diag > 0.0f) {
              const float nsum = d_mg_neighbor_flux_sum(topo, fine, x_fine, tid, fx, fy, fz);
              const float res = rhs_fine[fid] - (diag * x_fine[fid] - nsum);
              r_sum += res;
            }
          }
        }
      }
      coarse.rhs[c_base + c_idx] = r_sum;
      coarse.x[c_base + c_idx] = 0.0f;
    }
  }
}

__device__ __forceinline__ void d_mg_prolongate_add_range(const DevicePyroTopo &topo,
                                                          const DevicePyroMgLevel &coarse,
                                                          const DevicePyroMgLevel &fine,
                                                          float *x_fine,
                                                          const int start_tid,
                                                          const int stride_tid)
{
  const int fd = fine.dim;
  const int cd = coarse.dim;
  for (int tid = start_tid; tid < topo.num_tiles; tid += stride_tid) {
    const int64_t f_base = int64_t(tid) * fine.voxels;
    const int64_t c_base = int64_t(tid) * coarse.voxels;
    for (int f_idx = threadIdx.x; f_idx < fine.voxels; f_idx += blockDim.x) {
      const int64_t fid = f_base + f_idx;
      if (fine.diag[fid] <= 0.0f) {
        continue;
      }
      const int fx = f_idx % fd;
      const int fy = (f_idx / fd) % fd;
      const int fz = f_idx / (fd * fd);
      const int cx = fx >> 1;
      const int cy = fy >> 1;
      const int cz = fz >> 1;
      const int64_t cid = c_base + (cz * cd + cy) * cd + cx;
      x_fine[fid] += coarse.x[cid];
    }
  }
}

/* Multi-launch fallback kernels for V-cycle and dot products. */
__global__ void k_pyro_mg_zero_vec(const int n, float *v)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    v[idx] = 0.0f;
  }
}

__global__ void k_pyro_mg_rbgs(const DevicePyroTopo topo,
                               const DevicePyroMgLevel lvl,
                               float *x_vec,
                               const float *rhs_vec,
                               const int color,
                               const float omega)
{
  d_mg_rbgs_color_range(topo, lvl, x_vec, rhs_vec, color, omega, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_mg_restrict(const DevicePyroTopo topo,
                                   const DevicePyroMgLevel fine,
                                   DevicePyroMgLevel coarse,
                                   const float *x_fine,
                                   const float *rhs_fine)
{
  d_mg_residual_and_restrict_range(topo, fine, coarse, x_fine, rhs_fine, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_mg_prolong_add(const DevicePyroTopo topo,
                                      const DevicePyroMgLevel coarse,
                                      const DevicePyroMgLevel fine,
                                      float *x_fine)
{
  d_mg_prolongate_add_range(topo, coarse, fine, x_fine, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_mg_spmv(const DevicePyroTopo topo,
                               const DevicePyroMgLevel l0,
                               const float *in_vec,
                               float *out_vec)
{
  d_mg_spmv_range(topo, l0, in_vec, out_vec, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_pcg_init_residual(const int n,
                                         const float *rhs,
                                         const float *ap,
                                         const float *diag,
                                         float *r,
                                         float *z,
                                         float *p,
                                         double *d_norms)
{
  double local_r2 = 0.0;
  double local_b2 = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const float rv = (diag[i] > 0.0f) ? (rhs[i] - ap[i]) : 0.0f;
    r[i] = rv;
    z[i] = 0.0f;
    p[i] = 0.0f;
    const double dr = double(rv);
    const double db = (diag[i] > 0.0f) ? double(rhs[i]) : 0.0;
    local_r2 += dr * dr;
    local_b2 += db * db;
  }
  /* Warp reduction + atomicAdd(double*, double) native on sm_89 */
  for (int off = 16; off > 0; off >>= 1) {
    local_r2 += __shfl_down_sync(0xFFFFFFFFu, local_r2, off);
    local_b2 += __shfl_down_sync(0xFFFFFFFFu, local_b2, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&d_norms[0], local_r2);
    atomicAdd(&d_norms[1], local_b2);
  }
}

__global__ void k_pyro_pcg_dot_pair(
    const int n, const float *a, const float *b, double *d_out_ab, double *d_out_aa)
{
  double sab = 0.0;
  double saa = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const double da = double(a[i]);
    const double db = double(b[i]);
    sab += da * db;
    saa += da * da;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sab += __shfl_down_sync(0xFFFFFFFFu, sab, off);
    saa += __shfl_down_sync(0xFFFFFFFFu, saa, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (d_out_ab != nullptr) {
      atomicAdd(d_out_ab, sab);
    }
    if (d_out_aa != nullptr) {
      atomicAdd(d_out_aa, saa);
    }
  }
}

__global__ void k_pyro_pcg_update_p(
    const int n, const float *z, float *p, const float beta, const bool first)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    p[i] = first ? z[i] : (z[i] + beta * p[i]);
  }
}

__global__ void k_pyro_pcg_axpy_step(const int n,
                                     float *x,
                                     float *r,
                                     const float *p,
                                     const float *ap,
                                     const float alpha,
                                     double *d_out_r2)
{
  double local_r2 = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    x[i] += alpha * p[i];
    const float rnew = r[i] - alpha * ap[i];
    r[i] = rnew;
    local_r2 += double(rnew) * double(rnew);
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_r2 += __shfl_down_sync(0xFFFFFFFFu, local_r2, off);
  }
  if ((threadIdx.x & 31) == 0 && d_out_r2 != nullptr) {
    atomicAdd(d_out_r2, local_r2);
  }
}

/* Device helper for 1 symmetric Jacobi sweep on flattened coarse level (read x_in -> write x_out). */
__device__ __forceinline__ void d_mg_flat_jacobi_sweep(const DevicePyroFlatMgLevel &fl,
                                                       const float *x_in,
                                                       float *x_out,
                                                       const float *rhs_vec,
                                                       const float omega)
{
  const int g_tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int g_stride = int(gridDim.x) * int(blockDim.x);
  for (int color = 0; color < 2; ++color) {
    const int count = min(fl.d_counts[color], fl.capacity);
    const int32_t *cids = (color == 0) ? fl.red_cids : fl.black_cids;
    const float *inv_d = (color == 0) ? fl.red_inv_diag : fl.black_inv_diag;
    const int32_t *nbrs = (color == 0) ? fl.red_nbr6 : fl.black_nbr6;
    const float *ws = (color == 0) ? fl.red_w6 : fl.black_w6;
    for (int k = g_tid; k < count; k += g_stride) {
      const int32_t cid = cids[k];
      float sum = rhs_vec[cid];
      const int64_t b6 = int64_t(k) * 6;
#pragma unroll
      for (int d = 0; d < 6; ++d) {
        const int32_t nb = nbrs[b6 + d];
        if (nb >= 0) {
          sum += ws[b6 + d] * x_in[nb];
        }
      }
      const float cur = x_in[cid];
      x_out[cid] = cur + omega * (sum * inv_d[k] - cur);
    }
  }
}

/* Gated kernels for CUDA Graph V-cycle + GPU-side PCG iteration. */
__global__ void k_pyro_mg_zero_vec_g(const int n, float *v, const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    v[idx] = 0.0f;
  }
}

__global__ void k_pyro_mg_l0_jacobi_g(
    const int n, const float *diag, const float *r, float *z, const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float d = diag[i];
    z[i] = (d > 0.0f) ? (r[i] / d) : 0.0f;
  }
}

__global__ void k_pyro_mg_rbgs_g(const DevicePyroTopo topo,
                                 const DevicePyroMgLevel lvl,
                                 float *x_vec,
                                 const float *rhs_vec,
                                 const int color,
                                 const float omega,
                                 const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_rbgs_color_range(topo, lvl, x_vec, rhs_vec, color, omega, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_mg_flat_rbgs_g(const DevicePyroFlatMgLevel fl,
                                      float *x_vec,
                                      const float *rhs_vec,
                                      const int color,
                                      const float omega,
                                      const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_flat_rbgs_color(fl, x_vec, rhs_vec, color, omega);
}

__global__ void k_pyro_mg_flat_jacobi_g(const DevicePyroFlatMgLevel fl,
                                        const float *x_in,
                                        float *x_out,
                                        const float *rhs_vec,
                                        const float omega,
                                        const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_flat_jacobi_sweep(fl, x_in, x_out, rhs_vec, omega);
}

__global__ void k_pyro_mg_restrict_flat_g(const DevicePyroTopo topo,
                                          const DevicePyroMgLevel fine,
                                          DevicePyroMgLevel coarse,
                                          const float *x_fine,
                                          const float *rhs_fine,
                                          const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_restrict_flat(topo, fine, coarse, x_fine, rhs_fine);
}

/* Specialized Down-L0 initializer (fuses zero(z0) + red RBGS(0) from zero initial guess). */
__global__ void k_pyro_mg_l0_down_init_red_g(const DevicePyroTopo topo,
                                             const DevicePyroMgLevel l0,
                                             float *z0,
                                             const float *r_vec,
                                             const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const bool unif = (l0.tile_uniform != nullptr && l0.tile_uniform[tid] != 0);
  const int64_t base = int64_t(tid) << 9;
  for (int loc = threadIdx.x; loc < 512; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = loc >> 6;
    const int64_t cid = base + loc;
    if (((lx ^ ly ^ lz) & 1) == 0) {
      const float rv = r_vec[cid];
      if (unif) {
        z0[cid] = rv * (1.0f / 6.0f);
      }
      else {
        const float d = l0.diag[cid];
        z0[cid] = (d > 0.0f) ? (rv / d) : 0.0f;
      }
    }
    else {
      z0[cid] = 0.0f;
    }
  }
}

/* SMEM-cached L0 -> L1 restriction (1 CTA per tile, zero DRAM neighbor reads). */
__global__ void k_pyro_mg_l0_restrict_flat_g(const DevicePyroTopo topo,
                                             const DevicePyroMgLevel l0,
                                             DevicePyroMgLevel l1,
                                             const float *x0,
                                             const float *r0,
                                             const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  __shared__ int s_nbr6[6];
  __shared__ int s_unif;
  __shared__ float s_v[1000];
  if (threadIdx.x < 6) {
    const int off[6] = {d_nbr27_idx(-1, 0, 0),
                        d_nbr27_idx(1, 0, 0),
                        d_nbr27_idx(0, -1, 0),
                        d_nbr27_idx(0, 1, 0),
                        d_nbr27_idx(0, 0, -1),
                        d_nbr27_idx(0, 0, 1)};
    s_nbr6[threadIdx.x] = __ldg(&topo.tile_nbr27[tid * PYRO_DEV_NBR27 + off[threadIdx.x]]);
  }
  if (threadIdx.x == 0) {
    s_unif = (l0.tile_uniform != nullptr && l0.tile_uniform[tid] != 0) ? 1 : 0;
  }
  __syncthreads();
  const int64_t base = int64_t(tid) << 9;
  d_mg_l0_load_smem10(x0, base, s_nbr6, s_v);
  __syncthreads();

  if (threadIdx.x < 64) {
    const int c_idx = threadIdx.x;
    const int cx = c_idx & 3;
    const int cy = (c_idx >> 2) & 3;
    const int cz = c_idx >> 4;
    const int fx0 = cx << 1;
    const int fy0 = cy << 1;
    const int fz0 = cz << 1;
    float r_sum = 0.0f;
    if (s_unif) {
#pragma unroll
      for (int dk = 0; dk < 2; ++dk) {
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) {
#pragma unroll
          for (int di = 0; di < 2; ++di) {
            const int fx = fx0 + di;
            const int fy = fy0 + dj;
            const int fz = fz0 + dk;
            const int64_t fid = base + ((fz << 6) | (fy << 3) | fx);
            const int sc = (fz + 1) * 100 + (fy + 1) * 10 + (fx + 1);
            const float nsum = s_v[sc - 1] + s_v[sc + 1] + s_v[sc - 10] + s_v[sc + 10] +
                               s_v[sc - 100] + s_v[sc + 100];
            r_sum += r0[fid] - (6.0f * s_v[sc] - nsum);
          }
        }
      }
    }
    else {
      for (int dk = 0; dk < 2; ++dk) {
        for (int dj = 0; dj < 2; ++dj) {
          for (int di = 0; di < 2; ++di) {
            const int fx = fx0 + di;
            const int fy = fy0 + dj;
            const int fz = fz0 + dk;
            const int64_t fid = base + ((fz << 6) | (fy << 3) | fx);
            const float diag = l0.diag[fid];
            if (diag > 0.0f) {
              const int sc = (fz + 1) * 100 + (fy + 1) * 10 + (fx + 1);
              const float nsum = d_mg_l0_smem_flux_sum(l0, s_v, s_nbr6, fid, sc, fx, fy, fz);
              r_sum += r0[fid] - (diag * s_v[sc] - nsum);
            }
          }
        }
      }
    }
    const int64_t c_gid = (int64_t(tid) << 6) + c_idx;
    l1.rhs[c_gid] = r_sum;
    l1.x[c_gid] = 0.0f;
  }
}

__global__ void k_pyro_mg_l0_prolong_flat_g(const DevicePyroTopo topo,
                                            const DevicePyroMgLevel l1,
                                            const DevicePyroMgLevel l0,
                                            float *z0,
                                            const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const bool unif = (l0.tile_uniform != nullptr && l0.tile_uniform[tid] != 0);
  const int64_t f_base = int64_t(tid) << 9;
  const int64_t c_base = int64_t(tid) << 6;
  for (int loc = threadIdx.x; loc < 512; loc += blockDim.x) {
    const int64_t cid = f_base + loc;
    if (unif || l0.diag[cid] > 0.0f) {
      const int c_idx = ((loc >> 7) << 4) | (((loc >> 4) & 3) << 2) | ((loc >> 1) & 3);
      z0[cid] += l1.x[c_base + c_idx];
    }
  }
}

__global__ void k_pyro_mg_prolong_flat_g(const DevicePyroTopo topo,
                                         const DevicePyroMgLevel coarse,
                                         const DevicePyroMgLevel fine,
                                         float *x_fine,
                                         const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_prolongate_add_flat(topo, coarse, fine, x_fine);
}

/* Single-CTA Shared-Memory L3 RBGS solver: zero grid.sync(), 20ns __syncthreads() (up to 8192 tiles). */
__global__ void k_pyro_mg_l3_single_cta_g(const int num_tiles,
                                          const DevicePyroFlatMgLevel fl3,
                                          float *x3,
                                          const float *rhs3,
                                          const int half_sweeps,
                                          const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  __shared__ float s_x[8192];
  for (int i = threadIdx.x; i < num_tiles; i += blockDim.x) {
    s_x[i] = 0.0f;
  }
  __syncthreads();

  auto sweep_color = [&](const int color) {
    const int count = min(fl3.d_counts[color], fl3.capacity);
    const int32_t *cids = (color == 0) ? fl3.red_cids : fl3.black_cids;
    const float *inv_d = (color == 0) ? fl3.red_inv_diag : fl3.black_inv_diag;
    const int32_t *nbrs = (color == 0) ? fl3.red_nbr6 : fl3.black_nbr6;
    const float *ws = (color == 0) ? fl3.red_w6 : fl3.black_w6;
    for (int k = threadIdx.x; k < count; k += blockDim.x) {
      const int32_t cid = cids[k];
      float sum = rhs3[cid];
      const int64_t b6 = int64_t(k) * 6;
#pragma unroll
      for (int d = 0; d < 6; ++d) {
        const int32_t nb = nbrs[b6 + d];
        if (nb >= 0) {
          sum += ws[b6 + d] * s_x[nb];
        }
      }
      s_x[cid] = sum * inv_d[k];
    }
    __syncthreads();
  };

  for (int s = 0; s < half_sweeps; ++s) {
    sweep_color(0);
    sweep_color(1);
  }
  for (int s = 0; s < half_sweeps; ++s) {
    sweep_color(1);
    sweep_color(0);
  }
  for (int i = threadIdx.x; i < num_tiles; i += blockDim.x) {
    x3[i] = s_x[i];
  }
}

/* Single-CTA Shared-Memory L3 Chebyshev-Jacobi solver (dynamic shared memory: 2 * num_tiles * 4B). */
__global__ void k_pyro_mg_l3_cheb_single_cta_g(const int num_tiles,
                                               const DevicePyroFlatMgLevel fl3,
                                               float *x3,
                                               const float *rhs3,
                                               const int num_sweeps,
                                               const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  extern __shared__ float smem[];
  float *sa = smem;
  float *sb = smem + num_tiles;
  for (int i = threadIdx.x; i < num_tiles; i += blockDim.x) {
    sa[i] = 0.0f;
    sb[i] = 0.0f;
  }
  __syncthreads();

  static constexpr float kCheb4[4] = {0.51896f, 0.71054f, 1.48670f, 6.53253f};
  static constexpr float kCheb6[6] = {0.50840f, 0.58279f, 0.78061f, 1.28378f, 2.90605f, 10.7469f};
  const int n_sw = (num_sweeps == 6) ? 6 : 4;
  float *cur_in = sa;
  float *cur_out = sb;

  for (int s = 0; s < n_sw; ++s) {
    const float omega = (n_sw == 6) ? kCheb6[s] : kCheb4[s];
    for (int color = 0; color < 2; ++color) {
      const int count = min(fl3.d_counts[color], fl3.capacity);
      const int32_t *cids = (color == 0) ? fl3.red_cids : fl3.black_cids;
      const float *inv_d = (color == 0) ? fl3.red_inv_diag : fl3.black_inv_diag;
      const int32_t *nbrs = (color == 0) ? fl3.red_nbr6 : fl3.black_nbr6;
      const float *ws = (color == 0) ? fl3.red_w6 : fl3.black_w6;
      for (int k = threadIdx.x; k < count; k += blockDim.x) {
        const int32_t cid = cids[k];
        float sum = rhs3[cid];
        const int64_t b6 = int64_t(k) * 6;
#pragma unroll
        for (int d = 0; d < 6; ++d) {
          const int32_t nb = nbrs[b6 + d];
          if (nb >= 0) {
            sum += ws[b6 + d] * cur_in[nb];
          }
        }
        const float v = cur_in[cid];
        cur_out[cid] = v + omega * (sum * inv_d[k] - v);
      }
    }
    __syncthreads();
    float *tmp = cur_in;
    cur_in = cur_out;
    cur_out = tmp;
  }
  for (int i = threadIdx.x; i < num_tiles; i += blockDim.x) {
    x3[i] = cur_in[i];
  }
}

__global__ void k_pyro_mg_spmv_g(const DevicePyroTopo topo,
                                 const DevicePyroMgLevel l0,
                                 const float *in_vec,
                                 float *out_vec,
                                 const double *d_done)
{
  if (d_done != nullptr && *d_done != 0.0) {
    return;
  }
  d_mg_spmv_range(topo, l0, in_vec, out_vec, blockIdx.x, gridDim.x);
}

__global__ void k_pyro_pcg_init_dev(const float tol,
                                    double *d_scalars,
                                    int *d_out_iters,
                                    double *d_out_rel_res)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double r0_2 = d_scalars[0];
    const double b2 = d_scalars[1];
    const double tol2_b2 = double(tol) * double(tol) * b2;
    d_scalars[2] = 0.0; /* rz_new */
    d_scalars[3] = 0.0; /* pAp */
    d_scalars[4] = 0.0; /* r2 */
    d_scalars[5] = 0.0; /* rz_old */
    d_scalars[7] = tol2_b2;
    *d_out_iters = 0;
    *d_out_rel_res = (b2 > 1.0e-36) ? sqrt(r0_2 / b2) : 0.0;
    d_scalars[6] = (b2 <= 1.0e-36 || r0_2 <= tol2_b2) ? 1.0 : 0.0;
  }
}

__global__ void k_pyro_pcg_dot_pair_g(
    const int n, const float *a, const float *b, double *d_scalars, const int out_slot)
{
  if (d_scalars[6] != 0.0) {
    return;
  }
  double sab = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    sab += double(a[i]) * double(b[i]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sab += __shfl_down_sync(0xFFFFFFFFu, sab, off);
  }
  __shared__ double s_w[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_w[warp] = sab;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    double bsum = (lane < nwarps) ? s_w[lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
    }
    if (lane == 0) {
      atomicAdd(&d_scalars[out_slot], bsum);
    }
  }
}

__global__ void k_pyro_pcg_update_p_dev(const int n,
                                        const float *z,
                                        float *p,
                                        double *d_scalars)
{
  if (d_scalars[6] != 0.0) {
    return;
  }
  const double rz_new = d_scalars[2];
  if (rz_new <= 1.0e-30 || !isfinite(rz_new)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      d_scalars[6] = 1.0;
    }
    return;
  }
  const double rz_old = d_scalars[5];
  const bool first = (rz_old <= 1.0e-30);
  const float beta = first ? 0.0f : float(rz_new / rz_old);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    p[i] = first ? z[i] : (z[i] + beta * p[i]);
  }
}

__global__ void k_pyro_pcg_axpy_dev(
    const int n, float *x, float *r, const float *p, const float *ap, double *d_scalars)
{
  if (d_scalars[6] != 0.0) {
    return;
  }
  const double rz_new = d_scalars[2];
  const double pAp = d_scalars[3];
  if (pAp <= 1.0e-30 || !isfinite(pAp)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      d_scalars[6] = 1.0;
    }
    return;
  }
  const float alpha = float(rz_new / pAp);
  double local_r2 = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    x[i] += alpha * p[i];
    const float rnew = r[i] - alpha * ap[i];
    r[i] = rnew;
    local_r2 += double(rnew) * double(rnew);
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_r2 += __shfl_down_sync(0xFFFFFFFFu, local_r2, off);
  }
  __shared__ double s_w[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_w[warp] = local_r2;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    double bsum = (lane < nwarps) ? s_w[lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
    }
    if (lane == 0) {
      atomicAdd(&d_scalars[4], bsum);
    }
  }
}

__global__ void k_pyro_pcg_check_conv(double *d_scalars,
                                      int *d_out_iters,
                                      double *d_out_rel_res)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_scalars[6] != 0.0) {
      return;
    }
    const double rz_new = d_scalars[2];
    const double pAp = d_scalars[3];
    if (rz_new <= 1.0e-30 || pAp <= 1.0e-30 || !isfinite(rz_new) || !isfinite(pAp)) {
      d_scalars[6] = 1.0;
      return;
    }
    const double r2 = d_scalars[4];
    const double b2 = d_scalars[1];
    d_scalars[5] = rz_new;
    (*d_out_iters) += 1;
    *d_out_rel_res = (b2 > 1.0e-36) ? sqrt(r2 / b2) : 0.0;
    if (r2 <= d_scalars[7]) {
      d_scalars[6] = 1.0;
    }
    d_scalars[2] = 0.0;
    d_scalars[3] = 0.0;
    d_scalars[4] = 0.0;
  }
}

/* Persistent Cooperative MG-PCG Kernel (symmetric RBGS V-cycle + FP64 PCG scalars). */
__global__ void k_pyro_pcg_persistent(const DevicePyroTopo topo,
                                      DevicePyroMgLevel l0,
                                      DevicePyroMgLevel l1,
                                      DevicePyroMgLevel l2,
                                      DevicePyroMgLevel l3,
                                      DevicePyroFlatMgLevel fl1,
                                      DevicePyroFlatMgLevel fl2,
                                      DevicePyroFlatMgLevel fl3,
                                      float *z0,
                                      float *p0,
                                      float *ap0,
                                      const int max_iters,
                                      const float tol,
                                      const bool use_mg,
                                      const int l3_mode,
                                      const int l3_sweeps,
                                      double *d_scalars,
                                      int *d_out_iters,
                                      double *d_out_rel_res)
{
  cg::grid_group grid = cg::this_grid();
  const int tid_start = int(blockIdx.x);
  const int tid_stride = int(gridDim.x);
  const int n = topo.num_tiles * PYRO_DEV_TILE_V;
  const int g_tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int g_stride = int(gridDim.x) * int(blockDim.x);

  auto zero_vec = [&](float *v, const int len) {
    for (int i = g_tid; i < len; i += g_stride) {
      v[i] = 0.0f;
    }
  };

  auto dot_reduce_into = [&](const int slot, const float *a, const float *b) {
    double sum = 0.0;
    for (int i = g_tid; i < n; i += g_stride) {
      sum += double(a[i]) * double(b[i]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    if ((threadIdx.x & 31) == 0) {
      atomicAdd(&d_scalars[slot], sum);
    }
  };

  auto run_vcycle = [&]() {
    if (!use_mg) {
      for (int i = g_tid; i < n; i += g_stride) {
        const float d = l0.diag[i];
        z0[i] = (d > 0.0f) ? (l0.r[i] / d) : 0.0f;
      }
      grid.sync();
      return;
    }

    zero_vec(z0, n);
    grid.sync();

    /* Down L0 -> L1 */
    d_mg_rbgs_color_range(topo, l0, z0, l0.r, 0, 1.0f, tid_start, tid_stride);
    grid.sync();
    d_mg_rbgs_color_range(topo, l0, z0, l0.r, 1, 1.0f, tid_start, tid_stride);
    grid.sync();
    d_mg_restrict_flat(topo, l0, l1, z0, l0.r);
    grid.sync();

    /* Down L1 -> L2 */
    d_mg_flat_rbgs_color(fl1, l1.x, l1.rhs, 0, 1.0f);
    grid.sync();
    d_mg_flat_rbgs_color(fl1, l1.x, l1.rhs, 1, 1.0f);
    grid.sync();
    d_mg_restrict_flat(topo, l1, l2, l1.x, l1.rhs);
    grid.sync();

    /* Down L2 -> L3 */
    d_mg_flat_rbgs_color(fl2, l2.x, l2.rhs, 0, 1.0f);
    grid.sync();
    d_mg_flat_rbgs_color(fl2, l2.x, l2.rhs, 1, 1.0f);
    grid.sync();
    d_mg_restrict_flat(topo, l2, l3, l2.x, l2.rhs);
    grid.sync();

    /* Coarse solve at L3 */
    if (l3_mode == 1) {
      static constexpr float kCheb4[4] = {0.51896f, 0.71054f, 1.48670f, 6.53253f};
      static constexpr float kCheb6[6] = {
          0.50840f, 0.58279f, 0.78061f, 1.28378f, 2.90605f, 10.7469f};
      const int n_sw = (l3_sweeps == 6) ? 6 : 4;
      float *cur_in = l3.x;
      float *cur_out = l3.r;
      for (int k = 0; k < n_sw; ++k) {
        const float w = (n_sw == 6) ? kCheb6[k] : kCheb4[k];
        d_mg_flat_jacobi_sweep(fl3, cur_in, cur_out, l3.rhs, w);
        grid.sync();
        float *tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
      }
    }
    else {
      const int hs = max(1, l3_sweeps);
      for (int k = 0; k < hs; ++k) {
        d_mg_flat_rbgs_color(fl3, l3.x, l3.rhs, 0, 1.0f);
        grid.sync();
        d_mg_flat_rbgs_color(fl3, l3.x, l3.rhs, 1, 1.0f);
        grid.sync();
      }
      for (int k = 0; k < hs; ++k) {
        d_mg_flat_rbgs_color(fl3, l3.x, l3.rhs, 1, 1.0f);
        grid.sync();
        d_mg_flat_rbgs_color(fl3, l3.x, l3.rhs, 0, 1.0f);
        grid.sync();
      }
    }

    /* Up L3 -> L2 */
    d_mg_prolongate_add_flat(topo, l3, l2, l2.x);
    grid.sync();
    d_mg_flat_rbgs_color(fl2, l2.x, l2.rhs, 1, 1.0f);
    grid.sync();
    d_mg_flat_rbgs_color(fl2, l2.x, l2.rhs, 0, 1.0f);
    grid.sync();

    /* Up L2 -> L1 */
    d_mg_prolongate_add_flat(topo, l2, l1, l1.x);
    grid.sync();
    d_mg_flat_rbgs_color(fl1, l1.x, l1.rhs, 1, 1.0f);
    grid.sync();
    d_mg_flat_rbgs_color(fl1, l1.x, l1.rhs, 0, 1.0f);
    grid.sync();

    /* Up L1 -> L0 (Black -> Red post-smooth guarantees symmetric SPD M^-1) */
    d_mg_prolongate_add_flat(topo, l1, l0, z0);
    grid.sync();
    d_mg_rbgs_color_range(topo, l0, z0, l0.r, 1, 1.0f, tid_start, tid_stride);
    grid.sync();
    d_mg_rbgs_color_range(topo, l0, z0, l0.r, 0, 1.0f, tid_start, tid_stride);
    grid.sync();
  };

  if (g_tid < 8) {
    d_scalars[g_tid] = 0.0;
  }
  grid.sync();

  /* Initial SpMV ap0 = A * x */
  d_mg_spmv_range(topo, l0, l0.x, ap0, tid_start, tid_stride);
  grid.sync();

  double local_r2 = 0.0;
  double local_b2 = 0.0;
  for (int i = g_tid; i < n; i += g_stride) {
    const float rv = (l0.diag[i] > 0.0f) ? (l0.rhs[i] - ap0[i]) : 0.0f;
    l0.r[i] = rv;
    z0[i] = 0.0f;
    p0[i] = 0.0f;
    local_r2 += double(rv) * double(rv);
    const double db = (l0.diag[i] > 0.0f) ? double(l0.rhs[i]) : 0.0;
    local_b2 += db * db;
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_r2 += __shfl_down_sync(0xFFFFFFFFu, local_r2, off);
    local_b2 += __shfl_down_sync(0xFFFFFFFFu, local_b2, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&d_scalars[0], local_r2);
    atomicAdd(&d_scalars[1], local_b2);
  }
  grid.sync();

  const double b_norm = sqrt(d_scalars[1]);
  const double r0_norm = sqrt(d_scalars[0]);
  if (b_norm <= 1.0e-18 || r0_norm <= double(tol) * b_norm) {
    if (g_tid == 0) {
      *d_out_iters = 0;
      *d_out_rel_res = (b_norm > 1.0e-18) ? (r0_norm / b_norm) : 0.0;
    }
    return;
  }

  double rz_old = 0.0;
  int done_iters = 0;
  double last_rel = r0_norm / b_norm;

  for (int iter = 0; iter < max_iters; ++iter) {
    if (g_tid == 2) {
      d_scalars[2] = 0.0; /* rz */
      d_scalars[3] = 0.0; /* pAp */
      d_scalars[4] = 0.0; /* r2 */
    }
    grid.sync();

    run_vcycle();
    dot_reduce_into(2, l0.r, z0);
    grid.sync();

    const double rz_new = d_scalars[2];
    if (rz_new <= 1.0e-30 || !isfinite(rz_new)) {
      break;
    }
    const float beta = (iter == 0 || rz_old <= 1.0e-30) ? 0.0f : float(rz_new / rz_old);
    for (int i = g_tid; i < n; i += g_stride) {
      p0[i] = (iter == 0) ? z0[i] : (z0[i] + beta * p0[i]);
    }
    grid.sync();

    d_mg_spmv_range(topo, l0, p0, ap0, tid_start, tid_stride);
    grid.sync();

    dot_reduce_into(3, p0, ap0);
    grid.sync();

    const double pAp = d_scalars[3];
    if (pAp <= 1.0e-30 || !isfinite(pAp)) {
      break;
    }
    const float alpha = float(rz_new / pAp);

    double r2_step = 0.0;
    for (int i = g_tid; i < n; i += g_stride) {
      l0.x[i] += alpha * p0[i];
      const float rnew = l0.r[i] - alpha * ap0[i];
      l0.r[i] = rnew;
      r2_step += double(rnew) * double(rnew);
    }
    for (int off = 16; off > 0; off >>= 1) {
      r2_step += __shfl_down_sync(0xFFFFFFFFu, r2_step, off);
    }
    if ((threadIdx.x & 31) == 0) {
      atomicAdd(&d_scalars[4], r2_step);
    }
    grid.sync();

    rz_old = rz_new;
    done_iters = iter + 1;
    last_rel = sqrt(d_scalars[4]) / b_norm;
    if (last_rel <= double(tol)) {
      break;
    }
  }

  if (g_tid == 0) {
    *d_out_iters = done_iters;
    *d_out_rel_res = last_rel;
  }
}

__global__ void k_pyro_pressure_project_vel(const DevicePyroTopo topo,
                                            const float *p_sol,
                                            const bool clear_div,
                                            DevicePyroFields f)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  const float inv_dx = topo.inv_dx;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const bool act_c = d_cell_in_domain(topo, gx, gy, gz) && (f.phi_solid[cid] > 0.0f);
    const float pc = act_c ? p_sol[cid] : 0.0f;
    f.pressure[cid] = pc;
    if (clear_div) {
      f.divergence[cid] = 0.0f;
    }

    auto upd_face = [&](float *v_arr,
                        const float *o_arr,
                        const float *sv_arr,
                        const int ddx,
                        const int ddy,
                        const int ddz) {
      if (o_arr[cid] <= 0.0f) {
        v_arr[cid] = sv_arr[cid];
        return;
      }
      const int nid = d_nbr_voxel(topo, tid, lx, ly, lz, ddx, ddy, ddz);
      const bool act_n = (nid >= 0) &&
                         d_cell_in_domain(topo, gx + ddx, gy + ddy, gz + ddz) &&
                         (f.phi_solid[nid] > 0.0f);
      if (!act_c && !act_n) {
        return;
      }
      const float pn = act_n ? p_sol[nid] : 0.0f;
      v_arr[cid] -= (pc - pn) * inv_dx;
    };

    upd_face(f.vel_x, f.open_x, f.svel_x, -1, 0, 0);
    upd_face(f.vel_y, f.open_y, f.svel_y, 0, -1, 0);
    upd_face(f.vel_z, f.open_z, f.svel_z, 0, 0, -1);
  }
}

/* Diagnostics reduction (post-projection max divergence, max speed, max density, max temp). */
__device__ __forceinline__ void atomicMaxFloat(float *addr, const float val)
{
  int *addr_as_int = reinterpret_cast<int *>(addr);
  int old = *addr_as_int;
  int expected;
  do {
    expected = old;
    const float old_f = __int_as_float(old);
    if (old_f >= val) {
      break;
    }
    old = atomicCAS(addr_as_int, expected, __float_as_int(val));
  } while (expected != old);
}

__device__ __forceinline__ float d_cell_constrained_div(const DevicePyroTopo &topo,
                                                           const DevicePyroFields &f,
                                                           const int tid,
                                                           const int lx,
                                                           const int ly,
                                                           const int lz,
                                                           const int gx,
                                                           const int gy,
                                                           const int gz,
                                                           const int64_t cid,
                                                           const bool use_target_div)
{
  if (!d_cell_in_domain(topo, gx, gy, gz) || f.phi_solid[cid] <= 0.0f) {
    return 0.0f;
  }
  const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
  const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
  const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);

  const float ox_m = f.open_x[cid];
  const float oy_m = f.open_y[cid];
  const float oz_m = f.open_z[cid];
  const float ox_p = (cxp >= 0) ? f.open_x[cxp] :
                                  ((topo.clip_to_domain && ((topo.closed_mask & 2) != 0) &&
                                    (gx + 1 == topo.dom_max_cell.x)) ?
                                       0.0f :
                                       1.0f);
  const float oy_p = (cyp >= 0) ? f.open_y[cyp] :
                                  ((topo.clip_to_domain && ((topo.closed_mask & 8) != 0) &&
                                    (gy + 1 == topo.dom_max_cell.y)) ?
                                       0.0f :
                                       1.0f);
  const float oz_p = (czp >= 0) ? f.open_z[czp] :
                                  ((topo.clip_to_domain && ((topo.closed_mask & 32) != 0) &&
                                    (gz + 1 == topo.dom_max_cell.z)) ?
                                       0.0f :
                                       1.0f);
  const float diag_val = ox_m + oy_m + oz_m + ox_p + oy_p + oz_p;
  if (diag_val <= 0.0f) {
    return 0.0f;
  }

  const float u_m = ox_m * f.vel_x[cid] + (1.0f - ox_m) * f.svel_x[cid];
  const float v_m = oy_m * f.vel_y[cid] + (1.0f - oy_m) * f.svel_y[cid];
  const float w_m = oz_m * f.vel_z[cid] + (1.0f - oz_m) * f.svel_z[cid];
  const float u_p = (cxp >= 0) ? (ox_p * f.vel_x[cxp] + (1.0f - ox_p) * f.svel_x[cxp]) :
                                 (ox_p * f.pressure[cid] * topo.inv_dx);
  const float v_p = (cyp >= 0) ? (oy_p * f.vel_y[cyp] + (1.0f - oy_p) * f.svel_y[cyp]) :
                                 (oy_p * f.pressure[cid] * topo.inv_dx);
  const float w_p = (czp >= 0) ? (oz_p * f.vel_z[czp] + (1.0f - oz_p) * f.svel_z[czp]) :
                                 (oz_p * f.pressure[cid] * topo.inv_dx);
  const float div_u = ((u_p - u_m) + (v_p - v_m) + (w_p - w_m)) * topo.inv_dx;
  const float target_s = use_target_div ? f.divergence[cid] : 0.0f;
  return fabsf(div_u - target_s);
}

__global__ void k_pyro_compute_constrained_div(const DevicePyroTopo topo,
                                               const DevicePyroFields f,
                                               const bool use_target_div,
                                               float *d_max1)
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  float m_div = 0.0f;
  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;
    const float dv = d_cell_constrained_div(
        topo, f, tid, lx, ly, lz, gx, gy, gz, cid, use_target_div);
    m_div = fmaxf(m_div, dv);
  }
  for (int off = 16; off > 0; off >>= 1) {
    m_div = fmaxf(m_div, __shfl_down_sync(0xFFFFFFFFu, m_div, off));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMaxFloat(d_max1, m_div);
  }
}

__global__ void k_pyro_compute_stats(const DevicePyroTopo topo,
                                     const DevicePyroFields f,
                                     float *d_max_4) /* [0]=div, [1]=speed, [2]=dens, [3]=temp */
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;

  float m_div = 0.0f, m_spd = 0.0f, m_dens = 0.0f, m_temp = 0.0f;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = (loc >> 6) & 7;
    const int gx = (tc.x << 3) + lx;
    const int gy = (tc.y << 3) + ly;
    const int gz = (tc.z << 3) + lz;
    const int64_t cid = base + loc;

    const float spd_f = fmaxf(fabsf(f.vel_x[cid]), fmaxf(fabsf(f.vel_y[cid]), fabsf(f.vel_z[cid])));
    m_spd = fmaxf(m_spd, spd_f);

    if (d_cell_in_domain(topo, gx, gy, gz) && f.phi_solid[cid] > 0.0f) {
      m_dens = fmaxf(m_dens, f.density[cid]);
      m_temp = fmaxf(m_temp, f.temperature[cid]);
      const float div_u = d_cell_constrained_div(topo, f, tid, lx, ly, lz, gx, gy, gz, cid, true);
      m_div = fmaxf(m_div, div_u);
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    m_div = fmaxf(m_div, __shfl_down_sync(0xFFFFFFFFu, m_div, off));
    m_spd = fmaxf(m_spd, __shfl_down_sync(0xFFFFFFFFu, m_spd, off));
    m_dens = fmaxf(m_dens, __shfl_down_sync(0xFFFFFFFFu, m_dens, off));
    m_temp = fmaxf(m_temp, __shfl_down_sync(0xFFFFFFFFu, m_temp, off));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMaxFloat(&d_max_4[0], m_div);
    atomicMaxFloat(&d_max_4[1], m_spd);
    atomicMaxFloat(&d_max_4[2], m_dens);
    atomicMaxFloat(&d_max_4[3], m_temp);
  }
}

/* Compute active in-domain AABB (min_xyz, max_xyz) for compact GTE display export. */
__global__ void k_pyro_find_active_aabb(const DevicePyroTopo topo,
                                        const DevicePyroFields f,
                                        const bool include_vel,
                                        int32_t *d_aabb6) /* [minx,miny,minz,maxx,maxy,maxz] */
{
  const int tid = blockIdx.x;
  if (tid >= topo.num_tiles) {
    return;
  }
  const int3 tc = topo.tile_coords[tid];
  const int64_t base = int64_t(tid) << 9;
  int minx = INT_MAX, miny = INT_MAX, minz = INT_MAX;
  int maxx = INT_MIN, maxy = INT_MIN, maxz = INT_MIN;

  for (int loc = threadIdx.x; loc < PYRO_DEV_TILE_V; loc += blockDim.x) {
    const int gx = (tc.x << 3) + (loc & 7);
    const int gy = (tc.y << 3) + ((loc >> 3) & 7);
    const int gz = (tc.z << 3) + ((loc >> 6) & 7);
    if (!d_cell_in_domain(topo, gx, gy, gz)) {
      continue;
    }
    const int64_t cid = base + loc;
    if (f.density[cid] > 1.0e-5f || f.temperature[cid] > 1.0e-4f || f.flame[cid] > 1.0e-5f ||
        f.fuel[cid] > 1.0e-5f ||
        (include_vel && (fabsf(f.vel_x[cid]) > 1.0e-5f || fabsf(f.vel_y[cid]) > 1.0e-5f ||
                         fabsf(f.vel_z[cid]) > 1.0e-5f)))
    {
      minx = min(minx, gx);
      miny = min(miny, gy);
      minz = min(minz, gz);
      maxx = max(maxx, gx);
      maxy = max(maxy, gy);
      maxz = max(maxz, gz);
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    minx = min(minx, __shfl_down_sync(0xFFFFFFFFu, minx, off));
    miny = min(miny, __shfl_down_sync(0xFFFFFFFFu, miny, off));
    minz = min(minz, __shfl_down_sync(0xFFFFFFFFu, minz, off));
    maxx = max(maxx, __shfl_down_sync(0xFFFFFFFFu, maxx, off));
    maxy = max(maxy, __shfl_down_sync(0xFFFFFFFFu, maxy, off));
    maxz = max(maxz, __shfl_down_sync(0xFFFFFFFFu, maxz, off));
  }
  if ((threadIdx.x & 31) == 0 && minx <= maxx) {
    atomicMin(&d_aabb6[0], minx);
    atomicMin(&d_aabb6[1], miny);
    atomicMin(&d_aabb6[2], minz);
    atomicMax(&d_aabb6[3], maxx);
    atomicMax(&d_aabb6[4], maxy);
    atomicMax(&d_aabb6[5], maxz);
  }
}

__global__ void k_pyro_pack_compact_aabb(const DevicePyroTopo topo,
                                         const DevicePyroFields f,
                                         const int ox,
                                         const int oy,
                                         const int oz,
                                         const int rx,
                                         const int ry,
                                         const int rz,
                                         const int ds_factor,
                                         float *out_d,
                                         float *out_t,
                                         float *out_fl,
                                         float *out_fu,
                                         float *out_vel_interleaved)
{
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(rx) * ry * rz;
  if (idx >= total) {
    return;
  }
  const int x = int(idx % rx);
  const int y = int((idx / rx) % ry);
  const int z = int(idx / (int64_t(rx) * ry));
  const int gx = ox + x * ds_factor;
  const int gy = oy + y * ds_factor;
  const int gz = oz + z * ds_factor;

  const int cid = d_find_voxel(topo, gx, gy, gz);
  if (cid >= 0 && d_cell_in_domain(topo, gx, gy, gz)) {
    out_d[idx] = f.density[cid];
    out_t[idx] = f.temperature[cid];
    out_fl[idx] = f.flame[cid];
    if (out_fu) {
      out_fu[idx] = f.fuel[cid];
    }
    if (out_vel_interleaved) {
      const int tid = cid >> 9;
      const int loc = cid & 511;
      const int lx = loc & 7, ly = (loc >> 3) & 7, lz = (loc >> 6) & 7;
      const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
      const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
      const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);
      out_vel_interleaved[idx * 3 + 0] = 0.5f * (f.vel_x[cid] + ((cxp >= 0) ? f.vel_x[cxp] : 0.0f));
      out_vel_interleaved[idx * 3 + 1] = 0.5f * (f.vel_y[cid] + ((cyp >= 0) ? f.vel_y[cyp] : 0.0f));
      out_vel_interleaved[idx * 3 + 2] = 0.5f * (f.vel_z[cid] + ((czp >= 0) ? f.vel_z[czp] : 0.0f));
    }
  }
  else {
    out_d[idx] = 0.0f;
    out_t[idx] = 0.0f;
    out_fl[idx] = 0.0f;
    if (out_fu) {
      out_fu[idx] = 0.0f;
    }
    if (out_vel_interleaved) {
      out_vel_interleaved[idx * 3 + 0] = 0.0f;
      out_vel_interleaved[idx * 3 + 1] = 0.0f;
      out_vel_interleaved[idx * 3 + 2] = 0.0f;
    }
  }
}

__global__ void k_pyro_upload_compact_seed(const DevicePyroTopo topo,
                                           const int ox,
                                           const int oy,
                                           const int oz,
                                           const int rx,
                                           const int ry,
                                           const int rz,
                                           const float *in_d,
                                           const float *in_t,
                                           const float *in_fl,
                                           const float *in_fu,
                                           const float *in_vel_interleaved,
                                           DevicePyroFields f)
{
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(rx) * ry * rz;
  if (idx >= total) {
    return;
  }
  const int x = int(idx % rx);
  const int y = int((idx / rx) % ry);
  const int z = int(idx / (int64_t(rx) * ry));
  const int gx = ox + x;
  const int gy = oy + y;
  const int gz = oz + z;

  const int cid = d_find_voxel(topo, gx, gy, gz);
  if (cid >= 0 && d_cell_in_domain(topo, gx, gy, gz)) {
    if (in_d) {
      f.density[cid] = in_d[idx];
    }
    if (in_t) {
      f.temperature[cid] = in_t[idx];
    }
    if (in_fl) {
      f.flame[cid] = in_fl[idx];
    }
    if (in_fu) {
      f.fuel[cid] = in_fu[idx];
    }
    if (in_vel_interleaved) {
      f.vel_x[cid] = in_vel_interleaved[idx * 3 + 0];
      f.vel_y[cid] = in_vel_interleaved[idx * 3 + 1];
      f.vel_z[cid] = in_vel_interleaved[idx * 3 + 2];
    }
  }
}

__global__ void k_pyro_pack_compact_aabb_fp16(const DevicePyroTopo topo,
                                              const DevicePyroFields f,
                                              const int ox,
                                              const int oy,
                                              const int oz,
                                              const int rx,
                                              const int ry,
                                              const int rz,
                                              const int ds_factor,
                                              uint16_t *out_d,
                                              uint16_t *out_t,
                                              uint16_t *out_fl,
                                              uint16_t *out_fu,
                                              uint16_t *out_vel_fp16)
{
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(rx) * ry * rz;
  if (idx >= total) {
    return;
  }
  const int x = int(idx % rx);
  const int y = int((idx / rx) % ry);
  const int z = int(idx / (int64_t(rx) * ry));
  const int gx = ox + x * ds_factor;
  const int gy = oy + y * ds_factor;
  const int gz = oz + z * ds_factor;

  const int cid = d_find_voxel(topo, gx, gy, gz);
  if (cid >= 0 && d_cell_in_domain(topo, gx, gy, gz)) {
    if (out_d) {
      out_d[idx] = __half_as_ushort(__float2half(f.density[cid]));
    }
    if (out_t) {
      out_t[idx] = __half_as_ushort(__float2half(f.temperature[cid]));
    }
    if (out_fl) {
      out_fl[idx] = __half_as_ushort(__float2half(f.flame[cid]));
    }
    if (out_fu) {
      out_fu[idx] = __half_as_ushort(__float2half(f.fuel[cid]));
    }
    if (out_vel_fp16) {
      const int tid = cid >> 9;
      const int loc = cid & 511;
      const int lx = loc & 7, ly = (loc >> 3) & 7, lz = (loc >> 6) & 7;
      const int cxp = d_nbr_voxel(topo, tid, lx, ly, lz, 1, 0, 0);
      const int cyp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 1, 0);
      const int czp = d_nbr_voxel(topo, tid, lx, ly, lz, 0, 0, 1);
      const float vx = 0.5f * (f.vel_x[cid] + ((cxp >= 0) ? f.vel_x[cxp] : 0.0f));
      const float vy = 0.5f * (f.vel_y[cid] + ((cyp >= 0) ? f.vel_y[cyp] : 0.0f));
      const float vz = 0.5f * (f.vel_z[cid] + ((czp >= 0) ? f.vel_z[czp] : 0.0f));
      out_vel_fp16[idx * 3 + 0] = __half_as_ushort(__float2half(vx));
      out_vel_fp16[idx * 3 + 1] = __half_as_ushort(__float2half(vy));
      out_vel_fp16[idx * 3 + 2] = __half_as_ushort(__float2half(vz));
    }
  }
  else {
    if (out_d) {
      out_d[idx] = 0u;
    }
    if (out_t) {
      out_t[idx] = 0u;
    }
    if (out_fl) {
      out_fl[idx] = 0u;
    }
    if (out_fu) {
      out_fu[idx] = 0u;
    }
    if (out_vel_fp16) {
      out_vel_fp16[idx * 3 + 0] = 0u;
      out_vel_fp16[idx * 3 + 1] = 0u;
      out_vel_fp16[idx * 3 + 2] = 0u;
    }
  }
}

}  // namespace blender::geometry
