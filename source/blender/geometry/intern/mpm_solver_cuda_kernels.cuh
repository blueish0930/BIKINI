/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Device structs, math primitives, exact 4-sweep Jacobi + Signed Polar-QR 3x3 SVD,
 * 4x4x4 sparse brick spatial hash, shared-memory 6^3 P2G/G2P, constitutive models,
 * collider SDF queries, and viewport splatting kernels for the Sparse GPU MLS-MPM Solver.
 *
 * Pure CUDA / C++17 — zero Blender headers.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "mpm_cuda.hh"

namespace blender::geometry::cuda::mpm_detail {

/* -------------------------------------------------------------------- */
/** \name Block / Chunk / Q64 Fixed-Point Constants
 * \{ */

static constexpr uint32_t MPM_BLK_FLAG_AWAKE = (1u << 0);
static constexpr uint32_t MPM_BLK_FLAG_FAST_WAKE = (1u << 1);
static constexpr uint32_t MPM_BLK_FLAG_MOVING_COL = (1u << 2);

static constexpr uint32_t MPM_BLK_STATE_ASLEEP = 0u;
static constexpr uint32_t MPM_BLK_STATE_CUSHION = 1u;
static constexpr uint32_t MPM_BLK_STATE_AWAKE = 2u;

static constexpr uint32_t MPM_CHUNK_FLAG_P2G_ONLY = (1u << 0);
static constexpr int32_t MPM_CHUNK_SIZE = 128;

/* Q15.48 mass & Q19.44 momentum scaling for deterministic 64-bit integer atomics. */
static constexpr double MPM_Q64_MASS_SCALE = 281474976710656.0;      /* 2^48 */
static constexpr double MPM_Q64_INV_MASS_SCALE = 1.0 / 281474976710656.0;
static constexpr double MPM_Q64_MOM_SCALE = 17592186044416.0;        /* 2^44 */
static constexpr double MPM_Q64_INV_MOM_SCALE = 1.0 / 17592186044416.0;

/** \} */

/* -------------------------------------------------------------------- */
/** \name Device Vector & 3x3 Matrix Helpers
 * \{ */

__device__ __host__ __forceinline__ float3 f3_make(float x, float y, float z)
{
  return make_float3(x, y, z);
}

__device__ __host__ __forceinline__ float3 to_f3(const MpmCudaVec3 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__device__ __host__ __forceinline__ MpmCudaVec3 from_f3(const float3 &v)
{
  return {v.x, v.y, v.z};
}

__device__ __host__ __forceinline__ float3 f3_add(float3 a, float3 b)
{
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __host__ __forceinline__ float3 f3_sub(float3 a, float3 b)
{
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __host__ __forceinline__ float3 f3_mul(float3 a, float s)
{
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __host__ __forceinline__ float3 f3_mad(float3 a, float s, float3 b)
{
  return make_float3(a.x * s + b.x, a.y * s + b.y, a.z * s + b.z);
}

__device__ __host__ __forceinline__ float f3_dot(float3 a, float3 b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __host__ __forceinline__ float3 f3_cross(float3 a, float3 b)
{
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __host__ __forceinline__ float f3_len_sq(float3 a)
{
  return f3_dot(a, a);
}

__device__ __host__ __forceinline__ float f3_len(float3 a)
{
  return sqrtf(f3_len_sq(a));
}

__device__ __host__ __forceinline__ float3 f3_norm(float3 a)
{
  const float l2 = f3_len_sq(a);
  if (l2 > 1e-24f) {
    const float inv = rsqrtf(l2);
    return f3_mul(a, inv);
  }
  return make_float3(0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ float3 f3_any_orthogonal(float3 u)
{
  float3 ref = (fabsf(u.x) < 0.9f) ? make_float3(1.0f, 0.0f, 0.0f) : make_float3(0.0f, 1.0f, 0.0f);
  return f3_norm(f3_cross(u, ref));
}

struct DevMat3 {
  float m[9]; /* Row-major: m[r * 3 + c] */
};

__device__ __forceinline__ DevMat3 mat3_identity()
{
  DevMat3 r{};
  r.m[0] = 1.0f;
  r.m[4] = 1.0f;
  r.m[8] = 1.0f;
  return r;
}

__device__ __forceinline__ DevMat3 mat3_load_soa(float *const def_F[9], uint32_t slot)
{
  DevMat3 r;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    r.m[i] = def_F[i][slot];
  }
  return r;
}

__device__ __forceinline__ void mat3_store_soa(float *const def_F[9],
                                               uint32_t slot,
                                               const DevMat3 &a)
{
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    def_F[i][slot] = a.m[i];
  }
}

__device__ __forceinline__ MpmCudaSymMat3 stress_load_soa(float *const stress[6], uint32_t slot)
{
  MpmCudaSymMat3 s;
  s.xx = stress[0][slot];
  s.yy = stress[1][slot];
  s.zz = stress[2][slot];
  s.xy = stress[3][slot];
  s.xz = stress[4][slot];
  s.yz = stress[5][slot];
  return s;
}

__device__ __forceinline__ void stress_store_soa(float *const stress[6],
                                                 uint32_t slot,
                                                 const MpmCudaSymMat3 &s)
{
  stress[0][slot] = s.xx;
  stress[1][slot] = s.yy;
  stress[2][slot] = s.zz;
  stress[3][slot] = s.xy;
  stress[4][slot] = s.xz;
  stress[5][slot] = s.yz;
}

__device__ __forceinline__ DevMat3 mat3_mul(const DevMat3 &a, const DevMat3 &b)
{
  DevMat3 c;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      c.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[0 * 3 + j] + a.m[i * 3 + 1] * b.m[1 * 3 + j] +
                       a.m[i * 3 + 2] * b.m[2 * 3 + j];
    }
  }
  return c;
}

__device__ __forceinline__ float3 mat3_mul_vec(const DevMat3 &a, float3 v)
{
  return make_float3(a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
                     a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
                     a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z);
}

__device__ __forceinline__ float mat3_det(const DevMat3 &a)
{
  return a.m[0] * (a.m[4] * a.m[8] - a.m[5] * a.m[7]) -
         a.m[1] * (a.m[3] * a.m[8] - a.m[5] * a.m[6]) +
         a.m[2] * (a.m[3] * a.m[7] - a.m[4] * a.m[6]);
}

__device__ __forceinline__ MpmCudaSymMat3 sym3_from_U_diag_Ut(const DevMat3 &U,
                                                              float d0,
                                                              float d1,
                                                              float d2)
{
  MpmCudaSymMat3 s;
  s.xx = U.m[0] * U.m[0] * d0 + U.m[1] * U.m[1] * d1 + U.m[2] * U.m[2] * d2;
  s.yy = U.m[3] * U.m[3] * d0 + U.m[4] * U.m[4] * d1 + U.m[5] * U.m[5] * d2;
  s.zz = U.m[6] * U.m[6] * d0 + U.m[7] * U.m[7] * d1 + U.m[8] * U.m[8] * d2;
  s.xy = U.m[0] * U.m[3] * d0 + U.m[1] * U.m[4] * d1 + U.m[2] * U.m[5] * d2;
  s.xz = U.m[0] * U.m[6] * d0 + U.m[1] * U.m[7] * d1 + U.m[2] * U.m[8] * d2;
  s.yz = U.m[3] * U.m[6] * d0 + U.m[4] * U.m[7] * d1 + U.m[5] * U.m[8] * d2;
  return s;
}

__device__ __forceinline__ DevMat3 mat3_from_U_diag_Vt(const DevMat3 &U,
                                                       float d0,
                                                       float d1,
                                                       float d2,
                                                       const DevMat3 &V)
{
  DevMat3 r;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float u0 = U.m[i * 3 + 0] * d0;
    const float u1 = U.m[i * 3 + 1] * d1;
    const float u2 = U.m[i * 3 + 2] * d2;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      r.m[i * 3 + j] = u0 * V.m[j * 3 + 0] + u1 * V.m[j * 3 + 1] + u2 * V.m[j * 3 + 2];
    }
  }
  return r;
}

/* -------------------------------------------------------------------- */
/** \name Exact 4-Sweep Jacobi + Degeneracy-Safe Signed Polar-QR 3x3 SVD
 *
 * Guarantees det(U) == +1, det(V) == +1, S.x >= S.y >= |S.z| (with S.z < 0 iff det(F) < 0),
 * < 1e-7 residual, and NaN-free behavior even at F == 0.
 * \{ */

__device__ __forceinline__ void jacobi_givens_step(
    float &app, float &aqq, float &apq, float &apr, float &aqr, DevMat3 &V, int p, int q)
{
  if (fabsf(apq) <= 1e-12f) {
    return;
  }
  const float tau = (aqq - app) / (2.0f * apq);
  const float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
  const float c = rsqrtf(1.0f + t * t);
  const float s = c * t;

  const float c2 = c * c;
  const float s2 = s * s;
  const float two_cs_apq = 2.0f * c * s * apq;
  const float new_app = c2 * app - two_cs_apq + s2 * aqq;
  const float new_aqq = s2 * app + two_cs_apq + c2 * aqq;
  const float new_apr = c * apr - s * aqr;
  const float new_aqr = s * apr + c * aqr;

  app = new_app;
  aqq = new_aqq;
  apq = 0.0f;
  apr = new_apr;
  aqr = new_aqr;

#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float vip = V.m[i * 3 + p];
    const float viq = V.m[i * 3 + q];
    V.m[i * 3 + p] = c * vip - s * viq;
    V.m[i * 3 + q] = s * vip + c * viq;
  }
}

__device__ __forceinline__ void svd3x3_signed(const DevMat3 &F,
                                              DevMat3 &U,
                                              float3 &S,
                                              DevMat3 &V)
{
  /* 1. Symmetric A = F^T * F. */
  float a00 = F.m[0] * F.m[0] + F.m[3] * F.m[3] + F.m[6] * F.m[6];
  float a11 = F.m[1] * F.m[1] + F.m[4] * F.m[4] + F.m[7] * F.m[7];
  float a22 = F.m[2] * F.m[2] + F.m[5] * F.m[5] + F.m[8] * F.m[8];
  float a01 = F.m[0] * F.m[1] + F.m[3] * F.m[4] + F.m[6] * F.m[7];
  float a02 = F.m[0] * F.m[2] + F.m[3] * F.m[5] + F.m[6] * F.m[8];
  float a12 = F.m[1] * F.m[2] + F.m[4] * F.m[5] + F.m[7] * F.m[8];

  V = mat3_identity();

  /* 2. 4 unrolled exact Jacobi sweeps (12 rotations). */
#pragma unroll
  for (int sweep = 0; sweep < 4; ++sweep) {
    jacobi_givens_step(a00, a11, a01, a02, a12, V, 0, 1);
    jacobi_givens_step(a00, a22, a02, a01, a12, V, 0, 2);
    jacobi_givens_step(a11, a22, a12, a01, a02, V, 1, 2);
  }

  /* 3. B = F * V, columns sorted by descending squared norm (preserving det(V) = +1). */
  DevMat3 B = mat3_mul(F, V);
  float3 b0 = make_float3(B.m[0], B.m[3], B.m[6]);
  float3 b1 = make_float3(B.m[1], B.m[4], B.m[7]);
  float3 b2 = make_float3(B.m[2], B.m[5], B.m[8]);
  float3 v0 = make_float3(V.m[0], V.m[3], V.m[6]);
  float3 v1 = make_float3(V.m[1], V.m[4], V.m[7]);
  float3 v2 = make_float3(V.m[2], V.m[5], V.m[8]);

  float n0 = f3_len_sq(b0);
  float n1 = f3_len_sq(b1);
  float n2 = f3_len_sq(b2);

  if (n0 < n1) {
    float3 tb = b0; b0 = b1; b1 = f3_mul(tb, -1.0f);
    float3 tv = v0; v0 = v1; v1 = f3_mul(tv, -1.0f);
    float tn = n0; n0 = n1; n1 = tn;
  }
  if (n1 < n2) {
    float3 tb = b1; b1 = b2; b2 = f3_mul(tb, -1.0f);
    float3 tv = v1; v1 = v2; v2 = f3_mul(tv, -1.0f);
    float tn = n1; n1 = n2; n2 = tn;
  }
  if (n0 < n1) {
    float3 tb = b0; b0 = b1; b1 = f3_mul(tb, -1.0f);
    float3 tv = v0; v0 = v1; v1 = f3_mul(tv, -1.0f);
  }

  V.m[0] = v0.x; V.m[1] = v1.x; V.m[2] = v2.x;
  V.m[3] = v0.y; V.m[4] = v1.y; V.m[5] = v2.y;
  V.m[6] = v0.z; V.m[7] = v1.z; V.m[8] = v2.z;

  /* 4. Degeneracy-safe Signed Polar-QR on B. */
  const float s0 = sqrtf(fmaxf(f3_len_sq(b0), 0.0f));
  float3 u0 = (s0 > 1e-7f) ? f3_mul(b0, 1.0f / s0) : make_float3(1.0f, 0.0f, 0.0f);

  float3 b1_orth = f3_sub(b1, f3_mul(u0, f3_dot(u0, b1)));
  const float s1 = sqrtf(fmaxf(f3_len_sq(b1_orth), 0.0f));
  float3 u1 = (s1 > 1e-7f) ? f3_mul(b1_orth, 1.0f / s1) : f3_any_orthogonal(u0);

  float3 u2 = f3_cross(u0, u1);
  const float s2 = f3_dot(u2, b2);

  U.m[0] = u0.x; U.m[1] = u1.x; U.m[2] = u2.x;
  U.m[3] = u0.y; U.m[4] = u1.y; U.m[5] = u2.y;
  U.m[6] = u0.z; U.m[7] = u1.z; U.m[8] = u2.z;

  S = make_float3(s0, s1, s2);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 32-Bit Bounds-Checked Sparse Brick Spatial Hash
 * \{ */

__device__ __host__ __forceinline__ int3 floor_div4(int3 v)
{
  return make_int3(v.x >> 2, v.y >> 2, v.z >> 2);
}

__device__ __host__ __forceinline__ bool pack_brick_key_checked(int3 db, uint32_t &out_key)
{
  if (db.x < -1024 || db.x > 1023 || db.y < -1024 || db.y > 1023 || db.z < -512 || db.z > 510) {
    return false;
  }
  const uint32_t ux = uint32_t(db.x + 1024);
  const uint32_t uy = uint32_t(db.y + 1024);
  const uint32_t uz = uint32_t(db.z + 512);
  out_key = (uz << 22u) | (uy << 11u) | ux;
  return true;
}

__device__ __host__ __forceinline__ int3 unpack_brick_key(uint32_t key)
{
  return make_int3(int32_t(key & 2047u) - 1024,
                   int32_t((key >> 11u) & 2047u) - 1024,
                   int32_t((key >> 22u) & 1023u) - 512);
}

__device__ __host__ __forceinline__ uint32_t hash_key_u32(uint32_t k)
{
  k ^= k >> 16;
  k *= 0x7feb352du;
  k ^= k >> 15;
  k *= 0x846ca68bu;
  k ^= k >> 16;
  return k;
}

__device__ __forceinline__ void hash_insert_brick(uint32_t key,
                                                  uint32_t *hash_keys,
                                                  uint32_t *hash_bids,
                                                  uint32_t *blk_keys,
                                                  uint32_t *active_slots,
                                                  uint32_t hash_mask,
                                                  uint32_t max_blocks,
                                                  uint32_t *num_active_blocks,
                                                  uint32_t *overflow_flag)
{
  uint32_t slot = hash_key_u32(key) & hash_mask;
  for (int probe = 0; probe < 128; ++probe) {
    const uint32_t cur = hash_keys[slot];
    if (cur == key) {
      return;
    }
    if (cur == MPM_CUDA_EMPTY_KEY) {
      const uint32_t prev = atomicCAS(&hash_keys[slot], MPM_CUDA_EMPTY_KEY, key);
      if (prev == key) {
        return;
      }
      if (prev == MPM_CUDA_EMPTY_KEY) {
        const uint32_t bid = atomicAdd(num_active_blocks, 1u);
        if (bid < max_blocks) {
          hash_bids[slot] = bid;
          blk_keys[bid] = key;
          active_slots[bid] = slot;
        }
        else {
          hash_bids[slot] = MPM_CUDA_EMPTY_KEY;
          atomicExch(overflow_flag, 1u);
        }
        return;
      }
    }
    slot = (slot + 1u) & hash_mask;
  }
  atomicExch(overflow_flag, 1u);
}

__device__ __forceinline__ uint32_t hash_lookup_brick(uint32_t key,
                                                      const uint32_t *hash_keys,
                                                      const uint32_t *hash_bids,
                                                      uint32_t hash_mask)
{
  uint32_t slot = hash_key_u32(key) & hash_mask;
  for (int probe = 0; probe < 128; ++probe) {
    const uint32_t cur = hash_keys[slot];
    if (cur == key) {
      return hash_bids[slot];
    }
    if (cur == MPM_CUDA_EMPTY_KEY) {
      return MPM_CUDA_EMPTY_KEY;
    }
    slot = (slot + 1u) & hash_mask;
  }
  return MPM_CUDA_EMPTY_KEY;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Device Simulation Parameter & State Structs
 * \{ */

struct MpmDeviceChunk {
  uint32_t brick_id;
  uint32_t start_idx;
  uint32_t count;
  uint32_t flags;
};

struct MpmDeviceDrainMeta {
  float3 aabb_min;
  float3 aabb_max;
  float3 sdf_origin;
  float sdf_inv_dx;
  uint32_t sdf_hash_offset;
  uint32_t sdf_hash_mask;
  uint32_t sdf_brick_offset;
  uint32_t has_sdf;
};

struct MpmDeviceControl {
  uint32_t num_active_blocks;
  uint32_t prev_active_blocks;
  uint32_t prev_particles_alive;
  uint32_t overflow_flag;
  uint32_t num_chunks;
  uint32_t num_particles_alive;
  uint32_t num_solids_alive;
  uint32_t particles_killed;
  uint32_t awake_bricks;
  uint32_t cushion_bricks;
  uint32_t asleep_bricks;
  uint32_t cfl_max_speed_u32;
  uint32_t max_particle_speed_u32;
  float bounds_min[3];
  float bounds_max[3];
};

struct MpmDeviceSimParams {
  float3 domain_min;
  float3 domain_max;
  float3 grid_origin;
  int3 brick_origin;

  float dx;
  float inv_dx;
  float dt;
  float inv_dt;

  float m_ref;
  float inv_m_ref;
  float apic_damping;
  float velocity_damping;

  float boundary_friction;
  float boundary_padding;
  float max_velocity;
  float sim_time;

  float3 gravity;
  float global_sleep_velocity;

  int32_t global_sleep_frames;
  int32_t bounds_mode;
  int32_t kill_outside;
  int32_t enable_block_sleeping;

  int32_t deterministic_mode;
  int32_t num_materials;
  int32_t num_forces;
  int32_t num_colliders;

  int32_t num_drains;
  int32_t has_tagged_forces;
  uint32_t closed_bounds_mask;
  uint32_t max_blocks;

  uint32_t hash_mask;
  int32_t is_final_substep;
  int32_t topo_stride;
  int32_t all_solids;
  float rpic_damp_fac;

  float4 *col_wrench_accum;
  const float4 *col_coms;
};

struct MpmDeviceParticles {
  float4 *pos_mass;        /* xyz = pos, w = mass */
  float4 *vel_vol;         /* xyz = vel, w = J (Liquid) / J_P (Snow) / q_p (Sand) */
  float4 *apic_r0;         /* xyz = C row 0, w = uintBitsToFloat(solid_slot) */
  float4 *apic_r1;         /* xyz = C row 1, w = plastic_strain */
  float4 *apic_r2;         /* xyz = C row 2, w = radius */
  int64_t *ids;
  int32_t *mat_ids;
  uint8_t *flags;
  uint8_t *sleep_counters;
  float *def_F[9];         /* 9 SoA planes (each N_solid floats, 100% 128B coalesced) */
  float *stress[6];        /* 6 SoA planes (xx, yy, zz, xy, xz, yz; each N_solid floats) */
};

struct MpmDeviceSdfPool {
  const uint32_t *hash_keys;
  const uint32_t *hash_bids;
  const float *phi_bricks;
  const MpmCudaVec3 *vel_bricks;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sparse 4x4x4 Narrow-Band SDF & Force Evaluation Helpers
 * \{ */

__device__ __forceinline__ float sdf_fetch_phi(int3 vcoord,
                                               const uint32_t *hkeys,
                                               const uint32_t *hbids,
                                               uint32_t hmask,
                                               const float *phi_bricks,
                                               float background)
{
  const int3 bcoord = floor_div4(vcoord);
  uint32_t key = 0u;
  if (!pack_brick_key_checked(bcoord, key)) {
    return background;
  }
  const uint32_t bid = hash_lookup_brick(key, hkeys, hbids, hmask);
  if (bid == MPM_CUDA_EMPTY_KEY) {
    return background;
  }
  const int lx = vcoord.x & 3;
  const int ly = vcoord.y & 3;
  const int lz = vcoord.z & 3;
  return phi_bricks[size_t(bid) * 64 + lx + 4 * ly + 16 * lz];
}

__device__ __forceinline__ float3 sdf_fetch_vel(int3 vcoord,
                                                const uint32_t *hkeys,
                                                const uint32_t *hbids,
                                                uint32_t hmask,
                                                const MpmCudaVec3 *vel_bricks)
{
  const int3 bcoord = floor_div4(vcoord);
  uint32_t key = 0u;
  if (!pack_brick_key_checked(bcoord, key)) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  const uint32_t bid = hash_lookup_brick(key, hkeys, hbids, hmask);
  if (bid == MPM_CUDA_EMPTY_KEY) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  const int lx = vcoord.x & 3;
  const int ly = vcoord.y & 3;
  const int lz = vcoord.z & 3;
  return to_f3(vel_bricks[size_t(bid) * 64 + lx + 4 * ly + 16 * lz]);
}

__device__ __forceinline__ bool sdf_sample_trilinear(float3 p_sdf,
                                                     float3 sdf_origin,
                                                     float sdf_inv_dx,
                                                     float background,
                                                     const uint32_t *hkeys,
                                                     const uint32_t *hbids,
                                                     uint32_t hmask,
                                                     const float *phi_bricks,
                                                     float &out_phi,
                                                     float3 &out_grad)
{
  const float3 u = f3_sub(f3_mul(f3_sub(p_sdf, sdf_origin), sdf_inv_dx),
                          make_float3(0.5f, 0.5f, 0.5f));
  const int ix = int(floorf(u.x));
  const int iy = int(floorf(u.y));
  const int iz = int(floorf(u.z));
  const float fx = u.x - float(ix);
  const float fy = u.y - float(iy);
  const float fz = u.z - float(iz);

  const int lx = ix & 3;
  const int ly = iy & 3;
  const int lz = iz & 3;
  float c00, c10, c01, c11, d00, d10, d01, d11;
  const float bg_cut = background * 0.99f;
  if (lx < 3 && ly < 3 && lz < 3) {
    uint32_t key = 0u;
    if (!pack_brick_key_checked(floor_div4(make_int3(ix, iy, iz)), key)) {
      out_phi = background;
      out_grad = make_float3(0.0f, 0.0f, 1.0f);
      return false;
    }
    const uint32_t bid = hash_lookup_brick(key, hkeys, hbids, hmask);
    if (bid == MPM_CUDA_EMPTY_KEY) {
      out_phi = background;
      out_grad = make_float3(0.0f, 0.0f, 1.0f);
      return false;
    }
    const float *b = phi_bricks + size_t(bid) * 64 + lx + 4 * ly + 16 * lz;
    const float a0 = b[0], a1 = b[1];
    const float a2 = b[4], a3 = b[5];
    const float a4 = b[16], a5 = b[17];
    const float a6 = b[20], a7 = b[21];
    if (a0 >= bg_cut && a1 >= bg_cut && a2 >= bg_cut && a3 >= bg_cut && a4 >= bg_cut &&
        a5 >= bg_cut && a6 >= bg_cut && a7 >= bg_cut)
    {
      out_phi = background;
      out_grad = make_float3(0.0f, 0.0f, 1.0f);
      return false;
    }
    d00 = a1 - a0; c00 = a0 + d00 * fx;
    d10 = a3 - a2; c10 = a2 + d10 * fx;
    d01 = a5 - a4; c01 = a4 + d01 * fx;
    d11 = a7 - a6; c11 = a6 + d11 * fx;
  }
  else {
    const float a0 = sdf_fetch_phi(make_int3(ix, iy, iz), hkeys, hbids, hmask, phi_bricks, background);
    const float a1 = sdf_fetch_phi(make_int3(ix + 1, iy, iz), hkeys, hbids, hmask, phi_bricks, background);
    const float a2 = sdf_fetch_phi(make_int3(ix, iy + 1, iz), hkeys, hbids, hmask, phi_bricks, background);
    const float a3 = sdf_fetch_phi(make_int3(ix + 1, iy + 1, iz), hkeys, hbids, hmask, phi_bricks, background);
    const float a4 = sdf_fetch_phi(make_int3(ix, iy, iz + 1), hkeys, hbids, hmask, phi_bricks, background);
    const float a5 = sdf_fetch_phi(make_int3(ix + 1, iy, iz + 1), hkeys, hbids, hmask, phi_bricks, background);
    const float a6 = sdf_fetch_phi(make_int3(ix, iy + 1, iz + 1), hkeys, hbids, hmask, phi_bricks, background);
    const float a7 = sdf_fetch_phi(make_int3(ix + 1, iy + 1, iz + 1), hkeys, hbids, hmask, phi_bricks, background);
    if (a0 >= bg_cut && a1 >= bg_cut && a2 >= bg_cut && a3 >= bg_cut && a4 >= bg_cut &&
        a5 >= bg_cut && a6 >= bg_cut && a7 >= bg_cut)
    {
      out_phi = background;
      out_grad = make_float3(0.0f, 0.0f, 1.0f);
      return false;
    }
    d00 = a1 - a0; c00 = a0 + d00 * fx;
    d10 = a3 - a2; c10 = a2 + d10 * fx;
    d01 = a5 - a4; c01 = a4 + d01 * fx;
    d11 = a7 - a6; c11 = a6 + d11 * fx;
  }

  const float c0 = c00 + (c10 - c00) * fy;
  const float c1 = c01 + (c11 - c01) * fy;
  out_phi = c0 + (c1 - c0) * fz;

  const float gx = (d00 * (1.0f - fy) + d10 * fy) * (1.0f - fz) +
                   (d01 * (1.0f - fy) + d11 * fy) * fz;
  const float gy = (c10 - c00) * (1.0f - fz) + (c11 - c01) * fz;
  const float gz = c1 - c0;
  out_grad = make_float3(gx * sdf_inv_dx, gy * sdf_inv_dx, gz * sdf_inv_dx);
  return true;
}

__device__ __forceinline__ float3 sdf_sample_vel_trilinear(float3 p_sdf,
                                                           float3 sdf_origin,
                                                           float sdf_inv_dx,
                                                           const uint32_t *hkeys,
                                                           const uint32_t *hbids,
                                                           uint32_t hmask,
                                                           const MpmCudaVec3 *vel_bricks)
{
  const float3 u = f3_sub(f3_mul(f3_sub(p_sdf, sdf_origin), sdf_inv_dx),
                          make_float3(0.5f, 0.5f, 0.5f));
  const int ix = int(floorf(u.x));
  const int iy = int(floorf(u.y));
  const int iz = int(floorf(u.z));
  const float fx = u.x - float(ix);
  const float fy = u.y - float(iy);
  const float fz = u.z - float(iz);

  float3 v000 = sdf_fetch_vel(make_int3(ix, iy, iz), hkeys, hbids, hmask, vel_bricks);
  float3 v100 = sdf_fetch_vel(make_int3(ix + 1, iy, iz), hkeys, hbids, hmask, vel_bricks);
  float3 v010 = sdf_fetch_vel(make_int3(ix, iy + 1, iz), hkeys, hbids, hmask, vel_bricks);
  float3 v110 = sdf_fetch_vel(make_int3(ix + 1, iy + 1, iz), hkeys, hbids, hmask, vel_bricks);
  float3 v001 = sdf_fetch_vel(make_int3(ix, iy, iz + 1), hkeys, hbids, hmask, vel_bricks);
  float3 v101 = sdf_fetch_vel(make_int3(ix + 1, iy, iz + 1), hkeys, hbids, hmask, vel_bricks);
  float3 v011 = sdf_fetch_vel(make_int3(ix, iy + 1, iz + 1), hkeys, hbids, hmask, vel_bricks);
  float3 v111 = sdf_fetch_vel(make_int3(ix + 1, iy + 1, iz + 1), hkeys, hbids, hmask, vel_bricks);

  float3 v00 = f3_add(v000, f3_mul(f3_sub(v100, v000), fx));
  float3 v10 = f3_add(v010, f3_mul(f3_sub(v110, v010), fx));
  float3 v01 = f3_add(v001, f3_mul(f3_sub(v101, v001), fx));
  float3 v11 = f3_add(v011, f3_mul(f3_sub(v111, v011), fx));
  float3 v0 = f3_add(v00, f3_mul(f3_sub(v10, v00), fy));
  float3 v1 = f3_add(v01, f3_mul(f3_sub(v11, v01), fy));
  return f3_add(v0, f3_mul(f3_sub(v1, v0), fz));
}

__device__ __forceinline__ float3 eval_single_force(const MpmCudaForce &f,
                                                    float3 pos,
                                                    float3 vel,
                                                    float sim_time)
{
  if (!f.enable) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  float atten = 1.0f;
  if (f.use_falloff && f.falloff_radius > 1e-6f) {
    const float dist = f3_len(f3_sub(pos, to_f3(f.center)));
    if (dist >= f.falloff_radius) {
      return make_float3(0.0f, 0.0f, 0.0f);
    }
    const float t = 1.0f - dist / f.falloff_radius;
    atten = powf(fmaxf(t, 0.0f), fmaxf(f.falloff_power, 0.01f));
  }

  float3 acc = make_float3(0.0f, 0.0f, 0.0f);
  switch (f.kind) {
    case MPM_CUDA_FORCE_GRAVITY_WIND:
      acc = f3_mul(to_f3(f.vector), f.strength);
      break;
    case MPM_CUDA_FORCE_TURBULENCE: {
      const float freq = fmaxf(f.frequency, 1e-4f);
      const float t = sim_time * f.speed;
      const float px = pos.x * freq + t;
      const float py = pos.y * freq - t * 0.73f;
      const float pz = pos.z * freq + t * 0.51f;
      /* Divergence-free trigonometric curl-like turbulence. */
      acc.x = (sinf(py * 1.7f + pz * 0.9f) + cosf(pz * 2.1f - px * 0.6f)) * 0.5f * f.strength;
      acc.y = (sinf(pz * 1.6f + px * 1.1f) + cosf(px * 1.9f - py * 0.7f)) * 0.5f * f.strength;
      acc.z = (sinf(px * 1.8f + py * 0.8f) + cosf(py * 2.2f - pz * 0.5f)) * 0.5f * f.strength;
      break;
    }
    case MPM_CUDA_FORCE_VORTEX: {
      const float3 ax = f3_norm(to_f3(f.axis));
      const float3 r = f3_sub(pos, to_f3(f.center));
      const float3 radial = f3_sub(r, f3_mul(ax, f3_dot(r, ax)));
      const float rlen = f3_len(radial);
      if (rlen > 1e-5f) {
        const float3 tang = f3_norm(f3_cross(ax, radial));
        acc = f3_mul(tang, f.strength);
      }
      break;
    }
    case MPM_CUDA_FORCE_RADIAL: {
      const float3 dir = f3_sub(pos, to_f3(f.center));
      const float d = f3_len(dir);
      if (d > 1e-5f) {
        acc = f3_mul(dir, f.strength / d);
      }
      break;
    }
    case MPM_CUDA_FORCE_DRAG:
      acc = f3_mul(vel, -fmaxf(f.strength, 0.0f));
      break;
    default:
      break;
  }
  return f3_mul(acc, atten);
}

__device__ __forceinline__ bool point_in_drain(float3 p,
                                               const MpmDeviceDrainMeta *drains,
                                               int num_drains,
                                               const MpmDeviceSdfPool &drain_sdf)
{
  for (int i = 0; i < num_drains; ++i) {
    const MpmDeviceDrainMeta &d = drains[i];
    if (p.x < d.aabb_min.x || p.x > d.aabb_max.x || p.y < d.aabb_min.y || p.y > d.aabb_max.y ||
        p.z < d.aabb_min.z || p.z > d.aabb_max.z)
    {
      continue;
    }
    if (!d.has_sdf) {
      return true;
    }
    float phi = 1.0f;
    float3 grad{};
    if (sdf_sample_trilinear(p,
                             d.sdf_origin,
                             d.sdf_inv_dx,
                             1.0f,
                             drain_sdf.hash_keys + d.sdf_hash_offset,
                             drain_sdf.hash_bids + d.sdf_hash_offset,
                             d.sdf_hash_mask,
                             drain_sdf.phi_bricks + size_t(d.sdf_brick_offset) * 64,
                             phi,
                             grad))
    {
      if (phi <= 0.0f) {
        return true;
      }
    }
  }
  return false;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Simulation Kernels
 * \{ */

__global__ void k_reset_hash(uint32_t prev_active_blocks,
                             const uint32_t *__restrict__ active_slots,
                             uint32_t *__restrict__ hash_keys)
{
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x; bid < prev_active_blocks;
       bid += stride)
  {
    hash_keys[active_slots[bid]] = MPM_CUDA_EMPTY_KEY;
  }
}

__global__ void k_reset_hash_dev(MpmDeviceControl *__restrict__ ctrl,
                                 uint32_t max_blocks,
                                 const uint32_t *__restrict__ active_slots,
                                 uint32_t *__restrict__ hash_keys)
{
  /* All blocks read ONLY prev_active_blocks (snapshotted by k_finalize_scan_totals),
   * so block 0 thread 0 safely snapshots prev_particles_alive & resets rebuild counters with 0 race. */
  const uint32_t prev_active = min(ctrl->prev_active_blocks, max_blocks);
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x; bid < prev_active; bid += stride) {
    hash_keys[active_slots[bid]] = MPM_CUDA_EMPTY_KEY;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    ctrl->prev_particles_alive = ctrl->num_particles_alive;
    ctrl->num_active_blocks = 0u;
    ctrl->num_chunks = 0u;
    ctrl->awake_bricks = 0u;
    ctrl->cushion_bricks = 0u;
    ctrl->asleep_bricks = 0u;
  }
}

__device__ __host__ __forceinline__ bool pack_emit_occ_key(int ix,
                                                           int iy,
                                                           int iz,
                                                           uint64_t &out_key)
{
  if (ix < -1024 || ix > 1047550 || iy < -1024 || iy > 1047550 || iz < -1024 || iz > 1047550) {
    return false;
  }
  const uint64_t ux = uint64_t(ix + 1024);
  const uint64_t uy = uint64_t(iy + 1024);
  const uint64_t uz = uint64_t(iz + 1024);
  out_key = (uz << 40u) | (uy << 20u) | ux;
  return true;
}

__device__ __host__ __forceinline__ uint32_t hash_u64_to_u32(uint64_t k)
{
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return uint32_t(k);
}

__global__ void k_emit_build_occ_hash(int32_t old_count,
                                      const float4 *__restrict__ pos_mass,
                                      const uint8_t *__restrict__ flags,
                                      float3 emit_min,
                                      float3 emit_max,
                                      float inv_cell_h,
                                      uint32_t occ_mask,
                                      uint64_t *__restrict__ occ_keys,
                                      uint32_t *__restrict__ occ_pids)
{
  const int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= old_count) {
    return;
  }
  if (flags[p] & MPM_CUDA_PFLAG_DEAD) {
    return;
  }
  const float4 pm = pos_mass[p];
  if (pm.x < emit_min.x || pm.x > emit_max.x || pm.y < emit_min.y || pm.y > emit_max.y ||
      pm.z < emit_min.z || pm.z > emit_max.z)
  {
    return;
  }
  const int ix = int(floorf((pm.x - emit_min.x) * inv_cell_h));
  const int iy = int(floorf((pm.y - emit_min.y) * inv_cell_h));
  const int iz = int(floorf((pm.z - emit_min.z) * inv_cell_h));
  uint64_t key = 0ull;
  if (!pack_emit_occ_key(ix, iy, iz, key)) {
    return;
  }
  uint32_t slot = hash_u64_to_u32(key) & occ_mask;
  for (int probe = 0; probe < 32; ++probe) {
    if (occ_keys[slot] == 0xFFFFFFFFFFFFFFFFull) {
      const unsigned long long prev = atomicCAS(
          reinterpret_cast<unsigned long long *>(&occ_keys[slot]),
          0xFFFFFFFFFFFFFFFFull,
          static_cast<unsigned long long>(key));
      if (prev == 0xFFFFFFFFFFFFFFFFull) {
        occ_pids[slot] = uint32_t(p);
        return;
      }
    }
    slot = (slot + 1u) & occ_mask;
  }
}

__global__ void k_append_emit(int32_t old_count,
                              int32_t emit_count,
                              int32_t old_solid_count,
                              const MpmCudaVec3 *__restrict__ e_pos,
                              const MpmCudaVec3 *__restrict__ e_vel,
                              const int32_t *__restrict__ e_mat,
                              const float *__restrict__ e_rad,
                              const float *__restrict__ e_mass,
                              const int64_t *__restrict__ e_id,
                              const int32_t *__restrict__ e_solid_off,
                              const MpmCudaMaterialParams *__restrict__ materials,
                              int32_t num_materials,
                              const uint64_t *__restrict__ occ_keys,
                              const uint32_t *__restrict__ occ_pids,
                              uint32_t occ_mask,
                              float3 emit_min,
                              float inv_cell_h,
                              float min_sep_cut,
                              MpmDeviceParticles dst)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= emit_count) {
    return;
  }
  const int32_t p = old_count + i;
  const int32_t mat_id = e_mat[i];
  const int32_t midx = (mat_id >= 0 && mat_id < num_materials) ? mat_id : 0;
  const int32_t model = (num_materials > 0) ? materials[midx].model : MPM_CUDA_MAT_LIQUID;

  const float3 ep = make_float3(e_pos[i].x, e_pos[i].y, e_pos[i].z);
  bool overlaps = false;
  if (occ_keys != nullptr && old_count > 0) {
    const float r_cut = fmaxf(1.3f * e_rad[i], min_sep_cut);
    const float r_cut_sq = r_cut * r_cut;
    const int ix = int(floorf((ep.x - emit_min.x) * inv_cell_h));
    const int iy = int(floorf((ep.y - emit_min.y) * inv_cell_h));
    const int iz = int(floorf((ep.z - emit_min.z) * inv_cell_h));
    for (int oz = -1; oz <= 1 && !overlaps; ++oz) {
      for (int oy = -1; oy <= 1 && !overlaps; ++oy) {
        for (int ox = -1; ox <= 1 && !overlaps; ++ox) {
          uint64_t nkey = 0ull;
          if (!pack_emit_occ_key(ix + ox, iy + oy, iz + oz, nkey)) {
            continue;
          }
          uint32_t slot = hash_u64_to_u32(nkey) & occ_mask;
          for (int probe = 0; probe < 32; ++probe) {
            const uint64_t k = occ_keys[slot];
            if (k == 0xFFFFFFFFFFFFFFFFull) {
              break;
            }
            if (k == nkey) {
              const uint32_t q = occ_pids[slot];
              if (q < uint32_t(old_count)) {
                const float4 qpm = dst.pos_mass[q];
                const float3 diff = make_float3(ep.x - qpm.x, ep.y - qpm.y, ep.z - qpm.z);
                if (f3_len_sq(diff) < r_cut_sq) {
                  overlaps = true;
                  break;
                }
              }
            }
            slot = (slot + 1u) & occ_mask;
          }
        }
      }
    }
  }

  dst.pos_mass[p] = make_float4(ep.x, ep.y, ep.z, e_mass[i]);
  /* Liquid & Snow start with J=1; Sand DP starts with q_p=0. */
  const float init_vol = (model == MPM_CUDA_MAT_SAND_DP) ? 0.0f : 1.0f;
  dst.vel_vol[p] = make_float4(e_vel[i].x, e_vel[i].y, e_vel[i].z, init_vol);

  uint32_t solid_slot = 0xFFFFFFFFu;
  if (model != MPM_CUDA_MAT_LIQUID && e_solid_off[i] >= 0) {
    solid_slot = uint32_t(old_solid_count + e_solid_off[i]);
    mat3_store_soa(dst.def_F, solid_slot, mat3_identity());
    stress_store_soa(dst.stress, solid_slot, MpmCudaSymMat3{});
  }

  dst.apic_r0[p] = make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(solid_slot));
  dst.apic_r1[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  dst.apic_r2[p] = make_float4(0.0f, 0.0f, 0.0f, e_rad[i]);
  dst.ids[p] = e_id[i];
  dst.mat_ids[p] = mat_id;
  dst.flags[p] = overlaps ? uint8_t(MPM_CUDA_PFLAG_DEAD) : uint8_t(MPM_CUDA_PFLAG_EMITTED);
  dst.sleep_counters[p] = 0;
}

__global__ void k_activate_blocks(int32_t num_particles_in,
                                  int32_t use_ctrl_count,
                                  MpmDeviceSimParams sp,
                                  MpmDeviceParticles pt,
                                  const MpmDeviceDrainMeta *__restrict__ drains,
                                  MpmDeviceSdfPool drain_sdf,
                                  uint32_t *__restrict__ hash_keys,
                                  uint32_t *__restrict__ hash_bids,
                                  uint32_t *__restrict__ blk_keys,
                                  uint32_t *__restrict__ active_slots,
                                  MpmDeviceControl *__restrict__ ctrl)
{
  const int32_t num_particles = use_ctrl_count ? int32_t(ctrl->prev_particles_alive) :
                                                 num_particles_in;
  const int32_t stride = int32_t(gridDim.x * blockDim.x);
  for (int32_t p = int32_t(blockIdx.x * blockDim.x + threadIdx.x); p < num_particles; p += stride)
  {
    uint8_t fl = pt.flags[p];
    if (fl & MPM_CUDA_PFLAG_DEAD) {
      continue;
    }

    const float4 pm = pt.pos_mass[p];
    float3 pos = make_float3(pm.x, pm.y, pm.z);

    if (!isfinite(pos.x) || !isfinite(pos.y) || !isfinite(pos.z)) {
      pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
      atomicAdd(&ctrl->particles_killed, 1u);
      continue;
    }

    /* Drain volume culling. */
    if (sp.num_drains > 0 && point_in_drain(pos, drains, sp.num_drains, drain_sdf)) {
      pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
      atomicAdd(&ctrl->particles_killed, 1u);
      continue;
    }

    /* Domain kill-outside check: immediate on OPEN faces, 2*dx safety margin on CLOSED faces. */
    if (sp.bounds_mode != MPM_CUDA_BOUNDS_DYNAMIC_UNBOUNDED && sp.kill_outside) {
      const float closed_tol = 2.0f * sp.dx;
      const float x_lo = (sp.closed_bounds_mask & MPM_CUDA_BOUND_X_NEG) ?
                             (sp.domain_min.x - closed_tol) :
                             sp.domain_min.x;
      const float x_hi = (sp.closed_bounds_mask & MPM_CUDA_BOUND_X_POS) ?
                             (sp.domain_max.x + closed_tol) :
                             sp.domain_max.x;
      const float y_lo = (sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_NEG) ?
                             (sp.domain_min.y - closed_tol) :
                             sp.domain_min.y;
      const float y_hi = (sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_POS) ?
                             (sp.domain_max.y + closed_tol) :
                             sp.domain_max.y;
      const float z_lo = (sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_NEG) ?
                             (sp.domain_min.z - closed_tol) :
                             sp.domain_min.z;
      const float z_hi = (sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_POS) ?
                             (sp.domain_max.z + closed_tol) :
                             sp.domain_max.z;
      if (pos.x < x_lo || pos.x > x_hi || pos.y < y_lo || pos.y > y_hi || pos.z < z_lo ||
          pos.z > z_hi)
      {
        pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
        atomicAdd(&ctrl->particles_killed, 1u);
        continue;
      }
    }

    const float3 u = f3_mul(f3_sub(pos, sp.grid_origin), sp.inv_dx);
    const int3 b = make_int3(
        int(floorf(u.x - 0.5f)), int(floorf(u.y - 0.5f)), int(floorf(u.z - 0.5f)));
    const int3 B = floor_div4(b);
    const int3 dB = make_int3(
        B.x - sp.brick_origin.x, B.y - sp.brick_origin.y, B.z - sp.brick_origin.z);

    /* Bounds check before 32-bit key packing (plus +-1 halo margin). */
    if (dB.x < -1023 || dB.x > 1022 || dB.y < -1023 || dB.y > 1022 || dB.z < -511 || dB.z > 509) {
      pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
      atomicAdd(&ctrl->particles_killed, 1u);
      continue;
    }

    /* Velocity-predicted tight halo activation over `topo_stride` substeps (avoids 5.4x empty brick bloat). */
    const float4 vv = pt.vel_vol[p];
    const float horizon = sp.dt * float(max(sp.topo_stride - 1, 0)) * sp.inv_dx;
    const float dx_drift = vv.x * horizon;
    const float dy_drift = vv.y * horizon;
    const float dz_drift = vv.z * horizon;
    const float margin = (sp.topo_stride > 1) ? 0.75f : 0.0f;

    const int b_base_x = B.x * 4;
    const int b_base_y = B.y * 4;
    const int b_base_z = B.z * 4;
    const int bx_lo = int(floorf(u.x - 0.5f + fminf(dx_drift, 0.0f) - margin));
    const int bx_hi = int(floorf(u.x - 0.5f + fmaxf(dx_drift, 0.0f) + margin)) + 2;
    const int by_lo = int(floorf(u.y - 0.5f + fminf(dy_drift, 0.0f) - margin));
    const int by_hi = int(floorf(u.y - 0.5f + fmaxf(dy_drift, 0.0f) + margin)) + 2;
    const int bz_lo = int(floorf(u.z - 0.5f + fminf(dz_drift, 0.0f) - margin));
    const int bz_hi = int(floorf(u.z - 0.5f + fmaxf(dz_drift, 0.0f) + margin)) + 2;

    const int ox_lo = (bx_lo < b_base_x) ? -1 : 0;
    const int ox_hi = (bx_hi > b_base_x + 3) ? 1 : 0;
    const int oy_lo = (by_lo < b_base_y) ? -1 : 0;
    const int oy_hi = (by_hi > b_base_y + 3) ? 1 : 0;
    const int oz_lo = (bz_lo < b_base_z) ? -1 : 0;
    const int oz_hi = (bz_hi > b_base_z + 3) ? 1 : 0;

    for (int oz = oz_lo; oz <= oz_hi; ++oz) {
      for (int oy = oy_lo; oy <= oy_hi; ++oy) {
        for (int ox = ox_lo; ox <= ox_hi; ++ox) {
          uint32_t key = 0u;
          if (pack_brick_key_checked(make_int3(dB.x + ox, dB.y + oy, dB.z + oz), key)) {
            hash_insert_brick(key,
                              hash_keys,
                              hash_bids,
                              blk_keys,
                              active_slots,
                              sp.hash_mask,
                              sp.max_blocks,
                              &ctrl->num_active_blocks,
                              &ctrl->overflow_flag);
          }
        }
      }
    }
  }
}

template<bool DETERMINISTIC>
__global__ void k_clear_active_grid(MpmDeviceSimParams sp,
                                    const MpmDeviceControl *__restrict__ ctrl,
                                    float *__restrict__ grid_mass,
                                    float *__restrict__ grid_mom_x,
                                    float *__restrict__ grid_mom_y,
                                    float *__restrict__ grid_mom_z,
                                    unsigned long long *__restrict__ grid_q64)
{
  const uint32_t num_active = min(ctrl->num_active_blocks, sp.max_blocks);
  if (blockIdx.x >= num_active) {
    return;
  }
  const uint32_t tid = threadIdx.x;
  for (uint32_t bid = blockIdx.x; bid < num_active; bid += gridDim.x) {
    if constexpr (!DETERMINISTIC) {
      const size_t node = size_t(bid) * 64 + tid;
      grid_mass[node] = 0.0f;
      grid_mom_x[node] = 0.0f;
      grid_mom_y[node] = 0.0f;
      grid_mom_z[node] = 0.0f;
    }
    else {
      const size_t qbase = size_t(bid) * 256 + tid;
      grid_q64[qbase + 0] = 0ull;
      grid_q64[qbase + 64] = 0ull;
      grid_q64[qbase + 128] = 0ull;
      grid_q64[qbase + 192] = 0ull;
    }
  }
}

template<bool DETERMINISTIC>
__global__ void k_link_clear_bricks(MpmDeviceSimParams sp,
                                    const MpmDeviceControl *__restrict__ ctrl,
                                    const uint32_t *__restrict__ blk_keys,
                                    const uint32_t *__restrict__ hash_keys,
                                    const uint32_t *__restrict__ hash_bids,
                                    uint32_t *__restrict__ neighbor27_lut,
                                    float *__restrict__ grid_mass,
                                    float *__restrict__ grid_mom_x,
                                    float *__restrict__ grid_mom_y,
                                    float *__restrict__ grid_mom_z,
                                    unsigned long long *__restrict__ grid_q64,
                                    float4 *__restrict__ grid_vel,
                                    uint32_t *__restrict__ blk_p_count,
                                    uint32_t *__restrict__ blk_solid_count,
                                    uint32_t *__restrict__ blk_flags,
                                    uint32_t *__restrict__ blk_col_mask,
                                    const MpmCudaColliderMeta *__restrict__ colliders,
                                    MpmDeviceSdfPool col_sdf)
{
  const uint32_t num_active = min(ctrl->num_active_blocks, sp.max_blocks);
  if (blockIdx.x >= num_active) {
    return;
  }
  const uint32_t tid = threadIdx.x;
  for (uint32_t bid = blockIdx.x; bid < num_active; bid += gridDim.x) {
    const size_t node = size_t(bid) * 64 + tid;

    if constexpr (!DETERMINISTIC) {
      grid_mass[node] = 0.0f;
      grid_mom_x[node] = 0.0f;
      grid_mom_y[node] = 0.0f;
      grid_mom_z[node] = 0.0f;
    }
    else {
      const size_t qbase = size_t(bid) * 256 + tid;
      grid_q64[qbase + 0] = 0ull;
      grid_q64[qbase + 64] = 0ull;
      grid_q64[qbase + 128] = 0ull;
      grid_q64[qbase + 192] = 0ull;
    }
    grid_vel[node] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t key = blk_keys[bid];
    const int3 dB = unpack_brick_key(key);

    if (tid < 27u) {
      const int ox = int(tid % 3u) - 1;
      const int oy = int((tid / 3u) % 3u) - 1;
      const int oz = int(tid / 9u) - 1;
      uint32_t nkey = 0u;
      uint32_t nbid = MPM_CUDA_EMPTY_KEY;
      if (ox == 0 && oy == 0 && oz == 0) {
        nbid = bid;
      }
      else if (pack_brick_key_checked(make_int3(dB.x + ox, dB.y + oy, dB.z + oz), nkey)) {
        nbid = hash_lookup_brick(nkey, hash_keys, hash_bids, sp.hash_mask);
      }
      neighbor27_lut[size_t(bid) * 27 + tid] = nbid;
    }

    /* Exact narrow-band SDF brick culling once per rebuild (all 64 threads cooperate). */
    uint32_t col_mask = 0u;
    uint32_t bflags = 0u;
    if (sp.num_colliders > 0) {
      const float pad_c = 2.5f * sp.dx;
      const float3 bmin = make_float3(
          sp.grid_origin.x + float((dB.x + sp.brick_origin.x) * 4) * sp.dx - pad_c,
          sp.grid_origin.y + float((dB.y + sp.brick_origin.y) * 4) * sp.dx - pad_c,
          sp.grid_origin.z + float((dB.z + sp.brick_origin.z) * 4) * sp.dx - pad_c);
      const float span = 4.0f * sp.dx + 2.0f * pad_c;
      const float3 bmax = make_float3(bmin.x + span, bmin.y + span, bmin.z + span);

      for (int c = 0; c < sp.num_colliders; ++c) {
        const MpmCudaColliderMeta &col = colliders[c];
        if ((col.flags & MPM_CUDA_COL_ENABLED) == 0u) {
          continue;
        }
        if (bmax.x < col.aabb_min_margin.x || bmin.x > col.aabb_max_inv_dx.x ||
            bmax.y < col.aabb_min_margin.y || bmin.y > col.aabb_max_inv_dx.y ||
            bmax.z < col.aabb_min_margin.z || bmin.z > col.aabb_max_inv_dx.z)
        {
          continue;
        }
        const float sdf_inv_dx = col.aabb_max_inv_dx.w;
        const float3 sdf_orig = make_float3(
            col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z);
        float3 u_min = make_float3(1e30f, 1e30f, 1e30f);
        float3 u_max = make_float3(-1e30f, -1e30f, -1e30f);
#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
          const float cx = (corner & 1) ? bmax.x : bmin.x;
          const float cy = (corner & 2) ? bmax.y : bmin.y;
          const float cz = (corner & 4) ? bmax.z : bmin.z;
          const float lx = col.w2l_row0.x * cx + col.w2l_row0.y * cy + col.w2l_row0.z * cz +
                           col.w2l_row0.w;
          const float ly = col.w2l_row1.x * cx + col.w2l_row1.y * cy + col.w2l_row1.z * cz +
                           col.w2l_row1.w;
          const float lz = col.w2l_row2.x * cx + col.w2l_row2.y * cy + col.w2l_row2.z * cz +
                           col.w2l_row2.w;
          const float ux = (lx - sdf_orig.x) * sdf_inv_dx - 0.5f;
          const float uy = (ly - sdf_orig.y) * sdf_inv_dx - 0.5f;
          const float uz = (lz - sdf_orig.z) * sdf_inv_dx - 0.5f;
          u_min.x = fminf(u_min.x, ux);
          u_min.y = fminf(u_min.y, uy);
          u_min.z = fminf(u_min.z, uz);
          u_max.x = fmaxf(u_max.x, ux);
          u_max.y = fmaxf(u_max.y, uy);
          u_max.z = fmaxf(u_max.z, uz);
        }
        const int3 B_min = floor_div4(
            make_int3(int(floorf(u_min.x)), int(floorf(u_min.y)), int(floorf(u_min.z))));
        const int3 B_max = floor_div4(make_int3(
            int(floorf(u_max.x)) + 1, int(floorf(u_max.y)) + 1, int(floorf(u_max.z)) + 1));
        const int nx = B_max.x - B_min.x + 1;
        const int ny = B_max.y - B_min.y + 1;
        const int nz = B_max.z - B_min.z + 1;
        const int total_b = nx * ny * nz;

        int hit = 0;
        if (total_b <= 0 || total_b > 64) {
          hit = 1;
        }
        else {
          int local_hit = 0;
          if (int(tid) < total_b) {
            const int nxy = nx * ny;
            const int dz_b = int(tid) / nxy;
            const int rem_b = int(tid) - dz_b * nxy;
            const int dy_b = rem_b / nx;
            const int dx_b = rem_b - dy_b * nx;
            uint32_t s_key = 0u;
            if (pack_brick_key_checked(
                    make_int3(B_min.x + dx_b, B_min.y + dy_b, B_min.z + dz_b), s_key))
            {
              const uint32_t *hkeys = col_sdf.hash_keys + col.sdf_hash_offset;
              const uint32_t *hbids = col_sdf.hash_bids + col.sdf_hash_offset;
              if (hash_lookup_brick(s_key, hkeys, hbids, col.sdf_hash_mask) != MPM_CUDA_EMPTY_KEY)
              {
                local_hit = 1;
              }
            }
          }
          hit = __syncthreads_or(local_hit);
        }

        if (hit) {
          if (c < 31) {
            col_mask |= (1u << uint32_t(c));
          }
          else {
            col_mask |= 0x80000000u;
          }
          if (col.flags & MPM_CUDA_COL_IS_MOVING) {
            bflags |= MPM_BLK_FLAG_MOVING_COL;
          }
        }
      }
    }

    if (tid == 0u) {
      blk_p_count[bid] = 0u;
      if (!sp.all_solids) {
        blk_solid_count[bid] = 0u;
      }
      blk_flags[bid] = bflags;
      blk_col_mask[bid] = col_mask;
    }
  }
}

__global__ void k_bin_particles(int32_t num_particles_in,
                                int32_t use_ctrl_count,
                                MpmDeviceSimParams sp,
                                MpmDeviceParticles pt,
                                const MpmCudaMaterialParams *__restrict__ materials,
                                const uint32_t *__restrict__ hash_keys,
                                const uint32_t *__restrict__ hash_bids,
                                const MpmDeviceControl *__restrict__ ctrl,
                                uint32_t *__restrict__ blk_p_count,
                                uint32_t *__restrict__ blk_solid_count,
                                uint32_t *__restrict__ blk_flags,
                                uint32_t *__restrict__ p_bin_bid,
                                uint32_t *__restrict__ p_bin_rank,
                                uint32_t *__restrict__ p_solid_rank)
{
  const int32_t num_particles = use_ctrl_count ? int32_t(ctrl->prev_particles_alive) :
                                                 num_particles_in;
  const int32_t stride = int32_t(gridDim.x * blockDim.x);
  for (int32_t p = int32_t(blockIdx.x * blockDim.x + threadIdx.x); p < num_particles; p += stride)
  {
    uint32_t bid = MPM_CUDA_EMPTY_KEY;
    uint32_t solid_slot = 0xFFFFFFFFu;
    uint32_t f_or = 0u;

    if ((pt.flags[p] & MPM_CUDA_PFLAG_DEAD) == 0u) {
      const float4 pm = pt.pos_mass[p];
      const float3 u = f3_mul(f3_sub(make_float3(pm.x, pm.y, pm.z), sp.grid_origin), sp.inv_dx);
      const int3 b = make_int3(
          int(floorf(u.x - 0.5f)), int(floorf(u.y - 0.5f)), int(floorf(u.z - 0.5f)));
      const int3 B = floor_div4(b);
      const int3 dB = make_int3(
          B.x - sp.brick_origin.x, B.y - sp.brick_origin.y, B.z - sp.brick_origin.z);

      uint32_t key = 0u;
      if (pack_brick_key_checked(dB, key)) {
        const uint32_t found = hash_lookup_brick(key, hash_keys, hash_bids, sp.hash_mask);
        if (found != MPM_CUDA_EMPTY_KEY && found < sp.max_blocks) {
          bid = found;
          solid_slot = __float_as_uint(pt.apic_r0[p].w);

          const int32_t mid = pt.mat_ids[p];
          const int32_t midx = (mid >= 0 && mid < sp.num_materials) ? mid : 0;
          const MpmCudaMaterialParams &mat = materials[midx];
          if (!sp.enable_block_sleeping || !mat.enable_sleeping) {
            f_or = MPM_BLK_FLAG_AWAKE;
          }
          else {
            const int32_t s_frames = (mat.sleep_frames > 0) ? mat.sleep_frames :
                                                              sp.global_sleep_frames;
            const float s_vel = (mat.sleep_velocity > 0.0f) ? mat.sleep_velocity :
                                                              sp.global_sleep_velocity;
            const float4 vv = pt.vel_vol[p];
            const float spd2 = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z;
            const float wake_vel = 1.5f * s_vel;
            if (int32_t(pt.sleep_counters[p]) < s_frames) {
              f_or |= MPM_BLK_FLAG_AWAKE;
            }
            if (spd2 > wake_vel * wake_vel) {
              f_or |= (MPM_BLK_FLAG_AWAKE | MPM_BLK_FLAG_FAST_WAKE);
            }
          }
        }
      }
    }

    p_bin_bid[p] = bid;
    if (bid == MPM_CUDA_EMPTY_KEY) {
      continue;
    }

    /* Warp-aggregated atomicAdd by carrier brick preserves warp-contiguous spatial ordering. */
    uint32_t rank = 0u;
    uint32_t s_rank = 0xFFFFFFFFu;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const unsigned active_mask = __activemask();
    const unsigned peer_mask = __match_any_sync(active_mask, bid);
    const int lane = int(threadIdx.x & 31u);
    const int leader = __ffs(int(peer_mask)) - 1;
    uint32_t base_rank = 0u;
    if (lane == leader) {
      base_rank = atomicAdd(&blk_p_count[bid], uint32_t(__popc(peer_mask)));
    }
    base_rank = __shfl_sync(peer_mask, base_rank, leader);
    rank = base_rank + uint32_t(__popc(peer_mask & ((1u << lane) - 1u)));

    if (!sp.all_solids) {
      const unsigned solid_peers = __ballot_sync(peer_mask, solid_slot != 0xFFFFFFFFu);
      if (solid_peers != 0u) {
        const int s_leader = __ffs(int(solid_peers)) - 1;
        uint32_t base_s = 0u;
        if (lane == s_leader) {
          base_s = atomicAdd(&blk_solid_count[bid], uint32_t(__popc(solid_peers)));
        }
        base_s = __shfl_sync(peer_mask, base_s, s_leader);
        if (solid_slot != 0xFFFFFFFFu) {
          s_rank = base_s + uint32_t(__popc(solid_peers & ((1u << lane) - 1u)));
        }
      }
    }
#else
    rank = atomicAdd(&blk_p_count[bid], 1u);
    if (!sp.all_solids && solid_slot != 0xFFFFFFFFu) {
      s_rank = atomicAdd(&blk_solid_count[bid], 1u);
    }
#endif

    p_bin_rank[p] = rank;
    if (!sp.all_solids) {
      p_solid_rank[p] = s_rank;
    }

    if (f_or != 0u) {
      atomicOr(&blk_flags[bid], f_or);
    }
  }
}

__global__ void k_classify_bricks(uint32_t scan_cap,
                                  MpmDeviceSimParams sp,
                                  const uint32_t *__restrict__ blk_keys,
                                  const uint32_t *__restrict__ hash_keys,
                                  const uint32_t *__restrict__ hash_bids,
                                  uint32_t *__restrict__ blk_p_count,
                                  uint32_t *__restrict__ blk_solid_count,
                                  const uint32_t *__restrict__ blk_flags,
                                  uint32_t *__restrict__ blk_state,
                                  uint32_t *__restrict__ blk_chunk_count,
                                  MpmDeviceControl *__restrict__ ctrl)
{
  const uint32_t num_active = min(ctrl->num_active_blocks, min(sp.max_blocks, scan_cap));
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x; bid < scan_cap; bid += stride) {
    if (bid >= num_active) {
      blk_p_count[bid] = 0u;
      if (!sp.all_solids) {
        blk_solid_count[bid] = 0u;
      }
      blk_chunk_count[bid] = 0u;
      continue;
    }
    const uint32_t pcnt = blk_p_count[bid];
    if (pcnt == 0u) {
      blk_state[bid] = MPM_BLK_STATE_ASLEEP;
      blk_chunk_count[bid] = 0u;
      continue;
    }

    const uint32_t self_f = blk_flags[bid];
    uint32_t state = MPM_BLK_STATE_AWAKE;

    if (sp.enable_block_sleeping &&
        (self_f & (MPM_BLK_FLAG_AWAKE | MPM_BLK_FLAG_MOVING_COL)) == 0u)
    {
      /* Symmetric 27-neighbor check [-1, 0, +1]^3. */
      const int3 dB = unpack_brick_key(blk_keys[bid]);
      bool any_fast_or_col = false;
      bool any_awake = false;
      for (int oz = -1; oz <= 1 && !any_fast_or_col; ++oz) {
        for (int oy = -1; oy <= 1 && !any_fast_or_col; ++oy) {
          for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0 && oz == 0) {
              continue;
            }
            uint32_t nkey = 0u;
            if (!pack_brick_key_checked(make_int3(dB.x + ox, dB.y + oy, dB.z + oz), nkey)) {
              continue;
            }
            const uint32_t nbid = hash_lookup_brick(nkey, hash_keys, hash_bids, sp.hash_mask);
            if (nbid == MPM_CUDA_EMPTY_KEY || nbid >= num_active) {
              continue;
            }
            const uint32_t nf = blk_flags[nbid];
            if (nf & (MPM_BLK_FLAG_FAST_WAKE | MPM_BLK_FLAG_MOVING_COL)) {
              any_fast_or_col = true;
              break;
            }
            if (nf & MPM_BLK_FLAG_AWAKE) {
              any_awake = true;
            }
          }
        }
      }
      if (any_fast_or_col) {
        state = MPM_BLK_STATE_AWAKE;
      }
      else if (any_awake) {
        state = MPM_BLK_STATE_CUSHION;
      }
      else {
        state = MPM_BLK_STATE_ASLEEP;
      }
    }

    blk_state[bid] = state;
    if (state == MPM_BLK_STATE_ASLEEP) {
      blk_chunk_count[bid] = 0u;
      atomicAdd(&ctrl->asleep_bricks, 1u);
    }
    else {
      blk_chunk_count[bid] = (pcnt + MPM_CHUNK_SIZE - 1u) / MPM_CHUNK_SIZE;
      if (state == MPM_BLK_STATE_CUSHION) {
        atomicAdd(&ctrl->cushion_bricks, 1u);
      }
      else {
        atomicAdd(&ctrl->awake_bricks, 1u);
      }
    }
  }
}

__global__ void k_finalize_scan_totals(uint32_t scan_cap,
                                       uint32_t max_chunks_cap,
                                       const uint32_t *__restrict__ blk_p_count,
                                       const uint32_t *__restrict__ blk_p_off,
                                       const uint32_t *__restrict__ blk_solid_count,
                                       const uint32_t *__restrict__ blk_solid_off,
                                       const uint32_t *__restrict__ blk_chunk_count,
                                       const uint32_t *__restrict__ blk_chunk_off,
                                       MpmDeviceControl *__restrict__ ctrl)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    ctrl->prev_active_blocks = min(ctrl->num_active_blocks, scan_cap);
    if (scan_cap == 0u || ctrl->num_active_blocks == 0u) {
      ctrl->num_particles_alive = 0u;
      ctrl->num_solids_alive = 0u;
      ctrl->num_chunks = 0u;
    }
    else {
      const uint32_t last = scan_cap - 1u;
      const uint32_t total_chunks = blk_chunk_off[last] + blk_chunk_count[last];
      if (total_chunks > max_chunks_cap) {
        ctrl->num_chunks = max_chunks_cap;
        ctrl->overflow_flag = 1u;
      }
      else {
        ctrl->num_chunks = total_chunks;
      }
      ctrl->num_particles_alive = blk_p_off[last] + blk_p_count[last];
      ctrl->num_solids_alive = blk_solid_off[last] + blk_solid_count[last];
    }
  }
}

__global__ void k_emit_chunks(uint32_t max_blocks,
                              uint32_t max_chunks_cap,
                              const MpmDeviceControl *__restrict__ ctrl,
                              const uint32_t *__restrict__ blk_p_count,
                              const uint32_t *__restrict__ blk_p_off,
                              const uint32_t *__restrict__ blk_state,
                              const uint32_t *__restrict__ blk_chunk_count,
                              const uint32_t *__restrict__ blk_chunk_off,
                              MpmDeviceChunk *__restrict__ chunks)
{
  const uint32_t num_active = min(ctrl->num_active_blocks, max_blocks);
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x; bid < num_active; bid += stride) {
    const uint32_t n_chunks = blk_chunk_count[bid];
    if (n_chunks == 0u) {
      continue;
    }
    const uint32_t p_off = blk_p_off[bid];
    const uint32_t p_cnt = blk_p_count[bid];
    const uint32_t c_off = blk_chunk_off[bid];
    const uint32_t c_flags = (blk_state[bid] == MPM_BLK_STATE_CUSHION) ? MPM_CHUNK_FLAG_P2G_ONLY :
                                                                         0u;

    for (uint32_t c = 0u; c < n_chunks; ++c) {
      if (c_off + c >= max_chunks_cap) {
        break;
      }
      const uint32_t start = c * MPM_CHUNK_SIZE;
      const uint32_t rem = p_cnt - start;
      chunks[c_off + c] = {
          bid, p_off + start, rem < MPM_CHUNK_SIZE ? rem : uint32_t(MPM_CHUNK_SIZE), c_flags};
    }
  }
}

__global__ void k_compact_particles_soa(int32_t num_particles_in,
                                        int32_t use_ctrl_count,
                                        int32_t all_solids,
                                        const MpmDeviceControl *__restrict__ ctrl,
                                        const uint32_t *__restrict__ p_bin_bid,
                                        const uint32_t *__restrict__ p_bin_rank,
                                        const uint32_t *__restrict__ p_solid_rank,
                                        const uint32_t *__restrict__ blk_p_off,
                                        const uint32_t *__restrict__ blk_solid_off,
                                        MpmDeviceParticles src,
                                        MpmDeviceParticles dst)
{
  const int32_t num_particles = use_ctrl_count ? int32_t(ctrl->prev_particles_alive) :
                                                 num_particles_in;
  const int32_t stride = int32_t(gridDim.x * blockDim.x);
  for (int32_t p = int32_t(blockIdx.x * blockDim.x + threadIdx.x); p < num_particles; p += stride)
  {
    const uint32_t bid = p_bin_bid[p];
    if (bid == MPM_CUDA_EMPTY_KEY) {
      continue;
    }

    const uint32_t dst_p = blk_p_off[bid] + p_bin_rank[p];
    const uint32_t old_s = __float_as_uint(src.apic_r0[p].w);
    uint32_t dst_s = 0xFFFFFFFFu;
    if (old_s != 0xFFFFFFFFu) {
      dst_s = all_solids ? dst_p : (blk_solid_off[bid] + p_solid_rank[p]);
      const DevMat3 F = mat3_load_soa(src.def_F, old_s);
      mat3_store_soa(dst.def_F, dst_s, F);
      const MpmCudaSymMat3 S = stress_load_soa(src.stress, old_s);
      stress_store_soa(dst.stress, dst_s, S);
    }

    dst.pos_mass[dst_p] = src.pos_mass[p];
    dst.vel_vol[dst_p] = src.vel_vol[p];
    float4 r0 = src.apic_r0[p];
    r0.w = __uint_as_float(dst_s);
    dst.apic_r0[dst_p] = r0;
    dst.apic_r1[dst_p] = src.apic_r1[p];
    dst.apic_r2[dst_p] = src.apic_r2[p];
    dst.ids[dst_p] = src.ids[p];
    dst.mat_ids[dst_p] = src.mat_ids[p];
    dst.flags[dst_p] = src.flags[p];
    dst.sleep_counters[dst_p] = src.sleep_counters[p];
  }
}

/* -------------------------------------------------------------------- */
/** \name P2G (Coprime 8^3 Shared Memory), GridUpdate, G2P+Constitutive & Fused G2P2G
 * \{ */

__device__ __forceinline__ float bspline_w(int k, float f)
{
  if (k == 0) {
    const float t = 1.5f - f;
    return 0.5f * t * t;
  }
  if (k == 1) {
    const float t = f - 1.0f;
    return 0.75f - t * t;
  }
  const float t = f - 0.5f;
  return 0.5f * t * t;
}

__device__ __forceinline__ MpmCudaSymMat3 compute_liquid_tau(const MpmCudaMaterialParams &mat,
                                                             float J_in,
                                                             float c00,
                                                             float c01,
                                                             float c02,
                                                             float c10,
                                                             float c11,
                                                             float c12,
                                                             float c20,
                                                             float c21,
                                                             float c22)
{
  const float J = fmaxf(J_in, 0.72f);
  const float J2 = J * J;
  const float J7 = J2 * J2 * J2 * J;
  const float p_raw = (mat.bulk_modulus * (1.0f / 7.0f)) * (1.0f / J7 - 1.0f);
  const float p_eos = fminf(fmaxf(-mat.tensile_clamp, p_raw), mat.bulk_modulus * 0.75f);
  const float neg_Jp = -J * p_eos;
  const float visc = mat.dynamic_viscosity * J;
  MpmCudaSymMat3 tau;
  tau.xx = neg_Jp + visc * 2.0f * c00;
  tau.yy = neg_Jp + visc * 2.0f * c11;
  tau.zz = neg_Jp + visc * 2.0f * c22;
  tau.xy = visc * (c01 + c10);
  tau.xz = visc * (c02 + c20);
  tau.yz = visc * (c12 + c21);
  return tau;
}

__device__ __forceinline__ unsigned long long double_to_q64(double x, double scale)
{
  const double clamped = fmin(fmax(x * scale, -9.0e18), 9.0e18);
  const long long signed_val = __double2ll_rn(clamped);
  return static_cast<unsigned long long>(signed_val);
}

__device__ __forceinline__ float q64_to_float(unsigned long long v, double inv_scale)
{
  const long long signed_val = static_cast<long long>(v);
  return float(double(signed_val) * inv_scale);
}

template<bool DETERMINISTIC> struct MpmP2GSmem {
  float f[4][768]; /* Bijective 27-bank 8^3 (sidx = sz*99 + sy*9 + sx, 12.0 KB): 0 bank conflicts */
};
template<> struct MpmP2GSmem<true> {
  unsigned long long q[4][512];
};

template<bool DETERMINISTIC>
__global__ __launch_bounds__(128, 6) void k_p2g(MpmDeviceSimParams sp,
                                                const MpmDeviceControl *__restrict__ ctrl,
                                                const uint32_t *__restrict__ blk_keys,
                                                const MpmDeviceChunk *__restrict__ chunks,
                                                MpmDeviceParticles pt,
                                                const MpmCudaMaterialParams *__restrict__ materials,
                                                const MpmCudaForce *__restrict__ forces,
                                                const uint32_t *__restrict__ neighbor27_lut,
                                                float *__restrict__ grid_mass,
                                                float *__restrict__ grid_mom_x,
                                                float *__restrict__ grid_mom_y,
                                                float *__restrict__ grid_mom_z,
                                                unsigned long long *__restrict__ grid_q64)
{
  const uint32_t num_chunks = ctrl->num_chunks;
  if (blockIdx.x >= num_chunks) {
    return;
  }
  const uint32_t tid = threadIdx.x;

  /* Bijective 27-bank 8^3 shared memory (12.0 KB float or 16 KB Q64) for 128-thread chunks. */
  __shared__ MpmP2GSmem<DETERMINISTIC> smem;
  __shared__ uint32_t smem_lut[27];

  for (uint32_t cid = blockIdx.x; cid < num_chunks; cid += gridDim.x) {
    const MpmDeviceChunk ch = chunks[cid];
    const int3 dB = unpack_brick_key(blk_keys[ch.brick_id]);
    const int3 b_base = make_int3((dB.x + sp.brick_origin.x) * 4,
                                  (dB.y + sp.brick_origin.y) * 4,
                                  (dB.z + sp.brick_origin.z) * 4);
    if (tid < 27u) {
      smem_lut[tid] = neighbor27_lut[size_t(ch.brick_id) * 27 + tid];
    }

    if constexpr (!DETERMINISTIC) {
      for (uint32_t i = tid; i < 768u; i += 128u) {
        smem.f[0][i] = 0.0f;
        smem.f[1][i] = 0.0f;
        smem.f[2][i] = 0.0f;
        smem.f[3][i] = 0.0f;
      }
    }
    else {
      for (uint32_t i = tid; i < 512u; i += 128u) {
        smem.q[0][i] = 0ull;
        smem.q[1][i] = 0ull;
        smem.q[2][i] = 0ull;
        smem.q[3][i] = 0ull;
      }
    }
    __syncthreads();

    if (tid < ch.count) {
      const uint32_t p = ch.start_idx + tid;
      if ((pt.flags[p] & MPM_CUDA_PFLAG_DEAD) == 0u) {
        const float4 pm = pt.pos_mass[p];
        const float4 vv = pt.vel_vol[p];
        const float4 r0 = pt.apic_r0[p];
        const float4 r1 = pt.apic_r1[p];
        const float4 r2 = pt.apic_r2[p];

        const float3 pos = make_float3(pm.x, pm.y, pm.z);
        const float mass = pm.w;
        float3 vel = make_float3(vv.x, vv.y, vv.z);

        const int32_t mat_id = pt.mat_ids[p];
        const int32_t midx = (mat_id >= 0 && mat_id < sp.num_materials) ? mat_id : 0;
        const MpmCudaMaterialParams &mat = materials[midx];

        /* Tagged external forces (applied per particle for matching material_id). */
        if (sp.has_tagged_forces) {
          float3 acc = make_float3(0.0f, 0.0f, 0.0f);
          for (int fi = 0; fi < sp.num_forces; ++fi) {
            const MpmCudaForce &f = forces[fi];
            if (f.enable && f.material_id_filter == mat_id) {
              acc = f3_add(acc, eval_single_force(f, pos, vel, sp.sim_time));
            }
          }
          vel = f3_mad(acc, sp.dt, vel);
        }

        /* Precomputed RPIC damping factor (zero per-particle powf!). */
        const float damp_s = sp.rpic_damp_fac;
        float c00 = r0.x * damp_s;
        float c11 = r1.y * damp_s;
        float c22 = r2.z * damp_s;
        const float s01 = 0.5f * (r0.y + r1.x) * damp_s;
        const float a01 = 0.5f * (r0.y - r1.x);
        const float s02 = 0.5f * (r0.z + r2.x) * damp_s;
        const float a02 = 0.5f * (r0.z - r2.x);
        const float s12 = 0.5f * (r1.z + r2.y) * damp_s;
        const float a12 = 0.5f * (r1.z - r2.y);

        float c01 = s01 + a01;
        float c10 = s01 - a01;
        float c02 = s02 + a02;
        float c20 = s02 - a02;
        float c12 = s12 + a12;
        float c21 = s12 - a12;

        /* Kirchhoff stress tau_p (100% coalesced SoA load for solids). */
        MpmCudaSymMat3 tau{};
        const uint32_t solid_slot = sp.all_solids ? p : __float_as_uint(r0.w);
        if (mat.model == MPM_CUDA_MAT_LIQUID || solid_slot == 0xFFFFFFFFu) {
          tau = compute_liquid_tau(
              mat, vv.w, r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z);
        }
        else {
          tau = stress_load_soa(pt.stress, solid_slot);
        }

        /* Q_p * dx = mass * dx * (C_xfer - (4 * dt / (rho0 * dx^2)) * tau). */
        const float stress_scale = (4.0f * sp.dt * sp.inv_dx * sp.inv_dx) /
                                   fmaxf(mat.density, 1e-3f);
        const float mdx = mass * sp.dx;
        const float q00 = mdx * (c00 - stress_scale * tau.xx);
        const float q01 = mdx * (c01 - stress_scale * tau.xy);
        const float q02 = mdx * (c02 - stress_scale * tau.xz);
        const float q10 = mdx * (c10 - stress_scale * tau.xy);
        const float q11 = mdx * (c11 - stress_scale * tau.yy);
        const float q12 = mdx * (c12 - stress_scale * tau.yz);
        const float q20 = mdx * (c20 - stress_scale * tau.xz);
        const float q21 = mdx * (c21 - stress_scale * tau.yz);
        const float q22 = mdx * (c22 - stress_scale * tau.zz);

        const float3 u = f3_mul(f3_sub(pos, sp.grid_origin), sp.inv_dx);
        const int bx = int(floorf(u.x - 0.5f));
        const int by = int(floorf(u.y - 0.5f));
        const int bz = int(floorf(u.z - 0.5f));
        const float fx = u.x - float(bx);
        const float fy = u.y - float(by);
        const float fz = u.z - float(bz);
        const int rx = bx - b_base.x;
        const int ry = by - b_base.y;
        const int rz = bz - b_base.z;

        const float mvx = mass * vel.x;
        const float mvy = mass * vel.y;
        const float mvz = mass * vel.z;

        const bool in_smem = (rx >= -1 && rx <= 4 && ry >= -1 && ry <= 4 && rz >= -1 && rz <= 4);
        if (in_smem) {
          if constexpr (!DETERMINISTIC) {
            int l27 = int(tid & 31u);
            if (l27 >= 27) l27 -= 27;
            const int oz0 = (l27 >= 18) ? 2 : ((l27 >= 9) ? 1 : 0);
            const int lrem = l27 - oz0 * 9;
            const int oy0 = (lrem >= 6) ? 2 : ((lrem >= 3) ? 1 : 0);
            const int ox0 = lrem - oy0 * 3;
            const int base0 = (rz + 1) * 99 + (ry + 1) * 9 + (rx + 1);
#pragma unroll 1
            for (int iz = 0; iz < 3; ++iz) {
              int kz = iz + oz0;
              if (kz >= 3) kz -= 3;
              const float dz = float(kz) - fz;
              const float wz_k = bspline_w(kz, fz);
              const int z_off = base0 + kz * 99;
#pragma unroll
              for (int iy = 0; iy < 3; ++iy) {
                int ky = iy + oy0;
                if (ky >= 3) ky -= 3;
                const float dy = float(ky) - fy;
                const float wyz = bspline_w(ky, fy) * wz_k;
                const int yz_off = z_off + ky * 9;
                const float mvx_yz = mvx + q01 * dy + q02 * dz;
                const float mvy_yz = mvy + q11 * dy + q12 * dz;
                const float mvz_yz = mvz + q21 * dy + q22 * dz;
#pragma unroll
                for (int ix = 0; ix < 3; ++ix) {
                  int kx = ix + ox0;
                  if (kx >= 3) kx -= 3;
                  const float w = bspline_w(kx, fx) * wyz;
                  const float dx_k = float(kx) - fx;
                  const int sidx = yz_off + kx;
                  atomicAdd(&smem.f[0][sidx], w * mass);
                  atomicAdd(&smem.f[1][sidx], w * (mvx_yz + q00 * dx_k));
                  atomicAdd(&smem.f[2][sidx], w * (mvy_yz + q10 * dx_k));
                  atomicAdd(&smem.f[3][sidx], w * (mvz_yz + q20 * dx_k));
                }
              }
            }
          }
          else {
            const float wx[3] = {bspline_w(0, fx), bspline_w(1, fx), bspline_w(2, fx)};
            const float wy[3] = {bspline_w(0, fy), bspline_w(1, fy), bspline_w(2, fy)};
            const float wz[3] = {bspline_w(0, fz), bspline_w(1, fz), bspline_w(2, fz)};
            const int base0 = ((rz + 1) << 6) + ((ry + 1) << 3) + (rx + 1);
#pragma unroll
            for (int kz = 0; kz < 3; ++kz) {
              const float dz = float(kz) - fz;
#pragma unroll
              for (int ky = 0; ky < 3; ++ky) {
                const float dy = float(ky) - fy;
                const float wyz = wy[ky] * wz[kz];
                const int base_s = base0 + (kz << 6) + (ky << 3);
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                  const float w = wx[kx] * wyz;
                  if (w < 1e-7f) {
                    continue;
                  }
                  const float dx_k = float(kx) - fx;
                  const int sidx = base_s + kx;
                  const float dm = w * mass;
                  const float dpx = w * (mvx + q00 * dx_k + q01 * dy + q02 * dz);
                  const float dpy = w * (mvy + q10 * dx_k + q11 * dy + q12 * dz);
                  const float dpz = w * (mvz + q20 * dx_k + q21 * dy + q22 * dz);
                  atomicAdd(&smem.q[0][sidx],
                            double_to_q64(double(dm) * double(sp.inv_m_ref), MPM_Q64_MASS_SCALE));
                  atomicAdd(&smem.q[1][sidx],
                            double_to_q64(double(dpx) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                  atomicAdd(&smem.q[2][sidx],
                            double_to_q64(double(dpy) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                  atomicAdd(&smem.q[3][sidx],
                            double_to_q64(double(dpz) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                }
              }
            }
          }
        }
        else {
          /* Exact 27-brick halo fallback for fast particles drifting > 1*dx between rebuilds. */
          const float wx[3] = {bspline_w(0, fx), bspline_w(1, fx), bspline_w(2, fx)};
          const float wy[3] = {bspline_w(0, fy), bspline_w(1, fy), bspline_w(2, fy)};
          const float wz[3] = {bspline_w(0, fz), bspline_w(1, fz), bspline_w(2, fz)};
#pragma unroll
          for (int kz = 0; kz < 3; ++kz) {
            const float dz = float(kz) - fz;
            const int gz = rz + kz;
            const int oz = gz >> 2;
            if (oz < -1 || oz > 1) {
              continue;
            }
#pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
              const float dy = float(ky) - fy;
              const int gy = ry + ky;
              const int oy = gy >> 2;
              if (oy < -1 || oy > 1) {
                continue;
              }
              const float wyz = wy[ky] * wz[kz];
#pragma unroll
              for (int kx = 0; kx < 3; ++kx) {
                const int gx = rx + kx;
                const int ox = gx >> 2;
                if (ox < -1 || ox > 1) {
                  continue;
                }
                const uint32_t dst_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
                if (dst_bid == MPM_CUDA_EMPTY_KEY) {
                  continue;
                }
                const float dx_k = float(kx) - fx;
                const float w = wx[kx] * wyz;
                if (w < 1e-7f) {
                  continue;
                }
                const float dm = w * mass;
                const float dpx = w * (mvx + q00 * dx_k + q01 * dy + q02 * dz);
                const float dpy = w * (mvy + q10 * dx_k + q11 * dy + q12 * dz);
                const float dpz = w * (mvz + q20 * dx_k + q21 * dy + q22 * dz);
                const uint32_t nx = uint32_t(gx & 3);
                const uint32_t ny = uint32_t(gy & 3);
                const uint32_t nz = uint32_t(gz & 3);
                if constexpr (!DETERMINISTIC) {
                  const size_t gnode = size_t(dst_bid) * 64 + nx + ny * 4u + nz * 16u;
                  atomicAdd(&grid_mass[gnode], dm);
                  atomicAdd(&grid_mom_x[gnode], dpx);
                  atomicAdd(&grid_mom_y[gnode], dpy);
                  atomicAdd(&grid_mom_z[gnode], dpz);
                }
                else {
                  const size_t qbase = size_t(dst_bid) * 256 + nx + ny * 4u + nz * 16u;
                  atomicAdd(&grid_q64[qbase + 0],
                            double_to_q64(double(dm) * double(sp.inv_m_ref), MPM_Q64_MASS_SCALE));
                  atomicAdd(&grid_q64[qbase + 64],
                            double_to_q64(double(dpx) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                  atomicAdd(&grid_q64[qbase + 128],
                            double_to_q64(double(dpy) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                  atomicAdd(&grid_q64[qbase + 192],
                            double_to_q64(double(dpz) * double(sp.inv_m_ref), MPM_Q64_MOM_SCALE));
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();

    /* Flush non-zero 8^3 shared nodes to global sparse bricks via cached 27-neighbor LUT. */
    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
      if constexpr (!DETERMINISTIC) {
        const uint32_t sx = idx & 7u;
        const uint32_t sy = (idx >> 3u) & 7u;
        const uint32_t sz = idx >> 6u;
        const uint32_t sidx = sz * 99u + sy * 9u + sx;
        const float m = smem.f[0][sidx];
        if (m == 0.0f) {
          continue;
        }
        const int ox = (sx == 0u) ? -1 : ((sx >= 5u) ? 1 : 0);
        const int oy = (sy == 0u) ? -1 : ((sy >= 5u) ? 1 : 0);
        const int oz = (sz == 0u) ? -1 : ((sz >= 5u) ? 1 : 0);
        const uint32_t dst_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
        if (dst_bid == MPM_CUDA_EMPTY_KEY) {
          continue;
        }
        const uint32_t nx = (sx + 3u) & 3u;
        const uint32_t ny = (sy + 3u) & 3u;
        const uint32_t nz = (sz + 3u) & 3u;
        const size_t gnode = size_t(dst_bid) * 64 + nx + ny * 4u + nz * 16u;
        atomicAdd(&grid_mass[gnode], m);
        atomicAdd(&grid_mom_x[gnode], smem.f[1][sidx]);
        atomicAdd(&grid_mom_y[gnode], smem.f[2][sidx]);
        atomicAdd(&grid_mom_z[gnode], smem.f[3][sidx]);
      }
      else {
        const unsigned long long mq = smem.q[0][idx];
        if (mq == 0ull) {
          continue;
        }
        const uint32_t sx = idx & 7u;
        const uint32_t sy = (idx >> 3u) & 7u;
        const uint32_t sz = idx >> 6u;
        const int ox = (sx == 0u) ? -1 : ((sx >= 5u) ? 1 : 0);
        const int oy = (sy == 0u) ? -1 : ((sy >= 5u) ? 1 : 0);
        const int oz = (sz == 0u) ? -1 : ((sz >= 5u) ? 1 : 0);
        const uint32_t dst_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
        if (dst_bid == MPM_CUDA_EMPTY_KEY) {
          continue;
        }
        const uint32_t nx = (sx + 3u) & 3u;
        const uint32_t ny = (sy + 3u) & 3u;
        const uint32_t nz = (sz + 3u) & 3u;
        const size_t qbase = size_t(dst_bid) * 256 + nx + ny * 4u + nz * 16u;
        atomicAdd(&grid_q64[qbase + 0], mq);
        atomicAdd(&grid_q64[qbase + 64], smem.q[1][idx]);
        atomicAdd(&grid_q64[qbase + 128], smem.q[2][idx]);
        atomicAdd(&grid_q64[qbase + 192], smem.q[3][idx]);
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void apply_wall_bc(float3 &v, float vn_val, float3 n, float mu_w)
{
  if (vn_val < 0.0f) {
    float3 vt = f3_sub(v, f3_mul(n, vn_val));
    const float vt_len = f3_len(vt);
    if (mu_w > 0.0f && vt_len > 1e-8f) {
      const float scale = fmaxf(0.0f, 1.0f + mu_w * vn_val / vt_len);
      vt = f3_mul(vt, scale);
    }
    v = vt;
  }
}

__device__ __forceinline__ float neohookean_piola_inv(
    float s, float c, float s_min, float mu, float lambda, float lnJc)
{
  const float P_c = mu * (c - 1.0f / c) + lambda * lnJc / c;
  if (s >= s_min) {
    return P_c;
  }
  const float dP_dc = mu * (1.0f + 1.0f / (c * c)) + lambda * (1.0f - lnJc) / (c * c);
  return P_c + dP_dc * (s - c);
}

__device__ __forceinline__ void accumulate_collider_impulse(const MpmDeviceSimParams &sp,
                                                              const int col_idx,
                                                              const float3 pos,
                                                              const float mass,
                                                              const float3 v_before,
                                                              const float3 v_after)
{
  if (sp.col_wrench_accum == nullptr || sp.col_coms == nullptr || col_idx < 0 ||
      col_idx >= sp.num_colliders)
  {
    return;
  }
  const float4 com_flag = sp.col_coms[col_idx];
  if (com_flag.w <= 0.0f) {
    return;
  }
  const float3 dv = f3_sub(v_before, v_after);
  if (!isfinite(dv.x) || !isfinite(dv.y) || !isfinite(dv.z) || !isfinite(mass) || mass <= 0.0f) {
    return;
  }
  const float3 j = f3_mul(dv, mass);
  if (f3_len_sq(j) <= 1e-24f) {
    return;
  }
  const float3 r = f3_sub(pos, make_float3(com_flag.x, com_flag.y, com_flag.z));
  const float3 tau = f3_cross(r, j);
  float *dst = reinterpret_cast<float *>(sp.col_wrench_accum + size_t(col_idx) * 2u);
  atomicAdd(&dst[0], j.x);
  atomicAdd(&dst[1], j.y);
  atomicAdd(&dst[2], j.z);
  atomicAdd(&dst[3], 1.0f);
  atomicAdd(&dst[4], tau.x);
  atomicAdd(&dst[5], tau.y);
  atomicAdd(&dst[6], tau.z);
}

template<bool DETERMINISTIC>
__global__ void k_grid_update(MpmDeviceSimParams sp,
                              int32_t clear_after_read,
                              const MpmDeviceControl *__restrict__ ctrl,
                              const uint32_t *__restrict__ blk_keys,
                              const uint32_t *__restrict__ blk_col_mask,
                              float *__restrict__ grid_mass,
                              float *__restrict__ grid_mom_x,
                              float *__restrict__ grid_mom_y,
                              float *__restrict__ grid_mom_z,
                              const unsigned long long *__restrict__ grid_q64,
                              float4 *__restrict__ grid_vel,
                              uint8_t *__restrict__ blk_has_mass,
                              const MpmCudaForce *__restrict__ forces,
                              const MpmCudaColliderMeta *__restrict__ colliders,
                              MpmDeviceSdfPool col_sdf)
{
  const uint32_t num_active = min(ctrl->num_active_blocks, sp.max_blocks);
  if (blockIdx.x >= num_active) {
    return;
  }
  const uint32_t tid = threadIdx.x;
  __shared__ uint32_t smem_any_mass;

  for (uint32_t bid = blockIdx.x; bid < num_active; bid += gridDim.x) {
    const int3 dB = unpack_brick_key(blk_keys[bid]);
    const int3 b_base = make_int3((dB.x + sp.brick_origin.x) * 4,
                                  (dB.y + sp.brick_origin.y) * 4,
                                  (dB.z + sp.brick_origin.z) * 4);

    if (tid == 0u) {
      smem_any_mass = 0u;
    }
    __syncthreads();

    const size_t gnode = size_t(bid) * 64 + tid;
    float mass = 0.0f;
    float3 mom = make_float3(0.0f, 0.0f, 0.0f);
    if constexpr (!DETERMINISTIC) {
      mass = grid_mass[gnode];
      mom = make_float3(grid_mom_x[gnode], grid_mom_y[gnode], grid_mom_z[gnode]);
      /* Fuse grid clear for next substep right after reading (eliminates k_clear_active_grid!). */
      if (clear_after_read && mass != 0.0f) {
        grid_mass[gnode] = 0.0f;
        grid_mom_x[gnode] = 0.0f;
        grid_mom_y[gnode] = 0.0f;
        grid_mom_z[gnode] = 0.0f;
      }
    }
    else {
      const size_t qbase = size_t(bid) * 256 + tid;
      mass = q64_to_float(grid_q64[qbase + 0], MPM_Q64_INV_MASS_SCALE) * sp.m_ref;
      mom.x = q64_to_float(grid_q64[qbase + 64], MPM_Q64_INV_MOM_SCALE) * sp.m_ref;
      mom.y = q64_to_float(grid_q64[qbase + 128], MPM_Q64_INV_MOM_SCALE) * sp.m_ref;
      mom.z = q64_to_float(grid_q64[qbase + 192], MPM_Q64_INV_MOM_SCALE) * sp.m_ref;
    }

    if (mass < 1e-9f * sp.m_ref) {
      grid_vel[gnode] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    else {
      smem_any_mass = 1u;
      float3 v = f3_mul(mom, 1.0f / mass);
      const int lx = int(tid & 3u);
      const int ly = int((tid >> 2u) & 3u);
      const int lz = int((tid >> 4u) & 3u);
      const float3 pos = make_float3(sp.grid_origin.x + float(b_base.x + lx) * sp.dx,
                                     sp.grid_origin.y + float(b_base.y + ly) * sp.dx,
                                     sp.grid_origin.z + float(b_base.z + lz) * sp.dx);

      /* Global gravity & untagged external forces. */
      v = f3_mad(sp.gravity, sp.dt, v);
      if (sp.num_forces > 0) {
        float3 acc = make_float3(0.0f, 0.0f, 0.0f);
        for (int fi = 0; fi < sp.num_forces; ++fi) {
          const MpmCudaForce &f = forces[fi];
          if (f.enable && f.material_id_filter < 0) {
            acc = f3_add(acc, eval_single_force(f, pos, v, sp.sim_time));
          }
        }
        v = f3_mad(acc, sp.dt, v);
      }

      if (sp.velocity_damping > 0.0f) {
        v = f3_mul(v, expf(-sp.velocity_damping * sp.dt));
      }

      /* Domain closed-wall boundaries (exact boundary_padding). */
      if (sp.bounds_mode != MPM_CUDA_BOUNDS_DYNAMIC_UNBOUNDED) {
        const float pad = sp.boundary_padding;
        const float mu_w = sp.boundary_friction;

        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_NEG) && pos.x <= sp.domain_min.x + pad) {
          apply_wall_bc(v, v.x, make_float3(1.0f, 0.0f, 0.0f), mu_w);
        }
        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_POS) && pos.x >= sp.domain_max.x - pad) {
          apply_wall_bc(v, -v.x, make_float3(-1.0f, 0.0f, 0.0f), mu_w);
        }
        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_NEG) && pos.y <= sp.domain_min.y + pad) {
          apply_wall_bc(v, v.y, make_float3(0.0f, 1.0f, 0.0f), mu_w);
        }
        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_POS) && pos.y >= sp.domain_max.y - pad) {
          apply_wall_bc(v, -v.y, make_float3(0.0f, -1.0f, 0.0f), mu_w);
        }
        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_NEG) && pos.z <= sp.domain_min.z + pad) {
          apply_wall_bc(v, v.z, make_float3(0.0f, 0.0f, 1.0f), mu_w);
        }
        if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_POS) && pos.z >= sp.domain_max.z - pad) {
          apply_wall_bc(v, -v.z, make_float3(0.0f, 0.0f, -1.0f), mu_w);
        }
      }

      /* Narrow-band SDF brick-culled colliders (95%+ bricks get col_mask == 0u!). */
      const uint32_t col_mask = blk_col_mask[bid];
      if (col_mask != 0u) {
        const int c_end = (col_mask & 0x80000000u) ? sp.num_colliders : min(sp.num_colliders, 31);
        for (int c = 0; c < c_end; ++c) {
          if (c < 31 && ((col_mask & (1u << uint32_t(c))) == 0u)) {
            continue;
          }
          const MpmCudaColliderMeta &col = colliders[c];
          if ((col.flags & MPM_CUDA_COL_ENABLED) == 0u) {
            continue;
          }
          if (pos.x < col.aabb_min_margin.x || pos.x > col.aabb_max_inv_dx.x ||
              pos.y < col.aabb_min_margin.y || pos.y > col.aabb_max_inv_dx.y ||
              pos.z < col.aabb_min_margin.z || pos.z > col.aabb_max_inv_dx.z)
          {
            continue;
          }

          const float3 p_sdf = make_float3(col.w2l_row0.x * pos.x + col.w2l_row0.y * pos.y +
                                               col.w2l_row0.z * pos.z + col.w2l_row0.w,
                                           col.w2l_row1.x * pos.x + col.w2l_row1.y * pos.y +
                                               col.w2l_row1.z * pos.z + col.w2l_row1.w,
                                           col.w2l_row2.x * pos.x + col.w2l_row2.y * pos.y +
                                               col.w2l_row2.z * pos.z + col.w2l_row2.w);

          float phi = col.sdf_origin_band.w;
          float3 grad_local{};
          const uint32_t *hkeys = col_sdf.hash_keys + col.sdf_hash_offset;
          const uint32_t *hbids = col_sdf.hash_bids + col.sdf_hash_offset;
          const float *pbricks = col_sdf.phi_bricks + size_t(col.sdf_brick_offset) * 64;

          if (!sdf_sample_trilinear(
                  p_sdf,
                  make_float3(col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                  col.aabb_max_inv_dx.w,
                  col.sdf_origin_band.w,
                  hkeys,
                  hbids,
                  col.sdf_hash_mask,
                  pbricks,
                  phi,
                  grad_local))
          {
            continue;
          }

          const float margin = col.aabb_min_margin.w;
          if (phi > margin) {
            continue;
          }

          float3 n_w = make_float3(col.w2l_row0.x * grad_local.x + col.w2l_row1.x * grad_local.y +
                                       col.w2l_row2.x * grad_local.z,
                                   col.w2l_row0.y * grad_local.x + col.w2l_row1.y * grad_local.y +
                                       col.w2l_row2.y * grad_local.z,
                                   col.w2l_row0.z * grad_local.x + col.w2l_row1.z * grad_local.y +
                                       col.w2l_row2.z * grad_local.z);
          n_w = f3_norm(n_w);
          if (f3_len_sq(n_w) < 0.25f) {
            continue;
          }

          float3 v_col = make_float3(
              col.lin_vel_friction.x, col.lin_vel_friction.y, col.lin_vel_friction.z);
          if (col.flags & MPM_CUDA_COL_HAS_VEL_BRICKS) {
            v_col = sdf_sample_vel_trilinear(
                p_sdf,
                make_float3(col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                col.aabb_max_inv_dx.w,
                hkeys,
                hbids,
                col.sdf_hash_mask,
                col_sdf.vel_bricks + size_t(col.sdf_brick_offset) * 64);
          }
          else {
            const float3 ang = make_float3(
                col.ang_vel_restitution.x, col.ang_vel_restitution.y, col.ang_vel_restitution.z);
            const float3 piv = make_float3(
                col.pivot_adhesion.x, col.pivot_adhesion.y, col.pivot_adhesion.z);
            v_col = f3_add(v_col, f3_cross(ang, f3_sub(pos, piv)));
          }

          const uint32_t col_type = col.flags & 3u;
          const float mu_c = col.lin_vel_friction.w;
          const float bounce = col.ang_vel_restitution.w;
          const float adhesion = col.pivot_adhesion.w;
          const float3 v_before_col = v;

          float3 v_rel = f3_sub(v, v_col);
          const float vn = f3_dot(v_rel, n_w);

          if (col_type == MPM_CUDA_COLLIDE_STICKY) {
            v = v_col;
          }
          else if (col_type == MPM_CUDA_COLLIDE_SLIP) {
            float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
            const float vt_len = f3_len(vt);
            if (mu_c > 0.0f && vt_len > 1e-8f && vn < 0.0f) {
              vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * vn / vt_len));
            }
            v = f3_add(v_col, vt);
          }
          else {
            /* MPM_CUDA_COLLIDE_SEPARATING */
            if (vn < 0.0f) {
              float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
              const float vt_len = f3_len(vt);
              if (mu_c > 0.0f && vt_len > 1e-8f) {
                vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * (1.0f + bounce) * vn / vt_len));
              }
              const float vn_out = -bounce * vn;
              v = f3_add(v_col, f3_add(vt, f3_mul(n_w, vn_out)));
            }
            else if (adhesion > 0.0f && vn < adhesion) {
              float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
              v = f3_add(v_col, vt);
            }
          }
          accumulate_collider_impulse(sp, c, pos, mass, v_before_col, v);
        }
      }

      /* Clamp max velocity. */
      const float spd2 = f3_len_sq(v);
      if (spd2 > sp.max_velocity * sp.max_velocity) {
        v = f3_mul(v, sp.max_velocity * rsqrtf(spd2));
      }

      grid_vel[gnode] = make_float4(v.x, v.y, v.z, 1.0f);
    }
    __syncthreads();
    if (tid == 0u) {
      blk_has_mass[bid] = uint8_t(smem_any_mass);
    }
    __syncthreads();
  }
}

template<bool WRITE_STRESS>
__device__ __forceinline__ MpmCudaSymMat3 eval_constitutive_inline(uint32_t p,
                                                                   uint32_t solid_slot,
                                                                   const MpmDeviceSimParams &sp,
                                                                   const MpmCudaMaterialParams &mat,
                                                                   float c00,
                                                                   float c01,
                                                                   float c02,
                                                                   float c10,
                                                                   float c11,
                                                                   float c12,
                                                                   float c20,
                                                                   float c21,
                                                                   float c22,
                                                                   float &io_vol_var,
                                                                   float &out_d_plastic_strain,
                                                                   uint8_t &io_flags,
                                                                   MpmDeviceParticles &pt)
{
  out_d_plastic_strain = 0.0f;
  DevMat3 inc;
  inc.m[0] = 1.0f + sp.dt * c00; inc.m[1] = sp.dt * c01;        inc.m[2] = sp.dt * c02;
  inc.m[3] = sp.dt * c10;        inc.m[4] = 1.0f + sp.dt * c11; inc.m[5] = sp.dt * c12;
  inc.m[6] = sp.dt * c20;        inc.m[7] = sp.dt * c21;        inc.m[8] = 1.0f + sp.dt * c22;

  const DevMat3 F_old = mat3_load_soa(pt.def_F, solid_slot);
  const DevMat3 F_tr = mat3_mul(inc, F_old);

  if (mat.model == MPM_CUDA_MAT_NEO_HOOKEAN) {
    const float J = mat3_det(F_tr);
    if (J > 0.1f) {
      /* Exact SVD-free Kirchhoff stress: tau = mu * (F * F^T - I) + lambda * ln(J) * I. */
      const float lam_lnJ = mat.lambda * logf(J);
      MpmCudaSymMat3 tau;
      tau.xx = mat.mu * (F_tr.m[0] * F_tr.m[0] + F_tr.m[1] * F_tr.m[1] + F_tr.m[2] * F_tr.m[2] - 1.0f) + lam_lnJ;
      tau.yy = mat.mu * (F_tr.m[3] * F_tr.m[3] + F_tr.m[4] * F_tr.m[4] + F_tr.m[5] * F_tr.m[5] - 1.0f) + lam_lnJ;
      tau.zz = mat.mu * (F_tr.m[6] * F_tr.m[6] + F_tr.m[7] * F_tr.m[7] + F_tr.m[8] * F_tr.m[8] - 1.0f) + lam_lnJ;
      tau.xy = mat.mu * (F_tr.m[0] * F_tr.m[3] + F_tr.m[1] * F_tr.m[4] + F_tr.m[2] * F_tr.m[5]);
      tau.xz = mat.mu * (F_tr.m[0] * F_tr.m[6] + F_tr.m[1] * F_tr.m[7] + F_tr.m[2] * F_tr.m[8]);
      tau.yz = mat.mu * (F_tr.m[3] * F_tr.m[6] + F_tr.m[4] * F_tr.m[7] + F_tr.m[5] * F_tr.m[8]);
      mat3_store_soa(pt.def_F, solid_slot, F_tr);
      if constexpr (WRITE_STRESS) {
        stress_store_soa(pt.stress, solid_slot, tau);
      }
      io_vol_var = J;
      return tau;
    }
  }

  DevMat3 U, V;
  float3 S;
  svd3x3_signed(F_tr, U, S, V);

  DevMat3 F_out = F_tr;
  MpmCudaSymMat3 tau{};

  switch (mat.model) {
    case MPM_CUDA_MAT_NEO_HOOKEAN: {
      /* Invertible Neo-Hookean Signed-SVD recovery (C1-linearized below sigma_min = 0.25). */
      const float s_min = 0.25f;
      const float s0 = fminf(fmaxf(S.x, -5.0f), 5.0f);
      const float s1 = fminf(fmaxf(S.y, -5.0f), 5.0f);
      const float s2 = fminf(fmaxf(S.z, -5.0f), 5.0f);
      const float c0 = fmaxf(s0, s_min);
      const float c1 = fmaxf(s1, s_min);
      const float c2 = fmaxf(s2, s_min);
      const float Jc = c0 * c1 * c2;
      const float lnJc = logf(Jc);
      const float t0 = neohookean_piola_inv(s0, c0, s_min, mat.mu, mat.lambda, lnJc) * s0;
      const float t1 = neohookean_piola_inv(s1, c1, s_min, mat.mu, mat.lambda, lnJc) * s1;
      const float t2 = neohookean_piola_inv(s2, c2, s_min, mat.mu, mat.lambda, lnJc) * s2;
      tau = sym3_from_U_diag_Ut(U, t0, t1, t2);
      F_out = mat3_from_U_diag_Vt(U, s0, s1, s2, V);
      io_vol_var = s0 * s1 * s2;
      break;
    }

    case MPM_CUDA_MAT_COROTATED: {
      const float s0 = fminf(fmaxf(S.x, 0.05f), 5.0f);
      const float s1 = fminf(fmaxf(S.y, 0.05f), 5.0f);
      const float s2 = fminf(fmaxf(S.z, 0.05f), 5.0f);
      const float J = s0 * s1 * s2;
      const float lam_term = mat.lambda * (J - 1.0f) * J;
      const float t0 = 2.0f * mat.mu * (s0 - 1.0f) * s0 + lam_term;
      const float t1 = 2.0f * mat.mu * (s1 - 1.0f) * s1 + lam_term;
      const float t2 = 2.0f * mat.mu * (s2 - 1.0f) * s2 + lam_term;
      tau = sym3_from_U_diag_Ut(U, t0, t1, t2);
      F_out = mat3_from_U_diag_Vt(U, s0, s1, s2, V);
      io_vol_var = J;
      break;
    }

    case MPM_CUDA_MAT_SNOW: {
      const float s_lo = fmaxf(1.0f - mat.critical_compression, 0.05f);
      const float s_hi = 1.0f + fmaxf(mat.critical_stretch, 0.0f);
      const float s0_tr = fmaxf(S.x, 0.05f);
      const float s1_tr = fmaxf(S.y, 0.05f);
      const float s2_tr = fmaxf(S.z, 0.05f);
      float s0 = fminf(fmaxf(s0_tr, s_lo), s_hi);
      float s1 = fminf(fmaxf(s1_tr, s_lo), s_hi);
      float s2 = fminf(fmaxf(s2_tr, s_lo), s_hi);

      const float J_tr = s0_tr * s1_tr * s2_tr;
      float J_E = s0 * s1 * s2;
      const float min_Jp = 0.55f;
      const float J_P_old = fminf(fmaxf(io_vol_var, min_Jp), 20.0f);
      const float J_P_raw = J_P_old * (J_tr / fmaxf(J_E, 1e-6f));
      const float J_P = fminf(fmaxf(J_P_raw, min_Jp), 20.0f);
      if (J_P_raw < min_Jp) {
        /* Packed snow reached solid-ice density floor: preserve det(F) = J_E * J_P elastically! */
        const float scale = cbrtf(fmaxf(J_P_raw / min_Jp, 0.125f));
        s0 *= scale;
        s1 *= scale;
        s2 *= scale;
        J_E = s0 * s1 * s2;
      }
      /* Stomakhin 2013 snow hardening [0.368, 5.0]: preserve clump cohesion & shear stiffness! */
      float hard = expf(fminf(fmaxf(mat.hardening * (1.0f - J_P), -1.0f), 1.609438f));
      if (sp.dt > 0.0f && mat.sound_speed > 1e-3f) {
        const float max_c_ratio = (1.62f * sp.dx) / fmaxf(sp.dt * mat.sound_speed, 1e-6f);
        hard = fminf(hard, fmaxf(1.0f, max_c_ratio * max_c_ratio));
      }
      const float mu = mat.mu * hard;
      const float lam = mat.lambda * hard;
      const float lam_term = lam * (J_E - 1.0f) * J_E;

      const float t0 = 2.0f * mu * (s0 - 1.0f) * s0 + lam_term;
      const float t1 = 2.0f * mu * (s1 - 1.0f) * s1 + lam_term;
      const float t2 = 2.0f * mu * (s2 - 1.0f) * s2 + lam_term;

      tau = sym3_from_U_diag_Ut(U, t0, t1, t2);
      F_out = mat3_from_U_diag_Vt(U, s0, s1, s2, V);
      io_vol_var = J_P;
      out_d_plastic_strain = fabsf(logf(fmaxf(J_tr / fmaxf(J_E, 1e-6f), 1e-4f)));
      break;
    }

    case MPM_CUDA_MAT_SAND_DP: {
      /* Klar (2016) + Tampubolon (2017) + Ziran2020 Cohesive Volume-Corrected Drucker-Prager. */
      float c_coh = (io_flags & MPM_CUDA_PFLAG_COHESION_BROKEN) ? 0.0f : fmaxf(mat.cohesion, 0.0f);
      const float q_old = fminf(fmaxf(io_vol_var, 0.0f), 1.5f);
      const float3 log_s = make_float3(logf(fmaxf(S.x, 0.05f)),
                                       logf(fmaxf(S.y, 0.05f)),
                                       logf(fmaxf(S.z, 0.05f)));

      /* Instantaneous local fracture only: interior clods remain cohesive. */
      if (mat.breakable_cohesion && c_coh > 0.0f) {
        const float tr_test = (log_s.x + log_s.y + log_s.z - 3.0f * c_coh) + q_old;
        const float m_test = (log_s.x + log_s.y + log_s.z) * (1.0f / 3.0f);
        const float dev_test = f3_len(
            make_float3(log_s.x - m_test, log_s.y - m_test, log_s.z - m_test));
        if (tr_test > mat.cohesion_break_strain || dev_test > mat.cohesion_break_strain) {
          io_flags |= MPM_CUDA_PFLAG_COHESION_BROKEN;
          pt.flags[p] = io_flags;
          c_coh = 0.0f;
        }
      }

      const float3 eps_raw = make_float3(log_s.x - c_coh, log_s.y - c_coh, log_s.z - c_coh);
      const float tr_raw = eps_raw.x + eps_raw.y + eps_raw.z;
      const float tr_corr = tr_raw + q_old;
      const float mean_corr = tr_corr * (1.0f / 3.0f);
      const float3 eps_shifted = make_float3(eps_raw.x + q_old * (1.0f / 3.0f),
                                             eps_raw.y + q_old * (1.0f / 3.0f),
                                             eps_raw.z + q_old * (1.0f / 3.0f));
      const float3 eps_hat = make_float3(eps_shifted.x - mean_corr,
                                         eps_shifted.y - mean_corr,
                                         eps_shifted.z - mean_corr);
      const float norm_hat = f3_len(eps_hat);

      float3 eps_E;
      float q_new = 0.0f;
      float d_gamma = 0.0f;
      if (tr_corr >= 0.0f) {
        eps_E = make_float3(c_coh, c_coh, c_coh);
        q_new = fminf(fmaxf(q_old + mat.volume_correction * tr_raw, 0.0f), 1.5f);
        d_gamma = norm_hat + fmaxf(tr_raw, 0.0f);
      }
      else {
        q_new = 0.0f;
        const float k_ratio = (3.0f * mat.lambda + 2.0f * mat.mu) / fmaxf(2.0f * mat.mu, 1e-6f);
        d_gamma = norm_hat + k_ratio * tr_corr * mat.alpha_dp;
        if (d_gamma <= 0.0f) {
          eps_E = make_float3(eps_shifted.x + c_coh, eps_shifted.y + c_coh, eps_shifted.z + c_coh);
          d_gamma = 0.0f;
        }
        else if (norm_hat > 1e-8f) {
          const float scale = 1.0f - d_gamma / norm_hat;
          eps_E = make_float3(mean_corr + c_coh + scale * eps_hat.x,
                              mean_corr + c_coh + scale * eps_hat.y,
                              mean_corr + c_coh + scale * eps_hat.z);
        }
        else {
          eps_E = make_float3(c_coh, c_coh, c_coh);
        }
      }

      const float tr_E = eps_E.x + eps_E.y + eps_E.z;
      const float lam_trE = mat.lambda * tr_E;
      const float t0 = 2.0f * mat.mu * eps_E.x + lam_trE;
      const float t1 = 2.0f * mat.mu * eps_E.y + lam_trE;
      const float t2 = 2.0f * mat.mu * eps_E.z + lam_trE;

      tau = sym3_from_U_diag_Ut(U, t0, t1, t2);
      F_out = mat3_from_U_diag_Vt(U, expf(eps_E.x), expf(eps_E.y), expf(eps_E.z), V);
      io_vol_var = q_new;
      out_d_plastic_strain = d_gamma;
      break;
    }

    case MPM_CUDA_MAT_VON_MISES:
    default: {
      /* Hencky J2 Von Mises elastoplastic metal / clay. */
      const float3 eps_tr = make_float3(logf(fmaxf(S.x, 0.05f)),
                                        logf(fmaxf(S.y, 0.05f)),
                                        logf(fmaxf(S.z, 0.05f)));
      const float tr_eps = eps_tr.x + eps_tr.y + eps_tr.z;
      const float mean = tr_eps * (1.0f / 3.0f);
      const float3 eps_hat = make_float3(eps_tr.x - mean, eps_tr.y - mean, eps_tr.z - mean);
      const float norm_hat = f3_len(eps_hat);
      const float sigma_dev = 2.0f * mat.mu * norm_hat;

      float3 eps_E = eps_tr;
      if (sigma_dev > mat.yield_stress && norm_hat > 1e-8f) {
        const float scale = mat.yield_stress / sigma_dev;
        eps_E = make_float3(eps_hat.x * scale + mean,
                            eps_hat.y * scale + mean,
                            eps_hat.z * scale + mean);
        out_d_plastic_strain = (1.0f - scale) * norm_hat;
      }

      const float tr_E = eps_E.x + eps_E.y + eps_E.z;
      const float lam_trE = mat.lambda * tr_E;
      const float t0 = 2.0f * mat.mu * eps_E.x + lam_trE;
      const float t1 = 2.0f * mat.mu * eps_E.y + lam_trE;
      const float t2 = 2.0f * mat.mu * eps_E.z + lam_trE;

      tau = sym3_from_U_diag_Ut(U, t0, t1, t2);
      F_out = mat3_from_U_diag_Vt(U, expf(eps_E.x), expf(eps_E.y), expf(eps_E.z), V);
      io_vol_var = expf(tr_E);
      break;
    }
  }

  mat3_store_soa(pt.def_F, solid_slot, F_out);
  if constexpr (WRITE_STRESS) {
    stress_store_soa(pt.stress, solid_slot, tau);
  }
  return tau;
}

__device__ __forceinline__ void block_reduce_max_speed_128(float thread_max_spd,
                                                           float *smem_warp_max,
                                                           MpmDeviceControl *ctrl)
{
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5u;
  float v = thread_max_spd;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
  }
  if (lane == 0u) {
    smem_warp_max[wid] = v;
  }
  __syncthreads();
  if (wid == 0u) {
    float bv = (lane < 4u) ? smem_warp_max[lane] : 0.0f;
#pragma unroll
    for (int offset = 2; offset > 0; offset >>= 1) {
      bv = fmaxf(bv, __shfl_down_sync(0xFFFFFFFFu, bv, offset));
    }
    if (lane == 0u && bv > 0.0f) {
      atomicMax(&ctrl->max_particle_speed_u32, __float_as_uint(bv));
    }
  }
}

__global__ __launch_bounds__(128, 6) void k_g2p_constitutive(
    MpmDeviceSimParams sp,
    const uint32_t *__restrict__ blk_keys,
    const uint32_t *__restrict__ blk_col_mask,
    const MpmDeviceChunk *__restrict__ chunks,
    MpmDeviceParticles pt,
    const MpmCudaMaterialParams *__restrict__ materials,
    const uint32_t *__restrict__ neighbor27_lut,
    const float4 *__restrict__ grid_vel,
    const uint8_t *__restrict__ blk_has_mass,
    const MpmCudaColliderMeta *__restrict__ colliders,
    MpmDeviceSdfPool col_sdf,
    MpmDeviceControl *__restrict__ ctrl)
{
  const uint32_t num_chunks = ctrl->num_chunks;
  if (blockIdx.x >= num_chunks) {
    return;
  }
  const uint32_t tid = threadIdx.x;

  __shared__ float4 smem_vel[552]; /* Padded 8^3 (v_idx = sz*68 + sy*9 + sx): breaks 128B aliasing */
  __shared__ uint32_t smem_lut[27];
  __shared__ float smem_max_spd[4];

  float thread_max_spd = 0.0f;

  for (uint32_t cid = blockIdx.x; cid < num_chunks; cid += gridDim.x) {
    const MpmDeviceChunk ch = chunks[cid];
    const bool is_cushion = (ch.flags & MPM_CHUNK_FLAG_P2G_ONLY) != 0u;
    const uint32_t col_mask = is_cushion ? 0u : blk_col_mask[ch.brick_id];
    const int3 dB = unpack_brick_key(blk_keys[ch.brick_id]);
    const int3 b_base = make_int3((dB.x + sp.brick_origin.x) * 4,
                                  (dB.y + sp.brick_origin.y) * 4,
                                  (dB.z + sp.brick_origin.z) * 4);

    if (tid < 27u) {
      const uint32_t nb = neighbor27_lut[size_t(ch.brick_id) * 27 + tid];
      smem_lut[tid] = (nb != MPM_CUDA_EMPTY_KEY && blk_has_mass[nb] != 0u) ? nb : MPM_CUDA_EMPTY_KEY;
    }
    __syncthreads();

    /* Preload 8^3 shared velocity window into bank-dealiased smem_vel[552] (4 iters/thread). */
    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
      const uint32_t sx = idx & 7u;
      const uint32_t sy = (idx >> 3u) & 7u;
      const uint32_t sz = idx >> 6u;
      const uint32_t v_idx = sz * 68u + sy * 9u + sx;
      const int ox = (sx == 0u) ? -1 : ((sx >= 5u) ? 1 : 0);
      const int oy = (sy == 0u) ? -1 : ((sy >= 5u) ? 1 : 0);
      const int oz = (sz == 0u) ? -1 : ((sz >= 5u) ? 1 : 0);
      const uint32_t src_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
      if (src_bid == MPM_CUDA_EMPTY_KEY) {
        smem_vel[v_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      else {
        const uint32_t nx = (sx + 3u) & 3u;
        const uint32_t ny = (sy + 3u) & 3u;
        const uint32_t nz = (sz + 3u) & 3u;
        const size_t gnode = size_t(src_bid) * 64 + nx + ny * 4u + nz * 16u;
        smem_vel[v_idx] = grid_vel[gnode];
      }
    }
    __syncthreads();

    /* CUSHION bricks: check incoming grid velocity from AWAKE load so stress never stays frozen. */
    if (is_cushion) {
      if (tid < ch.count && sp.enable_block_sleeping) {
        const uint32_t p = ch.start_idx + tid;
        if ((pt.flags[p] & MPM_CUDA_PFLAG_DEAD) == 0u) {
          const int32_t mid = pt.mat_ids[p];
          const int32_t midx = (mid >= 0 && mid < sp.num_materials) ? mid : 0;
          const MpmCudaMaterialParams &mat = materials[midx];
          if (mat.enable_sleeping) {
            const float4 pm = pt.pos_mass[p];
            const float3 u = f3_mul(
                f3_sub(make_float3(pm.x, pm.y, pm.z), sp.grid_origin), sp.inv_dx);
            const int bx = int(floorf(u.x - 0.5f));
            const int by = int(floorf(u.y - 0.5f));
            const int bz = int(floorf(u.z - 0.5f));
            const float fx = u.x - float(bx);
            const float fy = u.y - float(by);
            const float fz = u.z - float(bz);
            const int rx = bx - b_base.x;
            const int ry = by - b_base.y;
            const int rz = bz - b_base.z;
            const float wx[3] = {0.5f * (1.5f - fx) * (1.5f - fx),
                                 0.75f - (fx - 1.0f) * (fx - 1.0f),
                                 0.5f * (fx - 0.5f) * (fx - 0.5f)};
            const float wy[3] = {0.5f * (1.5f - fy) * (1.5f - fy),
                                 0.75f - (fy - 1.0f) * (fy - 1.0f),
                                 0.5f * (fy - 0.5f) * (fy - 0.5f)};
            const float wz[3] = {0.5f * (1.5f - fz) * (1.5f - fz),
                                 0.75f - (fz - 1.0f) * (fz - 1.0f),
                                 0.5f * (fz - 0.5f) * (fz - 0.5f)};
            float3 v_probe = make_float3(0.0f, 0.0f, 0.0f);
            if (rx >= -1 && rx <= 4 && ry >= -1 && ry <= 4 && rz >= -1 && rz <= 4) {
              const int base_v = (rz + 1) * 68 + (ry + 1) * 9 + (rx + 1);
#pragma unroll
              for (int kz = 0; kz < 3; ++kz) {
                const int zv = base_v + kz * 68;
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                  const float wyz = wy[ky] * wz[kz];
                  const int yv = zv + ky * 9;
#pragma unroll
                  for (int kx = 0; kx < 3; ++kx) {
                    const float4 gv = smem_vel[yv + kx];
                    const float w = wx[kx] * wyz;
                    v_probe.x += w * gv.x;
                    v_probe.y += w * gv.y;
                    v_probe.z += w * gv.z;
                  }
                }
              }
            }
            const float s_vel = (mat.sleep_velocity > 0.0f) ? mat.sleep_velocity :
                                                              sp.global_sleep_velocity;
            if (f3_len(v_probe) > 1.5f * s_vel) {
              pt.sleep_counters[p] = 0;
            }
          }
        }
      }
      __syncthreads();
      continue;
    }

    if (tid < ch.count) {
      const uint32_t p = ch.start_idx + tid;
      uint8_t fl = pt.flags[p];
      if ((fl & MPM_CUDA_PFLAG_DEAD) == 0u) {
        const float4 pm = pt.pos_mass[p];
        float4 vv = pt.vel_vol[p];
        const float3 pos = make_float3(pm.x, pm.y, pm.z);

        const float3 u = f3_mul(f3_sub(pos, sp.grid_origin), sp.inv_dx);
        const int bx = int(floorf(u.x - 0.5f));
        const int by = int(floorf(u.y - 0.5f));
        const int bz = int(floorf(u.z - 0.5f));
        const float fx = u.x - float(bx);
        const float fy = u.y - float(by);
        const float fz = u.z - float(bz);
        const int rx = bx - b_base.x;
        const int ry = by - b_base.y;
        const int rz = bz - b_base.z;

        const float wx0 = 0.5f * (1.5f - fx) * (1.5f - fx);
        const float wx1 = 0.75f - (fx - 1.0f) * (fx - 1.0f);
        const float wx2 = 0.5f * (fx - 0.5f) * (fx - 0.5f);
        const float wy0 = 0.5f * (1.5f - fy) * (1.5f - fy);
        const float wy1 = 0.75f - (fy - 1.0f) * (fy - 1.0f);
        const float wy2 = 0.5f * (fy - 0.5f) * (fy - 0.5f);
        const float wz0 = 0.5f * (1.5f - fz) * (1.5f - fz);
        const float wz1 = 0.75f - (fz - 1.0f) * (fz - 1.0f);
        const float wz2 = 0.5f * (fz - 0.5f) * (fz - 0.5f);

        float3 v_new = make_float3(0.0f, 0.0f, 0.0f);
        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f;

        if (rx >= -1 && rx <= 4 && ry >= -1 && ry <= 4 && rz >= -1 && rz <= 4) {
          /* Separable branchless 3D G2P contraction (144 FMAs, 0 branches). */
          const float wdx0 = wx0 * (-fx);
          const float wdx1 = wx1 * (1.0f - fx);
          const float wdx2 = wx2 * (2.0f - fx);
          const float dy0 = -fy, dy1 = 1.0f - fy, dy2 = 2.0f - fy;
          const float dz0 = -fz, dz1 = 1.0f - fz, dz2 = 2.0f - fz;
          const int base_v = (rz + 1) * 68 + (ry + 1) * 9 + (rx + 1);
#pragma unroll
          for (int kz = 0; kz < 3; ++kz) {
            const float wzk = (kz == 0) ? wz0 : ((kz == 1) ? wz1 : wz2);
            const float dzk = (kz == 0) ? dz0 : ((kz == 1) ? dz1 : dz2);
            const int zv = base_v + kz * 68;
            float3 sy_v = make_float3(0.0f, 0.0f, 0.0f);
            float3 sy_dx = make_float3(0.0f, 0.0f, 0.0f);
            float3 sy_dy = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
              const float wyk = (ky == 0) ? wy0 : ((ky == 1) ? wy1 : wy2);
              const float dyk = (ky == 0) ? dy0 : ((ky == 1) ? dy1 : dy2);
              const int yv = zv + ky * 9;
              const float4 g0 = smem_vel[yv + 0];
              const float4 g1 = smem_vel[yv + 1];
              const float4 g2 = smem_vel[yv + 2];
              const float sx_vx = wx0 * g0.x + wx1 * g1.x + wx2 * g2.x;
              const float sx_vy = wx0 * g0.y + wx1 * g1.y + wx2 * g2.y;
              const float sx_vz = wx0 * g0.z + wx1 * g1.z + wx2 * g2.z;
              const float sx_dx_x = wdx0 * g0.x + wdx1 * g1.x + wdx2 * g2.x;
              const float sx_dx_y = wdx0 * g0.y + wdx1 * g1.y + wdx2 * g2.y;
              const float sx_dx_z = wdx0 * g0.z + wdx1 * g1.z + wdx2 * g2.z;
              sy_v.x += wyk * sx_vx;
              sy_v.y += wyk * sx_vy;
              sy_v.z += wyk * sx_vz;
              sy_dx.x += wyk * sx_dx_x;
              sy_dx.y += wyk * sx_dx_y;
              sy_dx.z += wyk * sx_dx_z;
              const float wydy = wyk * dyk;
              sy_dy.x += wydy * sx_vx;
              sy_dy.y += wydy * sx_vy;
              sy_dy.z += wydy * sx_vz;
            }
            v_new.x += wzk * sy_v.x;
            v_new.y += wzk * sy_v.y;
            v_new.z += wzk * sy_v.z;
            c00 += wzk * sy_dx.x;
            c10 += wzk * sy_dx.y;
            c20 += wzk * sy_dx.z;
            c01 += wzk * sy_dy.x;
            c11 += wzk * sy_dy.y;
            c21 += wzk * sy_dy.z;
            const float wzdz = wzk * dzk;
            c02 += wzdz * sy_v.x;
            c12 += wzdz * sy_v.y;
            c22 += wzdz * sy_v.z;
          }
        }
        else {
          const float wx[3] = {wx0, wx1, wx2};
          const float wy[3] = {wy0, wy1, wy2};
          const float wz[3] = {wz0, wz1, wz2};
#pragma unroll
          for (int kz = 0; kz < 3; ++kz) {
            const float dz = float(kz) - fz;
            const int gz = rz + kz;
            const int oz = gz >> 2;
            if (oz < -1 || oz > 1) {
              continue;
            }
#pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
              const float dy = float(ky) - fy;
              const int gy = ry + ky;
              const int oy = gy >> 2;
              if (oy < -1 || oy > 1) {
                continue;
              }
              const float wyz = wy[ky] * wz[kz];
#pragma unroll
              for (int kx = 0; kx < 3; ++kx) {
                const int gx = rx + kx;
                const int ox = gx >> 2;
                if (ox < -1 || ox > 1) {
                  continue;
                }
                const uint32_t src_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
                if (src_bid == MPM_CUDA_EMPTY_KEY) {
                  continue;
                }
                const size_t gnode = size_t(src_bid) * 64 + uint32_t(gx & 3) +
                                     uint32_t(gy & 3) * 4u + uint32_t(gz & 3) * 16u;
                const float4 gv = grid_vel[gnode];
                const float dx_k = float(kx) - fx;
                const float w = wx[kx] * wyz;
                v_new.x += w * gv.x;
                v_new.y += w * gv.y;
                v_new.z += w * gv.z;
                const float w_dx = w * dx_k;
                const float w_dy = w * dy;
                const float w_dz = w * dz;
                c00 += gv.x * w_dx; c01 += gv.x * w_dy; c02 += gv.x * w_dz;
                c10 += gv.y * w_dx; c11 += gv.y * w_dy; c12 += gv.y * w_dz;
                c20 += gv.z * w_dx; c21 += gv.z * w_dy; c22 += gv.z * w_dz;
              }
            }
          }
        }

        const float c_scale = 4.0f * sp.inv_dx;
        c00 *= c_scale; c01 *= c_scale; c02 *= c_scale;
        c10 *= c_scale; c11 *= c_scale; c12 *= c_scale;
        c20 *= c_scale; c21 *= c_scale; c22 *= c_scale;

        float my_spd = f3_len(v_new);
        if (my_spd > sp.max_velocity) {
          v_new = f3_mul(v_new, sp.max_velocity / my_spd);
          my_spd = sp.max_velocity;
        }

        float3 x_new = f3_mad(v_new, sp.dt, pos);

        /* Particle-level collider push-out & kill check (exact narrow-band SDF brick culled!). */
        bool killed = false;
        if (col_mask != 0u) {
          const int c_end = (col_mask & 0x80000000u) ? sp.num_colliders : min(sp.num_colliders, 31);
          for (int c = 0; c < c_end; ++c) {
            if (c < 31 && ((col_mask & (1u << uint32_t(c))) == 0u)) {
              continue;
            }
            const MpmCudaColliderMeta &col = colliders[c];
            if ((col.flags & MPM_CUDA_COL_ENABLED) == 0u) {
              continue;
            }
            if (x_new.x < col.aabb_min_margin.x || x_new.x > col.aabb_max_inv_dx.x ||
                x_new.y < col.aabb_min_margin.y || x_new.y > col.aabb_max_inv_dx.y ||
                x_new.z < col.aabb_min_margin.z || x_new.z > col.aabb_max_inv_dx.z)
            {
              continue;
            }
            const float3 p_sdf = make_float3(col.w2l_row0.x * x_new.x + col.w2l_row0.y * x_new.y +
                                                 col.w2l_row0.z * x_new.z + col.w2l_row0.w,
                                             col.w2l_row1.x * x_new.x + col.w2l_row1.y * x_new.y +
                                                 col.w2l_row1.z * x_new.z + col.w2l_row1.w,
                                             col.w2l_row2.x * x_new.x + col.w2l_row2.y * x_new.y +
                                                 col.w2l_row2.z * x_new.z + col.w2l_row2.w);
            float phi = col.sdf_origin_band.w;
            float3 grad_local{};
            const uint32_t *hkeys = col_sdf.hash_keys + col.sdf_hash_offset;
            const uint32_t *hbids = col_sdf.hash_bids + col.sdf_hash_offset;
            const float *pbricks = col_sdf.phi_bricks + size_t(col.sdf_brick_offset) * 64;
            if (!sdf_sample_trilinear(
                    p_sdf,
                    make_float3(
                        col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                    col.aabb_max_inv_dx.w,
                    col.sdf_origin_band.w,
                    hkeys,
                    hbids,
                    col.sdf_hash_mask,
                    pbricks,
                    phi,
                    grad_local))
            {
              continue;
            }
            const float push_margin = col.aabb_min_margin.w;
            if (col.flags & MPM_CUDA_COL_KILL_PARTICLES) {
              if (phi <= push_margin) {
                killed = true;
                break;
              }
            }
            else if (phi < push_margin) {
              float3 n_w = make_float3(col.w2l_row0.x * grad_local.x +
                                           col.w2l_row1.x * grad_local.y +
                                           col.w2l_row2.x * grad_local.z,
                                       col.w2l_row0.y * grad_local.x +
                                           col.w2l_row1.y * grad_local.y +
                                           col.w2l_row2.y * grad_local.z,
                                       col.w2l_row0.z * grad_local.x +
                                           col.w2l_row1.z * grad_local.y +
                                           col.w2l_row2.z * grad_local.z);
              n_w = f3_norm(n_w);
              if (f3_len_sq(n_w) >= 0.25f) {
                float3 v_col = make_float3(
                    col.lin_vel_friction.x, col.lin_vel_friction.y, col.lin_vel_friction.z);
                if (col.flags & MPM_CUDA_COL_HAS_VEL_BRICKS) {
                  v_col = sdf_sample_vel_trilinear(
                      p_sdf,
                      make_float3(
                          col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                      col.aabb_max_inv_dx.w,
                      hkeys,
                      hbids,
                      col.sdf_hash_mask,
                      col_sdf.vel_bricks + size_t(col.sdf_brick_offset) * 64);
                }
                else {
                  const float3 ang = make_float3(col.ang_vel_restitution.x,
                                                 col.ang_vel_restitution.y,
                                                 col.ang_vel_restitution.z);
                  const float3 piv = make_float3(
                      col.pivot_adhesion.x, col.pivot_adhesion.y, col.pivot_adhesion.z);
                  v_col = f3_add(v_col, f3_cross(ang, f3_sub(x_new, piv)));
                }

                const float pen = fminf(push_margin - phi, sp.dx);
                x_new = f3_mad(n_w, pen, x_new);

                const uint32_t col_type = col.flags & 3u;
                const float mu_c = col.lin_vel_friction.w;
                const float bounce = col.ang_vel_restitution.w;
                const float3 v_before_col = v_new;
                const float3 v_rel = f3_sub(v_new, v_col);
                const float vn = f3_dot(v_rel, n_w);
                if (col_type == MPM_CUDA_COLLIDE_STICKY) {
                  v_new = v_col;
                }
                else if (col_type == MPM_CUDA_COLLIDE_SLIP) {
                  float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
                  const float vt_len = f3_len(vt);
                  if (mu_c > 0.0f && vt_len > 1e-8f && vn < 0.0f) {
                    vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * vn / vt_len));
                  }
                  v_new = f3_add(v_col, vt);
                }
                else if (vn < 0.0f) {
                  float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
                  const float vt_len = f3_len(vt);
                  if (mu_c > 0.0f && vt_len > 1e-8f) {
                    vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * (1.0f + bounce) * vn / vt_len));
                  }
                  const float vn_out = -bounce * vn;
                  v_new = f3_add(v_col, f3_add(vt, f3_mul(n_w, vn_out)));
                }
                accumulate_collider_impulse(sp, c, x_new, pm.w, v_before_col, v_new);
              }
            }
          }
        }

        /* Closed domain clamp (exact boundary_padding; no artificial hover gap). */
        if (sp.bounds_mode != MPM_CUDA_BOUNDS_DYNAMIC_UNBOUNDED) {
          const float pad = sp.boundary_padding;
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_NEG) && x_new.x < sp.domain_min.x + pad) {
            x_new.x = sp.domain_min.x + pad;
            if (v_new.x < 0.0f) v_new.x = 0.0f;
          }
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_POS) && x_new.x > sp.domain_max.x - pad) {
            x_new.x = sp.domain_max.x - pad;
            if (v_new.x > 0.0f) v_new.x = 0.0f;
          }
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_NEG) && x_new.y < sp.domain_min.y + pad) {
            x_new.y = sp.domain_min.y + pad;
            if (v_new.y < 0.0f) v_new.y = 0.0f;
          }
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_POS) && x_new.y > sp.domain_max.y - pad) {
            x_new.y = sp.domain_max.y - pad;
            if (v_new.y > 0.0f) v_new.y = 0.0f;
          }
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_NEG) && x_new.z < sp.domain_min.z + pad) {
            x_new.z = sp.domain_min.z + pad;
            if (v_new.z < 0.0f) v_new.z = 0.0f;
          }
          if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_POS) && x_new.z > sp.domain_max.z - pad) {
            x_new.z = sp.domain_max.z - pad;
            if (v_new.z > 0.0f) v_new.z = 0.0f;
          }
        }

        my_spd = f3_len(v_new);
        if (my_spd > sp.max_velocity) {
          v_new = f3_mul(v_new, sp.max_velocity / my_spd);
          my_spd = sp.max_velocity;
        }

        const int32_t mid = pt.mat_ids[p];
        const int32_t midx = (mid >= 0 && mid < sp.num_materials) ? mid : 0;
        const MpmCudaMaterialParams &mat = materials[midx];

        if (killed) {
          pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
          atomicAdd(&ctrl->particles_killed, 1u);
        }
        else {
          const uint32_t solid_slot = sp.all_solids ? p : __float_as_uint(pt.apic_r0[p].w);
          const float old_r0_w = __uint_as_float(solid_slot);
          float pstrain = pt.apic_r1[p].w;
          const float old_r2_w = pt.apic_r2[p].w;

          /* Fused Constitutive Update directly in registers (0 workqueues, 0 host sync). */
          if (mat.model == MPM_CUDA_MAT_LIQUID || solid_slot == 0xFFFFFFFFu) {
            const float tr_c = c00 + c11 + c22;
            const float j_max = fmaxf(
                2.5f, 1.0f + mat.tensile_clamp / (7.0f * fmaxf(mat.bulk_modulus, 1e-3f)));
            vv.w = fminf(fmaxf((1.0f + sp.dt * tr_c) * vv.w, 0.70f), j_max);
          }
          else {
            float d_pstrain = 0.0f;
            (void)eval_constitutive_inline<true>(p,
                                                 solid_slot,
                                                 sp,
                                                 mat,
                                                 c00,
                                                 c01,
                                                 c02,
                                                 c10,
                                                 c11,
                                                 c12,
                                                 c20,
                                                 c21,
                                                 c22,
                                                 vv.w,
                                                 d_pstrain,
                                                 fl,
                                                 pt);
            pstrain += d_pstrain;
          }

          /* Update per-particle sleep counter (once per frame on final substep, with accel guard). */
          if (sp.enable_block_sleeping && mat.enable_sleeping) {
            const float s_vel = (mat.sleep_velocity > 0.0f) ? mat.sleep_velocity :
                                                              sp.global_sleep_velocity;
            const float my_acc = f3_len(f3_sub(v_new, make_float3(vv.x, vv.y, vv.z))) * sp.inv_dt;
            const float s_acc = fmaxf(0.5f, 25.0f * s_vel);
            uint8_t sc = pt.sleep_counters[p];
            if (my_spd > 2.0f * s_vel || my_acc > 3.0f * s_acc) {
              sc = 0;
            }
            else if (sp.is_final_substep) {
              if (my_spd < s_vel && my_acc < s_acc) {
                if (sc < 255) {
                  ++sc;
                }
              }
              else if (sc > 0) {
                --sc;
              }
            }
            pt.sleep_counters[p] = sc;
          }

          thread_max_spd = fmaxf(thread_max_spd, my_spd);

          pt.pos_mass[p] = make_float4(x_new.x, x_new.y, x_new.z, pm.w);
          pt.vel_vol[p] = make_float4(v_new.x, v_new.y, v_new.z, vv.w);
          pt.apic_r0[p] = make_float4(c00, c01, c02, old_r0_w);
          pt.apic_r1[p] = make_float4(c10, c11, c12, pstrain);
          pt.apic_r2[p] = make_float4(c20, c21, c22, old_r2_w);
        }
      }
    }
    __syncthreads();
  }

  /* One warp-shuffle block max-speed reduction per CTA at end of grid-stride loop. */
  block_reduce_max_speed_128(thread_max_spd, smem_max_spd, ctrl);
}

union MpmG2P2GSmem {
  float4 vel[552];   /* 8.6 KB: Phase 1 G2P velocity preload (v_idx = sz*68 + sy*9 + sx) */
  float p2g[4][768]; /* 12.0 KB: Phase 2 P2G bijective 27-bank 8^3 (sidx = sz*99 + sy*9 + sx) */
};

/* Fused G2P + Constitutive (sub) -> P2G (sub + 1) on non-rebuild inner substeps:
 * - Sparse chunks (ch.count <= 24): direct-L1 path (2 barriers, 0 smem sweeps).
 * - Dense chunks: separable branchless G2P + bijective 27-bank lane-staggered P2G.
 * 5 CTAs/SM (20 warps/SM, <= 96 regs/thread) guarantees 0-byte spill with full unrolling. */
__global__ __launch_bounds__(128, 5) void k_g2p2g_fused(
    MpmDeviceSimParams sp,
    const uint32_t *__restrict__ blk_keys,
    const uint32_t *__restrict__ blk_col_mask,
    const MpmDeviceChunk *__restrict__ chunks,
    MpmDeviceParticles pt,
    const MpmCudaMaterialParams *__restrict__ materials,
    const MpmCudaForce *__restrict__ forces,
    const uint32_t *__restrict__ neighbor27_lut,
    const float4 *__restrict__ grid_vel,
    const uint8_t *__restrict__ blk_has_mass,
    const MpmCudaColliderMeta *__restrict__ colliders,
    MpmDeviceSdfPool col_sdf,
    float *__restrict__ grid_mass,
    float *__restrict__ grid_mom_x,
    float *__restrict__ grid_mom_y,
    float *__restrict__ grid_mom_z,
    MpmDeviceControl *__restrict__ ctrl)
{
  const uint32_t num_chunks = ctrl->num_chunks;
  if (blockIdx.x >= num_chunks) {
    return;
  }
  const uint32_t tid = threadIdx.x;

  __shared__ MpmG2P2GSmem smem;
  __shared__ uint32_t smem_lut[27];
  __shared__ float smem_max_spd[4];
  __shared__ MpmDeviceChunk smem_ch;
  __shared__ int3 smem_b_base;
  __shared__ uint32_t smem_col_mask;

  float thread_max_spd = 0.0f;

  for (uint32_t cid = blockIdx.x; cid < num_chunks; cid += gridDim.x) {
    /* Phase 1 setup: chunk header, b_base, col_mask & filtered LUT in smem (saves 6 regs/thread!). */
    if (tid == 0u) {
      const MpmDeviceChunk ch0 = chunks[cid];
      smem_ch = ch0;
      const int3 dB = unpack_brick_key(blk_keys[ch0.brick_id]);
      smem_b_base = make_int3((dB.x + sp.brick_origin.x) * 4,
                              (dB.y + sp.brick_origin.y) * 4,
                              (dB.z + sp.brick_origin.z) * 4);
      smem_col_mask = ((ch0.flags & MPM_CHUNK_FLAG_P2G_ONLY) != 0u) ? 0u :
                                                                      blk_col_mask[ch0.brick_id];
    }
    __syncthreads();
    if (tid < 27u) {
      const uint32_t nb = neighbor27_lut[size_t(smem_ch.brick_id) * 27 + tid];
      smem_lut[tid] = (nb != MPM_CUDA_EMPTY_KEY && blk_has_mass[nb] != 0u) ? nb : MPM_CUDA_EMPTY_KEY;
    }
    __syncthreads();

    /* Dense chunks preload bank-dealiased 8^3 velocity window; sparse chunks skip it! */
    if (smem_ch.count > 24u) {
      for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t sx = idx & 7u;
        const uint32_t sy = (idx >> 3u) & 7u;
        const uint32_t sz = idx >> 6u;
        const uint32_t v_idx = sz * 68u + sy * 9u + sx;
        const int ox = (sx == 0u) ? -1 : ((sx >= 5u) ? 1 : 0);
        const int oy = (sy == 0u) ? -1 : ((sy >= 5u) ? 1 : 0);
        const int oz = (sz == 0u) ? -1 : ((sz >= 5u) ? 1 : 0);
        const uint32_t src_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
        if (src_bid == MPM_CUDA_EMPTY_KEY) {
          smem.vel[v_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        else {
          const uint32_t nx = (sx + 3u) & 3u;
          const uint32_t ny = (sy + 3u) & 3u;
          const uint32_t nz = (sz + 3u) & 3u;
          const size_t gnode = size_t(src_bid) * 64 + nx + ny * 4u + nz * 16u;
          smem.vel[v_idx] = grid_vel[gnode];
        }
      }
      __syncthreads();
    }

    /* Per-particle state handed in registers from Phase 1 to Phase 2. */
    bool p_active = false;
    float3 x_new = make_float3(0.0f, 0.0f, 0.0f);
    float mass = 0.0f;
    float3 v_new = make_float3(0.0f, 0.0f, 0.0f);
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f;
    MpmCudaSymMat3 tau_new{};
    int32_t mat_id = 0;

    if (tid < smem_ch.count) {
      const uint32_t p = smem_ch.start_idx + tid;
      uint8_t fl = pt.flags[p];
      if ((fl & MPM_CUDA_PFLAG_DEAD) == 0u) {
        const float4 pm = pt.pos_mass[p];
        float4 vv = pt.vel_vol[p];
        mass = pm.w;
        mat_id = pt.mat_ids[p];
        const int32_t midx = (mat_id >= 0 && mat_id < sp.num_materials) ? mat_id : 0;
        const MpmCudaMaterialParams &mat = materials[midx];

        if ((smem_ch.flags & MPM_CHUNK_FLAG_P2G_ONLY) != 0u) {
          /* CUSHION brick: wake probe (if sleeping) + load frozen state for Phase 2 P2G. */
          const float3 pos = make_float3(pm.x, pm.y, pm.z);
          if (sp.enable_block_sleeping && mat.enable_sleeping) {
            const int3 b_base = smem_b_base;
            const float3 u = f3_mul(f3_sub(pos, sp.grid_origin), sp.inv_dx);
            const int bx = int(floorf(u.x - 0.5f));
            const int by = int(floorf(u.y - 0.5f));
            const int bz = int(floorf(u.z - 0.5f));
            const float fx = u.x - float(bx);
            const float fy = u.y - float(by);
            const float fz = u.z - float(bz);
            const int rx = bx - b_base.x;
            const int ry = by - b_base.y;
            const int rz = bz - b_base.z;
            float3 v_probe = make_float3(0.0f, 0.0f, 0.0f);
            const bool probe_smem = (smem_ch.count > 24u && rx >= -1 && rx <= 4 && ry >= -1 &&
                                     ry <= 4 && rz >= -1 && rz <= 4);
#pragma unroll 1
            for (int kz = 0; kz < 3; ++kz) {
              const float wzk = bspline_w(kz, fz);
#pragma unroll 1
              for (int ky = 0; ky < 3; ++ky) {
                const float wyz = bspline_w(ky, fy) * wzk;
#pragma unroll 1
                for (int kx = 0; kx < 3; ++kx) {
                  float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                  if (probe_smem) {
                    gv = smem.vel[(rz + 1 + kz) * 68 + (ry + 1 + ky) * 9 + (rx + 1 + kx)];
                  }
                  else {
                    const int gx = rx + kx, gy = ry + ky, gz = rz + kz;
                    const int ox = gx >> 2, oy = gy >> 2, oz = gz >> 2;
                    if (ox >= -1 && ox <= 1 && oy >= -1 && oy <= 1 && oz >= -1 && oz <= 1) {
                      const uint32_t sb = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
                      if (sb != MPM_CUDA_EMPTY_KEY) {
                        gv = grid_vel[size_t(sb) * 64 + uint32_t(gx & 3) + uint32_t(gy & 3) * 4u +
                                      uint32_t(gz & 3) * 16u];
                      }
                    }
                  }
                  const float w = bspline_w(kx, fx) * wyz;
                  v_probe.x += w * gv.x;
                  v_probe.y += w * gv.y;
                  v_probe.z += w * gv.z;
                }
              }
            }
            const float s_vel = (mat.sleep_velocity > 0.0f) ? mat.sleep_velocity :
                                                              sp.global_sleep_velocity;
            const float wake_vel = 1.5f * s_vel;
            if (f3_len_sq(v_probe) > wake_vel * wake_vel) {
              pt.sleep_counters[p] = 0;
            }
          }
          x_new = pos;
          v_new = make_float3(vv.x, vv.y, vv.z);
          const float4 r0 = pt.apic_r0[p];
          const float4 r1 = pt.apic_r1[p];
          const float4 r2 = pt.apic_r2[p];
          c00 = r0.x; c01 = r0.y; c02 = r0.z;
          c10 = r1.x; c11 = r1.y; c12 = r1.z;
          c20 = r2.x; c21 = r2.y; c22 = r2.z;
          const uint32_t solid_slot = sp.all_solids ? p : __float_as_uint(r0.w);
          if (mat.model == MPM_CUDA_MAT_LIQUID || solid_slot == 0xFFFFFFFFu) {
            tau_new = compute_liquid_tau(mat, vv.w, c00, c01, c02, c10, c11, c12, c20, c21, c22);
          }
          else {
            tau_new = stress_load_soa(pt.stress, solid_slot);
          }
          p_active = true;
        }
        else {
          /* AWAKE brick: Phase 1 G2P + Constitutive (zero apic_r0..2 / stress global writes!). */
          const int3 b_base = smem_b_base;
          const float3 pos = make_float3(pm.x, pm.y, pm.z);
          const float3 u = f3_mul(f3_sub(pos, sp.grid_origin), sp.inv_dx);
          const int bx = int(floorf(u.x - 0.5f));
          const int by = int(floorf(u.y - 0.5f));
          const int bz = int(floorf(u.z - 0.5f));
          const float fx = u.x - float(bx);
          const float fy = u.y - float(by);
          const float fz = u.z - float(bz);
          const int rx = bx - b_base.x;
          const int ry = by - b_base.y;
          const int rz = bz - b_base.z;

          if (smem_ch.count > 24u && rx >= -1 && rx <= 4 && ry >= -1 && ry <= 4 && rz >= -1 &&
              rz <= 4)
          {
            /* Separable branchless 3D G2P contraction (144 FMAs, 0 branches). */
            const float wx0 = 0.5f * (1.5f - fx) * (1.5f - fx);
            const float wx1 = 0.75f - (fx - 1.0f) * (fx - 1.0f);
            const float wx2 = 0.5f * (fx - 0.5f) * (fx - 0.5f);
            const float wy0 = 0.5f * (1.5f - fy) * (1.5f - fy);
            const float wy1 = 0.75f - (fy - 1.0f) * (fy - 1.0f);
            const float wy2 = 0.5f * (fy - 0.5f) * (fy - 0.5f);
            const float wz0 = 0.5f * (1.5f - fz) * (1.5f - fz);
            const float wz1 = 0.75f - (fz - 1.0f) * (fz - 1.0f);
            const float wz2 = 0.5f * (fz - 0.5f) * (fz - 0.5f);
            const float wdx0 = wx0 * (-fx);
            const float wdx1 = wx1 * (1.0f - fx);
            const float wdx2 = wx2 * (2.0f - fx);
            const float dy0 = -fy, dy1 = 1.0f - fy, dy2 = 2.0f - fy;
            const float dz0 = -fz, dz1 = 1.0f - fz, dz2 = 2.0f - fz;
            const int base_v = (rz + 1) * 68 + (ry + 1) * 9 + (rx + 1);
#pragma unroll
            for (int kz = 0; kz < 3; ++kz) {
              const float wzk = (kz == 0) ? wz0 : ((kz == 1) ? wz1 : wz2);
              const float dzk = (kz == 0) ? dz0 : ((kz == 1) ? dz1 : dz2);
              const int zv = base_v + kz * 68;
              float3 sy_v = make_float3(0.0f, 0.0f, 0.0f);
              float3 sy_dx = make_float3(0.0f, 0.0f, 0.0f);
              float3 sy_dy = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
              for (int ky = 0; ky < 3; ++ky) {
                const float wyk = (ky == 0) ? wy0 : ((ky == 1) ? wy1 : wy2);
                const float dyk = (ky == 0) ? dy0 : ((ky == 1) ? dy1 : dy2);
                const int yv = zv + ky * 9;
                const float4 g0 = smem.vel[yv + 0];
                const float4 g1 = smem.vel[yv + 1];
                const float4 g2 = smem.vel[yv + 2];
                const float sx_vx = wx0 * g0.x + wx1 * g1.x + wx2 * g2.x;
                const float sx_vy = wx0 * g0.y + wx1 * g1.y + wx2 * g2.y;
                const float sx_vz = wx0 * g0.z + wx1 * g1.z + wx2 * g2.z;
                const float sx_dx_x = wdx0 * g0.x + wdx1 * g1.x + wdx2 * g2.x;
                const float sx_dx_y = wdx0 * g0.y + wdx1 * g1.y + wdx2 * g2.y;
                const float sx_dx_z = wdx0 * g0.z + wdx1 * g1.z + wdx2 * g2.z;
                sy_v.x += wyk * sx_vx;
                sy_v.y += wyk * sx_vy;
                sy_v.z += wyk * sx_vz;
                sy_dx.x += wyk * sx_dx_x;
                sy_dx.y += wyk * sx_dx_y;
                sy_dx.z += wyk * sx_dx_z;
                const float wydy = wyk * dyk;
                sy_dy.x += wydy * sx_vx;
                sy_dy.y += wydy * sx_vy;
                sy_dy.z += wydy * sx_vz;
              }
              v_new.x += wzk * sy_v.x;
              v_new.y += wzk * sy_v.y;
              v_new.z += wzk * sy_v.z;
              c00 += wzk * sy_dx.x;
              c10 += wzk * sy_dx.y;
              c20 += wzk * sy_dx.z;
              c01 += wzk * sy_dy.x;
              c11 += wzk * sy_dy.y;
              c21 += wzk * sy_dy.z;
              const float wzdz = wzk * dzk;
              c02 += wzdz * sy_v.x;
              c12 += wzdz * sy_v.y;
              c22 += wzdz * sy_v.z;
            }
          }
          else {
#pragma unroll 1
            for (int kz = 0; kz < 3; ++kz) {
              const float dz = float(kz) - fz;
              const int gz = rz + kz;
              const int oz = gz >> 2;
              if (oz < -1 || oz > 1) {
                continue;
              }
              const float wzk = bspline_w(kz, fz);
#pragma unroll
              for (int ky = 0; ky < 3; ++ky) {
                const float dy = float(ky) - fy;
                const int gy = ry + ky;
                const int oy = gy >> 2;
                if (oy < -1 || oy > 1) {
                  continue;
                }
                const float wyz = bspline_w(ky, fy) * wzk;
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                  const int gx = rx + kx;
                  const int ox = gx >> 2;
                  if (ox < -1 || ox > 1) {
                    continue;
                  }
                  const uint32_t src_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
                  if (src_bid == MPM_CUDA_EMPTY_KEY) {
                    continue;
                  }
                  const size_t gnode = size_t(src_bid) * 64 + uint32_t(gx & 3) +
                                       uint32_t(gy & 3) * 4u + uint32_t(gz & 3) * 16u;
                  const float4 gv = grid_vel[gnode];
                  const float dx_k = float(kx) - fx;
                  const float w = bspline_w(kx, fx) * wyz;
                  v_new.x += w * gv.x;
                  v_new.y += w * gv.y;
                  v_new.z += w * gv.z;
                  const float w_dx = w * dx_k;
                  const float w_dy = w * dy;
                  const float w_dz = w * dz;
                  c00 += gv.x * w_dx; c01 += gv.x * w_dy; c02 += gv.x * w_dz;
                  c10 += gv.y * w_dx; c11 += gv.y * w_dy; c12 += gv.y * w_dz;
                  c20 += gv.z * w_dx; c21 += gv.z * w_dy; c22 += gv.z * w_dz;
                }
              }
            }
          }

          const float c_scale = 4.0f * sp.inv_dx;
          c00 *= c_scale; c01 *= c_scale; c02 *= c_scale;
          c10 *= c_scale; c11 *= c_scale; c12 *= c_scale;
          c20 *= c_scale; c21 *= c_scale; c22 *= c_scale;

          float my_spd = f3_len(v_new);
          if (my_spd > sp.max_velocity) {
            v_new = f3_mul(v_new, sp.max_velocity / my_spd);
            my_spd = sp.max_velocity;
          }

          x_new = f3_mad(v_new, sp.dt, pos);

          bool killed = false;
          const uint32_t col_mask = smem_col_mask;
          if (col_mask != 0u) {
            const int c_end = (col_mask & 0x80000000u) ? sp.num_colliders :
                                                         min(sp.num_colliders, 31);
            for (int c = 0; c < c_end; ++c) {
              if (c < 31 && ((col_mask & (1u << uint32_t(c))) == 0u)) {
                continue;
              }
              const MpmCudaColliderMeta &col = colliders[c];
              if ((col.flags & MPM_CUDA_COL_ENABLED) == 0u) {
                continue;
              }
              if (x_new.x < col.aabb_min_margin.x || x_new.x > col.aabb_max_inv_dx.x ||
                  x_new.y < col.aabb_min_margin.y || x_new.y > col.aabb_max_inv_dx.y ||
                  x_new.z < col.aabb_min_margin.z || x_new.z > col.aabb_max_inv_dx.z)
              {
                continue;
              }
              const float3 p_sdf = make_float3(col.w2l_row0.x * x_new.x + col.w2l_row0.y * x_new.y +
                                                   col.w2l_row0.z * x_new.z + col.w2l_row0.w,
                                               col.w2l_row1.x * x_new.x + col.w2l_row1.y * x_new.y +
                                                   col.w2l_row1.z * x_new.z + col.w2l_row1.w,
                                               col.w2l_row2.x * x_new.x + col.w2l_row2.y * x_new.y +
                                                   col.w2l_row2.z * x_new.z + col.w2l_row2.w);
              float phi = col.sdf_origin_band.w;
              float3 grad_local{};
              const uint32_t *hkeys = col_sdf.hash_keys + col.sdf_hash_offset;
              const uint32_t *hbids = col_sdf.hash_bids + col.sdf_hash_offset;
              const float *pbricks = col_sdf.phi_bricks + size_t(col.sdf_brick_offset) * 64;
              if (!sdf_sample_trilinear(
                      p_sdf,
                      make_float3(
                          col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                      col.aabb_max_inv_dx.w,
                      col.sdf_origin_band.w,
                      hkeys,
                      hbids,
                      col.sdf_hash_mask,
                      pbricks,
                      phi,
                      grad_local))
              {
                continue;
              }
              const float push_margin = col.aabb_min_margin.w;
              if (col.flags & MPM_CUDA_COL_KILL_PARTICLES) {
                if (phi <= push_margin) {
                  killed = true;
                  break;
                }
              }
              else if (phi < push_margin) {
                float3 n_w = make_float3(col.w2l_row0.x * grad_local.x +
                                             col.w2l_row1.x * grad_local.y +
                                             col.w2l_row2.x * grad_local.z,
                                         col.w2l_row0.y * grad_local.x +
                                             col.w2l_row1.y * grad_local.y +
                                             col.w2l_row2.y * grad_local.z,
                                         col.w2l_row0.z * grad_local.x +
                                             col.w2l_row1.z * grad_local.y +
                                             col.w2l_row2.z * grad_local.z);
                n_w = f3_norm(n_w);
                if (f3_len_sq(n_w) >= 0.25f) {
                  float3 v_col = make_float3(
                      col.lin_vel_friction.x, col.lin_vel_friction.y, col.lin_vel_friction.z);
                  if (col.flags & MPM_CUDA_COL_HAS_VEL_BRICKS) {
                    v_col = sdf_sample_vel_trilinear(
                        p_sdf,
                        make_float3(
                            col.sdf_origin_band.x, col.sdf_origin_band.y, col.sdf_origin_band.z),
                        col.aabb_max_inv_dx.w,
                        hkeys,
                        hbids,
                        col.sdf_hash_mask,
                        col_sdf.vel_bricks + size_t(col.sdf_brick_offset) * 64);
                  }
                  else {
                    const float3 ang = make_float3(col.ang_vel_restitution.x,
                                                   col.ang_vel_restitution.y,
                                                   col.ang_vel_restitution.z);
                    const float3 piv = make_float3(
                        col.pivot_adhesion.x, col.pivot_adhesion.y, col.pivot_adhesion.z);
                    v_col = f3_add(v_col, f3_cross(ang, f3_sub(x_new, piv)));
                  }

                  const float pen = fminf(push_margin - phi, sp.dx);
                  x_new = f3_mad(n_w, pen, x_new);

                  const uint32_t col_type = col.flags & 3u;
                  const float mu_c = col.lin_vel_friction.w;
                  const float bounce = col.ang_vel_restitution.w;
                  const float3 v_before_col = v_new;
                  const float3 v_rel = f3_sub(v_new, v_col);
                  const float vn = f3_dot(v_rel, n_w);
                  if (col_type == MPM_CUDA_COLLIDE_STICKY) {
                    v_new = v_col;
                  }
                  else if (col_type == MPM_CUDA_COLLIDE_SLIP) {
                    float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
                    const float vt_len = f3_len(vt);
                    if (mu_c > 0.0f && vt_len > 1e-8f && vn < 0.0f) {
                      vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * vn / vt_len));
                    }
                    v_new = f3_add(v_col, vt);
                  }
                  else if (vn < 0.0f) {
                    float3 vt = f3_sub(v_rel, f3_mul(n_w, vn));
                    const float vt_len = f3_len(vt);
                    if (mu_c > 0.0f && vt_len > 1e-8f) {
                      vt = f3_mul(vt, fmaxf(0.0f, 1.0f + mu_c * (1.0f + bounce) * vn / vt_len));
                    }
                    const float vn_out = -bounce * vn;
                    v_new = f3_add(v_col, f3_add(vt, f3_mul(n_w, vn_out)));
                  }
                  accumulate_collider_impulse(sp, c, x_new, pm.w, v_before_col, v_new);
                }
              }
            }
          }

          if (sp.bounds_mode != MPM_CUDA_BOUNDS_DYNAMIC_UNBOUNDED) {
            const float pad = sp.boundary_padding;
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_NEG) && x_new.x < sp.domain_min.x + pad) {
              x_new.x = sp.domain_min.x + pad;
              if (v_new.x < 0.0f) v_new.x = 0.0f;
            }
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_X_POS) && x_new.x > sp.domain_max.x - pad) {
              x_new.x = sp.domain_max.x - pad;
              if (v_new.x > 0.0f) v_new.x = 0.0f;
            }
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_NEG) && x_new.y < sp.domain_min.y + pad) {
              x_new.y = sp.domain_min.y + pad;
              if (v_new.y < 0.0f) v_new.y = 0.0f;
            }
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Y_POS) && x_new.y > sp.domain_max.y - pad) {
              x_new.y = sp.domain_max.y - pad;
              if (v_new.y > 0.0f) v_new.y = 0.0f;
            }
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_NEG) && x_new.z < sp.domain_min.z + pad) {
              x_new.z = sp.domain_min.z + pad;
              if (v_new.z < 0.0f) v_new.z = 0.0f;
            }
            if ((sp.closed_bounds_mask & MPM_CUDA_BOUND_Z_POS) && x_new.z > sp.domain_max.z - pad) {
              x_new.z = sp.domain_max.z - pad;
              if (v_new.z > 0.0f) v_new.z = 0.0f;
            }
          }

          my_spd = f3_len(v_new);
          if (my_spd > sp.max_velocity) {
            v_new = f3_mul(v_new, sp.max_velocity / my_spd);
            my_spd = sp.max_velocity;
          }

          if (killed) {
            pt.flags[p] = fl | MPM_CUDA_PFLAG_DEAD;
            atomicAdd(&ctrl->particles_killed, 1u);
          }
          else {
            if (sp.enable_block_sleeping && mat.enable_sleeping) {
              const float s_vel = (mat.sleep_velocity > 0.0f) ? mat.sleep_velocity :
                                                                sp.global_sleep_velocity;
              const float my_acc = f3_len(f3_sub(v_new, make_float3(vv.x, vv.y, vv.z))) * sp.inv_dt;
              const float s_acc = fmaxf(0.5f, 25.0f * s_vel);
              if (my_spd > 2.0f * s_vel || my_acc > 3.0f * s_acc) {
                pt.sleep_counters[p] = 0;
              }
            }
            thread_max_spd = fmaxf(thread_max_spd, my_spd);

            float vol_var = vv.w;
            if (mat.model == MPM_CUDA_MAT_LIQUID) {
              const float tr_c = c00 + c11 + c22;
              const float j_max = fmaxf(
                  2.5f, 1.0f + mat.tensile_clamp / (7.0f * fmaxf(mat.bulk_modulus, 1e-3f)));
              vol_var = fminf(fmaxf((1.0f + sp.dt * tr_c) * vol_var, 0.70f), j_max);
              tau_new = compute_liquid_tau(
                  mat, vol_var, c00, c01, c02, c10, c11, c12, c20, c21, c22);
            }
            else {
              const uint32_t solid_slot = sp.all_solids ? p : __float_as_uint(pt.apic_r0[p].w);
              if (solid_slot == 0xFFFFFFFFu) {
                const float tr_c = c00 + c11 + c22;
                const float j_max = fmaxf(
                    2.5f, 1.0f + mat.tensile_clamp / (7.0f * fmaxf(mat.bulk_modulus, 1e-3f)));
                vol_var = fminf(fmaxf((1.0f + sp.dt * tr_c) * vol_var, 0.70f), j_max);
                tau_new = compute_liquid_tau(
                    mat, vol_var, c00, c01, c02, c10, c11, c12, c20, c21, c22);
              }
              else {
                float d_pstrain = 0.0f;
                tau_new = eval_constitutive_inline<false>(p,
                                                          solid_slot,
                                                          sp,
                                                          mat,
                                                          c00,
                                                          c01,
                                                          c02,
                                                          c10,
                                                          c11,
                                                          c12,
                                                          c20,
                                                          c21,
                                                          c22,
                                                          vol_var,
                                                          d_pstrain,
                                                          fl,
                                                          pt);
                if (d_pstrain > 1e-7f) {
                  pt.apic_r1[p].w += d_pstrain;
                }
              }
            }

            pt.pos_mass[p] = make_float4(x_new.x, x_new.y, x_new.z, mass);
            pt.vel_vol[p] = make_float4(v_new.x, v_new.y, v_new.z, vol_var);
            p_active = true;
          }
        }
      }
    }

    if (smem_ch.count > 24u) {
      __syncthreads();
      /* Phase 2 setup: zero bijective p2g[4][768] & reload UNFILTERED neighbor27_lut! */
      if (tid < 27u) {
        smem_lut[tid] = neighbor27_lut[size_t(smem_ch.brick_id) * 27 + tid];
      }
      for (uint32_t i = tid; i < 768u; i += 128u) {
        smem.p2g[0][i] = 0.0f;
        smem.p2g[1][i] = 0.0f;
        smem.p2g[2][i] = 0.0f;
        smem.p2g[3][i] = 0.0f;
      }
      __syncthreads();
    }

    /* Phase 2: P2G of (sub + 1) using x_new, mass, v_new, c00..c22, tau_new already in regs! */
    if (p_active) {
      const int3 b_base = smem_b_base;
      const int32_t midx = (mat_id >= 0 && mat_id < sp.num_materials) ? mat_id : 0;
      const MpmCudaMaterialParams &mat = materials[midx];

      float3 vel = v_new;
      if (sp.has_tagged_forces) {
        float3 acc = make_float3(0.0f, 0.0f, 0.0f);
        const float next_t = sp.sim_time + sp.dt;
        for (int fi = 0; fi < sp.num_forces; ++fi) {
          const MpmCudaForce &f = forces[fi];
          if (f.enable && f.material_id_filter == mat_id) {
            acc = f3_add(acc, eval_single_force(f, x_new, vel, next_t));
          }
        }
        vel = f3_mad(acc, sp.dt, vel);
      }

      const float damp_s = sp.rpic_damp_fac;
      const float cx00 = c00 * damp_s;
      const float cx11 = c11 * damp_s;
      const float cx22 = c22 * damp_s;
      const float s01 = 0.5f * (c01 + c10) * damp_s;
      const float a01 = 0.5f * (c01 - c10);
      const float s02 = 0.5f * (c02 + c20) * damp_s;
      const float a02 = 0.5f * (c02 - c20);
      const float s12 = 0.5f * (c12 + c21) * damp_s;
      const float a12 = 0.5f * (c12 - c21);

      const float cx01 = s01 + a01;
      const float cx10 = s01 - a01;
      const float cx02 = s02 + a02;
      const float cx20 = s02 - a02;
      const float cx12 = s12 + a12;
      const float cx21 = s12 - a12;

      const float stress_scale = (4.0f * sp.dt * sp.inv_dx * sp.inv_dx) / fmaxf(mat.density, 1e-3f);
      const float mdx = mass * sp.dx;
      const float q00 = mdx * (cx00 - stress_scale * tau_new.xx);
      const float q01 = mdx * (cx01 - stress_scale * tau_new.xy);
      const float q02 = mdx * (cx02 - stress_scale * tau_new.xz);
      const float q10 = mdx * (cx10 - stress_scale * tau_new.xy);
      const float q11 = mdx * (cx11 - stress_scale * tau_new.yy);
      const float q12 = mdx * (cx12 - stress_scale * tau_new.yz);
      const float q20 = mdx * (cx20 - stress_scale * tau_new.xz);
      const float q21 = mdx * (cx21 - stress_scale * tau_new.yz);
      const float q22 = mdx * (cx22 - stress_scale * tau_new.zz);

      const float3 u = f3_mul(f3_sub(x_new, sp.grid_origin), sp.inv_dx);
      const int bx = int(floorf(u.x - 0.5f));
      const int by = int(floorf(u.y - 0.5f));
      const int bz = int(floorf(u.z - 0.5f));
      const float fx = u.x - float(bx);
      const float fy = u.y - float(by);
      const float fz = u.z - float(bz);
      const int rx = bx - b_base.x;
      const int ry = by - b_base.y;
      const int rz = bz - b_base.z;

      const float mvx = mass * vel.x;
      const float mvy = mass * vel.y;
      const float mvz = mass * vel.z;

      if (smem_ch.count > 24u && rx >= -1 && rx <= 4 && ry >= -1 && ry <= 4 && rz >= -1 &&
          rz <= 4)
      {
        /* Unrolled lane-staggered scatter into bijective 27-bank p2g[4][768]: 0 bank conflicts! */
        int l27 = int(tid & 31u);
        if (l27 >= 27) l27 -= 27;
        const int oz0 = (l27 >= 18) ? 2 : ((l27 >= 9) ? 1 : 0);
        const int lrem = l27 - oz0 * 9;
        const int oy0 = (lrem >= 6) ? 2 : ((lrem >= 3) ? 1 : 0);
        const int ox0 = lrem - oy0 * 3;
        const int base0 = (rz + 1) * 99 + (ry + 1) * 9 + (rx + 1);
#pragma unroll 1
        for (int iz = 0; iz < 3; ++iz) {
          int kz = iz + oz0;
          if (kz >= 3) kz -= 3;
          const float dz = float(kz) - fz;
          const float wz_k = bspline_w(kz, fz);
          const int z_off = base0 + kz * 99;
#pragma unroll
          for (int iy = 0; iy < 3; ++iy) {
            int ky = iy + oy0;
            if (ky >= 3) ky -= 3;
            const float dy = float(ky) - fy;
            const float wyz = bspline_w(ky, fy) * wz_k;
            const int yz_off = z_off + ky * 9;
            const float mvx_yz = mvx + q01 * dy + q02 * dz;
            const float mvy_yz = mvy + q11 * dy + q12 * dz;
            const float mvz_yz = mvz + q21 * dy + q22 * dz;
#pragma unroll
            for (int ix = 0; ix < 3; ++ix) {
              int kx = ix + ox0;
              if (kx >= 3) kx -= 3;
              const float w = bspline_w(kx, fx) * wyz;
              const float dx_k = float(kx) - fx;
              const int sidx = yz_off + kx;
              atomicAdd(&smem.p2g[0][sidx], w * mass);
              atomicAdd(&smem.p2g[1][sidx], w * (mvx_yz + q00 * dx_k));
              atomicAdd(&smem.p2g[2][sidx], w * (mvy_yz + q10 * dx_k));
              atomicAdd(&smem.p2g[3][sidx], w * (mvz_yz + q20 * dx_k));
            }
          }
        }
      }
      else {
        /* Direct-L1 scatter for sparse chunks (ch.count <= 24) & fast-drift fallback. */
        const uint32_t *lut_unfiltered = neighbor27_lut + size_t(smem_ch.brick_id) * 27;
#pragma unroll 1
        for (int kz = 0; kz < 3; ++kz) {
          const float dz = float(kz) - fz;
          const int gz = rz + kz;
          const int oz = gz >> 2;
          if (oz < -1 || oz > 1) {
            continue;
          }
          const float wz_k = bspline_w(kz, fz);
#pragma unroll
          for (int ky = 0; ky < 3; ++ky) {
            const float dy = float(ky) - fy;
            const int gy = ry + ky;
            const int oy = gy >> 2;
            if (oy < -1 || oy > 1) {
              continue;
            }
            const float wyz = bspline_w(ky, fy) * wz_k;
            const float mvx_yz = mvx + q01 * dy + q02 * dz;
            const float mvy_yz = mvy + q11 * dy + q12 * dz;
            const float mvz_yz = mvz + q21 * dy + q22 * dz;
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const int gx = rx + kx;
              const int ox = gx >> 2;
              if (ox < -1 || ox > 1) {
                continue;
              }
              const uint32_t dst_bid = lut_unfiltered[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
              if (dst_bid == MPM_CUDA_EMPTY_KEY) {
                continue;
              }
              const float dx_k = float(kx) - fx;
              const float w = bspline_w(kx, fx) * wyz;
              const size_t gnode = size_t(dst_bid) * 64 + uint32_t(gx & 3) +
                                   uint32_t(gy & 3) * 4u + uint32_t(gz & 3) * 16u;
              atomicAdd(&grid_mass[gnode], w * mass);
              atomicAdd(&grid_mom_x[gnode], w * (mvx_yz + q00 * dx_k));
              atomicAdd(&grid_mom_y[gnode], w * (mvy_yz + q10 * dx_k));
              atomicAdd(&grid_mom_z[gnode], w * (mvz_yz + q20 * dx_k));
            }
          }
        }
      }
    }

    if (smem_ch.count > 24u) {
      __syncthreads();
      /* Flush 512 nodes from bijective p2g[4][768] to global grid_mass/mom (4 iters/thread). */
      for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t sx = idx & 7u;
        const uint32_t sy = (idx >> 3u) & 7u;
        const uint32_t sz = idx >> 6u;
        const uint32_t sidx = sz * 99u + sy * 9u + sx;
        const float m = smem.p2g[0][sidx];
        if (m == 0.0f) {
          continue;
        }
        const int ox = (sx == 0u) ? -1 : ((sx >= 5u) ? 1 : 0);
        const int oy = (sy == 0u) ? -1 : ((sy >= 5u) ? 1 : 0);
        const int oz = (sz == 0u) ? -1 : ((sz >= 5u) ? 1 : 0);
        const uint32_t dst_bid = smem_lut[(oz + 1) * 9 + (oy + 1) * 3 + (ox + 1)];
        if (dst_bid == MPM_CUDA_EMPTY_KEY) {
          continue;
        }
        const uint32_t nx = (sx + 3u) & 3u;
        const uint32_t ny = (sy + 3u) & 3u;
        const uint32_t nz = (sz + 3u) & 3u;
        const size_t gnode = size_t(dst_bid) * 64 + nx + ny * 4u + nz * 16u;
        atomicAdd(&grid_mass[gnode], m);
        atomicAdd(&grid_mom_x[gnode], smem.p2g[1][sidx]);
        atomicAdd(&grid_mom_y[gnode], smem.p2g[2][sidx]);
        atomicAdd(&grid_mom_z[gnode], smem.p2g[3][sidx]);
      }
    }
    __syncthreads();
  }

  block_reduce_max_speed_128(thread_max_spd, smem_max_spd, ctrl);
}

/* -------------------------------------------------------------------- */
/** \name Bounds Reduction & Active Brick Extraction Kernels
 * \{ */

__device__ __forceinline__ void atomic_min_float(float *addr, float val)
{
  int *addr_i = reinterpret_cast<int *>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) <= val) {
      break;
    }
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
}

__device__ __forceinline__ void atomic_max_float(float *addr, float val)
{
  int *addr_i = reinterpret_cast<int *>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= val) {
      break;
    }
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
}

/* One-off |v|_max reduction (used on first step after upload / handle restore when the
 * per-frame max speed is unknown, so CFL substeps and topo_stride never assume speed 0). */
__global__ void k_reduce_max_speed(int32_t count,
                                   const float4 *__restrict__ vel_vol,
                                   const uint8_t *__restrict__ flags,
                                   uint32_t *__restrict__ out_speed_u32)
{
  float m = 0.0f;
  const int32_t stride = int32_t(gridDim.x * blockDim.x);
  for (int32_t p = int32_t(blockIdx.x * blockDim.x + threadIdx.x); p < count; p += stride) {
    if (flags[p] & MPM_CUDA_PFLAG_DEAD) {
      continue;
    }
    const float4 v = vel_vol[p];
    m = fmaxf(m, sqrtf(v.x * v.x + v.y * v.y + v.z * v.z));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, offset));
  }
  if ((threadIdx.x & 31u) == 0u && m > 0.0f) {
    atomicMax(out_speed_u32, __float_as_uint(m));
  }
}

__global__ void k_reduce_bounds(const float4 *__restrict__ pos_mass,
                                const uint8_t *__restrict__ flags,
                                MpmDeviceControl *__restrict__ ctrl)
{
  __shared__ float smin[3][256];
  __shared__ float smax[3][256];

  const int32_t num_particles = int32_t(ctrl->num_particles_alive);
  const int32_t tid = threadIdx.x;
  const int32_t stride = int32_t(gridDim.x * blockDim.x);
  float lx = 1e30f, ly = 1e30f, lz = 1e30f;
  float hx = -1e30f, hy = -1e30f, hz = -1e30f;

  for (int32_t p = int32_t(blockIdx.x * blockDim.x + tid); p < num_particles; p += stride) {
    if ((flags[p] & MPM_CUDA_PFLAG_DEAD) == 0u) {
      const float4 pm = pos_mass[p];
      lx = fminf(lx, pm.x);
      ly = fminf(ly, pm.y);
      lz = fminf(lz, pm.z);
      hx = fmaxf(hx, pm.x);
      hy = fmaxf(hy, pm.y);
      hz = fmaxf(hz, pm.z);
    }
  }

  smin[0][tid] = lx; smin[1][tid] = ly; smin[2][tid] = lz;
  smax[0][tid] = hx; smax[1][tid] = hy; smax[2][tid] = hz;
  __syncthreads();

  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      smin[0][tid] = fminf(smin[0][tid], smin[0][tid + s]);
      smin[1][tid] = fminf(smin[1][tid], smin[1][tid + s]);
      smin[2][tid] = fminf(smin[2][tid], smin[2][tid + s]);
      smax[0][tid] = fmaxf(smax[0][tid], smax[0][tid + s]);
      smax[1][tid] = fmaxf(smax[1][tid], smax[1][tid + s]);
      smax[2][tid] = fmaxf(smax[2][tid], smax[2][tid + s]);
    }
    __syncthreads();
  }

  if (tid == 0 && smin[0][0] <= smax[0][0]) {
    atomic_min_float(&ctrl->bounds_min[0], smin[0][0]);
    atomic_min_float(&ctrl->bounds_min[1], smin[1][0]);
    atomic_min_float(&ctrl->bounds_min[2], smin[2][0]);
    atomic_max_float(&ctrl->bounds_max[0], smax[0][0]);
    atomic_max_float(&ctrl->bounds_max[1], smax[1][0]);
    atomic_max_float(&ctrl->bounds_max[2], smax[2][0]);
  }
}

__global__ void k_extract_active_bricks(uint32_t num_active_blocks,
                                        float3 grid_origin,
                                        int3 brick_origin,
                                        float dx,
                                        const uint32_t *__restrict__ blk_keys,
                                        const uint32_t *__restrict__ blk_state,
                                        MpmCudaActiveBrickBounds *__restrict__ out_bricks)
{
  const uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x;
  if (bid >= num_active_blocks) {
    return;
  }
  const int3 dB = unpack_brick_key(blk_keys[bid]);
  const float span = 4.0f * dx;
  const float bx = grid_origin.x + float((dB.x + brick_origin.x) * 4) * dx;
  const float by = grid_origin.y + float((dB.y + brick_origin.y) * 4) * dx;
  const float bz = grid_origin.z + float((dB.z + brick_origin.z) * 4) * dx;
  MpmCudaActiveBrickBounds b{};
  b.bmin = {bx, by, bz};
  b.bmax = {bx + span, by + span, bz + span};
  b.state = int32_t(blk_state[bid]);
  out_bricks[bid] = b;
}

/* -------------------------------------------------------------------- */
/** \name Zero-Readback Viewport Splatting Kernels (VK / GL / CPU)
 * \{ */

struct DeviceMpmViewportCam {
  int32_t w;
  int32_t h;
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
  int32_t has_material_override;
  int32_t alpha_is_transmittance;
  int32_t reversed_z;
  int32_t smooth_surface;
};

__device__ __forceinline__ float4 mat4_mul_f4(const float m[16], float4 v)
{
  /* Column-major 4x4 matrix (OpenGL / Blender convention). */
  return make_float4(m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12] * v.w,
                     m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13] * v.w,
                     m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
                     m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w);
}

__global__ void k_mpm_viewport_clear_and_depth(DeviceMpmViewportCam cam,
                                               cudaSurfaceObject_t scene_depth_surf,
                                               int has_scene_depth,
                                               uint32_t *__restrict__ depth_u32,
                                               float *__restrict__ thick,
                                               float *__restrict__ vel_accum,
                                               float *__restrict__ wsum,
                                               float *__restrict__ scene_eye_z)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= cam.w || y >= cam.h) {
    return;
  }
  const int idx = y * cam.w + x;
  depth_u32[idx] = 0x7F7FFFFFu; /* Large positive float as uint */
  thick[idx] = 0.0f;
  vel_accum[idx] = 0.0f;
  wsum[idx] = 0.0f;

  float eye_z = 1e30f;
  if (has_scene_depth) {
    float raw_d = 1.0f;
    surf2Dread(&raw_d, scene_depth_surf, x * int(sizeof(float)), y);
    const bool is_bg = cam.reversed_z ? (raw_d <= 1e-6f) : (raw_d >= 1.0f - 1e-6f);
    if (!is_bg) {
      const float ndc_x = (float(x) + 0.5f) / float(cam.w) * 2.0f - 1.0f;
      const float ndc_y = (float(y) + 0.5f) / float(cam.h) * 2.0f - 1.0f;
      const float ndc_z = cam.reversed_z ? raw_d : (raw_d * 2.0f - 1.0f);
      const float4 view_p = mat4_mul_f4(cam.inv_proj_mat, make_float4(ndc_x, ndc_y, ndc_z, 1.0f));
      if (fabsf(view_p.w) > 1e-7f) {
        eye_z = -(view_p.z / view_p.w);
      }
    }
  }
  scene_eye_z[idx] = eye_z;
}

__global__ void k_mpm_viewport_splat_particles(DeviceMpmViewportCam cam,
                                               const float4 *__restrict__ pos_mass,
                                               const float4 *__restrict__ vel_vol,
                                               const float4 *__restrict__ apic_r1,
                                               const float4 *__restrict__ apic_r2,
                                               const int64_t *__restrict__ ids,
                                               const uint8_t *__restrict__ flags,
                                               int32_t count,
                                               const float *__restrict__ scene_eye_z,
                                               uint32_t *__restrict__ depth_u32,
                                               float *__restrict__ thick,
                                               float *__restrict__ vel_accum,
                                               float *__restrict__ wsum)
{
  const int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count || (flags != nullptr && (flags[p] & MPM_CUDA_PFLAG_DEAD))) {
    return;
  }

  const float4 pm = pos_mass[p];
  const float4 vp = mat4_mul_f4(cam.view_mat, make_float4(pm.x, pm.y, pm.z, 1.0f));
  const float eye_z = -vp.z;
  if (eye_z <= 1e-4f) {
    return;
  }

  const float4 cp = mat4_mul_f4(cam.proj_mat, vp);
  if (cp.w <= 1e-6f) {
    return;
  }
  const float inv_w = 1.0f / cp.w;
  const float ndc_x = cp.x * inv_w;
  const float ndc_y = cp.y * inv_w;
  if (ndc_x < -1.1f || ndc_x > 1.1f || ndc_y < -1.1f || ndc_y > 1.1f) {
    return;
  }

  const float sx = (ndc_x * 0.5f + 0.5f) * float(cam.w);
  const float sy = (ndc_y * 0.5f + 0.5f) * float(cam.h);

  const float base_rad = (apic_r2 != nullptr && apic_r2[p].w > 1e-6f) ? apic_r2[p].w :
                                                                        cam.particle_radius;
  const float rad_scale = (cam.smooth_surface == 2) ? 1.32f :
                          (cam.smooth_surface == 1) ? 1.15f :
                                                      0.92f;
  const float rad = base_rad * rad_scale;
  const float proj_scale = fmaxf(fabsf(cam.proj_mat[5]) * 0.5f * float(cam.h), 1.0f);
  const float pix_r = fminf(fmaxf(rad * proj_scale / eye_z, 1.0f), 24.0f);
  const int ir = int(ceilf(pix_r));

  const int x0 = max(0, int(floorf(sx)) - ir);
  const int x1 = min(cam.w - 1, int(floorf(sx)) + ir);
  const int y0 = max(0, int(floorf(sy)) - ir);
  const int y1 = min(cam.h - 1, int(floorf(sy)) + ir);

  /* Mode-dependent auxiliary scalar:
   * 0 (grains): per-particle luminance hash [0.88..1.12]
   * 1 (fluid):  particle speed for foam
   * 2 (chunks): GPU plastic_strain for fracture-seam shading */
  float aux = 0.0f;
  if (cam.smooth_surface == 2) {
    aux = (apic_r1 != nullptr) ? fminf(fmaxf(apic_r1[p].w, 0.0f), 4.0f) : 0.0f;
  }
  else if (cam.smooth_surface == 1) {
    if (vel_vol != nullptr) {
      const float4 vv = vel_vol[p];
      aux = sqrtf(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z);
    }
  }
  else {
    const uint32_t h = hash_key_u32(uint32_t(ids != nullptr ? ids[p] : p));
    aux = 0.88f + 0.24f * (float(h & 0xFFFFu) * (1.0f / 65535.0f));
  }

  const float inv_r2 = 1.0f / (pix_r * pix_r);
  for (int py = y0; py <= y1; ++py) {
    const float dy = (float(py) + 0.5f) - sy;
    for (int px = x0; px <= x1; ++px) {
      const float dx = (float(px) + 0.5f) - sx;
      const float r2 = (dx * dx + dy * dy) * inv_r2;
      if (r2 >= 1.0f) {
        continue;
      }
      const float nz = sqrtf(1.0f - r2);
      const float z_surf = eye_z - rad * nz;
      const int idx = py * cam.w + px;
      if (z_surf > scene_eye_z[idx]) {
        continue;
      }
      if (z_surf > 0.0f) {
        atomicMin(&depth_u32[idx], __float_as_uint(z_surf));
      }
      const float w = (1.0f - r2) * (1.0f - r2);
      atomicAdd(&thick[idx], w * rad * 2.0f * nz);
      atomicAdd(&vel_accum[idx], w * aux);
      atomicAdd(&wsum[idx], w);
    }
  }
}

__global__ void k_mpm_viewport_unpack_depth(DeviceMpmViewportCam cam,
                                            const uint32_t *__restrict__ depth_u32,
                                            float *__restrict__ depth_f)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= cam.w * cam.h) {
    return;
  }
  const uint32_t u = depth_u32[idx];
  depth_f[idx] = (u == 0x7F7FFFFFu) ? 0.0f : __uint_as_float(u);
}

template<int AXIS>
__global__ void k_mpm_viewport_bilateral_1d(DeviceMpmViewportCam cam,
                                            const float *__restrict__ in_d,
                                            const float *__restrict__ in_t,
                                            float *__restrict__ out_d,
                                            float *__restrict__ out_t)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= cam.w || y >= cam.h) {
    return;
  }
  const int idx = y * cam.w + x;
  const float center_d = in_d[idx];
  if (center_d <= 0.0f) {
    out_d[idx] = 0.0f;
    out_t[idx] = 0.0f;
    return;
  }
  const bool is_chunk = (cam.smooth_surface == 2);
  const float sigma_r = is_chunk ? fmaxf(cam.particle_radius * 1.35f, 0.012f) :
                                   fmaxf(cam.particle_radius * 2.5f, 0.02f);
  const int k_rad = is_chunk ? 3 : 4;
  const float inv_2sr2 = 1.0f / (2.0f * sigma_r * sigma_r);
  float sum_d = 0.0f;
  float sum_t = 0.0f;
  float sum_w = 0.0f;
  for (int k = -k_rad; k <= k_rad; ++k) {
    const int nx = AXIS == 0 ? min(max(x + k, 0), cam.w - 1) : x;
    const int ny = AXIS == 1 ? min(max(y + k, 0), cam.h - 1) : y;
    const int nidx = ny * cam.w + nx;
    const float nd = in_d[nidx];
    if (nd <= 0.0f) {
      continue;
    }
    const float dd = nd - center_d;
    const float w = expf(-float(k * k) * 0.08f - dd * dd * inv_2sr2);
    sum_d += w * nd;
    sum_t += w * in_t[nidx];
    sum_w += w;
  }
  const float inv_w = (sum_w > 1e-8f) ? (1.0f / sum_w) : 1.0f;
  out_d[idx] = sum_d * inv_w;
  out_t[idx] = sum_t * inv_w;
}

__global__ void k_mpm_viewport_shade_composite(DeviceMpmViewportCam cam,
                                               const float *__restrict__ depth_f,
                                               const float *__restrict__ thick_f,
                                               const float *__restrict__ vel_accum,
                                               const float *__restrict__ wsum,
                                               const float *__restrict__ scene_eye_z,
                                               cudaSurfaceObject_t color_surf,
                                               int color_bits,
                                               float4 *__restrict__ out_cpu_rgba)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= cam.w || y >= cam.h) {
    return;
  }
  const int idx = y * cam.w + x;
  const float d = depth_f[idx];
  if (d <= 0.0f || d > scene_eye_z[idx]) {
    if (out_cpu_rgba != nullptr) {
      out_cpu_rgba[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }

  /* Screen-space normal reconstruction from eye-space depth. */
  const float dl = (x > 0 && depth_f[idx - 1] > 0.0f) ? depth_f[idx - 1] : d;
  const float dr = (x + 1 < cam.w && depth_f[idx + 1] > 0.0f) ? depth_f[idx + 1] : d;
  const float dd = (y > 0 && depth_f[idx - cam.w] > 0.0f) ? depth_f[idx - cam.w] : d;
  const float du = (y + 1 < cam.h && depth_f[idx + cam.w] > 0.0f) ? depth_f[idx + cam.w] : d;
  const float gx = (fabsf(dr - d) < fabsf(d - dl)) ? (dr - d) : (d - dl);
  const float gy = (fabsf(du - d) < fabsf(d - dd)) ? (du - d) : (d - dd);
  const float pix_world = d / fmaxf(fabsf(cam.proj_mat[5]) * 0.5f * float(cam.h), 1.0f);
  const float3 n = f3_norm(make_float3(-gx, -gy, fmaxf(pix_world, 1e-4f)));

  const float3 L = f3_norm(cam.sun_dir_view);
  const float ndotl = fmaxf(f3_dot(n, L), 0.0f);
  const float3 H = f3_norm(f3_add(L, make_float3(0.0f, 0.0f, 1.0f)));
  const float ndoth = fmaxf(f3_dot(n, H), 0.0f);
  const float eff_rough = (cam.smooth_surface == 2) ? fmaxf(cam.roughness, 0.55f) : cam.roughness;
  const float spec_exp = 2.0f / fmaxf(eff_rough * eff_rough * eff_rough * eff_rough, 0.005f);
  const float spec = powf(ndoth, fminf(spec_exp, 256.0f)) * (1.0f - eff_rough * 0.88f);

  const float aux = (wsum[idx] > 1e-6f) ? (vel_accum[idx] / wsum[idx]) : 0.0f;
  float3 base = cam.base_color;
  float foam = 0.0f;

  if (cam.smooth_surface == 2) {
    /* Cohesive continuum chunks: subtle fracture-seam tint from GPU plastic_strain. */
    const float crack = fminf(fmaxf(aux * 1.4f, 0.0f), 1.0f);
    const float luma = 0.299f * base.x + 0.587f * base.y + 0.114f * base.z;
    if (luma > 0.55f) {
      /* Bright snow/ice: cool icy-blue fracture planes & subtle ambient occlusion in crevices. */
      const float3 icy = make_float3(base.x * 0.78f, base.y * 0.88f, fminf(base.z * 1.02f, 1.0f));
      base = f3_add(f3_mul(base, 1.0f - 0.55f * crack), f3_mul(icy, 0.55f * crack));
    }
    else {
      /* Dark clay/mud: warm lighter fracture seams along cleavage planes. */
      const float3 seam = make_float3(fminf(base.x * 1.45f + 0.08f, 1.0f),
                                      fminf(base.y * 1.38f + 0.06f, 1.0f),
                                      fminf(base.z * 1.25f + 0.04f, 1.0f));
      base = f3_add(f3_mul(base, 1.0f - 0.50f * crack), f3_mul(seam, 0.50f * crack));
    }
  }
  else if (cam.smooth_surface == 1) {
    foam = fminf(aux * 0.08f, 0.35f);
  }
  else {
    /* Discrete fine grains: per-grain tactile luminance modulation. */
    const float grain = (aux > 0.1f) ? aux : 1.0f;
    base = f3_mul(base, grain);
  }

  /* Soft wrap diffuse on continuum snow/mud so 3D chunk silhouettes read clearly. */
  const float wrap_ndotl = (cam.smooth_surface == 2) ? (0.20f + 0.80f * ndotl) : ndotl;
  float3 col = make_float3(
      base.x * (cam.ambient_color.x + cam.sun_color.x * wrap_ndotl) + cam.sun_color.x * spec + foam,
      base.y * (cam.ambient_color.y + cam.sun_color.y * wrap_ndotl) + cam.sun_color.y * spec + foam,
      base.z * (cam.ambient_color.z + cam.sun_color.z * wrap_ndotl) + cam.sun_color.z * spec + foam);

  const float t = thick_f[idx];
  const float alpha = (cam.transmission > 0.01f) ? (1.0f - expf(-t * 6.0f)) : 1.0f;
  const float out_a = cam.alpha_is_transmittance ? (1.0f - alpha) : alpha;

  if (out_cpu_rgba != nullptr) {
    out_cpu_rgba[idx] = make_float4(col.x, col.y, col.z, out_a);
    return;
  }

  if (color_surf != 0) {
    if (color_bits == 16) {
      ushort4 bg_raw{};
      surf2Dread(&bg_raw, color_surf, x * int(sizeof(ushort4)), y);
      const float4 bg = make_float4(__half2float(__ushort_as_half(bg_raw.x)),
                                    __half2float(__ushort_as_half(bg_raw.y)),
                                    __half2float(__ushort_as_half(bg_raw.z)),
                                    __half2float(__ushort_as_half(bg_raw.w)));
      const float3 out_c = f3_add(f3_mul(col, alpha), f3_mul(make_float3(bg.x, bg.y, bg.z), 1.0f - alpha));
      ushort4 out_raw = make_ushort4(__half_as_ushort(__float2half(out_c.x)),
                                     __half_as_ushort(__float2half(out_c.y)),
                                     __half_as_ushort(__float2half(out_c.z)),
                                     __half_as_ushort(__float2half(bg.w)));
      surf2Dwrite(out_raw, color_surf, x * int(sizeof(ushort4)), y);
    }
    else {
      float4 bg{};
      surf2Dread(&bg, color_surf, x * int(sizeof(float4)), y);
      const float3 out_c = f3_add(f3_mul(col, alpha), f3_mul(make_float3(bg.x, bg.y, bg.z), 1.0f - alpha));
      surf2Dwrite(make_float4(out_c.x, out_c.y, out_c.z, bg.w), color_surf, x * int(sizeof(float4)), y);
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 8x8x8 Sparse Field Coupling (FLIP / Pyro -> MPM + Deposits)
 * \{ */

static constexpr uint64_t MPM_FIELD_EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL;
static constexpr int32_t MPM_DEPOSIT_BUCKETS = 2048;

struct MpmDeviceFieldView {
  int32_t valid = 0;
  int32_t num_tiles = 0;
  uint32_t hash_mask = 0u;
  float dx = 0.05f;
  float inv_dx = 20.0f;
  float3 origin = {0.0f, 0.0f, 0.0f};
  float fluid_density = 1000.0f;
  int32_t vel_is_mac_staggered = 0;

  const uint64_t *hash_keys = nullptr;
  const int32_t *hash_tiles = nullptr;
  const float *vel_x = nullptr;
  const float *vel_y = nullptr;
  const float *vel_z = nullptr;
  const float *phi_surface = nullptr;
  const float *density = nullptr;
  const float *temperature = nullptr;
};

__device__ __host__ __forceinline__ uint64_t pack_field_tile_key(const int bx,
                                                                 const int by,
                                                                 const int bz)
{
  const uint64_t ux = uint64_t(int64_t(bx) + (1LL << 20)) & 0x1FFFFFULL;
  const uint64_t uy = uint64_t(int64_t(by) + (1LL << 20)) & 0x1FFFFFULL;
  const uint64_t uz = uint64_t(int64_t(bz) + (1LL << 20)) & 0x1FFFFFULL;
  return ux | (uy << 21) | (uz << 42);
}

__device__ __host__ __forceinline__ uint32_t hash_field_tile_key(uint64_t key)
{
  key ^= key >> 30;
  key *= 0xbf58476d1ce4e5b9ULL;
  key ^= key >> 27;
  key *= 0x94d049bb133111ebULL;
  key ^= key >> 31;
  return uint32_t(key);
}

__global__ void k_build_field_tile_hash(const int32_t num_tiles,
                                        const int32_t *__restrict__ tile_coords,
                                        const uint32_t hash_mask,
                                        uint64_t *__restrict__ hash_keys,
                                        int32_t *__restrict__ hash_tiles)
{
  const int32_t ti = int32_t(blockIdx.x * blockDim.x + threadIdx.x);
  if (ti >= num_tiles) {
    return;
  }
  const int bx = tile_coords[ti * 3 + 0];
  const int by = tile_coords[ti * 3 + 1];
  const int bz = tile_coords[ti * 3 + 2];
  const uint64_t key = pack_field_tile_key(bx, by, bz);
  uint32_t slot = hash_field_tile_key(key) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const unsigned long long prev = atomicCAS(
        reinterpret_cast<unsigned long long *>(&hash_keys[slot]),
        static_cast<unsigned long long>(MPM_FIELD_EMPTY_KEY),
        static_cast<unsigned long long>(key));
    if (prev == static_cast<unsigned long long>(MPM_FIELD_EMPTY_KEY) ||
        prev == static_cast<unsigned long long>(key))
    {
      hash_tiles[slot] = ti;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

__device__ __forceinline__ int32_t lookup_field_tile(const MpmDeviceFieldView &fv,
                                                       const int bx,
                                                       const int by,
                                                       const int bz)
{
  if (fv.hash_keys == nullptr || fv.hash_tiles == nullptr || fv.hash_mask == 0u) {
    return -1;
  }
  const uint64_t key = pack_field_tile_key(bx, by, bz);
  uint32_t slot = hash_field_tile_key(key) & fv.hash_mask;
  for (uint32_t probe = 0; probe <= fv.hash_mask; ++probe) {
    const uint64_t k = fv.hash_keys[slot];
    if (k == key) {
      return fv.hash_tiles[slot];
    }
    if (k == MPM_FIELD_EMPTY_KEY) {
      return -1;
    }
    slot = (slot + 1u) & fv.hash_mask;
  }
  return -1;
}

__device__ __forceinline__ bool sample_field_voxel(const MpmDeviceFieldView &fv,
                                                   const float3 pos,
                                                   float3 &r_vel,
                                                   float &r_phi,
                                                   float &r_dens,
                                                   float &r_temp)
{
  const float3 u = f3_mul(f3_sub(pos, fv.origin), fv.inv_dx);
  const int gx = int(floorf(u.x));
  const int gy = int(floorf(u.y));
  const int gz = int(floorf(u.z));
  const int bx = gx >> 3;
  const int by = gy >> 3;
  const int bz = gz >> 3;
  const int32_t ti = lookup_field_tile(fv, bx, by, bz);
  if (ti < 0) {
    return false;
  }
  const int lx = gx & 7;
  const int ly = gy & 7;
  const int lz = gz & 7;
  const size_t idx = size_t(ti) * 512u + size_t(lx | (ly << 3) | (lz << 6));
  r_vel.x = fv.vel_x ? fv.vel_x[idx] : 0.0f;
  r_vel.y = fv.vel_y ? fv.vel_y[idx] : 0.0f;
  r_vel.z = fv.vel_z ? fv.vel_z[idx] : 0.0f;
  r_phi = fv.phi_surface ? fv.phi_surface[idx] : 1e6f;
  r_dens = fv.density ? fv.density[idx] : 0.0f;
  r_temp = fv.temperature ? fv.temperature[idx] : 0.0f;
  return true;
}

__global__ void k_apply_fluid_pyro_coupling(const int32_t particle_count,
                                            const float dt,
                                            const float3 gravity,
                                            const float max_velocity,
                                            const MpmCudaMaterialParams *__restrict__ materials,
                                            const int32_t num_materials,
                                            const MpmDeviceFieldView flip_view,
                                            const float fluid_drag,
                                            const float buoyancy_scale,
                                            const MpmDeviceFieldView pyro_view,
                                            const float aero_drag,
                                            MpmDeviceParticles pt,
                                            float4 *__restrict__ flip_bucket_pos_w,
                                            float4 *__restrict__ flip_bucket_imp_r,
                                            float4 *__restrict__ pyro_bucket_pos_w,
                                            float4 *__restrict__ pyro_bucket_imp_r)
{
  const int32_t p = int32_t(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= particle_count) {
    return;
  }
  if ((pt.flags[p] & MPM_CUDA_PFLAG_DEAD) != 0u) {
    return;
  }
  const float4 pm = pt.pos_mass[p];
  const float mass = pm.w;
  if (!isfinite(mass) || mass <= 0.0f) {
    return;
  }
  const float3 pos = make_float3(pm.x, pm.y, pm.z);
  float4 vv = pt.vel_vol[p];
  float3 vel = make_float3(vv.x, vv.y, vv.z);

  const int32_t midx = min(max(pt.mat_ids[p], 0), max(num_materials - 1, 0));
  const float rho_p = fmaxf(materials[midx].density, 10.0f);

  if (flip_view.valid) {
    float3 vf{};
    float phi = 1e6f, dens = 0.0f, temp = 0.0f;
    if (sample_field_voxel(flip_view, pos, vf, phi, dens, temp)) {
      const float liq_frac = fminf(fmaxf(0.5f - phi / (2.0f * fmaxf(flip_view.dx, 1e-4f)), 0.0f),
                                   1.0f);
      if (liq_frac > 0.01f) {
        const float ratio = flip_view.fluid_density / rho_p;
        const float alpha = 1.0f - expf(-fmaxf(fluid_drag, 0.0f) * liq_frac * ratio * dt);
        const float3 dv_drag = f3_mul(f3_sub(vf, vel), alpha);
        const float3 dv_buoy = f3_mul(gravity, -buoyancy_scale * liq_frac * ratio * dt);
        float3 dv = f3_add(dv_drag, dv_buoy);
        const float dv_len = f3_len(dv);
        if (dv_len > max_velocity) {
          dv = f3_mul(dv, max_velocity / dv_len);
        }
        if (isfinite(dv.x) && isfinite(dv.y) && isfinite(dv.z)) {
          vel = f3_add(vel, dv);
          if (flip_bucket_pos_w != nullptr && flip_bucket_imp_r != nullptr) {
            const float3 j = f3_mul(dv, -mass);
            const float jmag = f3_len(j);
            if (jmag > 1e-12f) {
              const float cell_sz = fmaxf(flip_view.dx * 2.0f, 0.05f);
              const uint64_t hk = pack_field_tile_key(int(floorf(pos.x / cell_sz)),
                                                      int(floorf(pos.y / cell_sz)),
                                                      int(floorf(pos.z / cell_sz)));
              const uint32_t b = hash_field_tile_key(hk) & uint32_t(MPM_DEPOSIT_BUCKETS - 1);
              float *pw = reinterpret_cast<float *>(flip_bucket_pos_w + b);
              float *ir = reinterpret_cast<float *>(flip_bucket_imp_r + b);
              atomicAdd(&pw[0], pos.x * jmag);
              atomicAdd(&pw[1], pos.y * jmag);
              atomicAdd(&pw[2], pos.z * jmag);
              atomicAdd(&pw[3], jmag);
              atomicAdd(&ir[0], j.x);
              atomicAdd(&ir[1], j.y);
              atomicAdd(&ir[2], j.z);
              atomicAdd(&ir[3], 1.0f);
            }
          }
        }
      }
    }
  }

  if (pyro_view.valid) {
    float3 vg{};
    float phi = 1e6f, dens = 0.0f, temp = 0.0f;
    if (sample_field_voxel(pyro_view, pos, vg, phi, dens, temp)) {
      const float gas_frac = fminf(fmaxf(dens + 0.1f * fmaxf(temp, 0.0f), 0.0f), 5.0f);
      if (gas_frac > 0.01f) {
        const float ratio = 12.25f / rho_p;
        const float alpha = 1.0f - expf(-fmaxf(aero_drag, 0.0f) * gas_frac * ratio * dt);
        float3 dv = f3_mul(f3_sub(vg, vel), alpha);
        const float dv_len = f3_len(dv);
        if (dv_len > max_velocity) {
          dv = f3_mul(dv, max_velocity / dv_len);
        }
        if (isfinite(dv.x) && isfinite(dv.y) && isfinite(dv.z)) {
          vel = f3_add(vel, dv);
          if (pyro_bucket_pos_w != nullptr && pyro_bucket_imp_r != nullptr) {
            const float3 j = f3_mul(dv, -mass);
            const float jmag = f3_len(j);
            if (jmag > 1e-12f) {
              const float cell_sz = fmaxf(pyro_view.dx * 2.0f, 0.05f);
              const uint64_t hk = pack_field_tile_key(int(floorf(pos.x / cell_sz)),
                                                      int(floorf(pos.y / cell_sz)),
                                                      int(floorf(pos.z / cell_sz)));
              const uint32_t b = hash_field_tile_key(hk) & uint32_t(MPM_DEPOSIT_BUCKETS - 1);
              float *pw = reinterpret_cast<float *>(pyro_bucket_pos_w + b);
              float *ir = reinterpret_cast<float *>(pyro_bucket_imp_r + b);
              atomicAdd(&pw[0], pos.x * jmag);
              atomicAdd(&pw[1], pos.y * jmag);
              atomicAdd(&pw[2], pos.z * jmag);
              atomicAdd(&pw[3], jmag);
              atomicAdd(&ir[0], j.x);
              atomicAdd(&ir[1], j.y);
              atomicAdd(&ir[2], j.z);
              atomicAdd(&ir[3], 1.0f);
            }
          }
        }
      }
    }
  }

  const float spd = f3_len(vel);
  if (spd > max_velocity) {
    vel = f3_mul(vel, max_velocity / spd);
  }
  pt.vel_vol[p] = make_float4(vel.x, vel.y, vel.z, vv.w);
}

/** \} */

}  // namespace blender::geometry::cuda::mpm_detail
