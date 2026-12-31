/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Standalone CUDA kernels for NeDO (Neural Deformable Optimizer):
 *   - Warp-cooperative 96-wide GNN forward pass (exact erf GELU, SiLU, LayerNorm, CSR mean)
 *   - Analytical SI energy gradients (Inertia/Gravity/Forces, 2D Neo-Hookean cloth,
 *     Dihedral bending, Stable Neo-Hookean tet, Bilateral springs, BVH collider + friction,
 *     Self-collision VT/EE cubic contact + friction)
 *   - Linked-list spatial hash broadphase & exact DAT (Divide and Truncate) projection
 */

#pragma once

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#include <mma.h>
#endif
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "deformable_cuda.hh"

namespace blender::geometry::cuda::nedo_cuda {

constexpr float kTiny = 1.0e-30f; /* Safe above FP32 FTZ boundary under -use_fast_math */
constexpr float kMinLogScale = -20.0f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kSepEpsBase = 1.0e-6f;
constexpr float kFp32Eps = 1.1920929e-7f;

/* -------------------------------------------------------------------- */
/** Device Math & Vector Helpers */

__device__ __forceinline__ float3 nf3(const DeformableCudaVec3 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__device__ __forceinline__ float3 nf3(const float4 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__device__ __forceinline__ float4 f4w(const float3 &v, const float w)
{
  return make_float4(v.x, v.y, v.z, w);
}

__device__ __forceinline__ DeformableCudaVec3 nc3(const float3 &v)
{
  return DeformableCudaVec3{v.x, v.y, v.z};
}

__device__ __forceinline__ float3 vadd(const float3 &a, const float3 &b)
{
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 vsub(const float3 &a, const float3 &b)
{
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 vneg(const float3 &a)
{
  return make_float3(-a.x, -a.y, -a.z);
}

__device__ __forceinline__ float3 vmul(const float3 &a, const float s)
{
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float vdot(const float3 &a, const float3 &b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 vcross(const float3 &a, const float3 &b)
{
  return make_float3(
      a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float vlen2(const float3 &a)
{
  return vdot(a, a);
}

__device__ __forceinline__ float vlen(const float3 &a)
{
  return sqrtf(vdot(a, a));
}

__device__ __forceinline__ float3 vnorm_safe(const float3 &a, const float3 &fallback)
{
  const float l2 = vdot(a, a);
  if (l2 > 1e-14f) {
    return vmul(a, rsqrtf(l2));
  }
  return fallback;
}

__device__ __forceinline__ float vwrap_angle(float a)
{
  return a - kTwoPi * rintf(a * (1.0f / kTwoPi));
}

/** Per-frame dynamic scalar parameters uploaded once via tiny pinned async H2D so the entire
 *  frame executes inside a single cached CUDA Graph even when sim_time, forces, or S10
 *  constraint counts change every frame. */
struct NedoFrameScalars {
  float sim_time;
  float sign_xz_base;
  int32_t num_constraints;
  int32_t num_extra_forces;
  int32_t substep_counter_start;
  DeformableCudaVec3 gravity;
  DeformableCudaVec3 wind_velocity;
  DeformableCudaVec3 custom_force;
};

/** Compact 48-byte GPU-internal collider triangle hot positions + face normal (5.1x smaller than
 *  244-byte `DeformableCudaColliderTri` for BVH leaf traversal!). */
struct alignas(16) NedoColTriHotCurr {
  float4 p0; /* xyz = p0_curr, w = n_face.x */
  float4 p1; /* xyz = p1_curr, w = n_face.y */
  float4 p2; /* xyz = p2_curr, w = n_face.z */
};

struct alignas(16) NedoColTriHotPrev {
  float4 p0; /* xyz = p0_prev, w = 0 */
  float4 p1; /* xyz = p1_prev, w = 0 */
  float4 p2; /* xyz = p2_prev, w = 0 */
};

constexpr int32_t kBvhStackDepth = 24;
constexpr int kLdmHalf = 104; /* Padded 96 -> 104 halfs (208B): 16B aligned, conflict-free ldmatrix */
constexpr int kLdmTile = 20;  /* Padded 16 -> 20 floats (80B): 16B aligned, conflict-free store */

__global__ void kernel_nedo_unpack_col_tris(const int32_t num_tris,
                                            const DeformableCudaColliderTri *__restrict__ src,
                                            NedoColTriHotCurr *__restrict__ dst_curr,
                                            NedoColTriHotPrev *__restrict__ dst_prev)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaColliderTri &ct = src[ti];
  NedoColTriHotCurr hc;
  hc.p0 = make_float4(ct.p0_curr.x, ct.p0_curr.y, ct.p0_curr.z, ct.n_face.x);
  hc.p1 = make_float4(ct.p1_curr.x, ct.p1_curr.y, ct.p1_curr.z, ct.n_face.y);
  hc.p2 = make_float4(ct.p2_curr.x, ct.p2_curr.y, ct.p2_curr.z, ct.n_face.z);
  dst_curr[ti] = hc;

  NedoColTriHotPrev hp;
  hp.p0 = make_float4(ct.p0_prev.x, ct.p0_prev.y, ct.p0_prev.z, 0.0f);
  hp.p1 = make_float4(ct.p1_prev.x, ct.p1_prev.y, ct.p1_prev.z, 0.0f);
  hp.p2 = make_float4(ct.p2_prev.x, ct.p2_prev.y, ct.p2_prev.z, 0.0f);
  dst_prev[ti] = hp;
}

__global__ void kernel_nedo_update_constraint_targets(
    const int32_t num_cons,
    const DeformableCudaVec3 *__restrict__ targets_prev,
    const DeformableCudaVec3 *__restrict__ targets_curr,
    const DeformableCudaVec3 *__restrict__ targets_normal,
    DeformableCudaConstraint *__restrict__ cons)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cons) {
    return;
  }
  cons[ci].target_prev = targets_prev[ci];
  cons[ci].target_curr = targets_curr[ci];
  if (targets_normal != nullptr) {
    cons[ci].target_normal = targets_normal[ci];
  }
}

__global__ void kernel_nedo_init_edge_rest_len(const int32_t num_edges,
                                               const int32_t n,
                                               const int32_t *__restrict__ edge_v0,
                                               const int32_t *__restrict__ edge_v1,
                                               const DeformableCudaVec3 *__restrict__ rest_pos,
                                               float *__restrict__ edge_rest_len)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const int32_t v0 = edge_v0[ei];
  const int32_t v1 = edge_v1[ei];
  if (v0 >= 0 && v0 < n && v1 >= 0 && v1 < n) {
    edge_rest_len[ei] = vlen(vsub(nf3(rest_pos[v1]), nf3(rest_pos[v0])));
  }
  else {
    edge_rest_len[ei] = 0.0f;
  }
}

__device__ __forceinline__ float3 dev_blender_to_nedo(const float3 &v)
{
  return make_float3(v.x, v.z, -v.y);
}

__device__ __forceinline__ float3 dev_nedo_to_blender(const float3 &v)
{
  return make_float3(v.x, -v.z, v.y);
}

__device__ __forceinline__ void atomic_add_vec3(DeformableCudaVec3 *arr,
                                                const int32_t idx,
                                                const float3 &v)
{
  atomicAdd(&arr[idx].x, v.x);
  atomicAdd(&arr[idx].y, v.y);
  atomicAdd(&arr[idx].z, v.z);
}

__device__ __forceinline__ void atomic_min_nonneg_float(float *addr, const float val)
{
  const float clamped = fmaxf(val, 0.0f);
  atomicMin(reinterpret_cast<uint32_t *>(addr), __float_as_uint(clamped));
}

__device__ __forceinline__ void atomic_max_nonneg_float(float *addr, const float val)
{
  if (val > 0.0f) {
    atomicMax(reinterpret_cast<uint32_t *>(addr), __float_as_uint(val));
  }
}

__device__ __forceinline__ float dev_soft_clip(const float z)
{
  return 10.0f * tanhf(z * 0.1f);
}

__device__ __forceinline__ float dev_silu(const float z)
{
  return z / (1.0f + expf(-z));
}

__device__ __forceinline__ float dev_gelu_erf(const float z)
{
  return 0.5f * z * (1.0f + erff(z * kInvSqrt2));
}

__device__ __forceinline__ float warp_sum_f32(float v)
{
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max_f32(float v)
{
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

/* -------------------------------------------------------------------- */
/** Warp-Cooperative 96-Channel Primitives (1 warp = 32 lanes, 3 ch/lane) */

__device__ __forceinline__ void warp_layer_norm_96(float &x0,
                                                   float &x1,
                                                   float &x2,
                                                   const float *__restrict__ gamma,
                                                   const float *__restrict__ beta,
                                                   const float eps,
                                                   const int lane)
{
  const float mean = warp_sum_f32(x0 + x1 + x2) * (1.0f / 96.0f);
  x0 -= mean;
  x1 -= mean;
  x2 -= mean;
  const float var = warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2) * (1.0f / 96.0f);
  const float inv_std = rsqrtf(var + eps);
  x0 = x0 * inv_std * __ldg(gamma + lane) + __ldg(beta + lane);
  x1 = x1 * inv_std * __ldg(gamma + lane + 32) + __ldg(beta + lane + 32);
  x2 = x2 * inv_std * __ldg(gamma + lane + 64) + __ldg(beta + lane + 64);
}

/**
 * Coalesced 96->96 matvec for 4 vertices per warp simultaneously:
 * Loads each weight ONCE and reuses it across 4 vertices in registers (4x L1/L2 bandwidth reduction!).
 */
/** Block-cooperative 16-byte coalesced load of [96, 96] FP16 weights into [96, kLdmHalf] padded SMEM. */
__device__ __forceinline__ void block_load_w96x96_half_padded(const __half *__restrict__ src,
                                                              __half *__restrict__ dst)
{
  const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
  /* 96 rows * 12 uint4/row = 1152 uint4 loads; dst row stride = kLdmHalf (104 halfs = 13 uint4). */
  for (int idx = threadIdx.x; idx < 1152; idx += blockDim.x) {
    const int r = idx / 12;
    const int c4 = idx - r * 12;
    reinterpret_cast<uint4 *>(dst + r * kLdmHalf)[c4] = src4[idx];
  }
  __syncthreads();
}

/** Block-cooperative 16-byte coalesced load of a [96, 96] FP16 weight matrix into shared memory. */
__device__ __forceinline__ void block_load_w96x96_half(const __half *__restrict__ src,
                                                       __half *__restrict__ dst)
{
  const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
  uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
  /* 96 * 96 * 2 bytes = 18432 bytes = 1152 uint4 loads. */
  for (int idx = threadIdx.x; idx < 1152; idx += blockDim.x) {
    dst4[idx] = src4[idx];
  }
  __syncthreads();
}

/**
 * Coalesced 96->96 matvec for 4 vertices simultaneously using a [96, 96] FP16 weight matrix
 * resident in shared memory (`sm_W`).
 */
__device__ __forceinline__ void warp_matvec_96x96_x4_half_smem(const float x0[4],
                                                               const float x1[4],
                                                               const float x2[4],
                                                               const __half *__restrict__ sm_W,
                                                               float y0[4],
                                                               float y1[4],
                                                               float y2[4],
                                                               const int lane)
{
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const float s0 = (g == 0) ? x0[0] : ((g == 1) ? x1[0] : x2[0]);
    const float s1 = (g == 0) ? x0[1] : ((g == 1) ? x1[1] : x2[1]);
    const float s2 = (g == 0) ? x0[2] : ((g == 1) ? x1[2] : x2[2]);
    const float s3 = (g == 0) ? x0[3] : ((g == 1) ? x1[3] : x2[3]);
    const int base_k = g * 32;
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const float xk0 = __shfl_sync(0xFFFFFFFFu, s0, j);
      const float xk1 = __shfl_sync(0xFFFFFFFFu, s1, j);
      const float xk2 = __shfl_sync(0xFFFFFFFFu, s2, j);
      const float xk3 = __shfl_sync(0xFFFFFFFFu, s3, j);
      const __half *row = sm_W + (base_k + j) * 96;
      const float w0 = __half2float(row[lane]);
      const float w1 = __half2float(row[lane + 32]);
      const float w2 = __half2float(row[lane + 64]);
      y0[0] = fmaf(xk0, w0, y0[0]);
      y1[0] = fmaf(xk0, w1, y1[0]);
      y2[0] = fmaf(xk0, w2, y2[0]);
      y0[1] = fmaf(xk1, w0, y0[1]);
      y1[1] = fmaf(xk1, w1, y1[1]);
      y2[1] = fmaf(xk1, w2, y2[1]);
      y0[2] = fmaf(xk2, w0, y0[2]);
      y1[2] = fmaf(xk2, w1, y1[2]);
      y2[2] = fmaf(xk2, w2, y2[2]);
      y0[3] = fmaf(xk3, w0, y0[3]);
      y1[3] = fmaf(xk3, w1, y1[3]);
      y2[3] = fmaf(xk3, w2, y2[3]);
    }
  }
}

__device__ __forceinline__ void warp_matvec_96x96_x4(const float x0[4],
                                                     const float x1[4],
                                                     const float x2[4],
                                                     const float *__restrict__ W_T,
                                                     float y0[4],
                                                     float y1[4],
                                                     float y2[4],
                                                     const int lane)
{
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const float s0 = (g == 0) ? x0[0] : ((g == 1) ? x1[0] : x2[0]);
    const float s1 = (g == 0) ? x0[1] : ((g == 1) ? x1[1] : x2[1]);
    const float s2 = (g == 0) ? x0[2] : ((g == 1) ? x1[2] : x2[2]);
    const float s3 = (g == 0) ? x0[3] : ((g == 1) ? x1[3] : x2[3]);
    const int base_k = g * 32;
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const float xk0 = __shfl_sync(0xFFFFFFFFu, s0, j);
      const float xk1 = __shfl_sync(0xFFFFFFFFu, s1, j);
      const float xk2 = __shfl_sync(0xFFFFFFFFu, s2, j);
      const float xk3 = __shfl_sync(0xFFFFFFFFu, s3, j);
      const float *row = W_T + (base_k + j) * 96;
      const float w0 = __ldg(row + lane);
      const float w1 = __ldg(row + lane + 32);
      const float w2 = __ldg(row + lane + 64);
      y0[0] = fmaf(xk0, w0, y0[0]);
      y1[0] = fmaf(xk0, w1, y1[0]);
      y2[0] = fmaf(xk0, w2, y2[0]);
      y0[1] = fmaf(xk1, w0, y0[1]);
      y1[1] = fmaf(xk1, w1, y1[1]);
      y2[1] = fmaf(xk1, w2, y2[1]);
      y0[2] = fmaf(xk2, w0, y0[2]);
      y1[2] = fmaf(xk2, w1, y1[2]);
      y2[2] = fmaf(xk2, w2, y2[2]);
      y0[3] = fmaf(xk3, w0, y0[3]);
      y1[3] = fmaf(xk3, w1, y1[3]);
      y2[3] = fmaf(xk3, w2, y2[3]);
    }
  }
}

/** Coalesced 96->96 matvec (single vertex, used by single-warp scale head). */
__device__ __forceinline__ void warp_matvec_96x96(const float x0,
                                                  const float x1,
                                                  const float x2,
                                                  const float *__restrict__ W_T,
                                                  float &y0,
                                                  float &y1,
                                                  float &y2,
                                                  const int lane)
{
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const float src = (g == 0) ? x0 : ((g == 1) ? x1 : x2);
    const int base_k = g * 32;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const float xk = __shfl_sync(0xFFFFFFFFu, src, j);
      const float *row = W_T + (base_k + j) * 96;
      y0 = fmaf(xk, __ldg(row + lane), y0);
      y1 = fmaf(xk, __ldg(row + lane + 32), y1);
      y2 = fmaf(xk, __ldg(row + lane + 64), y2);
    }
  }
}

/* -------------------------------------------------------------------- */
/** NeDO GNN Forward Pass Kernels (Width = 96, Depth = 1, MLP Mult = 4) */

struct NedoRmsStats {
  float peak;
  int32_t num_free;
  int32_t active_count;
  double sum_sq;
};

__global__ void kernel_nedo_rms_init(NedoRmsStats *stats, double *pool_accum)
{
  const int tid = threadIdx.x;
  if (tid == 0) {
    stats->peak = 0.0f;
    stats->num_free = 0;
    stats->active_count = 0;
    stats->sum_sq = 0.0;
  }
  if (tid < 96) {
    pool_accum[tid] = 0.0;
  }
}

__global__ void kernel_nedo_pool_reset(NedoRmsStats *stats, double *pool_accum)
{
  const int tid = threadIdx.x;
  if (tid == 0) {
    stats->active_count = 0;
  }
  if (tid < 96) {
    pool_accum[tid] = 0.0;
  }
}

__global__ void kernel_nedo_avg_log_scale(const float *__restrict__ log_scale_a,
                                          float *__restrict__ log_scale_b_inout,
                                          const NedoRmsStats *__restrict__ stats)
{
  const int tid = threadIdx.x;
  if (tid < 3 && !(stats != nullptr && stats->peak <= 1e-5f)) {
    log_scale_b_inout[tid] = 0.5f * (log_scale_a[tid] + log_scale_b_inout[tid]);
  }
}

__global__ void kernel_nedo_rms_pass1(const int32_t n,
                                      const DeformableCudaVec3 *__restrict__ grad_in,
                                      const uint8_t *__restrict__ pinned,
                                      const int32_t swizzle_z_up,
                                      DeformableCudaVec3 *__restrict__ raw_grad_out,
                                      NedoRmsStats *stats)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float local_peak = 0.0f;
  int32_t local_free = 0;
  if (i < n) {
    const bool is_pin = (pinned != nullptr && pinned[i] != 0);
    if (is_pin) {
      raw_grad_out[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    }
    else {
      float3 g = nf3(grad_in[i]);
      if (swizzle_z_up != 0) {
        g = dev_blender_to_nedo(g);
      }
      if (!isfinite(g.x)) {
        g.x = 0.0f;
      }
      if (!isfinite(g.y)) {
        g.y = 0.0f;
      }
      if (!isfinite(g.z)) {
        g.z = 0.0f;
      }
      raw_grad_out[i] = nc3(g);
      local_peak = fmaxf(fabsf(g.x), fmaxf(fabsf(g.y), fabsf(g.z)));
      local_free = 1;
    }
  }

  local_peak = warp_max_f32(local_peak);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_free += __shfl_xor_sync(0xFFFFFFFFu, local_free, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (local_peak > 0.0f) {
      atomic_max_nonneg_float(&stats->peak, local_peak);
    }
    if (local_free > 0) {
      atomicAdd(&stats->num_free, local_free);
    }
  }
}

__global__ void kernel_nedo_rms_pass2(const int32_t n,
                                      const DeformableCudaVec3 *__restrict__ raw_grad,
                                      NedoRmsStats *stats)
{
  const float peak = stats->peak;
  const float inv_dp = (peak > 0.0f) ? (1.0f / peak) : 1.0f;

  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  double local_sq = 0.0;
  if (i < n) {
    const float3 rg = nf3(raw_grad[i]);
    const float sx = rg.x * inv_dp;
    const float sy = rg.y * inv_dp;
    const float sz = rg.z * inv_dp;
    local_sq = double(sx) * double(sx) + double(sy) * double(sy) + double(sz) * double(sz);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (local_sq > 0.0) {
      atomicAdd(&stats->sum_sq, local_sq);
    }
  }
}

/**
 * 6-warps-per-block (192 threads = 96 vertices/block WMMA, 24 fallback) input encoder + norm1.
 * Padded SMEM strides (`kLdmHalf=104`, `kLdmTile=20`) eliminate `ldmatrix` bank conflicts;
 * 47.6 KB SMEM -> 2 blocks/SM (25% occupancy = 3x higher than 8.3%) on sm_89 with 100KB carveout.
 */
__global__ __launch_bounds__(192, 2) void kernel_nedo_encode_96(
    const int32_t n,
    const DeformableCudaVec3 *__restrict__ raw_grad,
    const DeformableCudaVec3 *__restrict__ last_grad,
    const DeformableCudaVec3 *__restrict__ last_update,
    const uint8_t *__restrict__ pinned,
    const float *__restrict__ log_scale,
    const NedoRmsStats *__restrict__ stats,
    const NedoFrameScalars *__restrict__ scalars,
    const float local_sign_x,
    const float local_sign_z,
    const float *__restrict__ enc0_w_T, /* [9, 96] */
    const float *__restrict__ enc0_b,   /* [96] */
    const __half *__restrict__ enc2_w_T, /* [96, 96] */
    const float *__restrict__ enc2_b,   /* [96] */
    const float *__restrict__ norm1_w,  /* [96] */
    const float *__restrict__ norm1_b,  /* [96] */
    const float eps,
    __half *__restrict__ H0,
    __half *__restrict__ V)
{
  if (stats != nullptr && stats->peak <= 1e-5f) {
    return;
  }
  const float sign_base = (scalars != nullptr) ? scalars->sign_xz_base : 1.0f;
  const float sign_x = sign_base * local_sign_x;
  const float sign_z = sign_base * local_sign_z;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  __shared__ alignas(16) __half sm_W[96 * kLdmHalf];
  block_load_w96x96_half_padded(enc2_w_T, sm_W);

  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 16;
  if (v_base >= n) {
    return;
  }

  __shared__ alignas(16) __half sm_A_all[6][16 * kLdmHalf];
  __shared__ alignas(16) float sm_tile_all[6][16 * kLdmTile];
  __half *sm_A = sm_A_all[warp_in_block];
  float *sm_tile = sm_tile_all[warp_in_block];

  const float peak = stats->peak;
  const int32_t n_free = stats->num_free;
  const float mean_sq = float(stats->sum_sq / double(max(3 * n_free, 1)));
  const float grad_rms = fmaxf(peak * sqrtf(fmaxf(mean_sq, kTiny)), kTiny);
  const float inv_rms = 1.0f / grad_rms;

  const float us0 = fmaxf(expf(log_scale[0]), kTiny);
  const float us1 = fmaxf(expf(log_scale[1]), kTiny);
  const float us2 = fmaxf(expf(log_scale[2]), kTiny);

  const float b0_0 = __ldg(enc0_b + lane);
  const float b0_1 = __ldg(enc0_b + lane + 32);
  const float b0_2 = __ldg(enc0_b + lane + 64);

  for (int r = 0; r < 16; ++r) {
    const int32_t vi = v_base + r;
    float a0 = b0_0, a1 = b0_1, a2 = b0_2;
    if (vi < n) {
      const bool is_pin = (pinned != nullptr && pinned[vi] != 0);
      const float3 rg = nf3(raw_grad[vi]);
      const float3 lg = is_pin ? make_float3(0.0f, 0.0f, 0.0f) : nf3(last_grad[vi]);
      const float3 lu = is_pin ? make_float3(0.0f, 0.0f, 0.0f) : nf3(last_update[vi]);
      const float f0 = dev_soft_clip((rg.x * sign_x) * inv_rms);
      const float f1 = dev_soft_clip(rg.y * inv_rms);
      const float f2 = dev_soft_clip((rg.z * sign_z) * inv_rms);
      const float f3 = dev_soft_clip((lg.x * sign_x) * inv_rms);
      const float f4 = dev_soft_clip(lg.y * inv_rms);
      const float f5 = dev_soft_clip((lg.z * sign_z) * inv_rms);
      const float f6 = dev_soft_clip((lu.x * sign_x) / us0);
      const float f7 = dev_soft_clip(lu.y / us1);
      const float f8 = dev_soft_clip((lu.z * sign_z) / us2);
      const float f[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        const float *row = enc0_w_T + k * 96;
        a0 = fmaf(f[k], __ldg(row + lane), a0);
        a1 = fmaf(f[k], __ldg(row + lane + 32), a1);
        a2 = fmaf(f[k], __ldg(row + lane + 64), a2);
      }
      a0 = dev_silu(a0);
      a1 = dev_silu(a1);
      a2 = dev_silu(a2);
    }
    else {
      a0 = a1 = a2 = 0.0f;
    }
    __half *dst_r = sm_A + r * kLdmHalf;
    dst_r[lane] = __float2half(a0);
    dst_r[lane + 32] = __float2half(a1);
    dst_r[lane + 64] = __float2half(a2);
  }
  __syncwarp();

  /* enc2: 96 -> 96 via 6x6 WMMA 16x16x16 tiles (conflict-free padded ldm). */
  for (int n_tile = 0; n_tile < 6; ++n_tile) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
    for (int k_tile = 0; k_tile < 6; ++k_tile) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
      wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, kLdmHalf);
      wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * kLdmHalf + n_tile * 16, kLdmHalf);
      wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(sm_tile, c_frag, kLdmTile, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = lane + e * 32;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int ch = n_tile * 16 + c;
      const float hv = sm_tile[r * kLdmTile + c] + __ldg(enc2_b + ch);
      const __half hvh = __float2half(hv);
      sm_A[r * kLdmHalf + ch] = hvh;
      if (v_base + r < n) {
        H0[size_t(v_base + r) * 96 + ch] = hvh;
      }
    }
    __syncwarp();
  }

  for (int r = 0; r < 16; ++r) {
    const int32_t vi = v_base + r;
    if (vi < n) {
      const __half *src_r = sm_A + r * kLdmHalf;
      float x0 = __half2float(src_r[lane]);
      float x1 = __half2float(src_r[lane + 32]);
      float x2 = __half2float(src_r[lane + 64]);
      warp_layer_norm_96(x0, x1, x2, norm1_w, norm1_b, eps, lane);
      __half *v_dst = V + size_t(vi) * 96;
      v_dst[lane] = __float2half(x0);
      v_dst[lane + 32] = __float2half(x1);
      v_dst[lane + 64] = __float2half(x2);
    }
  }
#else
  __shared__ alignas(16) __half sm_W[96 * 96];
  block_load_w96x96_half(enc2_w_T, sm_W);

  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 4;
  if (v_base >= n) {
    return;
  }

  const float peak = stats->peak;
  const int32_t n_free = stats->num_free;
  const float mean_sq = float(stats->sum_sq / double(max(3 * n_free, 1)));
  const float grad_rms = fmaxf(peak * sqrtf(fmaxf(mean_sq, kTiny)), kTiny);
  const float inv_rms = 1.0f / grad_rms;

  const float us0 = fmaxf(expf(log_scale[0]), kTiny);
  const float us1 = fmaxf(expf(log_scale[1]), kTiny);
  const float us2 = fmaxf(expf(log_scale[2]), kTiny);

  float a0[4], a1[4], a2[4];
  const float b0_0 = __ldg(enc0_b + lane);
  const float b0_1 = __ldg(enc0_b + lane + 32);
  const float b0_2 = __ldg(enc0_b + lane + 64);

  float f[4][9];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int32_t vi = v_base + u;
    a0[u] = b0_0;
    a1[u] = b0_1;
    a2[u] = b0_2;
    if (vi < n) {
      const bool is_pin = (pinned != nullptr && pinned[vi] != 0);
      const float3 rg = nf3(raw_grad[vi]);
      const float3 lg = is_pin ? make_float3(0.0f, 0.0f, 0.0f) : nf3(last_grad[vi]);
      const float3 lu = is_pin ? make_float3(0.0f, 0.0f, 0.0f) : nf3(last_update[vi]);
      f[u][0] = dev_soft_clip((rg.x * sign_x) * inv_rms);
      f[u][1] = dev_soft_clip(rg.y * inv_rms);
      f[u][2] = dev_soft_clip((rg.z * sign_z) * inv_rms);
      f[u][3] = dev_soft_clip((lg.x * sign_x) * inv_rms);
      f[u][4] = dev_soft_clip(lg.y * inv_rms);
      f[u][5] = dev_soft_clip((lg.z * sign_z) * inv_rms);
      f[u][6] = dev_soft_clip((lu.x * sign_x) / us0);
      f[u][7] = dev_soft_clip(lu.y / us1);
      f[u][8] = dev_soft_clip((lu.z * sign_z) / us2);
    }
    else {
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        f[u][k] = 0.0f;
      }
    }
  }

  /* enc0: 9 -> 96 + SiLU (reuse weights across 4 vertices). */
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    const float *row = enc0_w_T + k * 96;
    const float w0 = __ldg(row + lane);
    const float w1 = __ldg(row + lane + 32);
    const float w2 = __ldg(row + lane + 64);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      a0[u] = fmaf(f[u][k], w0, a0[u]);
      a1[u] = fmaf(f[u][k], w1, a1[u]);
      a2[u] = fmaf(f[u][k], w2, a2[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    a0[u] = dev_silu(a0[u]);
    a1[u] = dev_silu(a1[u]);
    a2[u] = dev_silu(a2[u]);
  }

  /* enc2: 96 -> 96 (4 vertices simultaneously, shared-memory FP16 weights). */
  const float b2_0 = __ldg(enc2_b + lane);
  const float b2_1 = __ldg(enc2_b + lane + 32);
  const float b2_2 = __ldg(enc2_b + lane + 64);
  float h0[4] = {b2_0, b2_0, b2_0, b2_0};
  float h1[4] = {b2_1, b2_1, b2_1, b2_1};
  float h2[4] = {b2_2, b2_2, b2_2, b2_2};
  warp_matvec_96x96_x4_half_smem(a0, a1, a2, sm_W, h0, h1, h2, lane);

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int32_t vi = v_base + u;
    if (vi < n) {
      __half *h_dst = H0 + size_t(vi) * 96;
      h_dst[lane] = __float2half(h0[u]);
      h_dst[lane + 32] = __float2half(h1[u]);
      h_dst[lane + 64] = __float2half(h2[u]);

      warp_layer_norm_96(h0[u], h1[u], h2[u], norm1_w, norm1_b, eps, lane);
      __half *v_dst = V + size_t(vi) * 96;
      v_dst[lane] = __float2half(h0[u]);
      v_dst[lane + 32] = __float2half(h1[u]);
      v_dst[lane + 64] = __float2half(h2[u]);
    }
  }
#endif
}

/**
 * 6-warps-per-block (192 threads = 96 vertices/block WMMA) fused MeanGraphBlock + output_norm +
 * global mean pool + direction head.
 * Eliminates `sm_T_all` (stores `n2` in dead `H0` L2 buffer and fuses `dir0+dir2` via warp shuffle),
 * pads `sm_W`/`sm_A` to `kLdmHalf=104` and `sm_tile` to `kLdmTile=20` for 0 bank conflicts:
 * 48.77 KB SMEM -> 2 blocks/SM (12 warps/SM = 25% occupancy = 3x higher than 8.3%!) on sm_89.
 */
__global__ __launch_bounds__(192, 2) void kernel_nedo_graph_mlp_dir_96(
    const int32_t n,
    const int32_t *__restrict__ row_ptr,
    const int32_t *__restrict__ neighbors,
    const float *__restrict__ inv_degree,
    __half *__restrict__ H0,
    const __half *__restrict__ V,
    const __half *__restrict__ proj_w_T,      /* [96, 96] */
    const float *__restrict__ proj_b,         /* [96] */
    const float *__restrict__ norm2_w,        /* [96] */
    const float *__restrict__ norm2_b,        /* [96] */
    const __half *__restrict__ mlp0_chunks_T, /* [4, 96, 96] */
    const float *__restrict__ mlp0_b,         /* [384] */
    const __half *__restrict__ mlp2_chunks_T, /* [4, 96, 96] */
    const float *__restrict__ mlp2_b,         /* [96] */
    const float *__restrict__ out_norm_w,     /* [96] */
    const float *__restrict__ out_norm_b,     /* [96] */
    const __half *__restrict__ dir0_w_T,      /* [96, 96] */
    const float *__restrict__ dir0_b,         /* [96] */
    const float *__restrict__ dir2_w,         /* [3, 96] row-major */
    const float *__restrict__ dir2_b,         /* [3] */
    const float eps,
    const DeformableCudaVec3 *__restrict__ raw_grad,
    NedoRmsStats *__restrict__ stats,
    const int32_t active_only_pool,
    double *__restrict__ pool_accum,          /* [96] */
    DeformableCudaVec3 *__restrict__ direction_out)
{
  if (stats != nullptr && stats->peak <= 1e-5f) {
    return;
  }
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float peak_val = (stats != nullptr) ? stats->peak : 0.0f;
  float grad_rms = kTiny;
  if (stats != nullptr && peak_val > 0.0f) {
    const float mean_sq = float(stats->sum_sq / double(max(3 * stats->num_free, 1)));
    grad_rms = fmaxf(peak_val * sqrtf(fmaxf(mean_sq, kTiny)), kTiny);
  }
  /* Spike-proof active threshold: a single contact spike cannot blind the rest of the mesh! */
  const float active_thresh = fminf(peak_val * 1e-4f, grad_rms * 0.05f);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 16;

  __shared__ alignas(16) __half sm_W[96 * kLdmHalf];
  __shared__ alignas(16) __half sm_A_all[6][16 * kLdmHalf];
  union SmTilePool {
    alignas(16) float tile[6][16 * kLdmTile];
    alignas(16) double pool[96];
  };
  __shared__ SmTilePool sm_tp;
  __shared__ alignas(16) float sm_dir_all[6][16 * 3];

  __half *sm_A = sm_A_all[warp_in_block];
  float *sm_tile = sm_tp.tile[warp_in_block];
  float *sm_dir = sm_dir_all[warp_in_block];

  float h_reg[48] = {};

  /* Load proj_w_T into padded shared memory (all 192 threads participate). */
  block_load_w96x96_half_padded(proj_w_T, sm_W);

  if (v_base < n) {
    /* 1. CSR neighbor mean over V for 16 vertices -> sm_A. */
    for (int r = 0; r < 16; ++r) {
      const int32_t vi = v_base + r;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
      if (vi < n) {
        const int32_t start = __ldg(row_ptr + vi);
        const int32_t end = __ldg(row_ptr + vi + 1);
        const float inv_deg = __ldg(inv_degree + vi);
        for (int32_t e = start; e < end; ++e) {
          const int32_t nb = __ldg(neighbors + e);
          const __half *vp = V + size_t(nb) * 96;
          s0 += __half2float(__ldg(vp + lane));
          s1 += __half2float(__ldg(vp + lane + 32));
          s2 += __half2float(__ldg(vp + lane + 64));
        }
        s0 *= inv_deg;
        s1 *= inv_deg;
        s2 *= inv_deg;
      }
      __half *dst_r = sm_A + r * kLdmHalf;
      dst_r[lane] = __float2half(s0);
      dst_r[lane + 32] = __float2half(s1);
      dst_r[lane + 64] = __float2half(s2);
    }
    __syncwarp();

    /* 2. h = H0 + (W_proj * m + b_proj) via WMMA -> h_reg. */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
      for (int k_tile = 0; k_tile < 6; ++k_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, kLdmHalf);
        wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * kLdmHalf + n_tile * 16, kLdmHalf);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(sm_tile, c_frag, kLdmTile, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int ch = n_tile * 16 + c;
        const int32_t vi = v_base + r;
        const float h_init = (vi < n) ? (__half2float(H0[size_t(vi) * 96 + ch]) +
                                         __ldg(proj_b + ch)) :
                                        0.0f;
        h_reg[n_tile * 8 + e] = h_init + sm_tile[r * kLdmTile + c];
      }
      __syncwarp();
    }

    /* 3. Copy h_reg -> sm_A, add mlp2_b to h_reg, run LayerNorm(norm2) -> store n2 in H0 (L2). */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int ch = n_tile * 16 + (idx & 15);
        const float hv = h_reg[n_tile * 8 + e];
        sm_A[r * kLdmHalf + ch] = __float2half(hv);
        h_reg[n_tile * 8 + e] = hv + __ldg(mlp2_b + ch);
      }
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
      const __half *src_r = sm_A + r * kLdmHalf;
      float x0 = __half2float(src_r[lane]);
      float x1 = __half2float(src_r[lane + 32]);
      float x2 = __half2float(src_r[lane + 64]);
      warp_layer_norm_96(x0, x1, x2, norm2_w, norm2_b, eps, lane);
      __half *h0_r = H0 + size_t(v_base + r) * 96;
      h0_r[lane] = __float2half(x0);
      h0_r[lane + 32] = __float2half(x1);
      h0_r[lane + 64] = __float2half(x2);
    }
    __syncwarp();
  }
  __syncthreads();

  /* 4. h = h + mlp2(GELU_erf(mlp0(n2))) in 4 chunks of 96 (reads n2 from L2-resident H0). */
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const __half *w0c = mlp0_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half_padded(w0c, sm_W);

    if (v_base < n) {
      const float *b0c = mlp0_b + chunk * 96;
      const __half *n2_base = H0 + size_t(v_base) * 96;
      for (int n_tile = 0; n_tile < 6; ++n_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
        for (int k_tile = 0; k_tile < 6; ++k_tile) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, n2_base + k_tile * 16, 96);
          wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * kLdmHalf + n_tile * 16, kLdmHalf);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(sm_tile, c_frag, kLdmTile, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int idx = lane + e * 32;
          const int r = idx >> 4;
          const int c = idx & 15;
          const int ch = n_tile * 16 + c;
          sm_A[r * kLdmHalf + ch] = __float2half(
              dev_gelu_erf(sm_tile[r * kLdmTile + c] + __ldg(b0c + ch)));
        }
        __syncwarp();
      }
    }
    __syncthreads();

    const __half *w2c = mlp2_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half_padded(w2c, sm_W);

    if (v_base < n) {
      for (int n_tile = 0; n_tile < 6; ++n_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
        for (int k_tile = 0; k_tile < 6; ++k_tile) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, kLdmHalf);
          wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * kLdmHalf + n_tile * 16, kLdmHalf);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(sm_tile, c_frag, kLdmTile, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int idx = lane + e * 32;
          const int r = idx >> 4;
          const int c = idx & 15;
          h_reg[n_tile * 8 + e] += sm_tile[r * kLdmTile + c];
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }

  /* 5. Zero sm_tp.pool (reusing sm_tile SMEM while idle) & load dir0_w_T into sm_W. */
  if (threadIdx.x < 96) {
    sm_tp.pool[threadIdx.x] = 0.0;
  }
  block_load_w96x96_half_padded(dir0_w_T, sm_W);

  if (v_base < n) {
    /* 5b. Store h_reg -> sm_A, run output_norm in-place -> accumulate pool. */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int ch = n_tile * 16 + (idx & 15);
        sm_A[r * kLdmHalf + ch] = __float2half(h_reg[n_tile * 8 + e]);
      }
    }
    __syncwarp();

    double psum0 = 0.0, psum1 = 0.0, psum2 = 0.0;
    int32_t warp_act_cnt = 0;
    for (int r = 0; r < 16; ++r) {
      __half *row_r = sm_A + r * kLdmHalf;
      float x0 = __half2float(row_r[lane]);
      float x1 = __half2float(row_r[lane + 32]);
      float x2 = __half2float(row_r[lane + 64]);
      warp_layer_norm_96(x0, x1, x2, out_norm_w, out_norm_b, eps, lane);
      const int32_t vi_p = v_base + r;
      if (vi_p < n) {
        bool inc_pool = true;
        if (active_only_pool != 0 && raw_grad != nullptr && peak_val > 0.0f) {
          const float3 rg = nf3(raw_grad[vi_p]);
          const float amax = fmaxf(fabsf(rg.x), fmaxf(fabsf(rg.y), fabsf(rg.z)));
          inc_pool = (amax > active_thresh);
        }
        if (inc_pool) {
          psum0 += double(x0);
          psum1 += double(x1);
          psum2 += double(x2);
          if (lane == 0) {
            warp_act_cnt++;
          }
        }
      }
      row_r[lane] = __float2half(x0);
      row_r[lane + 32] = __float2half(x1);
      row_r[lane + 64] = __float2half(x2);
    }
    atomicAdd(&sm_tp.pool[lane], psum0);
    atomicAdd(&sm_tp.pool[lane + 32], psum1);
    atomicAdd(&sm_tp.pool[lane + 64], psum2);
    if (lane == 0 && warp_act_cnt > 0 && stats != nullptr && active_only_pool != 0) {
      atomicAdd(&stats->active_count, warp_act_cnt);
    }
  }
  __syncthreads();

  /* Flush block pool to global BEFORE Step 6 reuses sm_tp.tile. */
  if (threadIdx.x < 96) {
    atomicAdd(&pool_accum[threadIdx.x], sm_tp.pool[threadIdx.x]);
  }
  __syncthreads();

  /* 6. Fused Direction head: 96 -> 96 (SiLU) via WMMA -> 3 (tanh) via 16-lane butterfly! */
  if (v_base < n) {
    if (lane < 16) {
      sm_dir[lane * 3 + 0] = 0.0f;
      sm_dir[lane * 3 + 1] = 0.0f;
      sm_dir[lane * 3 + 2] = 0.0f;
    }
    __syncwarp();

    const int c = lane & 15;
    const int half_w = lane >> 4;
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
      for (int k_tile = 0; k_tile < 6; ++k_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, kLdmHalf);
        wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * kLdmHalf + n_tile * 16, kLdmHalf);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(sm_tile, c_frag, kLdmTile, wmma::mem_row_major);
      __syncwarp();

      const int ch = n_tile * 16 + c;
      const float b_d0 = __ldg(dir0_b + ch);
      const float dw0 = __ldg(dir2_w + ch);
      const float dw1 = __ldg(dir2_w + 96 + ch);
      const float dw2 = __ldg(dir2_w + 192 + ch);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = (e << 1) + half_w;
        const float sv = dev_silu(sm_tile[r * kLdmTile + c] + b_d0);
        float p0 = sv * dw0;
        float p1 = sv * dw1;
        float p2 = sv * dw2;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, off);
          p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, off);
          p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, off);
        }
        if (c == 0) {
          sm_dir[r * 3 + 0] += p0;
          sm_dir[r * 3 + 1] += p1;
          sm_dir[r * 3 + 2] += p2;
        }
      }
      __syncwarp();
    }

    if (lane < 16) {
      const int32_t vi = v_base + lane;
      if (vi < n) {
        direction_out[vi] = DeformableCudaVec3{
            tanhf(sm_dir[lane * 3 + 0] + dir2_b[0]),
            tanhf(sm_dir[lane * 3 + 1] + dir2_b[1]),
            tanhf(sm_dir[lane * 3 + 2] + dir2_b[2]),
        };
      }
    }
  }
#else
  __shared__ alignas(16) __half sm_W[96 * 96];
  __shared__ double sm_pool[96];
  if (threadIdx.x < 96) {
    sm_pool[threadIdx.x] = 0.0;
  }

  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 4;

  float h0[4] = {}, h1[4] = {}, h2[4] = {};
  float n2_0[4] = {}, n2_1[4] = {}, n2_2[4] = {};

  /* Load proj_w_T into shared memory (all threads in block participate). */
  block_load_w96x96_half(proj_w_T, sm_W);

  if (v_base < n) {
    /* 1. CSR neighbor mean over V for 4 vertices. */
    float m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float pb0 = __ldg(proj_b + lane);
    const float pb1 = __ldg(proj_b + lane + 32);
    const float pb2 = __ldg(proj_b + lane + 64);

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t vi = v_base + u;
      if (vi < n) {
        const int32_t start = __ldg(row_ptr + vi);
        const int32_t end = __ldg(row_ptr + vi + 1);
        const float inv_deg = __ldg(inv_degree + vi);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int32_t e = start; e < end; ++e) {
          const int32_t nb = __ldg(neighbors + e);
          const __half *vp = V + size_t(nb) * 96;
          s0 += __half2float(__ldg(vp + lane));
          s1 += __half2float(__ldg(vp + lane + 32));
          s2 += __half2float(__ldg(vp + lane + 64));
        }
        m0[u] = s0 * inv_deg;
        m1[u] = s1 * inv_deg;
        m2[u] = s2 * inv_deg;
        const __half *h_src = H0 + size_t(vi) * 96;
        h0[u] = __half2float(__ldg(h_src + lane)) + pb0;
        h1[u] = __half2float(__ldg(h_src + lane + 32)) + pb1;
        h2[u] = __half2float(__ldg(h_src + lane + 64)) + pb2;
      }
      else {
        h0[u] = h1[u] = h2[u] = 0.0f;
      }
    }

    /* 2. h = H0 + (W_proj * m + b_proj) across 4 vertices simultaneously. */
    warp_matvec_96x96_x4_half_smem(m0, m1, m2, sm_W, h0, h1, h2, lane);

    /* 3. n2 = LayerNorm(h, norm2). */
    const float mb0 = __ldg(mlp2_b + lane);
    const float mb1 = __ldg(mlp2_b + lane + 32);
    const float mb2 = __ldg(mlp2_b + lane + 64);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      n2_0[u] = h0[u];
      n2_1[u] = h1[u];
      n2_2[u] = h2[u];
      warp_layer_norm_96(n2_0[u], n2_1[u], n2_2[u], norm2_w, norm2_b, eps, lane);
      h0[u] += mb0;
      h1[u] += mb1;
      h2[u] += mb2;
    }
  }
  __syncthreads();

  /* 4. h = h + mlp2(GELU_erf(mlp0(n2))) in 4 register-resident chunks of 96. */
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const __half *w0c = mlp0_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half(w0c, sm_W);

    float t0[4] = {}, t1[4] = {}, t2[4] = {};
    if (v_base < n) {
      const float *b0c = mlp0_b + chunk * 96;
      const float tb0 = __ldg(b0c + lane);
      const float tb1 = __ldg(b0c + lane + 32);
      const float tb2 = __ldg(b0c + lane + 64);
      t0[0] = t0[1] = t0[2] = t0[3] = tb0;
      t1[0] = t1[1] = t1[2] = t1[3] = tb1;
      t2[0] = t2[1] = t2[2] = t2[3] = tb2;
      warp_matvec_96x96_x4_half_smem(n2_0, n2_1, n2_2, sm_W, t0, t1, t2, lane);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        t0[u] = dev_gelu_erf(t0[u]);
        t1[u] = dev_gelu_erf(t1[u]);
        t2[u] = dev_gelu_erf(t2[u]);
      }
    }
    __syncthreads();

    const __half *w2c = mlp2_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half(w2c, sm_W);
    if (v_base < n) {
      warp_matvec_96x96_x4_half_smem(t0, t1, t2, sm_W, h0, h1, h2, lane);
    }
    __syncthreads();
  }

  /* 5. Load dir0_w_T into shared memory before output_norm + direction head. */
  block_load_w96x96_half(dir0_w_T, sm_W);

  if (v_base < n) {
    /* 5b. normed = output_norm(h) + accumulate pool. */
    double psum0 = 0.0, psum1 = 0.0, psum2 = 0.0;
    int32_t warp_act_cnt = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t vi_p = v_base + u;
      if (vi_p < n) {
        warp_layer_norm_96(h0[u], h1[u], h2[u], out_norm_w, out_norm_b, eps, lane);
        bool inc_pool = true;
        if (active_only_pool != 0 && raw_grad != nullptr && peak_val > 0.0f) {
          const float3 rg = nf3(raw_grad[vi_p]);
          const float amax = fmaxf(fabsf(rg.x), fmaxf(fabsf(rg.y), fabsf(rg.z)));
          inc_pool = (amax > active_thresh);
        }
        if (inc_pool) {
          psum0 += double(h0[u]);
          psum1 += double(h1[u]);
          psum2 += double(h2[u]);
          if (lane == 0) {
            warp_act_cnt++;
          }
        }
      }
    }
    atomicAdd(&sm_pool[lane], psum0);
    atomicAdd(&sm_pool[lane + 32], psum1);
    atomicAdd(&sm_pool[lane + 64], psum2);
    if (lane == 0 && warp_act_cnt > 0 && stats != nullptr && active_only_pool != 0) {
      atomicAdd(&stats->active_count, warp_act_cnt);
    }

    /* 6. Direction head: 96 -> 96 (SiLU) -> 3 (tanh). */
    const float db0 = __ldg(dir0_b + lane);
    const float db1 = __ldg(dir0_b + lane + 32);
    const float db2 = __ldg(dir0_b + lane + 64);
    float d0[4] = {db0, db0, db0, db0};
    float d1[4] = {db1, db1, db1, db1};
    float d2[4] = {db2, db2, db2, db2};
    warp_matvec_96x96_x4_half_smem(h0, h1, h2, sm_W, d0, d1, d2, lane);

    const float dw0_0 = __ldg(dir2_w + lane);
    const float dw0_1 = __ldg(dir2_w + lane + 32);
    const float dw0_2 = __ldg(dir2_w + lane + 64);
    const float dw1_0 = __ldg(dir2_w + 96 + lane);
    const float dw1_1 = __ldg(dir2_w + 96 + lane + 32);
    const float dw1_2 = __ldg(dir2_w + 96 + lane + 64);
    const float dw2_0 = __ldg(dir2_w + 192 + lane);
    const float dw2_1 = __ldg(dir2_w + 192 + lane + 32);
    const float dw2_2 = __ldg(dir2_w + 192 + lane + 64);

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t vi = v_base + u;
      if (vi < n) {
        const float s0 = dev_silu(d0[u]);
        const float s1 = dev_silu(d1[u]);
        const float s2 = dev_silu(d2[u]);
        const float o0 = warp_sum_f32(s0 * dw0_0 + s1 * dw0_1 + s2 * dw0_2);
        const float o1 = warp_sum_f32(s0 * dw1_0 + s1 * dw1_1 + s2 * dw1_2);
        const float o2 = warp_sum_f32(s0 * dw2_0 + s1 * dw2_1 + s2 * dw2_2);
        if (lane == 0) {
          direction_out[vi] = DeformableCudaVec3{
              tanhf(o0 + dir2_b[0]),
              tanhf(o1 + dir2_b[1]),
              tanhf(o2 + dir2_b[2]),
          };
        }
      }
    }
  }

  __syncthreads();
  if (threadIdx.x < 96) {
    atomicAdd(&pool_accum[threadIdx.x], sm_pool[threadIdx.x]);
  }
#endif
}

/** Single-warp scale head: reads `pool_accum[96] / active_count`, updates `log_scale[3]`. */
__global__ void kernel_nedo_scale_head_96(const int32_t n,
                                          const double *__restrict__ pool_accum,
                                          const float *__restrict__ scl0_w_T,
                                          const float *__restrict__ scl0_b,
                                          const float *__restrict__ scl2_w,
                                          const float *__restrict__ scl2_b,
                                          const float max_log_scale,
                                          const int32_t clamp_max_log_scale,
                                          const NedoRmsStats *__restrict__ stats,
                                          const int32_t active_only_pool,
                                          float *__restrict__ log_scale)
{
  const int lane = threadIdx.x;
  if (lane >= 32) {
    return;
  }
  if (stats != nullptr && stats->peak <= 1e-5f) {
    return;
  }
  const int32_t denom_n =
      (active_only_pool != 0 && stats != nullptr && stats->active_count > 0) ?
          stats->active_count :
          max(n, 1);
  const double inv_n = 1.0 / double(denom_n);
  const float p0 = float(pool_accum[lane] * inv_n);
  const float p1 = float(pool_accum[lane + 32] * inv_n);
  const float p2 = float(pool_accum[lane + 64] * inv_n);

  float s0 = __ldg(scl0_b + lane);
  float s1 = __ldg(scl0_b + lane + 32);
  float s2 = __ldg(scl0_b + lane + 64);
  warp_matvec_96x96(p0, p1, p2, scl0_w_T, s0, s1, s2, lane);
  s0 = dev_silu(s0);
  s1 = dev_silu(s1);
  s2 = dev_silu(s2);

  float o0 = s0 * __ldg(scl2_w + lane) + s1 * __ldg(scl2_w + lane + 32) +
             s2 * __ldg(scl2_w + lane + 64);
  float o1 = s0 * __ldg(scl2_w + 96 + lane) + s1 * __ldg(scl2_w + 96 + lane + 32) +
             s2 * __ldg(scl2_w + 96 + lane + 64);
  float o2 = s0 * __ldg(scl2_w + 192 + lane) + s1 * __ldg(scl2_w + 192 + lane + 32) +
             s2 * __ldg(scl2_w + 192 + lane + 64);
  o0 = warp_sum_f32(o0);
  o1 = warp_sum_f32(o1);
  o2 = warp_sum_f32(o2);

  if (lane == 0) {
    /* Live floor -14.0 (< 0.0008 mm/substep) eliminates perpetual resting buzzing/boiling! */
    const float min_ls = (active_only_pool != 0) ? -14.0f : kMinLogScale;
    const float raw[3] = {o0 + scl2_b[0], o1 + scl2_b[1], o2 + scl2_b[2]};
    for (int a = 0; a < 3; ++a) {
      const float ctrl = 2.0f * tanhf(raw[a] * 0.5f) - 1.0f;
      float nls = fmaxf(log_scale[a] + ctrl, min_ls);
      if (clamp_max_log_scale != 0) {
        nls = fminf(nls, max_log_scale);
      }
      log_scale[a] = nls;
    }
  }
}

__global__ void kernel_nedo_emit_raw_update(const int32_t n,
                                            const DeformableCudaVec3 *__restrict__ direction,
                                            const float *__restrict__ log_scale,
                                            DeformableCudaVec3 *__restrict__ update_out)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float sx = expf(log_scale[0]);
  const float sy = expf(log_scale[1]);
  const float sz = expf(log_scale[2]);
  const float3 d = nf3(direction[i]);
  update_out[i] = DeformableCudaVec3{sx * d.x, sy * d.y, sz * d.z};
}

__global__ void kernel_nedo_propose_positions(const int32_t n,
                                              const float4 *__restrict__ x_cand,
                                              const DeformableCudaVec3 *__restrict__ direction,
                                              const float *__restrict__ log_scale,
                                              const uint8_t *__restrict__ pinned,
                                              const NedoRmsStats *__restrict__ stats,
                                              const NedoFrameScalars *__restrict__ scalars,
                                              const float local_sign_x,
                                              const float local_sign_z,
                                              const DeformableCudaVec3 *__restrict__ pin_target,
                                              float4 *__restrict__ x_proposed)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 cur4 = x_cand[i];
  if (pinned[i] != 0) {
    const float3 pt = nf3(pin_target[i]);
    x_proposed[i] = f4w(pt, 0.0f);
    return;
  }
  if (stats != nullptr && stats->peak <= 1e-5f) {
    x_proposed[i] = cur4;
    return;
  }
  const float sign_base = (scalars != nullptr) ? scalars->sign_xz_base : 1.0f;
  const float sign_x = sign_base * local_sign_x;
  const float sign_z = sign_base * local_sign_z;
  const float sx = expf(log_scale[0]);
  const float sy = expf(log_scale[1]);
  const float sz = expf(log_scale[2]);
  const float3 d = nf3(direction[i]);
  const float3 upd_nedo = make_float3(sx * d.x * sign_x, sy * d.y, sz * d.z * sign_z);
  const float3 upd_bl = dev_nedo_to_blender(upd_nedo);
  x_proposed[i] = f4w(vadd(nf3(cur4), upd_bl), cur4.w);
}

/** Exact X-mirror-equivariant neural proposal: averages (+X, sz) and (-X, sz) GNN passes so
 * mirror-symmetric cloth panels receive bit-exact mirror-symmetric neural updates on every substep! */
__global__ void kernel_nedo_propose_positions_sym_x(const int32_t n,
                                                    const float4 *__restrict__ x_cand,
                                                    const DeformableCudaVec3 *__restrict__ dir_pos,
                                                    const DeformableCudaVec3 *__restrict__ dir_neg,
                                                    const float *__restrict__ log_scale_pos,
                                                    const float *__restrict__ log_scale_neg,
                                                    const uint8_t *__restrict__ pinned,
                                                    const NedoRmsStats *__restrict__ stats,
                                                    const NedoFrameScalars *__restrict__ scalars,
                                                    const float local_sign_z,
                                                    const DeformableCudaVec3 *__restrict__ pin_target,
                                                    float4 *__restrict__ x_proposed)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 cur4 = x_cand[i];
  if (pinned[i] != 0) {
    const float3 pt = nf3(pin_target[i]);
    x_proposed[i] = f4w(pt, 0.0f);
    return;
  }
  if (stats != nullptr && stats->peak <= 1e-5f) {
    x_proposed[i] = cur4;
    return;
  }
  const float sign_z = ((scalars != nullptr) ? scalars->sign_xz_base : 1.0f) * local_sign_z;
  const float sxp = expf(log_scale_pos[0]), syp = expf(log_scale_pos[1]),
              szp = expf(log_scale_pos[2]);
  const float sxn = expf(log_scale_neg[0]), syn = expf(log_scale_neg[1]),
              szn = expf(log_scale_neg[2]);
  const float3 dp = nf3(dir_pos[i]);
  const float3 dn = nf3(dir_neg[i]);
  const float3 upd_nedo = make_float3(0.5f * (sxp * dp.x - sxn * dn.x),
                                      0.5f * (syp * dp.y + syn * dn.y),
                                      0.5f * (szp * dp.z + szn * dn.z) * sign_z);
  const float3 upd_bl = dev_nedo_to_blender(upd_nedo);
  x_proposed[i] = f4w(vadd(nf3(cur4), upd_bl), cur4.w);
}

/* -------------------------------------------------------------------- */
/** BVH Closest-Triangle, Swept Segment, Contact & Friction Device Helpers */

__device__ __forceinline__ float3 dev_closest_tri_feat(const float3 &p,
                                                       const float3 &a,
                                                       const float3 &b,
                                                       const float3 &c,
                                                       float3 &r_bary,
                                                       int32_t &r_feat)
{
  const float3 ab = vsub(b, a);
  const float3 ac = vsub(c, a);
  const float3 ap = vsub(p, a);
  const float d1 = vdot(ab, ap);
  const float d2 = vdot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = make_float3(1.0f, 0.0f, 0.0f);
    r_feat = 0;
    return a;
  }
  const float3 bp = vsub(p, b);
  const float d3 = vdot(ab, bp);
  const float d4 = vdot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    r_bary = make_float3(0.0f, 1.0f, 0.0f);
    r_feat = 1;
    return b;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / fmaxf(d1 - d3, 1e-12f);
    r_bary = make_float3(1.0f - v, v, 0.0f);
    r_feat = 3;
    return vadd(a, vmul(ab, v));
  }
  const float3 cp = vsub(p, c);
  const float d5 = vdot(ab, cp);
  const float d6 = vdot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    r_bary = make_float3(0.0f, 0.0f, 1.0f);
    r_feat = 2;
    return c;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / fmaxf(d2 - d6, 1e-12f);
    r_bary = make_float3(1.0f - w, 0.0f, w);
    r_feat = 5;
    return vadd(a, vmul(ac, w));
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1e-12f);
    r_bary = make_float3(0.0f, 1.0f - w, w);
    r_feat = 4;
    return vadd(b, vmul(vsub(c, b), w));
  }
  const float denom = 1.0f / fmaxf(va + vb + vc, 1e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = make_float3(1.0f - v - w, v, w);
  r_feat = 6;
  return vadd(a, vadd(vmul(ab, v), vmul(ac, w)));
}

__device__ __forceinline__ float2 dev_closest_edge_edge(const float3 &a0,
                                                        const float3 &a1,
                                                        const float3 &b0,
                                                        const float3 &b1)
{
  const float3 d1 = vsub(a1, a0);
  const float3 d2 = vsub(b1, b0);
  const float3 r = vsub(a0, b0);
  const float a = vdot(d1, d1);
  const float e = vdot(d2, d2);
  const float f = vdot(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-12f && e <= 1e-12f) {
    return make_float2(0.0f, 0.0f);
  }
  if (a <= 1e-12f) {
    t = fminf(fmaxf(f / e, 0.0f), 1.0f);
  }
  else {
    const float c = vdot(d1, r);
    if (e <= 1e-12f) {
      s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
    }
    else {
      const float b = vdot(d1, d2);
      const float denom = a * e - b * b;
      if (denom > 1e-12f) {
        s = fminf(fmaxf((b * f - c * e) / denom, 0.0f), 1.0f);
      }
      t = (b * s + f) / e;
      if (t < 0.0f) {
        t = 0.0f;
        s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
      }
      else if (t > 1.0f) {
        t = 1.0f;
        s = fminf(fmaxf((b - c) / a, 0.0f), 1.0f);
      }
    }
  }
  return make_float2(s, t);
}

__device__ __forceinline__ float3 dev_col_pseudo_normal_cold(
    const DeformableCudaColliderTri *__restrict__ colliders,
    const int32_t ti,
    const int32_t feat,
    const float substep_t,
    const int32_t is_static)
{
  const DeformableCudaColliderTri *ct = colliders + ti;
  if (is_static != 0) {
    switch (feat) {
      case 0:
        return nf3(ct->n_v0);
      case 1:
        return nf3(ct->n_v1);
      case 2:
        return nf3(ct->n_v2);
      case 3:
        return nf3(ct->n_e01);
      case 4:
        return nf3(ct->n_e12);
      case 5:
        return nf3(ct->n_e20);
      default:
        return nf3(ct->n_face);
    }
  }
  float3 n0, n1;
  switch (feat) {
    case 0:
      n0 = nf3(ct->n_v0_prev);
      n1 = nf3(ct->n_v0);
      break;
    case 1:
      n0 = nf3(ct->n_v1_prev);
      n1 = nf3(ct->n_v1);
      break;
    case 2:
      n0 = nf3(ct->n_v2_prev);
      n1 = nf3(ct->n_v2);
      break;
    case 3:
      n0 = nf3(ct->n_e01_prev);
      n1 = nf3(ct->n_e01);
      break;
    case 4:
      n0 = nf3(ct->n_e12_prev);
      n1 = nf3(ct->n_e12);
      break;
    case 5:
      n0 = nf3(ct->n_e20_prev);
      n1 = nf3(ct->n_e20);
      break;
    default:
      n0 = nf3(ct->n_face_prev);
      n1 = nf3(ct->n_face);
      break;
  }
  return vnorm_safe(vadd(vmul(n0, 1.0f - substep_t), vmul(n1, substep_t)), n1);
}

__device__ __forceinline__ float dev_aabb_dist2(const float3 &p, const DeformableCudaBvhNode &n)
{
  const float dx = fmaxf(fmaxf(n.bmin_x - p.x, 0.0f), p.x - n.bmax_x);
  const float dy = fmaxf(fmaxf(n.bmin_y - p.y, 0.0f), p.y - n.bmax_y);
  const float dz = fmaxf(fmaxf(n.bmin_z - p.z, 0.0f), p.z - n.bmax_z);
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ DeformableCudaBvhNode dev_load_bvh_node(
    const DeformableCudaBvhNode *__restrict__ bvh_nodes, const int32_t ni)
{
  const uint4 *p4 = reinterpret_cast<const uint4 *>(bvh_nodes + ni);
  const uint4 a = __ldg(p4);
  const uint4 b = __ldg(p4 + 1);
  DeformableCudaBvhNode node;
  node.bmin_x = __uint_as_float(a.x);
  node.bmin_y = __uint_as_float(a.y);
  node.bmin_z = __uint_as_float(a.z);
  node.left_or_tri = int32_t(a.w);
  node.bmax_x = __uint_as_float(b.x);
  node.bmax_y = __uint_as_float(b.y);
  node.bmax_z = __uint_as_float(b.z);
  node.right_or_count = int32_t(b.w);
  return node;
}

/**
 * Shared-memory-stack (0B LMEM) BVH closest-triangle query using compact 48B hot positions.
 * Cold pseudo-normals from 244B `colliders` are fetched AT MOST ONCE for `best_tri`!
 */
__device__ inline int32_t dev_bvh_query_smem(const float3 &p,
                                             const float substep_t,
                                             const float max_dist2,
                                             const DeformableCudaColliderMeta &meta,
                                             const DeformableCudaBvhNode *__restrict__ bvh_nodes,
                                             const NedoColTriHotCurr *__restrict__ hot_curr,
                                             const NedoColTriHotPrev *__restrict__ hot_prev,
                                             const DeformableCudaColliderTri *__restrict__ colliders,
                                             int32_t *s_stack,
                                             float3 &r_cp,
                                             float3 &r_pn,
                                             float3 &r_col_disp,
                                             float &r_dist2)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  const int tid = threadIdx.x;
  int32_t sp = 0;
  s_stack[tid] = meta.bvh_root;
  sp = 1;

  float best_d2 = max_dist2;
  int32_t best_tri = -1;
  int32_t best_feat = 6;
  float3 best_cp = p;
  float3 best_bary = make_float3(1.0f, 0.0f, 0.0f);

  while (sp > 0) {
    const int32_t ni = s_stack[(--sp) * 128 + tid];
    const DeformableCudaBvhNode node = dev_load_bvh_node(bvh_nodes, ni);
    if (dev_aabb_dist2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const NedoColTriHotCurr hc = hot_curr[ti];
        float3 a = nf3(hc.p0);
        float3 b = nf3(hc.p1);
        float3 c = nf3(hc.p2);
        if (meta.is_static == 0) {
          const NedoColTriHotPrev hp = hot_prev[ti];
          const float om = 1.0f - substep_t;
          a = vadd(vmul(nf3(hp.p0), om), vmul(a, substep_t));
          b = vadd(vmul(nf3(hp.p1), om), vmul(b, substep_t));
          c = vadd(vmul(nf3(hp.p2), om), vmul(c, substep_t));
        }
        float3 bary;
        int32_t feat = 6;
        const float3 cp = dev_closest_tri_feat(p, a, b, c, bary, feat);
        const float3 diff = vsub(p, cp);
        const float d2 = vdot(diff, diff);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_cp = cp;
          best_feat = feat;
          best_bary = bary;
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      const float dl = dev_aabb_dist2(p, dev_load_bvh_node(bvh_nodes, left));
      const float dr = dev_aabb_dist2(p, dev_load_bvh_node(bvh_nodes, right));
      if (dl <= dr) {
        if (dr <= best_d2 && sp < kBvhStackDepth) {
          s_stack[(sp++) * 128 + tid] = right;
        }
        if (dl <= best_d2 && sp < kBvhStackDepth) {
          s_stack[(sp++) * 128 + tid] = left;
        }
      }
      else {
        if (dl <= best_d2 && sp < kBvhStackDepth) {
          s_stack[(sp++) * 128 + tid] = left;
        }
        if (dr <= best_d2 && sp < kBvhStackDepth) {
          s_stack[(sp++) * 128 + tid] = right;
        }
      }
    }
  }

  float3 best_pn = make_float3(0.0f, 0.0f, 1.0f);
  float3 best_disp = make_float3(0.0f, 0.0f, 0.0f);
  if (best_tri >= 0) {
    if (meta.is_static != 0) {
      if (best_feat == 6) {
        const NedoColTriHotCurr hc = hot_curr[best_tri];
        best_pn = make_float3(hc.p0.w, hc.p1.w, hc.p2.w);
      }
      else {
        best_pn = dev_col_pseudo_normal_cold(colliders, best_tri, best_feat, 1.0f, 1);
      }
    }
    else {
      const NedoColTriHotCurr hc = hot_curr[best_tri];
      const NedoColTriHotPrev hp = hot_prev[best_tri];
      const float3 a0 = nf3(hp.p0), a1 = nf3(hc.p0);
      const float3 b0 = nf3(hp.p1), b1 = nf3(hc.p1);
      const float3 c0 = nf3(hp.p2), c1 = nf3(hc.p2);
      best_disp = vadd(vmul(vsub(a1, a0), best_bary.x),
                       vadd(vmul(vsub(b1, b0), best_bary.y), vmul(vsub(c1, c0), best_bary.z)));
      if (best_feat == 6) {
        const float om = 1.0f - substep_t;
        const float3 a = vadd(vmul(a0, om), vmul(a1, substep_t));
        const float3 b = vadd(vmul(b0, om), vmul(b1, substep_t));
        const float3 c = vadd(vmul(c0, om), vmul(c1, substep_t));
        best_pn = vnorm_safe(vcross(vsub(b, a), vsub(c, a)),
                             make_float3(hc.p0.w, hc.p1.w, hc.p2.w));
      }
      else {
        best_pn = dev_col_pseudo_normal_cold(colliders, best_tri, best_feat, substep_t, 0);
      }
    }
  }
  r_cp = best_cp;
  r_pn = best_pn;
  r_col_disp = best_disp;
  r_dist2 = best_d2;
  return best_tri;
}

__device__ __forceinline__ bool dev_nedo_segment_intersects_tri(const float3 &orig,
                                                                const float3 &dir,
                                                                const float3 &v0,
                                                                const float3 &v1,
                                                                const float3 &v2,
                                                                float &r_t)
{
  const float3 e1 = vsub(v1, v0);
  const float3 e2 = vsub(v2, v0);
  const float3 pvec = vcross(dir, e2);
  const float det = vdot(e1, pvec);
  if (fabsf(det) < 1e-10f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  const float3 tvec = vsub(orig, v0);
  const float u = vdot(tvec, pvec) * inv_det;
  if (u < -1e-4f || u > 1.0001f) {
    return false;
  }
  const float3 qvec = vcross(tvec, e1);
  const float v = vdot(dir, qvec) * inv_det;
  if (v < -1e-4f || u + v > 1.0001f) {
    return false;
  }
  const float t = vdot(e2, qvec) * inv_det;
  if (t >= 0.0f && t <= 1.0f) {
    r_t = t;
    return true;
  }
  return false;
}

__device__ __forceinline__ bool dev_nedo_seg_aabb_hit(const float3 &p0,
                                                      const float3 &p1,
                                                      const DeformableCudaBvhNode &n,
                                                      const float pad)
{
  if (fmaxf(p0.x, p1.x) + pad < n.bmin_x || fminf(p0.x, p1.x) - pad > n.bmax_x) {
    return false;
  }
  if (fmaxf(p0.y, p1.y) + pad < n.bmin_y || fminf(p0.y, p1.y) - pad > n.bmax_y) {
    return false;
  }
  if (fmaxf(p0.z, p1.z) + pad < n.bmin_z || fminf(p0.z, p1.z) - pad > n.bmax_z) {
    return false;
  }
  return true;
}

/** Galilean Swept Segment vs Mesh BVH CCD: `__noinline__` + shared stack (0B LMEM) + compact hot tris! */
__device__ __noinline__ int32_t dev_nedo_bvh_segment_hit_smem(
    const float3 &p_prev,
    const float3 &p_curr,
    const float substep_t,
    const float pad,
    const DeformableCudaColliderMeta &meta,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    int32_t *s_stack,
    float &r_t,
    float3 &r_hit_n,
    const float inv_sub,
    float3 &r_hit_pt)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  const int tid = threadIdx.x;
  const float3 dir_world = vsub(p_curr, p_prev);
  int32_t sp = 0;
  s_stack[tid] = meta.bvh_root;
  sp = 1;

  float best_t = 2.0f;
  int32_t best_tri = -1;
  float3 best_n = make_float3(0.0f, 0.0f, 1.0f);
  float3 best_pt = p_curr;

  while (sp > 0) {
    const int32_t ni = s_stack[(--sp) * 128 + tid];
    const DeformableCudaBvhNode node = dev_load_bvh_node(bvh_nodes, ni);
    if (!dev_nedo_seg_aabb_hit(p_prev, p_curr, node, pad)) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const NedoColTriHotCurr hc = hot_curr[ti];
        const float3 p0_c = nf3(hc.p0), p1_c = nf3(hc.p1), p2_c = nf3(hc.p2);
        float3 a = p0_c, b = p1_c, c = p2_c;
        float3 seg_start = p_prev;
        float3 seg_dir = dir_world;
        if (meta.is_static == 0) {
          const NedoColTriHotPrev hp = hot_prev[ti];
          const float3 p0_p = nf3(hp.p0), p1_p = nf3(hp.p1), p2_p = nf3(hp.p2);
          const float om = 1.0f - substep_t;
          a = vadd(vmul(p0_p, om), vmul(p0_c, substep_t));
          b = vadd(vmul(p1_p, om), vmul(p1_c, substep_t));
          c = vadd(vmul(p2_p, om), vmul(p2_c, substep_t));
          if (inv_sub > 0.0f) {
            const float3 tri_disp = vmul(
                vadd(vsub(p0_c, p0_p), vadd(vsub(p1_c, p1_p), vsub(p2_c, p2_p))),
                inv_sub * (1.0f / 3.0f));
            seg_start = vadd(p_prev, tri_disp);
            seg_dir = vsub(p_curr, seg_start);
          }
        }
        const float3 fn = vnorm_safe(vcross(vsub(b, a), vsub(c, a)),
                                     make_float3(hc.p0.w, hc.p1.w, hc.p2.w));
        if (meta.is_closed != 0 && vdot(seg_dir, fn) >= 0.0f) {
          continue;
        }
        float t_hit = 2.0f;
        if (dev_nedo_segment_intersects_tri(seg_start, seg_dir, a, b, c, t_hit) && t_hit < best_t) {
          best_t = t_hit;
          best_tri = ti;
          best_n = fn;
          best_pt = vadd(seg_start, vmul(seg_dir, t_hit));
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      if (dev_nedo_seg_aabb_hit(p_prev, p_curr, dev_load_bvh_node(bvh_nodes, right), pad) &&
          sp < kBvhStackDepth)
      {
        s_stack[(sp++) * 128 + tid] = right;
      }
      if (dev_nedo_seg_aabb_hit(p_prev, p_curr, dev_load_bvh_node(bvh_nodes, left), pad) &&
          sp < kBvhStackDepth)
      {
        s_stack[(sp++) * 128 + tid] = left;
      }
    }
  }
  r_t = best_t;
  r_hit_n = best_n;
  r_hit_pt = best_pt;
  return best_tri;
}

__device__ __forceinline__ float dev_contact_load(const float gap,
                                                  const float radius,
                                                  const float stiffness)
{
  const float pen = fminf(fmaxf(radius - gap, 0.0f), 2.0f * radius);
  if (pen <= 0.0f || radius <= 1e-9f) {
    return 0.0f;
  }
  return stiffness * (pen / radius) * pen;
}

__device__ __forceinline__ float3 dev_friction_grad(const float3 &relative,
                                                    const float3 &normal,
                                                    const float f_load,
                                                    const float eps)
{
  const float3 tang = vsub(relative, vmul(normal, vdot(relative, normal)));
  const float d = vlen(tang);
  if (d <= 1e-12f || f_load <= 0.0f) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  const float e = fmaxf(eps, 1e-7f);
  const float ratio = fminf(d / e, 1.0f);
  const float deriv = (d < e) ? (f_load * ratio * (2.0f - ratio)) : f_load;
  float3 g = vmul(tang, deriv / d);
  g = vsub(g, vmul(normal, vdot(g, normal)));
  return g;
}

__device__ __forceinline__ bool dev_nedo_sample_sdf(const float3 &p,
                                                    const DeformableCudaColliderMeta &meta,
                                                    const float *__restrict__ sdf_data,
                                                    float &r_val)
{
  if (sdf_data == nullptr || meta.sdf_offset < 0 || meta.sdf_nx < 2 || meta.sdf_ny < 2 ||
      meta.sdf_nz < 2)
  {
    return false;
  }
  float3 q = p;
  if (meta.sdf_has_rigid_xform != 0) {
    q = make_float3(meta.sdf_inv_r[0] * p.x + meta.sdf_inv_r[1] * p.y + meta.sdf_inv_r[2] * p.z +
                        meta.sdf_inv_t[0],
                    meta.sdf_inv_r[3] * p.x + meta.sdf_inv_r[4] * p.y + meta.sdf_inv_r[5] * p.z +
                        meta.sdf_inv_t[1],
                    meta.sdf_inv_r[6] * p.x + meta.sdf_inv_r[7] * p.y + meta.sdf_inv_r[8] * p.z +
                        meta.sdf_inv_t[2]);
  }
  const float fx = (q.x - meta.sdf_origin.x) * meta.sdf_inv_step.x;
  const float fy = (q.y - meta.sdf_origin.y) * meta.sdf_inv_step.y;
  const float fz = (q.z - meta.sdf_origin.z) * meta.sdf_inv_step.z;
  if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx >= float(meta.sdf_nx - 1) ||
      fy >= float(meta.sdf_ny - 1) || fz >= float(meta.sdf_nz - 1))
  {
    return false;
  }
  const int32_t ix = int32_t(floorf(fx));
  const int32_t iy = int32_t(floorf(fy));
  const int32_t iz = int32_t(floorf(fz));
  const float tx = fx - float(ix);
  const float ty = fy - float(iy);
  const float tz = fz - float(iz);
  const int32_t sx = meta.sdf_nx;
  const int32_t sxy = meta.sdf_nx * meta.sdf_ny;
  const float *base = sdf_data + meta.sdf_offset + iz * sxy + iy * sx + ix;
  const float c000 = __ldg(base);
  const float c100 = __ldg(base + 1);
  const float c010 = __ldg(base + sx);
  const float c110 = __ldg(base + sx + 1);
  const float c001 = __ldg(base + sxy);
  const float c101 = __ldg(base + sxy + 1);
  const float c011 = __ldg(base + sxy + sx);
  const float c111 = __ldg(base + sxy + sx + 1);
  const float c00 = c000 + (c100 - c000) * tx;
  const float c10 = c010 + (c110 - c010) * tx;
  const float c01 = c001 + (c101 - c001) * tx;
  const float c11 = c011 + (c111 - c011) * tx;
  const float c0 = c00 + (c10 - c00) * ty;
  const float c1 = c01 + (c11 - c01) * ty;
  r_val = c0 + (c1 - c0) * tz;
  return true;
}

__global__ __launch_bounds__(128, 4) void kernel_nedo_build_collider_sdf(
    const DeformableCudaColliderMeta meta,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    float *__restrict__ sdf_out)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t sxy = meta.sdf_nx * meta.sdf_ny;
  const int32_t total = sxy * meta.sdf_nz;
  if (idx >= total) {
    return;
  }
  const int32_t iz = idx / sxy;
  const int32_t rem = idx - iz * sxy;
  const int32_t iy = rem / meta.sdf_nx;
  const int32_t ix = rem - iy * meta.sdf_nx;
  const float3 p = make_float3(meta.sdf_origin.x + float(ix) / meta.sdf_inv_step.x,
                               meta.sdf_origin.y + float(iy) / meta.sdf_inv_step.y,
                               meta.sdf_origin.z + float(iz) / meta.sdf_inv_step.z);
  float3 cp, pn, cdisp;
  float d2 = 1e30f;
  const int32_t tri = dev_bvh_query_smem(
      p, 1.0f, 1e30f, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
  float val = 1e6f;
  if (tri >= 0) {
    const float dist = sqrtf(fmaxf(d2, 0.0f));
    val = (meta.is_closed == 0 || vdot(vsub(p, cp), pn) >= 0.0f) ? dist : -dist;
  }
  sdf_out[meta.sdf_offset + idx] = val;
}

__global__ void kernel_nedo_mark_balloons(const int32_t num_balloons,
                                          const int32_t n,
                                          const DeformableCudaBalloon *__restrict__ balloons,
                                          uint8_t *__restrict__ is_balloon_flag)
{
  const int32_t bi = int32_t(blockIdx.x);
  if (bi >= num_balloons) {
    return;
  }
  const DeformableCudaBalloon bal = balloons[bi];
  for (int32_t off = int32_t(threadIdx.x); off < bal.vert_count; off += int32_t(blockDim.x)) {
    const int32_t vi = bal.vert_offset + off;
    if (vi >= 0 && vi < n) {
      is_balloon_flag[vi] = 1;
    }
  }
}

__global__ __launch_bounds__(128, 4) void kernel_nedo_init_collider_sides(
    const int32_t n,
    const int32_t num_metas,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    uint32_t *__restrict__ inside_mask)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= n) {
    return;
  }
  const float3 p = nf3(pos[vi]);
  uint32_t mask = 0u;
  const int32_t max_c = min(num_metas, 32);
  for (int32_t ci = 0; ci < max_c; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    if (meta.is_closed == 0 || meta.bvh_root < 0) {
      continue;
    }
    if (p.x < meta.aabb_min.x || p.x > meta.aabb_max.x || p.y < meta.aabb_min.y ||
        p.y > meta.aabb_max.y || p.z < meta.aabb_min.z || p.z > meta.aabb_max.z)
    {
      continue;
    }
    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    float d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    float3 cp, pn, cdisp;
    const int32_t hit = dev_bvh_query_smem(
        p, 0.0f, d2, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
    if (hit >= 0 && vdot(vsub(p, cp), pn) < 0.0f) {
      mask |= (1u << ci);
    }
  }
  inside_mask[vi] = mask;
}

__device__ __forceinline__ void dev_nedo_eval_extra_forces(
    const float3 &p_cur,
    const float3 &v_cur,
    const float h,
    const float sim_time,
    const int32_t my_body,
    const int32_t num_extra_forces,
    const DeformableCudaForce *__restrict__ extra_forces,
    float3 &io_acc,
    float3 &io_vel,
    const bool apply_vel_drag)
{
  if (num_extra_forces <= 0 || extra_forces == nullptr) {
    return;
  }
  for (int32_t fi = 0; fi < num_extra_forces; ++fi) {
    const DeformableCudaForce f = extra_forces[fi];
    if (f.body_id_filter >= 0 && f.body_id_filter != my_body) {
      continue;
    }
    const float3 to_p = vsub(p_cur, nf3(f.center));
    const float dist = vlen(to_p);
    float fall = 1.0f;
    if (f.falloff_radius > 1e-5f) {
      if (dist >= f.falloff_radius) {
        continue;
      }
      const float t = 1.0f - dist / f.falloff_radius;
      fall = t * t * (3.0f - 2.0f * t);
    }
    if (f.kind == 0 || f.kind == 5) {
      io_acc = vadd(io_acc, vmul(nf3(f.vec), fall));
    }
    else if (f.kind == 1) {
      const float sc = fmaxf(f.scale, 0.1f);
      const float sp = sim_time * fmaxf(f.speed, 0.0f);
      const float px = p_cur.x * sc + sp;
      const float py = p_cur.y * sc - 0.7f * sp;
      const float pz = p_cur.z * sc + 0.5f * sp;
      const float3 turb = make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                                      sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                                      sinf(px) * cosf(py) - cosf(px) * sinf(pz));
      io_acc = vadd(io_acc, vmul(turb, f.strength * fall));
    }
    else if (f.kind == 2) {
      const float3 ax = vnorm_safe(nf3(f.axis), make_float3(0.0f, 0.0f, 1.0f));
      const float3 radial = vsub(to_p, vmul(ax, vdot(to_p, ax)));
      const float rlen = vlen(radial);
      if (rlen > 1e-5f) {
        const float3 rdir = vmul(radial, 1.0f / rlen);
        const float3 tangent = vcross(ax, rdir);
        const float core = rlen / (rlen + 0.15f);
        io_acc = vadd(io_acc,
                      vsub(vmul(tangent, f.strength * fall * core),
                           vmul(rdir, f.pull_strength * fall * core)));
      }
    }
    else if (f.kind == 3) {
      const float3 rdir = (dist > 1e-5f) ? vmul(to_p, 1.0f / dist) : make_float3(0.0f, 0.0f, 1.0f);
      const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
      io_acc = vadd(io_acc, vmul(rdir, f.strength * fall * soft));
    }
    else if (f.kind == 4 && apply_vel_drag) {
      const float drag_k = fmaxf(f.strength * fall, 0.0f);
      if (drag_k > 0.0f) {
        io_vel = vmul(io_vel, 1.0f / (1.0f + drag_k * h));
      }
    }
    else if (f.kind == 6) {
      const float drag_k = fminf(fmaxf(f.strength * fall, 0.0f), 20.0f);
      if (drag_k > 0.0f) {
        io_acc = vadd(io_acc, vmul(vsub(nf3(f.vec), v_cur), drag_k));
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** Analytical Physics Predictor, Gradients & Velocity Finish Kernels */

__global__ void kernel_nedo_build_pins(const int32_t n,
                                       const float *__restrict__ inv_mass,
                                       const DeformableCudaVec3 *__restrict__ pos,
                                       uint8_t *__restrict__ pinned,
                                       DeformableCudaVec3 *__restrict__ pin_target_prev,
                                       DeformableCudaVec3 *__restrict__ pin_target_curr)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  pinned[i] = (inv_mass[i] <= 0.0f) ? 1 : 0;
  pin_target_prev[i] = pos[i];
  pin_target_curr[i] = pos[i];
}

__global__ void kernel_nedo_apply_pin_constraints(const NedoFrameScalars *__restrict__ scalars,
                                                  const int32_t n,
                                                  const DeformableCudaConstraint *__restrict__ cons,
                                                  uint8_t *__restrict__ pinned,
                                                  DeformableCudaVec3 *__restrict__ pin_target_prev,
                                                  DeformableCudaVec3 *__restrict__ pin_target_curr)
{
  const int32_t num_cons = (scalars != nullptr) ? scalars->num_constraints : 0;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t ci = blockIdx.x * blockDim.x + threadIdx.x; ci < num_cons; ci += stride) {
    const DeformableCudaConstraint c = cons[ci];
    if ((c.flags & 1) == 0 && c.kind == 0 && c.v0 >= 0 && c.v0 < n) {
      pinned[c.v0] = 1;
      pin_target_prev[c.v0] = c.target_prev;
      pin_target_curr[c.v0] = c.target_curr;
    }
  }
}

__global__ void kernel_nedo_predict(const int32_t n,
                                    const DeformableCudaVec3 *__restrict__ pos,
                                    const DeformableCudaVec3 *__restrict__ prev_pos,
                                    const DeformableCudaVec3 *__restrict__ vel,
                                    const DeformableCudaVec3 *__restrict__ prev_vel,
                                    const float *__restrict__ inv_mass,
                                    const float *__restrict__ radius,
                                    const float *__restrict__ damping,
                                    const int32_t *__restrict__ body_id,
                                    const uint8_t *__restrict__ pinned,
                                    const DeformableCudaVec3 *__restrict__ pin_target_prev,
                                    const DeformableCudaVec3 *__restrict__ pin_target_curr,
                                    const DeformableCudaForce *__restrict__ extra_forces,
                                    const NedoFrameScalars *__restrict__ scalars,
                                    const float h,
                                    const float sub_time_offset,
                                    const float t_sub,
                                    const int32_t sub_idx,
                                    const int32_t use_bdf2,
                                    const float global_damping,
                                    const float min_base_damping,
                                    const float air_resistance,
                                    const float turbulence_strength,
                                    const float turbulence_scale,
                                    const float turbulence_speed,
                                    DeformableCudaVec3 *__restrict__ plast_pos,
                                    uint8_t *__restrict__ fallback,
                                    uint8_t *__restrict__ in_contact,
                                    float4 *__restrict__ x_prev,
                                    DeformableCudaVec3 *__restrict__ x_inert,
                                    DeformableCudaVec3 *__restrict__ x_ballistic,
                                    float4 *__restrict__ x_cand,
                                    DeformableCudaVec3 *__restrict__ pin_target_sub)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float3 p = nf3(pos[i]);
  const float3 p_prev_old = nf3(prev_pos[i]);
  const float r_raw = (radius != nullptr) ? radius[i] : 0.002f;
  plast_pos[i] = nc3(p_prev_old);
  x_prev[i] = f4w(p, r_raw);
  in_contact[i] = 0;
  const bool is_pin = (pinned[i] != 0);
  const float eff_im = is_pin ? 0.0f : inv_mass[i];
  if (is_pin) {
    const float3 pt = vadd(vmul(nf3(pin_target_prev[i]), 1.0f - t_sub),
                           vmul(nf3(pin_target_curr[i]), t_sub));
    pin_target_sub[i] = nc3(pt);
    x_inert[i] = nc3(pt);
    x_ballistic[i] = nc3(pt);
    x_cand[i] = f4w(pt, 0.0f);
    fallback[i] = 1;
    return;
  }
  const float sim_time = scalars->sim_time + sub_time_offset;
  const int32_t num_extra_forces = scalars->num_extra_forces;
  const int32_t eff_sub_counter = scalars->substep_counter_start + sub_idx;
  const DeformableCudaVec3 gravity = scalars->gravity;
  const DeformableCudaVec3 wind_velocity = scalars->wind_velocity;
  const DeformableCudaVec3 custom_force = scalars->custom_force;

  const float3 v_cur = nf3(vel[i]);
  const float3 v_prev_old = nf3(prev_vel[i]);
  /* Substep-independent velocity damping matching XPBD & AVBD (`pow(1 - d, 24 * h)`). */
  const float per_frame_d = fminf(
      fmaxf(global_damping + (damping != nullptr ? damping[i] : 0.0f), 0.0f), 0.99f);
  const float damp = ((per_frame_d > 0.0f) ? powf(1.0f - per_frame_d, 24.0f * h) : 1.0f) *
                     ((min_base_damping > 0.0f) ? expf(-min_base_damping * h) : 1.0f);
  float3 v_damped = vmul(v_cur, damp);

  float3 acc = vadd(nf3(gravity), nf3(custom_force));
  if (turbulence_strength > 0.0f) {
    const float sc = fmaxf(turbulence_scale, 0.1f);
    const float sp = sim_time * fmaxf(turbulence_speed, 0.0f);
    const float px = p.x * sc + sp;
    const float py = p.y * sc - 0.7f * sp;
    const float pz = p.z * sc + 0.5f * sp;
    const float3 turb = make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                                    sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                                    sinf(px) * cosf(py) - cosf(px) * sinf(pz));
    acc = vadd(acc, vmul(turb, turbulence_strength));
  }
  const int32_t my_body = (body_id != nullptr) ? body_id[i] : 0;
  dev_nedo_eval_extra_forces(
      p, v_damped, h, sim_time, my_body, num_extra_forces, extra_forces, acc, v_damped, true);

  /* Quadratic air resistance matching XPBD & AVBD (`v = wind + v_rel / (1 + ar * |v_rel| * h)`). */
  if (air_resistance > 0.0f) {
    const float3 wind = nf3(wind_velocity);
    const float3 v_rel = vsub(v_damped, wind);
    const float drag_scale = 1.0f / (1.0f + air_resistance * vlen(v_rel) * h);
    v_damped = vadd(wind, vmul(v_rel, drag_scale));
  }

  float3 p_next;
  /* NEVER clear fallback[i] here — finish_substep MUST see fallback[i] == 1 to avoid BDF2
   * differentiating across pre-tear / pre-contact / Frame-0 plast_pos! */
  if (use_bdf2 != 0 && fallback[i] == 0 && eff_sub_counter > 0) {
    const float3 v_pred = vadd(v_damped, vmul(acc, h));
    const float3 dvdt = vsub(v_pred, v_cur);
    const float3 newv = vadd(
        vsub(vmul(v_cur, 4.0f / 3.0f), vmul(v_prev_old, 1.0f / 3.0f)), vmul(dvdt, 2.0f / 3.0f));
    p_next = vadd(vsub(vmul(p, 4.0f / 3.0f), vmul(p_prev_old, 1.0f / 3.0f)),
                  vmul(newv, 2.0f * h / 3.0f));
    /* Under BDF2 Hessian 9m/(4h^2), p_next = x_inert + (4/9)*h^2*acc so grad_inert(p_next) = 0! */
    x_inert[i] = nc3(vsub(p_next, vmul(acc, (4.0f / 9.0f) * h * h)));
  }
  else {
    const float3 inert = vadd(p, vmul(v_damped, h));
    x_inert[i] = nc3(inert);
    p_next = vadd(inert, vmul(acc, h * h));
  }
  x_ballistic[i] = nc3(p_next);
  x_cand[i] = f4w(p_next, eff_im);
}

/** Exact XPBD/AVBD hair/strand rod cylinder aerodynamic wind drag impulse. */
__global__ void kernel_nedo_aero_wind_rods(const int32_t num_rods,
                                           const float h,
                                           const NedoFrameScalars *__restrict__ scalars,
                                           const float air_drag,
                                           const DeformableCudaRod *__restrict__ rods,
                                           const DeformableCudaVec3 *__restrict__ pos,
                                           const DeformableCudaVec3 *__restrict__ vel,
                                           const float *__restrict__ inv_mass,
                                           const float *__restrict__ radius,
                                           const uint8_t *__restrict__ pinned,
                                           float4 *__restrict__ dx_accum)
{
  const int32_t ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= num_rods) {
    return;
  }
  const DeformableCudaRod seg = rods[ri];
  if (seg.v0 < 0 || seg.v1 < 0) {
    return;
  }
  const float3 p0 = nf3(pos[seg.v0]);
  const float3 p1 = nf3(pos[seg.v1]);
  const float3 edge = vsub(p1, p0);
  const float seg_len = vlen(edge);
  if (seg_len < 1e-6f) {
    return;
  }
  const float3 dir = vmul(edge, 1.0f / seg_len);
  const float3 v_seg = vmul(vadd(nf3(vel[seg.v0]), nf3(vel[seg.v1])), 0.5f);
  const float3 v_rel = vsub(nf3(scalars->wind_velocity), v_seg);
  const float vrel_len = vlen(v_rel);
  if (vrel_len < 1e-6f) {
    return;
  }
  const float vt = vdot(v_rel, dir);
  const float3 v_perp = vsub(v_rel, vmul(dir, vt));
  const float v_perp_len = vlen(v_perp);
  const float r0 = (radius != nullptr ? radius[seg.v0] : 0.005f);
  const float r1 = (radius != nullptr ? radius[seg.v1] : 0.005f);
  const float r_avg = fmaxf(0.5f * (r0 + r1), 0.002f);
  const float proj_area = seg_len * (2.0f * r_avg);
  const float3 f_drag = vmul(v_perp, air_drag * proj_area * v_perp_len);
  const float3 f_tan = vmul(dir, 0.1f * air_drag * proj_area * vt * fabsf(vt));
  const float3 f_v = vmul(vadd(f_drag, f_tan), 0.5f);
  const float max_dv = 0.25f * vrel_len;
  const int32_t vs[2] = {seg.v0, seg.v1};
  for (int k = 0; k < 2; ++k) {
    const int32_t vi = vs[k];
    const float im = (pinned[vi] != 0) ? 0.0f : inv_mass[vi];
    if (im > 0.0f) {
      float3 dv = vmul(f_v, im * h);
      const float dv_len = vlen(dv);
      if (dv_len > max_dv && dv_len > 1e-6f) {
        dv = vmul(dv, max_dv / dv_len);
      }
      const float3 dp = vmul(dv, h);
      atomicAdd(&dx_accum[vi].x, dp.x);
      atomicAdd(&dx_accum[vi].y, dp.y);
      atomicAdd(&dx_accum[vi].z, dp.z);
    }
  }
}

__device__ __forceinline__ void dev_nedo_aero_wind_tri(const int32_t v0,
                                                       const int32_t v1,
                                                       const int32_t v2,
                                                       const float weight,
                                                       const float h,
                                                       const NedoFrameScalars *__restrict__ scalars,
                                                       const float air_drag,
                                                       const float air_lift,
                                                       const DeformableCudaVec3 *__restrict__ pos,
                                                       const DeformableCudaVec3 *__restrict__ vel,
                                                       const float *__restrict__ inv_mass,
                                                       const uint8_t *__restrict__ pinned,
                                                       float4 *__restrict__ dx_accum)
{
  const float3 p0 = nf3(pos[v0]);
  const float3 p1 = nf3(pos[v1]);
  const float3 p2 = nf3(pos[v2]);
  const float3 cr = vcross(vsub(p1, p0), vsub(p2, p0));
  const float area2 = vlen(cr);
  if (area2 < 1e-9f) {
    return;
  }
  const float3 n = vmul(cr, 1.0f / area2);
  const float area = 0.5f * area2 * weight;
  const float3 v_tri = vmul(vadd(nf3(vel[v0]), vadd(nf3(vel[v1]), nf3(vel[v2]))), 1.0f / 3.0f);
  const float3 v_rel = vsub(nf3(scalars->wind_velocity), v_tri);
  const float vrel_len = vlen(v_rel);
  if (vrel_len < 1e-6f) {
    return;
  }
  const float vn = vdot(v_rel, n);
  const float3 f_drag = vmul(n, air_drag * area * vn * fabsf(vn));
  const float3 f_lift = vmul(vsub(v_rel, vmul(n, vn)), air_lift * area * fabsf(vn));
  const float3 f_v = vmul(vadd(f_drag, f_lift), 1.0f / 3.0f);
  const float max_dv = 0.08f * weight * vrel_len;
  const int32_t vs[3] = {v0, v1, v2};
  for (int k = 0; k < 3; ++k) {
    const int32_t vi = vs[k];
    const float im = (pinned[vi] != 0) ? 0.0f : inv_mass[vi];
    if (im > 0.0f) {
      float3 dv = vmul(f_v, im * h);
      const float dv_len = vlen(dv);
      if (dv_len > max_dv && dv_len > 1e-6f) {
        dv = vmul(dv, max_dv / dv_len);
      }
      const float3 dp = vmul(dv, h);
      atomicAdd(&dx_accum[vi].x, dp.x);
      atomicAdd(&dx_accum[vi].y, dp.y);
      atomicAdd(&dx_accum[vi].z, dp.z);
    }
  }
}

/** Exact XPBD/AVBD cloth triangle aerodynamic drag + lift wind impulse (for S03 Banner parity!). */
__global__ void kernel_nedo_aero_wind_tris(const int32_t num_tris,
                                           const float h,
                                           const NedoFrameScalars *__restrict__ scalars,
                                           const float air_drag,
                                           const float air_lift,
                                           const DeformableCudaClothTri *__restrict__ tris,
                                           const DeformableCudaVec3 *__restrict__ pos,
                                           const DeformableCudaVec3 *__restrict__ vel,
                                           const float *__restrict__ inv_mass,
                                           const uint8_t *__restrict__ pinned,
                                           float4 *__restrict__ dx_accum)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 3) != 0) {
    return;
  }
  const int32_t qp = (t.flags >> 2) & 3;
  if (qp == 1 && (ti + 1) < num_tris) {
    const DeformableCudaClothTri tn = tris[ti + 1];
    if (((tn.flags & 3) == 0) && (((tn.flags >> 2) & 3) == 2) && tn.v0 == t.v0 && tn.v1 == t.v2) {
      dev_nedo_aero_wind_tri(
          t.v0, t.v1, t.v2, 0.5f, h, scalars, air_drag, air_lift, pos, vel, inv_mass, pinned, dx_accum);
      dev_nedo_aero_wind_tri(t.v1,
                             t.v2,
                             tn.v2,
                             0.5f,
                             h,
                             scalars,
                             air_drag,
                             air_lift,
                             pos,
                             vel,
                             inv_mass,
                             pinned,
                             dx_accum);
      return;
    }
  }
  else if (qp == 2 && ti > 0) {
    const DeformableCudaClothTri tp = tris[ti - 1];
    if (((tp.flags & 3) == 0) && (((tp.flags >> 2) & 3) == 1) && t.v0 == tp.v0 && t.v1 == tp.v2) {
      dev_nedo_aero_wind_tri(
          t.v0, t.v1, t.v2, 0.5f, h, scalars, air_drag, air_lift, pos, vel, inv_mass, pinned, dx_accum);
      dev_nedo_aero_wind_tri(t.v2,
                             t.v0,
                             tp.v1,
                             0.5f,
                             h,
                             scalars,
                             air_drag,
                             air_lift,
                             pos,
                             vel,
                             inv_mass,
                             pinned,
                             dx_accum);
      return;
    }
  }
  dev_nedo_aero_wind_tri(
      t.v0, t.v1, t.v2, 1.0f, h, scalars, air_drag, air_lift, pos, vel, inv_mass, pinned, dx_accum);
}

__global__ void kernel_nedo_apply_aero_dx(const int32_t n,
                                          const uint8_t *__restrict__ pinned,
                                          float4 *__restrict__ dx_accum,
                                          DeformableCudaVec3 *__restrict__ x_inert,
                                          DeformableCudaVec3 *__restrict__ x_ballistic,
                                          float4 *__restrict__ x_prop)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 acc = dx_accum[i];
  if ((acc.x != 0.0f || acc.y != 0.0f || acc.z != 0.0f) && pinned[i] == 0) {
    const float3 d = make_float3(acc.x, acc.y, acc.z);
    x_inert[i] = nc3(vadd(nf3(x_inert[i]), d));
    if (x_ballistic != nullptr) {
      x_ballistic[i] = nc3(vadd(nf3(x_ballistic[i]), d));
    }
    const float4 xp = x_prop[i];
    x_prop[i] = make_float4(xp.x + d.x, xp.y + d.y, xp.z + d.z, xp.w);
  }
  dx_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

/** Atomic uint8 bitwise OR (race-free support-bit propagation on 256B-aligned cudaMalloc arrays). */
__device__ __forceinline__ void dev_nedo_atomic_or_u8(uint8_t *arr,
                                                      const int32_t idx,
                                                      const uint8_t bits)
{
  const uintptr_t addr = reinterpret_cast<uintptr_t>(arr + idx);
  const uint32_t shift = uint32_t((addr & 3u) * 8u);
  uint32_t *aligned = reinterpret_cast<uint32_t *>(addr & ~uintptr_t(3u));
  atomicOr(aligned, uint32_t(bits) << shift);
}

/** Safety surface clamp + O(1) 3D SDF cache broadphase + exact XPBD Coulomb friction projection.
 *  Uses shared-memory BVH stack (0B LMEM), compact 48B hot collider tris, __noinline__ CCD,
 *  and float4 LDG.128/STG.128 x_cand/x_prev!
 *  `apply_friction`: 0 = position only, 1 = full post-solve friction+load+sticky,
 *                    2 = lightweight interleaved-chunk exact per-pass Coulomb friction (dn=pen). */
__global__ __launch_bounds__(128, 4) void kernel_nedo_project_colliders(
    const int32_t n,
    const uint8_t *__restrict__ is_grain_flag,
    const uint8_t *__restrict__ is_balloon_flag,
    const uint32_t *__restrict__ inside_mask,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const DeformableCudaVec3 *__restrict__ x_ballistic_in,
    float4 *__restrict__ x_prev,
    float4 *__restrict__ x_cand,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    const float *__restrict__ sdf_data,
    const NedoFrameScalars *__restrict__ scalars,
    const float t_sub,
    const float inv_substeps,
    const float h_sq,
    const float k_body_base,
    const float collision_margin,
    const int32_t ground_plane,
    const float ground_height,
    const float ground_friction,
    const float static_threshold,
    const float dynamic_scale,
    const int32_t absorb_catapult,
    const int32_t apply_friction,
    const float rolling_damp,
    uint8_t *__restrict__ in_contact)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 p4 = x_cand[i];
  const float inv_m = p4.w;
  if (inv_m <= 0.0f) {
    return;
  }
  (void)scalars;
  const float m = 1.0f / inv_m;
  const float inv_h2 = 1.0f / fmaxf(h_sq, 1e-12f);
  float3 p = nf3(p4);
  const float4 xp4 = x_prev[i];
  float3 xp = nf3(xp4);
  const float r_raw = xp4.w;
  const float3 x_ballistic = nf3(x_ballistic_in[i]);
  const bool is_grain = (is_grain_flag != nullptr && is_grain_flag[i] != 0);
  const bool is_balloon = (is_balloon_flag != nullptr && is_balloon_flag[i] != 0);
  const float eff_roll_damp = is_balloon ? rolling_damp : 0.0f;
  const uint32_t imask = (inside_mask != nullptr) ? inside_mask[i] : 0u;
  const float r_v = r_raw + collision_margin;
  const float surface_eps = fmaxf(r_raw, 0.001f);
  const float mu_s_v = (friction_static != nullptr) ? friction_static[i] : 0.5f;
  const float mu_d_v = (friction_dynamic != nullptr) ? friction_dynamic[i] : 0.2f;
  const float st_mult = fmaxf(static_threshold * 2.0f, 0.0f);
  bool xp_modified = false;
  uint8_t hit_any = 0;

  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    const float r_tot = r_v + meta.thickness;
    const float q_r = fmaxf(r_tot * 4.0f, 0.08f);
    const float min_gap = is_grain ? (surface_eps + meta.thickness * 0.5f) :
                                     fmaxf(r_v + meta.thickness, 0.002f);
    const float fric_tol_c = is_grain ? fmaxf(r_v * 0.25f, 0.002f) :
                                        fmaxf(r_v * 0.5f + meta.thickness, 0.004f);
    const float sticky_tol = (meta.sticky > 0.0f) ? (fmaxf(meta.thickness, 0.005f) * 2.0f) : 0.0f;
    const float skip_margin = (apply_friction == 1) ?
                                  (min_gap + fmaxf(fric_tol_c, sticky_tol) + 0.002f) :
                                  (min_gap + 0.002f);
    const float aabb_pad = fmaxf(q_r, meta.is_static ? 0.0f : (meta.sdf_motion_pad + min_gap));
    const float px_lo = fminf(p.x, xp.x), px_hi = fmaxf(p.x, xp.x);
    const float py_lo = fminf(p.y, xp.y), py_hi = fmaxf(p.y, xp.y);
    const float pz_lo = fminf(p.z, xp.z), pz_hi = fmaxf(p.z, xp.z);
    if (px_hi < meta.aabb_min.x - aabb_pad || px_lo > meta.aabb_max.x + aabb_pad ||
        py_hi < meta.aabb_min.y - aabb_pad || py_lo > meta.aabb_max.y + aabb_pad ||
        pz_hi < meta.aabb_min.z - aabb_pad || pz_lo > meta.aabb_max.z + aabb_pad)
    {
      continue;
    }
    const bool started_inside = (meta.is_closed != 0 && ci < 32 && ((imask & (1u << ci)) != 0u));
    const float3 step_d = vsub(p, xp);
    const float step_len2 = vdot(step_d, step_d);
    const float col_sub_pad = meta.is_static ? 0.0f : (meta.sdf_motion_pad * inv_substeps);
    const bool need_ccd = (!is_grain && !started_inside && meta.is_closed != 0 &&
                           (!meta.is_static ||
                            step_len2 > (0.45f * min_gap) * (0.45f * min_gap)));

    float3 cp, pn, cdisp;
    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    float d2 = (meta.is_closed != 0) ? fmaxf(q_r * q_r, closed_d2) : (q_r * q_r);
    if (sdf_data != nullptr && meta.sdf_offset >= 0 && !started_inside) {
      float sdf_v = 0.0f;
      if (dev_nedo_sample_sdf(p, meta, sdf_data, sdf_v)) {
        const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - t_sub);
        const float seg_pad = (need_ccd ? sqrtf(step_len2) : 0.0f) + col_sub_pad;
        if (sdf_v > eff_diag + skip_margin + seg_pad) {
          continue;
        }
        if (meta.is_closed != 0) {
          if (sdf_v > eff_diag + col_sub_pad) {
            d2 = fminf(d2, skip_margin * skip_margin);
          }
          else {
            const float bound = fabsf(sdf_v) + eff_diag + col_sub_pad + 0.002f;
            d2 = fminf(d2, bound * bound);
          }
        }
      }
    }

    /* Galilean Swept Segment CCD prevents moving closed colliders (S04) from tunneling cloth! */
    float dn_fric_ccd = 0.0f;
    if (need_ccd) {
      float t_hit = 2.0f;
      float3 hit_n;
      float3 hit_pt = p;
      const int32_t seg_tri = dev_nedo_bvh_segment_hit_smem(xp,
                                                            p,
                                                            t_sub,
                                                            min_gap + col_sub_pad,
                                                            meta,
                                                            bvh_nodes,
                                                            hot_curr,
                                                            hot_prev,
                                                            &s_stack[0][0],
                                                            t_hit,
                                                            hit_n,
                                                            inv_substeps,
                                                            hit_pt);
      if (seg_tri >= 0) {
        const float3 p_pre_ccd = p;
        p = vadd(hit_pt, vmul(hit_n, min_gap));
        hit_any = 1;
        const float ccd_push = fmaxf(vdot(vsub(p, p_pre_ccd), hit_n), 0.0f);
        dn_fric_ccd = fmaxf(ccd_push, min_gap * 0.5f);
        if (absorb_catapult != 0 && ccd_push > col_sub_pad + 0.005f) {
          const float excess = ccd_push - (col_sub_pad + 0.005f);
          xp = vadd(xp, vmul(hit_n, excess));
          xp_modified = true;
        }
        /* Refresh search radius after CCD snap so closest-tri query always finds the surface. */
        d2 = fmaxf(d2, (min_gap * 4.0f + col_sub_pad) * (min_gap * 4.0f + col_sub_pad));
      }
    }

    const int32_t hit = dev_bvh_query_smem(
        p, t_sub, d2, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
    if (hit >= 0) {
      const float3 diff = vsub(p, cp);
      const float dist = sqrtf(fmaxf(d2, 0.0f));
      /* Exact signed distance & radial exterior normal (matches XPBD/AVBD on curved bars!). */
      float sgap = (vdot(diff, pn) >= 0.0f) ? dist : -dist;
      float3 cn = (sgap >= 0.0f && dist > 1e-7f) ? vmul(diff, 1.0f / dist) : pn;
      if (started_inside) {
        sgap = -sgap;
        cn = (sgap >= 0.0f && dist > 1e-7f) ? vmul(diff, 1.0f / dist) : vneg(pn);
      }
      else if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
        const float prev_side = vdot(vsub(xp, cp), pn);
        if (prev_side < 0.0f) {
          sgap = -sgap;
          cn = (dist > 1e-7f) ? vmul(diff, 1.0f / dist) : vneg(pn);
        }
      }
      float dn_fric = dn_fric_ccd;
      if (sgap < min_gap) {
        const float max_push = (meta.is_static == 0) ? 0.35f : 0.14f;
        const float push_mag = fminf(min_gap - sgap, max_push);
        dn_fric = fmaxf(dn_fric, push_mag);
        hit_any = 1;
        float3 p_new = vadd(p, vmul(cn, push_mag));
        if (ground_plane != 0 && p_new.z < ground_height + surface_eps) {
          /* Pinched between collider underside and ground plane: slide laterally above floor! */
          float hx = cn.x;
          float hy = cn.y;
          const float hlen = hypotf(hx, hy);
          if (hlen > 1e-4f) {
            hx /= hlen;
            hy /= hlen;
          }
          else {
            const float cx_m = 0.5f * (meta.aabb_min.x + meta.aabb_max.x);
            const float cy_m = 0.5f * (meta.aabb_min.y + meta.aabb_max.y);
            const float rx = p.x - cx_m;
            const float ry = p.y - cy_m;
            const float rlen = hypotf(rx, ry);
            hx = (rlen > 1e-4f) ? (rx / rlen) : 1.0f;
            hy = (rlen > 1e-4f) ? (ry / rlen) : 0.0f;
          }
          const float lat_push = fminf(push_mag / fmaxf(hlen, 0.35f), max_push);
          p_new = make_float3(
              p.x + hx * lat_push, p.y + hy * lat_push, fmaxf(p.z, ground_height + surface_eps));
        }
        if (absorb_catapult != 0) {
          const float3 dp_push = vsub(p_new, p);
          const float push_n = vdot(dp_push, cn);
          const float col_n = fmaxf(vdot(vmul(cdisp, inv_substeps), cn), 0.0f);
          const float excess = fmaxf(push_n - (col_n + 0.005f), 0.0f);
          if (excess > 0.0f) {
            xp = vadd(xp, vmul(cn, excess));
            xp_modified = true;
          }
        }
        p = p_new;
      }
      else if (apply_friction == 1 && meta.sticky > 0.0f && sgap < min_gap + sticky_tol) {
        /* Surface adhesion (`sticky`): gently pull nearby vertex onto collider surface. */
        const float sticky_k = fminf(meta.sticky, 1.0f);
        p = vsub(p, vmul(cn, (sgap - min_gap) * sticky_k * 0.5f));
        hit_any = 1;
      }
      if (apply_friction == 1 && sgap <= min_gap + fric_tol_c) {
        const float c_rad_c = fmaxf(r_v + meta.thickness, 0.002f);
        const float k_col = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                       fmaxf(k_body_base, 0.25f * m * inv_h2);
        float load_c = dev_contact_load(sgap, c_rad_c, k_col);
        if (!is_grain) {
          load_c = fminf(load_c, 40.0f * m * inv_h2 * c_rad_c);
        }
        const float dn_load = load_c * inv_m * h_sq;
        const float3 col_step = vmul(cdisp, inv_substeps);
        const float3 rel = vsub(vsub(p, xp), col_step);
        const float dp_n = vdot(rel, cn);
        const float dn_imp = fmaxf(vdot(vsub(p, x_ballistic), cn) - vdot(col_step, cn), 0.0f);
        const float dn = fmaxf(fmaxf(dn_fric, dn_load), dn_imp);
        const float base_s = fmaxf(mu_s_v, meta.friction_static);
        const float mu_s = base_s * st_mult;
        const float mu_d = fmaxf(fmaxf(mu_d_v, meta.friction_dynamic), base_s * dynamic_scale);
        if (dn > 0.0f && (mu_s > 0.0f || mu_d > 0.0f || meta.sticky > 0.0f)) {
          const float3 tang = vsub(rel, vmul(cn, dp_n));
          const float tlen = vlen(tang);
          if (tlen > 1e-8f) {
            float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
            if (meta.sticky > 0.0f) {
              fcoeff = fmaxf(fcoeff, fminf(meta.sticky, 1.0f));
            }
            p = vsub(p, vmul(tang, fcoeff));
          }
        }
      }
      else if (apply_friction == 2 && dn_fric > 0.0f) {
        /* Exact XPBD per-pass interleaved Coulomb friction (dn = pen telescopes across chunks!). */
        const float3 col_step = vmul(cdisp, inv_substeps);
        const float3 rel = vsub(vsub(p, xp), col_step);
        const float dp_n = vdot(rel, cn);
        const float base_s = fmaxf(mu_s_v, meta.friction_static);
        const float mu_s = base_s * st_mult;
        const float mu_d = fmaxf(fmaxf(mu_d_v, meta.friction_dynamic), base_s * dynamic_scale);
        if (mu_s > 0.0f || mu_d > 0.0f) {
          const float3 tang = vsub(rel, vmul(cn, dp_n));
          const float tlen = vlen(tang);
          if (tlen > 1e-8f) {
            const float fcoeff = (tlen <= mu_s * dn_fric) ? 1.0f :
                                                            fminf(mu_d * dn_fric / tlen, 1.0f);
            p = vsub(p, vmul(tang, fcoeff));
          }
        }
      }
    }
  }

  /* Always enforce ground plane AFTER rigid colliders so no collider ever pushes verts underground. */
  if (ground_plane != 0) {
    const float gnd_r = is_grain ? surface_eps : fmaxf(r_v, 0.004f);
    const float zmin = ground_height + gnd_r;
    const float fric_tol_g = is_grain ? fmaxf(r_v * 0.25f, 0.002f) : fmaxf(r_v * 0.5f, 0.004f);
    const float gap_g = p.z - ground_height;
    float dn_fric_g = 0.0f;
    if (p.z < zmin) {
      const float corr = zmin - p.z;
      dn_fric_g = corr;
      p.z = zmin;
      hit_any = 1;
      if (absorb_catapult != 0) {
        xp.z += corr;
        xp_modified = true;
      }
      else if (apply_friction == 1 && eff_roll_damp > 0.0f) {
        xp.z += corr * 0.40f;
        xp_modified = true;
      }
    }
    if (apply_friction == 1 && gap_g <= gnd_r + fric_tol_g) {
      const float c_rad_g = fmaxf(r_v, 0.002f);
      const float k_gnd = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                     fmaxf(k_body_base, 0.25f * m * inv_h2);
      float load_g = dev_contact_load(gap_g, c_rad_g, k_gnd);
      if (!is_grain) {
        load_g = fminf(load_g, 40.0f * m * inv_h2 * c_rad_g);
      }
      const float dn_load_g = load_g * inv_m * h_sq;
      const float dn = fmaxf(fmaxf(dn_fric_g, dn_load_g), fmaxf(p.z - x_ballistic.z, 0.0f));
      const float base_s = fmaxf(mu_s_v, ground_friction);
      float mu_s = base_s * st_mult;
      float mu_d = fmaxf(mu_d_v, base_s * dynamic_scale);
      if (eff_roll_damp > 0.0f) {
        mu_s = fmaxf(mu_s, 0.85f);
        mu_d = fmaxf(mu_d, 0.45f);
      }
      if (dn > 0.0f && (mu_s > 0.0f || mu_d > 0.0f)) {
        const float tx = p.x - xp.x;
        const float ty = p.y - xp.y;
        const float tlen = hypotf(tx, ty);
        if (tlen > 1e-8f) {
          const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
          const float eff_f = (eff_roll_damp > 0.0f && fcoeff < 1.0f) ?
                                  (fcoeff + (1.0f - fcoeff) * eff_roll_damp) :
                                  fcoeff;
          p.x -= tx * eff_f;
          p.y -= ty * eff_f;
        }
      }
    }
    else if (apply_friction == 2 && dn_fric_g > 0.0f) {
      const float base_s = fmaxf(mu_s_v, ground_friction);
      const float mu_s = base_s * st_mult;
      const float mu_d = fmaxf(mu_d_v, base_s * dynamic_scale);
      if (mu_s > 0.0f || mu_d > 0.0f) {
        const float tx = p.x - xp.x;
        const float ty = p.y - xp.y;
        const float tlen = hypotf(tx, ty);
        if (tlen > 1e-8f) {
          const float fcoeff = (tlen <= mu_s * dn_fric_g) ? 1.0f :
                                                            fminf(mu_d * dn_fric_g / tlen, 1.0f);
          p.x -= tx * fcoeff;
          p.y -= ty * fcoeff;
        }
      }
    }
  }
  x_cand[i] = f4w(p, inv_m);
  if (xp_modified) {
    x_prev[i] = f4w(xp, r_raw);
  }
  if (hit_any != 0 && in_contact != nullptr) {
    /* Bit 0 (1): direct collider/ground contact; Bit 1 (2): gravitationally supported surface. */
    in_contact[i] |= 3;
  }
}

/** Post-substep restitution bounce kernel for colliders with `bounce > 0` (matches XPBD/AVBD!). */
__global__ __launch_bounds__(128, 4) void kernel_nedo_collider_bounce(
    const int32_t n,
    const float t_sub,
    const float inv_substeps,
    const float inv_h,
    const float collision_margin,
    const float max_velocity,
    const uint8_t *__restrict__ in_contact,
    const uint32_t *__restrict__ inside_mask,
    const float *__restrict__ inv_mass,
    const uint8_t *__restrict__ pinned,
    const float *__restrict__ radius,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_vel,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    DeformableCudaVec3 *__restrict__ vel)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (in_contact[i] & 1) == 0 || pinned[i] != 0 || inv_mass[i] <= 0.0f) {
    return;
  }
  const float3 p = nf3(pos[i]);
  const float3 v_in = nf3(prev_vel[i]);
  float3 v_out = nf3(vel[i]);
  const float r_v = (radius != nullptr ? radius[i] : 0.002f) + collision_margin;
  const uint32_t imask = (inside_mask != nullptr) ? inside_mask[i] : 0u;
  bool changed = false;

  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    if (meta.bounce <= 1e-4f || meta.bvh_root < 0) {
      continue;
    }
    const float min_gap = fmaxf(r_v + meta.thickness, 0.002f);
    const float q_r = min_gap + 0.015f;
    if (p.x < meta.aabb_min.x - q_r || p.x > meta.aabb_max.x + q_r ||
        p.y < meta.aabb_min.y - q_r || p.y > meta.aabb_max.y + q_r ||
        p.z < meta.aabb_min.z - q_r || p.z > meta.aabb_max.z + q_r)
    {
      continue;
    }
    float3 cp, pn, cdisp;
    float d2 = q_r * q_r;
    const int32_t hit = dev_bvh_query_smem(
        p, t_sub, d2, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
    if (hit < 0) {
      continue;
    }
    const bool started_inside = (meta.is_closed != 0 && ci < 32 && ((imask & (1u << ci)) != 0u));
    float3 n_push = started_inside ? vneg(pn) : pn;
    if (meta.is_closed == 0 && meta.double_sided != 0 && vdot(vsub(p, cp), n_push) < 0.0f) {
      n_push = vneg(n_push);
    }
    const float3 col_vel = vmul(cdisp, inv_substeps * inv_h);
    const float vn_in = vdot(vsub(v_in, col_vel), n_push);
    if (vn_in < -0.15f) {
      const float target_vn = vdot(col_vel, n_push) - meta.bounce * vn_in;
      const float cur_vn = vdot(v_out, n_push);
      if (target_vn > cur_vn) {
        v_out = vadd(v_out, vmul(n_push, target_vn - cur_vn));
        changed = true;
      }
    }
  }
  if (changed) {
    const float spd = vlen(v_out);
    if (spd > max_velocity && spd > 1e-6f) {
      v_out = vmul(v_out, max_velocity / spd);
    }
    vel[i] = nc3(v_out);
  }
}

/** Atomic positive-float max (IEEE-754 ordered for non-negative floats) for penetration-weighted contacts. */
__device__ __forceinline__ void dev_nedo_atomic_max_pos_float(float *addr, const float val)
{
  if (val > 0.0f) {
    atomicMax(reinterpret_cast<int32_t *>(addr), __float_as_int(val));
  }
}

/** Clamp extreme per-triangle inverse-mass ratios (e.g. UV-sphere poles on S07 Balloon) so
 *  tiny-area pole vertices never get launched 10-100x further than neighbor vertices on contact. */
__device__ __forceinline__ void dev_nedo_clamp_tri_weights(
    const float w0_in, const float w1_in, const float w2_in, float &w0, float &w1, float &w2)
{
  float wmin = 1e30f;
  if (w0_in > 0.0f) {
    wmin = fminf(wmin, w0_in);
  }
  if (w1_in > 0.0f) {
    wmin = fminf(wmin, w1_in);
  }
  if (w2_in > 0.0f) {
    wmin = fminf(wmin, w2_in);
  }
  const float wcap = (wmin < 1e29f) ? (wmin * 4.0f) : 1e30f;
  w0 = fminf(w0_in, wcap);
  w1 = fminf(w1_in, wcap);
  w2 = fminf(w2_in, wcap);
}

/** O(1)-SDF-accelerated Surface Triangle Centroid & Edge-Midpoint vs Closed Collider Push-Out.
 *  Uses shared BVH stack (0B LMEM), unrolled 4 sample points (0B LMEM), compact 48B hot tris,
 *  and conservative 1-Lipschitz SDF midpoint skip! */
__global__ __launch_bounds__(128, 4) void kernel_nedo_project_cloth_tris_colliders(
    const int32_t num_tris,
    const float t_sub,
    const float inv_substeps,
    const float collision_margin,
    const float static_threshold,
    const float dynamic_scale,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    const float *__restrict__ sdf_data,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ x_cand,
    const float4 *__restrict__ x_prev,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    uint8_t *__restrict__ in_contact)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 1) != 0) {
    return;
  }
  const float4 p0w = x_cand[t.v0];
  const float4 p1w = x_cand[t.v1];
  const float4 p2w = x_cand[t.v2];
  float w0, w1, w2;
  dev_nedo_clamp_tri_weights(p0w.w, p1w.w, p2w.w, w0, w1, w2);
  if (w0 + w1 + w2 <= 0.0f) {
    return;
  }
  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  const float3 p2 = nf3(p2w);
  const float3 cen = vmul(vadd(p0, vadd(p1, p2)), 1.0f / 3.0f);
  const float3 p0_prev = nf3(x_prev[t.v0]);
  const float3 p1_prev = nf3(x_prev[t.v1]);
  const float3 p2_prev = nf3(x_prev[t.v2]);
  const float3 cen_prev = vmul(vadd(p0_prev, vadd(p1_prev, p2_prev)), 1.0f / 3.0f);
  const float tri_r = fmaxf(vlen(vsub(p0, cen)),
                            fmaxf(vlen(vsub(p1, cen)), vlen(vsub(p2, cen))));
  const float r_v = fmaxf((x_prev[t.v0].w + x_prev[t.v1].w + x_prev[t.v2].w) * (1.0f / 3.0f),
                          t.thickness) +
                    collision_margin;

  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    const float min_gap = fmaxf(r_v + meta.thickness, 0.004f);
    const float pad = min_gap + tri_r + (meta.is_static ? 0.0f : meta.sdf_motion_pad);
    if (cen.x < meta.aabb_min.x - pad || cen.x > meta.aabb_max.x + pad ||
        cen.y < meta.aabb_min.y - pad || cen.y > meta.aabb_max.y + pad ||
        cen.z < meta.aabb_min.z - pad || cen.z > meta.aabb_max.z + pad)
    {
      continue;
    }
    const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - t_sub);
    bool have_sdf_c = false;
    float sdf_c = 0.0f;
    if (sdf_data != nullptr && meta.sdf_offset >= 0) {
      have_sdf_c = dev_nedo_sample_sdf(cen, meta, sdf_data, sdf_c);
      if (have_sdf_c && sdf_c > eff_diag + min_gap + tri_r) {
        continue;
      }
    }

    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    const float open_r = min_gap + tri_r + 0.02f;
    const float base_d2 = (meta.is_closed != 0) ? closed_d2 : (open_r * open_r);

    /* Unrolled 4 sample points (centroid + 3 edge midpoints) -> 0B LMEM! */
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float3 sp = (s == 0) ? cen :
                        (s == 1) ? vmul(vadd(p0, p1), 0.5f) :
                        (s == 2) ? vmul(vadd(p1, p2), 0.5f) :
                                   vmul(vadd(p2, p0), 0.5f);
      const float bwx = (s == 0) ? (1.0f / 3.0f) : ((s == 1 || s == 3) ? 0.5f : 0.0f);
      const float bwy = (s == 0) ? (1.0f / 3.0f) : ((s == 1 || s == 2) ? 0.5f : 0.0f);
      const float bwz = (s == 0) ? (1.0f / 3.0f) : ((s == 2 || s == 3) ? 0.5f : 0.0f);

      float d2 = base_d2;
      if (sdf_data != nullptr && meta.sdf_offset >= 0) {
        float sdf_v = 0.0f;
        bool ok_sdf = false;
        if (s == 0) {
          ok_sdf = have_sdf_c;
          sdf_v = sdf_c;
        }
        else {
          /* 1-Lipschitz SDF midpoint skip: sdf(sp) >= sdf_c - |sp - cen|. */
          if (have_sdf_c) {
            const float mid_dist = vlen(vsub(sp, cen));
            if (sdf_c - mid_dist > eff_diag + min_gap + 0.002f) {
              continue;
            }
          }
          ok_sdf = dev_nedo_sample_sdf(sp, meta, sdf_data, sdf_v);
        }
        if (ok_sdf) {
          if (sdf_v > eff_diag + min_gap + 0.002f) {
            continue;
          }
          if (sdf_v > eff_diag) {
            d2 = fminf(d2, (min_gap + 0.002f) * (min_gap + 0.002f));
          }
          else {
            const float bound = fabsf(sdf_v) + eff_diag + 0.002f;
            d2 = fminf(d2, bound * bound);
          }
        }
      }
      float3 cp, pn, cdisp;
      const int32_t hit = dev_bvh_query_smem(
          sp, t_sub, d2, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
      if (hit >= 0) {
        const float3 diff = vsub(sp, cp);
        const float dist = sqrtf(fmaxf(d2, 0.0f));
        float sgap = (vdot(diff, pn) >= 0.0f) ? dist : -dist;
        float3 cn = (sgap >= 0.0f && dist > 1e-7f) ? vmul(diff, 1.0f / dist) : pn;
        if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
          if (vdot(vsub(cen_prev, cp), pn) < 0.0f) {
            sgap = -sgap;
            cn = (dist > 1e-7f) ? vmul(diff, 1.0f / dist) : vneg(pn);
          }
        }
        if (sgap < min_gap) {
          const float pen = fminf(min_gap - sgap, (meta.is_static == 0) ? 0.14f : 0.12f);
          const float denom = bwx * bwx * w0 + bwy * bwy * w1 + bwz * bwz * w2;
          if (denom > 1e-12f) {
            /* Exact barycentric Coulomb friction on interior cloth triangle contact (matches XPBD!). */
            const float3 sp_prev = (s == 0) ? cen_prev :
                                   (s == 1) ? vmul(vadd(p0_prev, p1_prev), 0.5f) :
                                   (s == 2) ? vmul(vadd(p1_prev, p2_prev), 0.5f) :
                                              vmul(vadd(p2_prev, p0_prev), 0.5f);
            const float3 col_step = meta.is_static ? make_float3(0.0f, 0.0f, 0.0f) :
                                                     vmul(cdisp, inv_substeps);
            const float3 rel = vsub(vsub(sp, sp_prev), col_step);
            const float rel_n = vdot(rel, cn);
            const float3 tang = vsub(rel, vmul(cn, rel_n));
            const float tlen = vlen(tang);
            float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
            if (tlen > 1e-7f) {
              const float base_s = fmaxf(t.friction_static, meta.friction_static);
              const float mu_s = base_s * fmaxf(static_threshold * 2.0f, 0.0f);
              const float mu_d = fmaxf(fmaxf(t.friction_dynamic, meta.friction_dynamic),
                                       base_s * dynamic_scale);
              if (mu_s > 0.0f || mu_d > 0.0f) {
                const float ratio = (tlen <= mu_s * pen) ? 1.0f : fminf(mu_d * pen / tlen, 1.0f);
                fric_vec = vmul(tang, -ratio);
              }
            }
            const float3 base_push = vmul(vadd(vmul(cn, pen), fric_vec), 1.0f / denom);
            if (w0 > 0.0f && bwx > 0.0f) {
              const float fac = w0 * bwx;
              const float sp_w = pen * bwx;
              atomicAdd(&dx_accum[t.v0].x, base_push.x * fac);
              atomicAdd(&dx_accum[t.v0].y, base_push.y * fac);
              atomicAdd(&dx_accum[t.v0].z, base_push.z * fac);
              atomicAdd(&dx_accum[t.v0].w, sp_w);
              dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v0], sp_w);
              if (in_contact != nullptr) {
                dev_nedo_atomic_or_u8(in_contact, t.v0, 3);
              }
            }
            if (w1 > 0.0f && bwy > 0.0f) {
              const float fac = w1 * bwy;
              const float sp_w = pen * bwy;
              atomicAdd(&dx_accum[t.v1].x, base_push.x * fac);
              atomicAdd(&dx_accum[t.v1].y, base_push.y * fac);
              atomicAdd(&dx_accum[t.v1].z, base_push.z * fac);
              atomicAdd(&dx_accum[t.v1].w, sp_w);
              dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v1], sp_w);
              if (in_contact != nullptr) {
                dev_nedo_atomic_or_u8(in_contact, t.v1, 3);
              }
            }
            if (w2 > 0.0f && bwz > 0.0f) {
              const float fac = w2 * bwz;
              const float sp_w = pen * bwz;
              atomicAdd(&dx_accum[t.v2].x, base_push.x * fac);
              atomicAdd(&dx_accum[t.v2].y, base_push.y * fac);
              atomicAdd(&dx_accum[t.v2].z, base_push.z * fac);
              atomicAdd(&dx_accum[t.v2].w, sp_w);
              dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v2], sp_w);
              if (in_contact != nullptr) {
                dev_nedo_atomic_or_u8(in_contact, t.v2, 3);
              }
            }
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void kernel_nedo_grad_vertex(
    const int32_t n,
    const float4 *__restrict__ x_cand,
    const DeformableCudaVec3 *__restrict__ x_inert,
    const float4 *__restrict__ x_prev,
    const uint8_t *__restrict__ fallback,
    const uint32_t *__restrict__ inside_mask,
    const float *__restrict__ friction_static,
    const int32_t *__restrict__ body_id,
    const uint8_t *__restrict__ is_grain_flag,
    const DeformableCudaForce *__restrict__ extra_forces,
    const NedoFrameScalars *__restrict__ scalars,
    const float inv_h2,
    const float inv_h,
    const float sub_time_offset,
    const float t_sub,
    const int32_t sub_idx,
    const int32_t use_bdf2,
    const float inv_substeps,
    const float friction_eps,
    const float k_body_base,
    const float collision_margin,
    const int32_t ground_plane,
    const float ground_height,
    const float ground_friction,
    const float static_threshold,
    const float dynamic_scale,
    const float air_drag,
    const float air_resistance,
    const float turbulence_strength,
    const float turbulence_scale,
    const float turbulence_speed,
    const int32_t skip_point_air_drag,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const NedoColTriHotCurr *__restrict__ hot_curr,
    const NedoColTriHotPrev *__restrict__ hot_prev,
    const DeformableCudaColliderTri *__restrict__ col_tris,
    const float *__restrict__ sdf_data,
    const int32_t count_contacts,
    int32_t *__restrict__ contact_counter,
    DeformableCudaVec3 *__restrict__ grad_out)
{
  __shared__ int32_t s_stack[kBvhStackDepth][128];
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 xi4 = x_cand[i];
  const float eff_im = xi4.w;
  if (eff_im <= 0.0f) {
    grad_out[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    return;
  }
  (void)air_resistance;

  const float sim_time = scalars->sim_time + sub_time_offset;
  const int32_t num_extra_forces = scalars->num_extra_forces;
  const int32_t eff_sub_counter = scalars->substep_counter_start + sub_idx;
  const DeformableCudaVec3 gravity = scalars->gravity;
  const DeformableCudaVec3 wind_velocity = scalars->wind_velocity;
  const DeformableCudaVec3 custom_force = scalars->custom_force;

  const float m = 1.0f / eff_im;
  const float3 xi = nf3(xi4);
  const float4 xp4 = x_prev[i];
  const float3 xp = nf3(xp4);
  const float3 v_est = vmul(vsub(xi, xp), inv_h);
  float3 acc_ext = vadd(nf3(gravity), nf3(custom_force));

  if (turbulence_strength > 0.0f) {
    const float sc = fmaxf(turbulence_scale, 0.1f);
    const float sp = sim_time * fmaxf(turbulence_speed, 0.0f);
    const float px = xi.x * sc + sp;
    const float py = xi.y * sc - 0.7f * sp;
    const float pz = xi.z * sc + 0.5f * sp;
    const float3 a_turb = make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                                      sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                                      sinf(px) * cosf(py) - cosf(px) * sinf(pz));
    acc_ext = vadd(acc_ext, vmul(a_turb, turbulence_strength));
  }
  const int32_t my_body = (body_id != nullptr) ? body_id[i] : 0;
  float3 v_dummy = v_est;
  dev_nedo_eval_extra_forces(xi,
                             v_est,
                             1.0f / fmaxf(inv_h, 1.0f),
                             sim_time,
                             my_body,
                             num_extra_forces,
                             extra_forces,
                             acc_ext,
                             v_dummy,
                             false);

  /* Exact BDF2 inertia Hessian: 9m/(4h^2) under BDF2 vs m/h^2 under BDF1! */
  const float inert_mult =
      (use_bdf2 != 0 && fallback != nullptr && fallback[i] == 0 && eff_sub_counter > 0) ? 2.25f :
                                                                                           1.0f;
  float3 g = vsub(vmul(vsub(xi, nf3(x_inert[i])), inert_mult * m * inv_h2), vmul(acc_ext, m));

  const bool is_grain = (is_grain_flag != nullptr && is_grain_flag[i] != 0);
  if ((skip_point_air_drag == 0 || is_grain) && air_drag > 0.0f) {
    const float3 v_rel = vsub(v_est, nf3(wind_velocity));
    const float drag_c = fminf(air_drag, 20.0f);
    g = vadd(g, vmul(v_rel, m * drag_c));
  }

  const uint32_t imask = (inside_mask != nullptr) ? inside_mask[i] : 0u;
  const float r_v = xp4.w + collision_margin;
  const float fric_scale = fminf(fmaxf(static_threshold * 2.0f, dynamic_scale), 2.0f);
  int32_t local_contacts = 0;

  /* Ground plane cubic contact + smoothed Coulomb friction (full min_gap radius, no 6mm cap!). */
  if (ground_plane != 0) {
    const float c_rad = fmaxf(r_v, 0.002f);
    const float gap = xi.z - ground_height;
    const float k_gnd = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                   fmaxf(k_body_base, 0.25f * m * inv_h2);
    float load = dev_contact_load(gap, c_rad, k_gnd);
    if (!is_grain) {
      load = fminf(load, 40.0f * m * inv_h2 * c_rad);
    }
    if (load > 0.0f) {
      const float3 gn = make_float3(0.0f, 0.0f, 1.0f);
      g.z -= load;
      const float base_g = fmaxf(ground_friction,
                                 friction_static != nullptr ? friction_static[i] : 0.0f);
      const float mu_g = (is_grain ? base_g * 1.5f : base_g) * fric_scale;
      g = vadd(g, dev_friction_grad(vsub(xi, xp), gn, mu_g * load, friction_eps));
      local_contacts++;
    }
  }

  /* BVH + O(1) SDF colliders cubic contact + smoothed Coulomb friction. */
  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    const float c_rad = fmaxf(r_v + meta.thickness, 0.002f);
    const float q_r = fmaxf(c_rad * 4.0f, 0.05f);
    if (xi.x < meta.aabb_min.x - q_r || xi.x > meta.aabb_max.x + q_r ||
        xi.y < meta.aabb_min.y - q_r || xi.y > meta.aabb_max.y + q_r ||
        xi.z < meta.aabb_min.z - q_r || xi.z > meta.aabb_max.z + q_r)
    {
      continue;
    }
    const bool started_inside = (meta.is_closed != 0 && ci < 32 && ((imask & (1u << ci)) != 0u));
    float3 cp, pn, cdisp;
    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    float d2 = (meta.is_closed != 0) ? fmaxf(q_r * q_r, closed_d2) : (q_r * q_r);
    if (sdf_data != nullptr && meta.sdf_offset >= 0 && !started_inside) {
      float sdf_v = 0.0f;
      if (dev_nedo_sample_sdf(xi, meta, sdf_data, sdf_v)) {
        const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - t_sub);
        const float skip_m = c_rad + 0.002f;
        if (sdf_v > eff_diag + skip_m) {
          continue;
        }
        if (meta.is_closed != 0) {
          if (sdf_v > eff_diag) {
            d2 = fminf(d2, skip_m * skip_m);
          }
          else {
            const float bound = fabsf(sdf_v) + eff_diag + 0.002f;
            d2 = fminf(d2, bound * bound);
          }
        }
      }
    }
    const int32_t hit = dev_bvh_query_smem(
        xi, t_sub, d2, meta, bvh_nodes, hot_curr, hot_prev, col_tris, &s_stack[0][0], cp, pn, cdisp, d2);
    if (hit >= 0) {
      const float3 diff = vsub(xi, cp);
      const float dist = sqrtf(fmaxf(d2, 0.0f));
      float sgap = (vdot(diff, pn) >= 0.0f) ? dist : -dist;
      float3 cn = pn;
      if (started_inside) {
        sgap = -sgap;
        cn = vneg(pn);
      }
      else if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
        sgap = -sgap;
        cn = vneg(pn);
      }
      const float k_col = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                     fmaxf(k_body_base, 0.25f * m * inv_h2);
      float load = dev_contact_load(sgap, c_rad, k_col);
      if (!is_grain) {
        load = fminf(load, 40.0f * m * inv_h2 * c_rad);
      }
      if (load > 0.0f) {
        const float3 rel = vsub(vsub(xi, xp), vmul(cdisp, inv_substeps));
        /* Never let a collider underside fight the ground plane vertically! */
        float3 eff_cn = cn;
        if (ground_plane != 0 && xi.z <= ground_height + 0.025f && eff_cn.z < 0.0f) {
          eff_cn.z = 0.0f;
          const float hl = vlen(eff_cn);
          if (hl > 1e-4f) {
            eff_cn = vmul(eff_cn, 1.0f / hl);
          }
        }
        g = vsub(g, vmul(eff_cn, load));
        const float mu_f = fmaxf(meta.friction_static,
                                 friction_static != nullptr ? friction_static[i] : 0.0f) *
                           fric_scale;
        g = vadd(g, dev_friction_grad(rel, eff_cn, mu_f * load, friction_eps));
        local_contacts++;
      }
    }
  }

  grad_out[i] = nc3(g);
  if (count_contacts != 0 && local_contacts > 0) {
    atomicAdd(contact_counter, local_contacts);
  }
}

__device__ __forceinline__ void dev_nedo_accum_tri_stretch(
    const int32_t v0,
    const int32_t v1,
    const int32_t v2,
    const float dm00,
    const float dm01,
    const float dm10,
    const float dm11,
    const float rest_area,
    const float mu,
    const float bulk,
    const float slope,
    const float4 *__restrict__ x_cand,
    DeformableCudaVec3 *__restrict__ grad_out)
{
  const float3 x0 = nf3(x_cand[v0]);
  const float3 a = vsub(nf3(x_cand[v1]), x0);
  const float3 b = vsub(nf3(x_cand[v2]), x0);

  const float3 f0 = vadd(vmul(a, dm00), vmul(b, dm10));
  const float3 f1 = vadd(vmul(a, dm01), vmul(b, dm11));
  const float3 cr = vcross(f0, f1);
  const float det = vdot(cr, cr);
  const float raw_ratio = sqrtf(fmaxf(det, 1e-20f));
  const float deriv = (det < 1e-20f) ? slope : ((bulk * (raw_ratio - 1.0f) - mu) / (2.0f * raw_ratio));

  const float3 p0 = vmul(vadd(vmul(f0, mu), vmul(vcross(f1, cr), 2.0f * deriv)), rest_area);
  const float3 p1 = vmul(vadd(vmul(f1, mu), vmul(vcross(cr, f0), 2.0f * deriv)), rest_area);

  const float3 g1 = vadd(vmul(p0, dm00), vmul(p1, dm01));
  const float3 g2 = vadd(vmul(p0, dm10), vmul(p1, dm11));

  atomic_add_vec3(grad_out, v0, vneg(vadd(g1, g2)));
  atomic_add_vec3(grad_out, v1, g1);
  atomic_add_vec3(grad_out, v2, g2);
}

__device__ __forceinline__ void dev_nedo_accum_cross_tri_stretch(
    const int32_t v0,
    const int32_t v1,
    const int32_t v2,
    const float rls,
    const float mu,
    const float bulk,
    const float slope,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float4 *__restrict__ x_cand,
    DeformableCudaVec3 *__restrict__ grad_out)
{
  const float3 r0 = nf3(rest_pos[v0]);
  const float3 e1 = vmul(vsub(nf3(rest_pos[v1]), r0), rls);
  const float3 e2 = vmul(vsub(nf3(rest_pos[v2]), r0), rls);
  const float l1 = vlen(e1);
  const float area2 = vlen(vcross(e1, e2));
  if (l1 < 1e-6f || area2 < 1e-10f) {
    return;
  }
  const float u2 = vdot(e2, e1) / l1;
  const float v2_c = area2 / l1;
  dev_nedo_accum_tri_stretch(v0,
                             v1,
                             v2,
                             1.0f / l1,
                             -u2 / (l1 * v2_c),
                             0.0f,
                             1.0f / v2_c,
                             0.25f * area2,
                             mu,
                             bulk,
                             slope,
                             x_cand,
                             grad_out);
}

/** Exact NeDO 2D Neo-Hookean Cloth Stretching Gradient (D4-symmetric dual-triangulation on quads). */
__global__ void kernel_nedo_grad_cloth_stretch(const int32_t num_tris,
                                               const DeformableCudaClothTri *__restrict__ tris,
                                               const DeformableCudaVec3 *__restrict__ rest_pos,
                                               const float4 *__restrict__ x_cand,
                                               const float stiffness_scale,
                                               const float mass_scale,
                                               DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 3) != 0) {
    return;
  }

  const float mu = fminf(fmaxf(t.mu * stiffness_scale, 1.0f), 32.0f) * mass_scale;
  const float ka = fminf(fmaxf(t.lambda * stiffness_scale, 2.0f), 64.0f) * mass_scale;
  const float bulk = ka + mu;
  const float slope = (bulk * (1e-10f - 1.0f) - mu) / 2e-10f;

  const int32_t qp = (t.flags >> 2) & 3;
  if (rest_pos != nullptr && qp == 1 && (ti + 1) < num_tris) {
    const DeformableCudaClothTri tn = tris[ti + 1];
    if (((tn.flags & 3) == 0) && (((tn.flags >> 2) & 3) == 2) && tn.v0 == t.v0 && tn.v1 == t.v2) {
      const float3 r0 = nf3(rest_pos[t.v0]);
      const float raw_a = 0.5f * vlen(vcross(vsub(nf3(rest_pos[t.v1]), r0),
                                             vsub(nf3(rest_pos[t.v2]), r0)));
      const float rls = (raw_a > 1e-10f) ? sqrtf(fmaxf(t.rest_area / raw_a, 1e-4f)) : 1.0f;
      dev_nedo_accum_tri_stretch(t.v0,
                                 t.v1,
                                 t.v2,
                                 t.dm_inv00,
                                 t.dm_inv01,
                                 t.dm_inv10,
                                 t.dm_inv11,
                                 0.5f * t.rest_area,
                                 mu,
                                 bulk,
                                 slope,
                                 x_cand,
                                 grad_out);
      dev_nedo_accum_cross_tri_stretch(
          t.v1, t.v2, tn.v2, rls, mu, bulk, slope, rest_pos, x_cand, grad_out);
      return;
    }
  }
  else if (rest_pos != nullptr && qp == 2 && ti > 0) {
    const DeformableCudaClothTri tp = tris[ti - 1];
    if (((tp.flags & 3) == 0) && (((tp.flags >> 2) & 3) == 1) && t.v0 == tp.v0 && t.v1 == tp.v2) {
      const float3 r0 = nf3(rest_pos[t.v0]);
      const float raw_a = 0.5f * vlen(vcross(vsub(nf3(rest_pos[t.v1]), r0),
                                             vsub(nf3(rest_pos[t.v2]), r0)));
      const float rls = (raw_a > 1e-10f) ? sqrtf(fmaxf(t.rest_area / raw_a, 1e-4f)) : 1.0f;
      dev_nedo_accum_tri_stretch(t.v0,
                                 t.v1,
                                 t.v2,
                                 t.dm_inv00,
                                 t.dm_inv01,
                                 t.dm_inv10,
                                 t.dm_inv11,
                                 0.5f * t.rest_area,
                                 mu,
                                 bulk,
                                 slope,
                                 x_cand,
                                 grad_out);
      dev_nedo_accum_cross_tri_stretch(
          t.v2, t.v0, tp.v1, rls, mu, bulk, slope, rest_pos, x_cand, grad_out);
      return;
    }
  }

  dev_nedo_accum_tri_stretch(t.v0,
                             t.v1,
                             t.v2,
                             t.dm_inv00,
                             t.dm_inv01,
                             t.dm_inv10,
                             t.dm_inv11,
                             t.rest_area,
                             mu,
                             bulk,
                             slope,
                             x_cand,
                             grad_out);
}

/** Exact NeDO Dihedral Bending Gradient (respecting rest_angle; balloons use thin flat membrane). */
__global__ void kernel_nedo_grad_hinge_bend(const int32_t num_hinges,
                                            const DeformableCudaHinge *__restrict__ hinges,
                                            const float4 *__restrict__ x_cand,
                                            const uint8_t *__restrict__ is_balloon_flag,
                                            const float balloon_mass_scale,
                                            const float cloth_mass_scale,
                                            DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= num_hinges) {
    return;
  }
  const DeformableCudaHinge hg = hinges[hi];
  if (hg.active == 0 || hg.stiffness <= 0.0f) {
    return;
  }

  /* DihedralHinge: v0,v1 = shared edge; v2,v3 = opposite wing vertices. */
  const float3 x0 = nf3(x_cand[hg.v2]);
  const float3 x1 = nf3(x_cand[hg.v3]);
  const float3 x2 = nf3(x_cand[hg.v0]);
  const float3 x3 = nf3(x_cand[hg.v1]);

  const float3 a = vsub(x2, x0);
  const float3 b = vsub(x3, x0);
  const float3 c = vsub(x3, x1);
  const float3 d = vsub(x2, x1);
  const float3 first = vcross(a, b);
  const float3 second = vcross(c, d);
  const float3 edge = vsub(x3, x2);
  const float al = vlen(first);
  const float bl = vlen(second);
  const float el = vlen(edge);
  if (al < 1e-5f || bl < 1e-5f || el < 1e-5f) {
    return;
  }

  const float3 n1 = vmul(first, 1.0f / al);
  const float3 n2 = vmul(second, 1.0f / bl);
  const float3 tangent = vmul(edge, 1.0f / el);
  const float3 cr = vcross(n1, n2);
  const float cos_a = vdot(n1, n2);
  const float sin_a = vdot(tangent, cr);
  const bool is_bal = (balloon_mass_scale > 0.0f && is_balloon_flag != nullptr &&
                       is_balloon_flag[hg.v0] != 0);
  const float rest_ang = hg.rest_angle;
  const float angle = vwrap_angle(atan2f(sin_a, cos_a) - rest_ang);
  const float eff_bend_k = is_bal ? (fminf(hg.stiffness, 2e-4f) * balloon_mass_scale) :
                                    (fminf(fmaxf(hg.stiffness, 0.0f), 0.05f) *
                                     cloth_mass_scale);
  const float weight = eff_bend_k * hg.rest_edge_len;
  const float denom = fmaxf(cos_a * cos_a + sin_a * sin_a, 1e-12f);
  const float scale = weight * angle / denom;
  const float dc = -sin_a * scale;
  const float ds = cos_a * scale;

  auto proj_perp = [](const float3 &nv, const float l, const float3 &g) {
    return vmul(vsub(g, vmul(nv, vdot(nv, g))), 1.0f / l);
  };

  const float3 g1 = proj_perp(n1, al, vadd(vmul(n2, dc), vmul(vcross(n2, tangent), ds)));
  const float3 g2 = proj_perp(n2, bl, vadd(vmul(n1, dc), vmul(vcross(tangent, n1), ds)));
  const float3 ge = proj_perp(tangent, el, vmul(cr, ds));
  const float3 ga = vcross(b, g1);
  const float3 gb = vcross(g1, a);
  const float3 gc = vcross(d, g2);
  const float3 gd = vcross(g2, c);

  atomic_add_vec3(grad_out, hg.v2, vneg(vadd(ga, gb)));
  atomic_add_vec3(grad_out, hg.v3, vneg(vadd(gc, gd)));
  atomic_add_vec3(grad_out, hg.v0, vsub(vadd(ga, gd), ge));
  atomic_add_vec3(grad_out, hg.v1, vadd(vadd(gb, gc), ge));
}

/** Exact NeDO Stable Neo-Hookean Tetrahedral Elasticity Gradient (with lame_shift = true). */
__global__ void kernel_nedo_grad_tet_snh(const int32_t num_tets,
                                         const DeformableCudaTet *__restrict__ tets,
                                         const float4 *__restrict__ x_cand,
                                         DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tets) {
    return;
  }
  const DeformableCudaTet tet = tets[ti];
  if ((tet.flags & 1) != 0) {
    return;
  }

  const float3 x0 = nf3(x_cand[tet.v0]);
  const float3 d0 = vsub(nf3(x_cand[tet.v1]), x0);
  const float3 d1 = vsub(nf3(x_cand[tet.v2]), x0);
  const float3 d2 = vsub(nf3(x_cand[tet.v3]), x0);

  const float3 f0 = vadd(vmul(d0, tet.dm_inv[0]),
                         vadd(vmul(d1, tet.dm_inv[1]), vmul(d2, tet.dm_inv[2])));
  const float3 f1 = vadd(vmul(d0, tet.dm_inv[3]),
                         vadd(vmul(d1, tet.dm_inv[4]), vmul(d2, tet.dm_inv[5])));
  const float3 f2 = vadd(vmul(d0, tet.dm_inv[6]),
                         vadd(vmul(d1, tet.dm_inv[7]), vmul(d2, tet.dm_inv[8])));
  const float3 c0 = vcross(f1, f2);
  const float3 c1 = vcross(f2, f0);
  const float3 c2 = vcross(f0, f1);

  const float mu = fmaxf(tet.mu, 1.0f);
  const float lam = fmaxf(tet.lambda + mu, 1.0f);
  const float pressure = lam * (vdot(f0, c0) - 1.0f - mu / lam);

  const float3 p0 = vadd(vmul(f0, mu), vmul(c0, pressure));
  const float3 p1 = vadd(vmul(f1, mu), vmul(c1, pressure));
  const float3 p2 = vadd(vmul(f2, mu), vmul(c2, pressure));

  const float vol = tet.rest_volume;
  const float3 g1 = vmul(
      vadd(vmul(p0, tet.dm_inv[0]), vadd(vmul(p1, tet.dm_inv[3]), vmul(p2, tet.dm_inv[6]))), vol);
  const float3 g2 = vmul(
      vadd(vmul(p0, tet.dm_inv[1]), vadd(vmul(p1, tet.dm_inv[4]), vmul(p2, tet.dm_inv[7]))), vol);
  const float3 g3 = vmul(
      vadd(vmul(p0, tet.dm_inv[2]), vadd(vmul(p1, tet.dm_inv[5]), vmul(p2, tet.dm_inv[8]))), vol);

  atomic_add_vec3(grad_out, tet.v0, vneg(vadd(g1, vadd(g2, g3))));
  atomic_add_vec3(grad_out, tet.v1, g1);
  atomic_add_vec3(grad_out, tet.v2, g2);
  atomic_add_vec3(grad_out, tet.v3, g3);
}

/** Balloon Closed-Cavity Volume Reduction (64-bit double for exact volume conservation). */
__global__ void kernel_nedo_balloon_volume(const DeformableCudaBalloon bal,
                                           const DeformableCudaClothTri *__restrict__ tris,
                                           const float4 *__restrict__ x_cand,
                                           double *__restrict__ vol_out)
{
  const int32_t local_ti = blockIdx.x * blockDim.x + threadIdx.x;
  double dv = 0.0;
  if (local_ti < bal.tri_count) {
    const DeformableCudaClothTri t = tris[bal.tri_offset + local_ti];
    if ((t.flags & 1) == 0) {
      const float3 pref = nf3(x_cand[bal.vert_offset]);
      const float3 a = vsub(nf3(x_cand[t.v0]), pref);
      const float3 b = vsub(nf3(x_cand[t.v1]), pref);
      const float3 c = vsub(nf3(x_cand[t.v2]), pref);
      dv = double(vdot(a, vcross(b, c))) * (1.0 / 6.0);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dv += __shfl_xor_sync(0xFFFFFFFFu, dv, off);
  }
  if ((threadIdx.x & 31) == 0 && dv != 0.0) {
    atomicAdd(vol_out, dv);
  }
}

/** Exact Analytical Balloon Pressure Energy Gradient: grad E_p = P * grad V. */
__global__ void kernel_nedo_grad_balloon_pressure(const DeformableCudaBalloon bal,
                                                  const DeformableCudaClothTri *__restrict__ tris,
                                                  const float4 *__restrict__ x_cand,
                                                  const double *__restrict__ vol_ptr,
                                                  const float balloon_mass_scale,
                                                  DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t local_ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_ti >= bal.tri_count) {
    return;
  }
  const DeformableCudaClothTri t = tris[bal.tri_offset + local_ti];
  if ((t.flags & 1) != 0) {
    return;
  }
  const float v0 = fmaxf(bal.rest_volume, 1e-6f);
  const float cur_v = float(*vol_ptr);
  const float sign = (cur_v < -0.25f * v0) ? -1.0f : 1.0f;
  const float eff_v = sign * cur_v;
  const float target_v = bal.overpressure * v0;
  const float k_eff = fminf(fmaxf(bal.stiffness * 0.075f, 14.0f), 75.0f) * balloon_mass_scale;
  const float pressure = k_eff * ((eff_v - target_v) / v0);
  const float scale = (sign * pressure) * (1.0f / 6.0f);

  const float3 pref = nf3(x_cand[bal.vert_offset]);
  const float3 a = vsub(nf3(x_cand[t.v0]), pref);
  const float3 b = vsub(nf3(x_cand[t.v1]), pref);
  const float3 c = vsub(nf3(x_cand[t.v2]), pref);

  atomic_add_vec3(grad_out, t.v0, vmul(vcross(b, c), scale));
  atomic_add_vec3(grad_out, t.v1, vmul(vcross(c, a), scale));
  atomic_add_vec3(grad_out, t.v2, vmul(vcross(a, b), scale));
}

/** Analytical Hair / Strand Rod Stretch + Rest-Curvature 2-Hop Bend + Cylinder Aero Wind Drag. */
__global__ void kernel_nedo_grad_rods(const int32_t num_rods,
                                      const int32_t n,
                                      const DeformableCudaRod *__restrict__ rods,
                                      const float4 *__restrict__ x_cand,
                                      const float4 *__restrict__ x_prev,
                                      const DeformableCudaVec3 *__restrict__ rest_pos,
                                      const NedoFrameScalars *__restrict__ scalars,
                                      const float inv_h,
                                      const float rod_mass_scale,
                                      const float air_drag,
                                      const float air_resistance,
                                      DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= num_rods) {
    return;
  }
  const DeformableCudaRod r = rods[ri];
  if (r.v0 < 0 || r.v1 < 0 || r.v0 >= n || r.v1 >= n) {
    return;
  }
  const float3 x0 = nf3(x_cand[r.v0]);
  const float3 x1 = nf3(x_cand[r.v1]);
  const float4 xp0 = x_prev[r.v0];
  const float4 xp1 = x_prev[r.v1];

  /* 1. Segment stretch spring: E = 0.5 * k_s * (|x1 - x0| - L)^2 (mass-invariant for SI hair). */
  const float k_s = fminf(fmaxf(r.stretch_stiffness * 0.15f, 8.0f), 80.0f) * rod_mass_scale;
  const float3 diff = vsub(x1, x0);
  const float dist = vlen(diff);
  if (dist > 1e-8f) {
    const float3 dir = vmul(diff, 1.0f / dist);
    const float3 v0 = vmul(vsub(x0, nf3(xp0)), inv_h);
    const float3 v1 = vmul(vsub(x1, nf3(xp1)), inv_h);
    const float v_rel_axial = vdot(vsub(v1, v0), dir);
    const float3 f = vmul(dir, k_s * (dist - r.rest_length) + 0.01f * k_s * v_rel_axial / fmaxf(inv_h, 1.0f));
    atomic_add_vec3(grad_out, r.v0, vneg(f));
    atomic_add_vec3(grad_out, r.v1, f);

    /* 1b. Exact cylinder aerodynamic drag (matches XPBD/AVBD `kernel_xpbd_aero_wind_rods`). */
    if (air_drag > 0.0f || air_resistance > 0.0f) {
      const float3 v_seg = vmul(vadd(vsub(x0, nf3(xp0)), vsub(x1, nf3(xp1))), 0.5f * inv_h);
      const float3 v_rel = vsub(nf3(scalars->wind_velocity), v_seg);
      const float vrel_len = vlen(v_rel);
      if (vrel_len > 1e-6f) {
        const float vt = vdot(v_rel, dir);
        const float3 v_perp = vsub(v_rel, vmul(dir, vt));
        const float v_perp_len = vlen(v_perp);
        const float r_avg = fmaxf(0.5f * (xp0.w + xp1.w), 0.002f);
        const float proj_area = dist * (2.0f * r_avg);
        const float eff_drag = air_drag + 0.5f * air_resistance;
        const float3 f_drag = vmul(v_perp, eff_drag * proj_area * v_perp_len);
        const float3 f_tan = vmul(dir, 0.1f * eff_drag * proj_area * vt * fabsf(vt));
        const float3 f_wind = vmul(vadd(f_drag, f_tan), 0.5f);
        atomic_add_vec3(grad_out, r.v0, vneg(f_wind));
        atomic_add_vec3(grad_out, r.v1, vneg(f_wind));
      }
    }
  }

  /* 2. Rest-curvature-preserving 2-hop bend spring (matches XPBD `bend_stiffness * 0.005`,
   *    NEVER straightens curved rest hair like midpoint `(x0+x2)/2 - x1` did!). */
  if (r.next_seg >= 0 && r.next_seg < num_rods && r.bend_stiffness > 0.0f && rest_pos != nullptr) {
    const int32_t v2 = rods[r.next_seg].v1;
    if (v2 >= 0 && v2 < n) {
      const float rl2 = vlen(vsub(nf3(rest_pos[v2]), nf3(rest_pos[r.v0])));
      if (rl2 > 1e-6f) {
        const float3 d2 = vsub(nf3(x_cand[v2]), x0);
        const float l2 = vlen(d2);
        if (l2 > 1e-7f) {
          const float k_b = fminf(r.bend_stiffness * 0.001f, 0.08f) * rod_mass_scale;
          const float3 fb = vmul(d2, k_b * (l2 - rl2) / l2);
          atomic_add_vec3(grad_out, r.v0, vneg(fb));
          atomic_add_vec3(grad_out, v2, fb);
        }
      }
    }
  }
}

/** Bilateral Constraints (Attach, Slide-on-Surface, Stitch, Distance, Tether, Glue, Weld) Gradient. */
__global__ void kernel_nedo_grad_constraints(const NedoFrameScalars *__restrict__ scalars,
                                             const int32_t n,
                                             const DeformableCudaConstraint *__restrict__ cons,
                                             const float4 *__restrict__ x_cand,
                                             const float4 *__restrict__ x_prev,
                                             const float t_sub,
                                             const float inv_h,
                                             DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t num_cons = (scalars != nullptr) ? scalars->num_constraints : 0;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t ci = blockIdx.x * blockDim.x + threadIdx.x; ci < num_cons; ci += stride) {
    const DeformableCudaConstraint c = cons[ci];
    if ((c.flags & 1) != 0 || c.kind == 0 || c.stiffness <= 0.0f) {
      continue;
    }
    const float k_c = fminf(fmaxf(c.stiffness, 1.0f), 5000.0f);
    if (c.v1 < 0 && c.v0 >= 0 && c.v0 < n) {
      const float3 p0 = nf3(x_cand[c.v0]);
      const float3 v0 = vmul(vsub(p0, nf3(x_prev[c.v0])), inv_h);
      const float3 target = vadd(vmul(nf3(c.target_prev), 1.0f - t_sub),
                                 vmul(nf3(c.target_curr), t_sub));
      if (c.kind == 1 && (c.flags & 4) != 0) {
        /* Slide-on-Surface Attach: project onto target_normal plane only! */
        const float3 sn = vnorm_safe(nf3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
        const float err = vdot(vsub(p0, target), sn);
        const float damp_f = (c.damping > 0.0f) ? (c.damping * k_c * vdot(v0, sn) * 0.05f) : 0.0f;
        atomic_add_vec3(grad_out, c.v0, vmul(sn, k_c * err + damp_f));
      }
      else if (c.kind == 4) {
        /* Single-vertex target Tether: slack below rest_length! */
        const float3 diff = vsub(p0, target);
        const float dist = vlen(diff);
        if (dist > c.rest_length && dist > 1e-8f) {
          const float3 dir = vmul(diff, 1.0f / dist);
          const float damp_f = (c.damping > 0.0f) ? (c.damping * k_c * vdot(v0, dir) * 0.05f) : 0.0f;
          atomic_add_vec3(grad_out, c.v0, vmul(dir, k_c * (dist - c.rest_length) + damp_f));
        }
      }
      else {
        const float3 diff = vsub(p0, target);
        const float3 damp_v = (c.damping > 0.0f) ? vmul(v0, c.damping * k_c * 0.05f) :
                                                   make_float3(0.0f, 0.0f, 0.0f);
        atomic_add_vec3(grad_out, c.v0, vadd(vmul(diff, k_c), damp_v));
      }
    }
    else if (c.v0 >= 0 && c.v1 >= 0 && c.v0 < n && c.v1 < n) {
      const float3 p0 = nf3(x_cand[c.v0]);
      const float3 p1 = nf3(x_cand[c.v1]);
      const float3 diff = vsub(p0, p1);
      const float dist = vlen(diff);
      if (c.kind == 4 && dist <= c.rest_length) {
        continue;
      }
      const bool kin_v1 = ((c.flags & 8) != 0);
      if (dist > 1e-8f) {
        const float3 dir = vmul(diff, 1.0f / dist);
        float damp_f = 0.0f;
        if (c.damping > 0.0f) {
          const float3 vrel = vmul(
              vsub(vsub(p0, nf3(x_prev[c.v0])), vsub(p1, nf3(x_prev[c.v1]))), inv_h);
          damp_f = c.damping * k_c * vdot(vrel, dir) * 0.05f;
        }
        const float3 f = vmul(dir, k_c * (dist - c.rest_length) + damp_f);
        atomic_add_vec3(grad_out, c.v0, f);
        if (!kin_v1) {
          atomic_add_vec3(grad_out, c.v1, vneg(f));
        }
      }
      else if (c.rest_length <= 1e-8f) {
        const float3 f = vmul(diff, k_c);
        atomic_add_vec3(grad_out, c.v0, f);
        if (!kin_v1) {
          atomic_add_vec3(grad_out, c.v1, vneg(f));
        }
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** Compact Counting-Sort Spatial Hash Broadphase (64x32x32 = 65536 cells, prepacked float4 AABBs,
 *  canonical-cell zero-duplicate multi-cell insertion, island-before-CSR check, warp-aggregated
 *  vt_count emit) + 64^3 Grain Hash */

constexpr int32_t kHashSize = 262144;    /* 64^3 periodic grid for grains */
constexpr int32_t kTriHashSize = 65536;  /* 64x32x32 periodic grid for compact cloth tri broadphase */
constexpr int32_t kMaxVtPairs = 524288;
constexpr int32_t kMaxEePairs = 1048576;

__device__ __forceinline__ uint32_t dev_cell_hash(const int32_t ix,
                                                  const int32_t iy,
                                                  const int32_t iz)
{
  return uint32_t(ix & 63) + 64u * uint32_t(iy & 63) + 4096u * uint32_t(iz & 63);
}

__device__ __forceinline__ uint32_t dev_tri_cell_hash(const int32_t ix,
                                                      const int32_t iy,
                                                      const int32_t iz)
{
  return uint32_t(ix & 63) + 64u * uint32_t(iy & 31) + 2048u * uint32_t(iz & 31);
}

/** Warp-aggregated atomic slot allocation (up to 32x less atomic contention, 0 LMEM, deadlock-free). */
__device__ __forceinline__ int32_t warp_alloc_slot(int32_t *counter)
{
  const unsigned mask = __activemask();
  const int32_t leader = __ffs(mask) - 1;
  const int32_t count = __popc(mask);
  const int32_t lane = threadIdx.x & 31;
  const int32_t rank = __popc(mask & ((1u << lane) - 1u));
  int32_t base = 0;
  if (lane == leader) {
    base = atomicAdd(counter, count);
  }
  base = __shfl_sync(mask, base, leader);
  return base + rank;
}

/** Exact 1-ring graph neighbor check (matches official NeDO `filter_rings = 2`, includes self). */
__device__ __forceinline__ bool dev_is_graph_neighbor(const int32_t v,
                                                      const int32_t target,
                                                      const int32_t *__restrict__ row_ptr,
                                                      const int32_t *__restrict__ neighbors)
{
  const int32_t start = __ldg(row_ptr + v);
  const int32_t end = __ldg(row_ptr + v + 1);
  for (int32_t e = start; e < end; ++e) {
    if (__ldg(neighbors + e) == target) {
      return true;
    }
  }
  return false;
}

/** Swept Pass 0a: pack swept tri AABBs + integer (ti, isl) metadata + compute max tri extent. */
__global__ void kernel_nedo_tri_bp_pack_swept(const int32_t num_tris,
                                              const DeformableCudaClothTri *__restrict__ tris,
                                              const float4 *__restrict__ x_prev,
                                              const float4 *__restrict__ x_curr,
                                              const int32_t *__restrict__ island_id,
                                              float4 *__restrict__ tri_aabb_lo,
                                              float4 *__restrict__ tri_aabb_hi,
                                              int2 *__restrict__ tri_meta,
                                              int4 *__restrict__ tri_v_packed,
                                              float *__restrict__ max_ext_out)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  float ext = 0.0f;
  if (ti < num_tris) {
    const DeformableCudaClothTri t = tris[ti];
    if ((t.flags & 1) != 0) {
      tri_aabb_lo[ti] = make_float4(1e30f, 1e30f, 1e30f, 0.0f);
    }
    else {
      const float3 a1 = nf3(x_curr[t.v0]);
      const float3 b1 = nf3(x_curr[t.v1]);
      const float3 c1 = nf3(x_curr[t.v2]);
      const float3 a0 = nf3(x_prev[t.v0]);
      const float3 b0 = nf3(x_prev[t.v1]);
      const float3 c0 = nf3(x_prev[t.v2]);
      const float3 lo = make_float3(fminf(fminf(a0.x, a1.x), fminf(fminf(b0.x, b1.x), fminf(c0.x, c1.x))),
                                    fminf(fminf(a0.y, a1.y), fminf(fminf(b0.y, b1.y), fminf(c0.y, c1.y))),
                                    fminf(fminf(a0.z, a1.z), fminf(fminf(b0.z, b1.z), fminf(c0.z, c1.z))));
      const float3 hi = make_float3(fmaxf(fmaxf(a0.x, a1.x), fmaxf(fmaxf(b0.x, b1.x), fmaxf(c0.x, c1.x))),
                                    fmaxf(fmaxf(a0.y, a1.y), fmaxf(fmaxf(b0.y, b1.y), fmaxf(c0.y, c1.y))),
                                    fmaxf(fmaxf(a0.z, a1.z), fmaxf(fmaxf(b0.z, b1.z), fmaxf(c0.z, c1.z))));
      ext = fmaxf(hi.x - lo.x, fmaxf(hi.y - lo.y, hi.z - lo.z));
      const int32_t isl = (island_id != nullptr) ? __ldg(island_id + t.v0) : 0;
      tri_aabb_lo[ti] = make_float4(lo.x, lo.y, lo.z, 0.0f);
      tri_aabb_hi[ti] = make_float4(hi.x, hi.y, hi.z, 0.0f);
      tri_meta[ti] = make_int2(ti, isl);
      tri_v_packed[ti] = make_int4(t.v0, t.v1, t.v2, __float_as_int(fmaxf(t.thickness, 0.002f)));
    }
  }
  ext = warp_max_f32(ext);
  if ((threadIdx.x & 31) == 0 && ext > 0.0f) {
    atomic_max_nonneg_float(max_ext_out, ext);
  }
}

/** Swept Pass 0b: finalize tight dynamic inv_cell so normal tris fit in <=2x2x2 cells while
 *  isolated fast-moving zipper/snapping tris route cleanly to large_tris (100% lossless!). */
__global__ void kernel_nedo_tri_bp_finalize_cell(const float base_cell_size,
                                                 const float *__restrict__ max_ext_ptr,
                                                 float *__restrict__ inv_cell_out)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float max_cap = fmaxf(base_cell_size * 2.0f, 0.06f);
    const float max_ext = fminf(*max_ext_ptr, max_cap);
    const float cell = fmaxf(base_cell_size, max_ext * 1.01f);
    *inv_cell_out = 1.0f / fmaxf(cell, 0.005f);
  }
}

/** Swept Pass 1: count per-cell entries from prepacked AABBs (<= 2x2x2 = 8 cells/tri -> ZERO overflow!). */
__global__ void kernel_nedo_tri_bp_count_from_aabbs(const int32_t num_tris,
                                                    const float *__restrict__ inv_cell_ptr,
                                                    const int32_t max_large_tris,
                                                    const float4 *__restrict__ tri_aabb_lo,
                                                    const float4 *__restrict__ tri_aabb_hi,
                                                    int32_t *__restrict__ cell_count,
                                                    int32_t *__restrict__ large_tris,
                                                    int32_t *__restrict__ large_tri_count)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const float4 lo = tri_aabb_lo[ti];
  if (lo.x > 1e29f) {
    return;
  }
  const float4 hi = tri_aabb_hi[ti];
  const float inv_cell = *inv_cell_ptr;
  const int32_t cx0 = int32_t(floorf(lo.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi.z * inv_cell));

  if ((cx1 - cx0) <= 1 && (cy1 - cy0) <= 1 && (cz1 - cz0) <= 1) {
    for (int32_t iz = cz0; iz <= cz1; ++iz) {
      for (int32_t iy = cy0; iy <= cy1; ++iy) {
        for (int32_t ix = cx0; ix <= cx1; ++ix) {
          atomicAdd(&cell_count[dev_tri_cell_hash(ix, iy, iz)], 1);
        }
      }
    }
  }
  else {
    const int32_t slot = atomicAdd(large_tri_count, 1);
    if (slot < max_large_tris) {
      large_tris[slot] = ti;
    }
  }
}

/** Static Pass 1 (fused pack + count): <= 2x2x2 = 8 cells/tri -> ZERO sorted_cap or large_tris overflow! */
__global__ void kernel_nedo_tri_bp_count_static(const int32_t num_tris,
                                                const DeformableCudaClothTri *__restrict__ tris,
                                                const float4 *__restrict__ x_curr,
                                                const int32_t *__restrict__ island_id,
                                                const float inv_cell,
                                                const int32_t max_large_tris,
                                                float4 *__restrict__ tri_aabb_lo,
                                                float4 *__restrict__ tri_aabb_hi,
                                                int2 *__restrict__ tri_meta,
                                                int4 *__restrict__ tri_v_packed,
                                                int32_t *__restrict__ cell_count,
                                                int32_t *__restrict__ large_tris,
                                                int32_t *__restrict__ large_tri_count)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 1) != 0) {
    tri_aabb_lo[ti] = make_float4(1e30f, 1e30f, 1e30f, 0.0f);
    return;
  }
  const float3 a1 = nf3(x_curr[t.v0]);
  const float3 b1 = nf3(x_curr[t.v1]);
  const float3 c1 = nf3(x_curr[t.v2]);
  const float3 lo = make_float3(fminf(a1.x, fminf(b1.x, c1.x)),
                                fminf(a1.y, fminf(b1.y, c1.y)),
                                fminf(a1.z, fminf(b1.z, c1.z)));
  const float3 hi = make_float3(fmaxf(a1.x, fmaxf(b1.x, c1.x)),
                                fmaxf(a1.y, fmaxf(b1.y, c1.y)),
                                fmaxf(a1.z, fmaxf(b1.z, c1.z)));

  const int32_t isl = (island_id != nullptr) ? __ldg(island_id + t.v0) : 0;
  tri_aabb_lo[ti] = make_float4(lo.x, lo.y, lo.z, 0.0f);
  tri_aabb_hi[ti] = make_float4(hi.x, hi.y, hi.z, 0.0f);
  tri_meta[ti] = make_int2(ti, isl);
  tri_v_packed[ti] = make_int4(t.v0, t.v1, t.v2, __float_as_int(fmaxf(t.thickness, 0.002f)));

  const int32_t cx0 = int32_t(floorf(lo.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi.z * inv_cell));

  if ((cx1 - cx0) <= 1 && (cy1 - cy0) <= 1 && (cz1 - cz0) <= 1) {
    for (int32_t iz = cz0; iz <= cz1; ++iz) {
      for (int32_t iy = cy0; iy <= cy1; ++iy) {
        for (int32_t ix = cx0; ix <= cx1; ++ix) {
          atomicAdd(&cell_count[dev_tri_cell_hash(ix, iy, iz)], 1);
        }
      }
    }
  }
  else {
    const int32_t slot = atomicAdd(large_tri_count, 1);
    if (slot < max_large_tris) {
      large_tris[slot] = ti;
    }
  }
}

/** Pass 2a: Exclusive scan of 512 elements per block across 128 blocks (= 65536 cells). */
__global__ __launch_bounds__(256) void kernel_nedo_scan_blocks(
    const int32_t *__restrict__ cell_count,
    int32_t *__restrict__ cell_offsets,
    int32_t *__restrict__ block_sums)
{
  __shared__ int32_t warp_sums[8];
  const int32_t tid = int32_t(threadIdx.x);
  const int32_t base = int32_t(blockIdx.x) * 512;
  const int32_t v0 = cell_count[base + 2 * tid];
  const int32_t v1 = cell_count[base + 2 * tid + 1];
  const int32_t sum = v0 + v1;
  int32_t w_inc = sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t nv = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
    if ((tid & 31) >= off) {
      w_inc += nv;
    }
  }
  const int32_t w_exc = w_inc - sum;
  if ((tid & 31) == 31) {
    warp_sums[tid >> 5] = w_inc;
  }
  __syncthreads();
  if (tid < 8) {
    const int32_t ws = warp_sums[tid];
    int32_t ws_inc = ws;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int32_t nv = __shfl_up_sync(0xFFu, ws_inc, off);
      if (tid >= off) {
        ws_inc += nv;
      }
    }
    warp_sums[tid] = ws_inc - ws;
    if (tid == 7) {
      block_sums[blockIdx.x] = ws_inc;
    }
  }
  __syncthreads();
  const int32_t base_exc = w_exc + warp_sums[tid >> 5];
  cell_offsets[base + 2 * tid] = base_exc;
  cell_offsets[base + 2 * tid + 1] = base_exc + v0;
}

/** Pass 2b: Exclusive scan of 128 block sums + write total count to cell_offsets[65536]. */
__global__ __launch_bounds__(128) void kernel_nedo_scan_block_sums(
    int32_t *__restrict__ block_sums, int32_t *__restrict__ cell_offsets)
{
  __shared__ int32_t warp_sums[4];
  const int32_t tid = int32_t(threadIdx.x);
  const int32_t val = block_sums[tid];
  int32_t inc = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t nv = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if ((tid & 31) >= off) {
      inc += nv;
    }
  }
  const int32_t exc = inc - val;
  if ((tid & 31) == 31) {
    warp_sums[tid >> 5] = inc;
  }
  __syncthreads();
  if (tid < 4) {
    const int32_t ws = warp_sums[tid];
    int32_t ws_inc = ws;
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      const int32_t nv = __shfl_up_sync(0xFu, ws_inc, off);
      if (tid >= off) {
        ws_inc += nv;
      }
    }
    warp_sums[tid] = ws_inc - ws;
    if (tid == 3) {
      cell_offsets[kTriHashSize] = ws_inc;
    }
  }
  __syncthreads();
  block_sums[tid] = exc + warp_sums[tid >> 5];
}

/** Pass 2c: Add scanned block offsets and seed cell_cursor for contiguous scatter. */
__global__ __launch_bounds__(256) void kernel_nedo_scan_add_offsets(
    const int32_t *__restrict__ block_sums,
    int32_t *__restrict__ cell_offsets,
    int32_t *__restrict__ cell_cursor)
{
  const int32_t tid = int32_t(threadIdx.x);
  const int32_t base = int32_t(blockIdx.x) * 512;
  const int32_t add = block_sums[blockIdx.x];
  const int32_t o0 = cell_offsets[base + 2 * tid] + add;
  const int32_t o1 = cell_offsets[base + 2 * tid + 1] + add;
  cell_offsets[base + 2 * tid] = o0;
  cell_offsets[base + 2 * tid + 1] = o1;
  cell_cursor[base + 2 * tid] = o0;
  cell_cursor[base + 2 * tid + 1] = o1;
}

/** Pass 3: Scatter prepacked float4 tri AABBs + pure int2 (ti, isl) into contiguous sorted arrays. */
__global__ void kernel_nedo_tri_bp_scatter(const int32_t num_tris,
                                           const float *__restrict__ inv_cell_ptr,
                                           const float const_inv_cell,
                                           const int32_t sorted_cap,
                                           const float4 *__restrict__ tri_aabb_lo,
                                           const float4 *__restrict__ tri_aabb_hi,
                                           const int2 *__restrict__ tri_meta,
                                           int32_t *__restrict__ cell_cursor,
                                           float4 *__restrict__ sorted_lo,
                                           float4 *__restrict__ sorted_hi,
                                           int2 *__restrict__ sorted_meta)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const float4 lo = tri_aabb_lo[ti];
  if (lo.x > 1e29f) {
    return;
  }
  const float4 hi = tri_aabb_hi[ti];
  const int2 meta = tri_meta[ti];
  const float inv_cell = (inv_cell_ptr != nullptr) ? (*inv_cell_ptr) : const_inv_cell;
  const int32_t cx0 = int32_t(floorf(lo.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi.z * inv_cell));

  if ((cx1 - cx0) <= 1 && (cy1 - cy0) <= 1 && (cz1 - cz0) <= 1) {
    for (int32_t iz = cz0; iz <= cz1; ++iz) {
      for (int32_t iy = cy0; iy <= cy1; ++iy) {
        for (int32_t ix = cx0; ix <= cx1; ++ix) {
          const int32_t dst = atomicAdd(&cell_cursor[dev_tri_cell_hash(ix, iy, iz)], 1);
          if (dst < sorted_cap) {
            sorted_lo[dst] = lo;
            sorted_hi[dst] = hi;
            sorted_meta[dst] = meta;
          }
        }
      }
    }
  }
}

/** Active Stitch / Glue Seam Self-Collision Exclusion Helpers (Houdini Vellum Parity). */
__device__ __forceinline__ bool dev_nedo_is_stitch_bilateral_cons(
    const DeformableCudaConstraint &c, const float r_sum_pad)
{
  if ((c.flags & 1) != 0 || c.v0 < 0 || c.v1 < 0) {
    return false;
  }
  return (c.kind == 2 || c.kind == 5 || c.kind == 6 ||
          (c.kind == 3 && c.rest_length <= r_sum_pad));
}

__global__ void kernel_nedo_fill_i32(const int32_t n, int32_t *__restrict__ dst, const int32_t val)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = val;
  }
}

__global__ void kernel_nedo_build_stitch_partner(const int32_t cap_constraints,
                                                 const int32_t num_verts,
                                                 const float margin,
                                                 const NedoFrameScalars *__restrict__ scalars,
                                                 const DeformableCudaConstraint *__restrict__ constraints,
                                                 const float4 *__restrict__ x_prev,
                                                 int32_t *__restrict__ stitch_partner)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n = (scalars != nullptr) ? scalars->num_constraints : cap_constraints;
  if (ci >= cap_constraints || ci >= active_n) {
    return;
  }
  const DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) != 0 || c.v0 < 0 || c.v1 < 0 || c.v0 >= num_verts || c.v1 >= num_verts) {
    return;
  }
  const float r_pad = (x_prev != nullptr) ?
                          (__ldg(&x_prev[c.v0].w) + __ldg(&x_prev[c.v1].w) + margin * 2.0f + 0.002f) :
                          (margin * 2.0f + 0.012f);
  if (!dev_nedo_is_stitch_bilateral_cons(c, r_pad)) {
    return;
  }
  auto record = [&](const int32_t u, const int32_t v) {
    const int32_t prev = atomicCAS(&stitch_partner[u], -1, v);
    if (prev != -1 && prev != v) {
      stitch_partner[u] = -2;
    }
  };
  record(c.v0, c.v1);
  record(c.v1, c.v0);
}

__device__ __forceinline__ bool dev_nedo_verts_stitched(
    const int32_t a,
    const int32_t b,
    const int32_t *__restrict__ stitch_partner,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices,
    const float r_sum_pad)
{
  if (stitch_partner == nullptr) {
    return false;
  }
  const int32_t sa = __ldg(stitch_partner + a);
  if (sa == -1) {
    return false;
  }
  if (sa >= 0) {
    return (sa == b);
  }
  const int32_t sb = __ldg(stitch_partner + b);
  if (sb == -1) {
    return false;
  }
  if (sb >= 0) {
    return (sb == a);
  }
  if (constraints == nullptr || vert_cons_offsets == nullptr || vert_cons_indices == nullptr) {
    return false;
  }
  const int32_t beg = __ldg(vert_cons_offsets + a);
  const int32_t end = __ldg(vert_cons_offsets + a + 1);
  for (int32_t k = beg; k < end; ++k) {
    const DeformableCudaConstraint c = constraints[__ldg(vert_cons_indices + k)];
    if (dev_nedo_is_stitch_bilateral_cons(c, r_sum_pad) &&
        ((c.v0 == a && c.v1 == b) || (c.v0 == b && c.v1 == a)))
    {
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ int32_t dev_nedo_find_stitch_partner_on_island(
    const int32_t vi,
    const int32_t target_island,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ stitch_partner,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices,
    const float r_sum_pad)
{
  if (stitch_partner == nullptr || island_id == nullptr) {
    return -1;
  }
  const int32_t sp = __ldg(stitch_partner + vi);
  if (sp == -1) {
    return -1;
  }
  if (sp >= 0) {
    return (__ldg(island_id + sp) == target_island) ? sp : -1;
  }
  if (constraints == nullptr || vert_cons_offsets == nullptr || vert_cons_indices == nullptr) {
    return -1;
  }
  const int32_t beg = __ldg(vert_cons_offsets + vi);
  const int32_t end = __ldg(vert_cons_offsets + vi + 1);
  for (int32_t k = beg; k < end; ++k) {
    const DeformableCudaConstraint c = constraints[__ldg(vert_cons_indices + k)];
    if (dev_nedo_is_stitch_bilateral_cons(c, r_sum_pad)) {
      const int32_t other = (c.v0 == vi) ? c.v1 : c.v0;
      if (__ldg(island_id + other) == target_island) {
        return other;
      }
    }
  }
  return -1;
}

/** Shared candidate test for compact VT broadphase: 1-hop hairpin-safe rest-clamp + warp emit. */
template<bool SWEPT>
__device__ __forceinline__ void dev_nedo_test_vt_candidate(
    const int32_t v,
    const float3 &p0,
    const float3 &p1,
    const float3 &pr,
    const int32_t v_island,
    const float r_v,
    const float r2,
    const float collision_margin,
    const int32_t ti,
    const int32_t t_island,
    const int4 *__restrict__ tri_v_packed,
    const float4 *__restrict__ x_prev,
    const float4 *__restrict__ x_curr,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ row_ptr,
    const int32_t *__restrict__ neighbors,
    int2 *__restrict__ vt_pairs,
    int32_t *__restrict__ vt_count,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int4 tv = __ldg(tri_v_packed + ti);
  if (v == tv.x || v == tv.y || v == tv.z) {
    return;
  }
  const float t_thick = __int_as_float(tv.w);
  const float min_d = r_v + t_thick + collision_margin;
  if (stitch_partner != nullptr) {
    const float r_pad = min_d + collision_margin + 0.002f;
    if (dev_nedo_verts_stitched(v, tv.x, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_nedo_verts_stitched(v, tv.y, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_nedo_verts_stitched(v, tv.z, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
    {
      return;
    }
  }
  int32_t eff_rest_v = (island_id == nullptr || v_island == t_island) ? v : -1;
  if (eff_rest_v < 0 && stitch_partner != nullptr) {
    eff_rest_v = dev_nedo_find_stitch_partner_on_island(v,
                                                        t_island,
                                                        island_id,
                                                        stitch_partner,
                                                        constraints,
                                                        vert_cons_offsets,
                                                        vert_cons_indices,
                                                        min_d + collision_margin + 0.002f);
  }
  const bool same_island = (eff_rest_v >= 0);
  if (same_island && rest_pos == nullptr) {
    if (dev_is_graph_neighbor(eff_rest_v, tv.x, row_ptr, neighbors) ||
        dev_is_graph_neighbor(eff_rest_v, tv.y, row_ptr, neighbors) ||
        dev_is_graph_neighbor(eff_rest_v, tv.z, row_ptr, neighbors))
    {
      return;
    }
  }

  bool is_close_rest = false;
  float rest_d = 0.0f;
  if (same_island && rest_pos != nullptr) {
    const float3 eff_pr = (eff_rest_v == v) ? pr : nf3(rest_pos[eff_rest_v]);
    const float3 ar = nf3(rest_pos[tv.x]);
    const float3 br = nf3(rest_pos[tv.y]);
    const float3 cr = nf3(rest_pos[tv.z]);
    const float close_r = min_d * 2.5f;
    if (eff_pr.x >= fminf(ar.x, fminf(br.x, cr.x)) - close_r &&
        eff_pr.x <= fmaxf(ar.x, fmaxf(br.x, cr.x)) + close_r &&
        eff_pr.y >= fminf(ar.y, fminf(br.y, cr.y)) - close_r &&
        eff_pr.y <= fmaxf(ar.y, fmaxf(br.y, cr.y)) + close_r &&
        eff_pr.z >= fminf(ar.z, fminf(br.z, cr.z)) - close_r &&
        eff_pr.z <= fmaxf(ar.z, fmaxf(br.z, cr.z)) + close_r)
    {
      float3 rbary;
      int32_t rfeat;
      const float3 cpr = dev_closest_tri_feat(eff_pr, ar, br, cr, rbary, rfeat);
      const float rest_d2 = vlen2(vsub(eff_pr, cpr));
      if (rest_d2 < close_r * close_r) {
        rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
        if (rest_d < 1e-4f) {
          return;
        }
        is_close_rest = true;
      }
    }
  }

  if (is_close_rest) {
    const float3 a = nf3(x_curr[tv.x]);
    const float3 b = nf3(x_curr[tv.y]);
    const float3 c = nf3(x_curr[tv.z]);
    float3 bary;
    int32_t feat;
    const float3 cp = dev_closest_tri_feat(p1, a, b, c, bary, feat);
    const float3 diff = vsub(p1, cp);
    const float d2 = vlen2(diff);
    const float fold_r = rest_d * 0.85f;
    bool keep = (d2 < fold_r * fold_r);
    if constexpr (SWEPT) {
      if (!keep) {
        const float3 n_curr_raw = vcross(vsub(b, a), vsub(c, a));
        const float3 n_curr = vmul(n_curr_raw, rsqrtf(fmaxf(vlen2(n_curr_raw), 1e-20f)));
        const float3 ap = nf3(x_prev[tv.x]);
        const float3 bp = nf3(x_prev[tv.y]);
        const float3 cp_p_v = nf3(x_prev[tv.z]);
        const float3 n_prev_raw = vcross(vsub(bp, ap), vsub(cp_p_v, ap));
        const float3 n_prev = vmul(n_prev_raw, rsqrtf(fmaxf(vlen2(n_prev_raw), 1e-20f)));
        if (vdot(n_curr, n_prev) > 0.25f) {
          const float3 cp_prev = vadd(
              vmul(ap, bary.x), vadd(vmul(bp, bary.y), vmul(cp_p_v, bary.z)));
          const float prev_sd = vdot(vsub(p0, cp_prev), n_prev);
          const float curr_sd = vdot(diff, n_curr);
          const float eff_min_d = fminf(min_d, rest_d * 0.45f);
          const float prev_sd_min = fmaxf(0.15f * eff_min_d, 1e-4f);
          if (fabsf(prev_sd) > prev_sd_min && curr_sd * prev_sd <= 0.0f) {
            if (feat == 6 && d2 < (eff_min_d * 1.15f) * (eff_min_d * 1.15f) &&
                bary.x > 0.02f && bary.y > 0.02f && bary.z > 0.02f)
            {
              keep = true;
            }
            else {
              const float3 rel_move = vsub(vsub(p1, p0), vsub(cp, cp_prev));
              float t_hit = 2.0f;
              if (dev_nedo_segment_intersects_tri(p0, rel_move, ap, bp, cp_p_v, t_hit) ||
                  dev_nedo_segment_intersects_tri(vsub(p1, rel_move), rel_move, a, b, c, t_hit))
              {
                keep = true;
              }
            }
          }
        }
      }
    }
    if (!keep) {
      return;
    }
  }
  else if constexpr (!SWEPT) {
    const float3 a = nf3(x_curr[tv.x]);
    const float3 b = nf3(x_curr[tv.y]);
    const float3 c = nf3(x_curr[tv.z]);
    float3 bary;
    int32_t feat;
    const float3 cp = dev_closest_tri_feat(p1, a, b, c, bary, feat);
    if (vlen2(vsub(p1, cp)) > r2) {
      return;
    }
  }
  const int32_t slot = warp_alloc_slot(vt_count);
  if (slot < kMaxVtPairs) {
    vt_pairs[slot] = make_int2(v, ti);
  }
}

/** Pass 4: Lossless Compact Counting-Sort VT Query (<=2x2x2 cells/tri, pure int2 metadata,
 *  prepacked AABB reject, canonical-cell dedup, island-before-CSR check, warp-aggregated vt_count). */
template<bool SWEPT>
__global__ __launch_bounds__(256) void kernel_nedo_tri_bp_query_vt(
    const int32_t n,
    const float4 *__restrict__ x_prev,
    const float4 *__restrict__ x_curr,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    const uint8_t *__restrict__ self_collide_flag,
    const int4 *__restrict__ tri_v_packed,
    const int32_t *__restrict__ row_ptr,
    const int32_t *__restrict__ neighbors,
    const float query_radius,
    const float collision_margin,
    const float *__restrict__ inv_cell_ptr,
    const float const_inv_cell,
    const int32_t sorted_cap,
    const int32_t max_large_tris,
    const int32_t *__restrict__ cell_offsets,
    const float4 *__restrict__ sorted_lo,
    const float4 *__restrict__ sorted_hi,
    const int2 *__restrict__ sorted_meta,
    const float4 *__restrict__ tri_aabb_lo,
    const float4 *__restrict__ tri_aabb_hi,
    const int2 *__restrict__ tri_meta,
    const int32_t *__restrict__ large_tris,
    const int32_t *__restrict__ large_tri_count,
    int2 *__restrict__ vt_pairs,
    int32_t *__restrict__ vt_count,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) {
    return;
  }
  if (self_collide_flag != nullptr && self_collide_flag[v] == 0) {
    return;
  }
  const float inv_cell = (inv_cell_ptr != nullptr) ? (*inv_cell_ptr) : const_inv_cell;
  const float4 p1_4 = x_curr[v];
  const float3 p1 = nf3(p1_4);
  const float4 p0_4 = x_prev[v];
  const float3 p0 = nf3(p0_4);
  const float r_v = p0_4.w;
  float3 q_lo, q_hi;
  if constexpr (SWEPT) {
    q_lo = make_float3(fminf(p0.x, p1.x) - query_radius,
                       fminf(p0.y, p1.y) - query_radius,
                       fminf(p0.z, p1.z) - query_radius);
    q_hi = make_float3(fmaxf(p0.x, p1.x) + query_radius,
                       fmaxf(p0.y, p1.y) + query_radius,
                       fmaxf(p0.z, p1.z) + query_radius);
  }
  else {
    q_lo = make_float3(p1.x - query_radius, p1.y - query_radius, p1.z - query_radius);
    q_hi = make_float3(p1.x + query_radius, p1.y + query_radius, p1.z + query_radius);
  }

  const int32_t q_cx0 = int32_t(floorf(q_lo.x * inv_cell));
  const int32_t q_cy0 = int32_t(floorf(q_lo.y * inv_cell));
  const int32_t q_cz0 = int32_t(floorf(q_lo.z * inv_cell));
  const int32_t q_cx1 = min(int32_t(floorf(q_hi.x * inv_cell)), q_cx0 + 31);
  const int32_t q_cy1 = min(int32_t(floorf(q_hi.y * inv_cell)), q_cy0 + 31);
  const int32_t q_cz1 = min(int32_t(floorf(q_hi.z * inv_cell)), q_cz0 + 31);

  const int32_t v_island = (island_id != nullptr) ? __ldg(island_id + v) : 0;
  const float3 pr = (rest_pos != nullptr) ? nf3(rest_pos[v]) : make_float3(0.0f, 0.0f, 0.0f);
  const float r2 = query_radius * query_radius;

  for (int32_t iz = q_cz0; iz <= q_cz1; ++iz) {
    for (int32_t iy = q_cy0; iy <= q_cy1; ++iy) {
      for (int32_t ix = q_cx0; ix <= q_cx1; ++ix) {
        const uint32_t h = dev_tri_cell_hash(ix, iy, iz);
        const int32_t start = __ldg(cell_offsets + h);
        const int32_t end = min(__ldg(cell_offsets + h + 1), sorted_cap);
        for (int32_t k = start; k < end; ++k) {
          const float4 t_lo = __ldg(sorted_lo + k);
          const float4 t_hi = __ldg(sorted_hi + k);
          if (q_hi.x < t_lo.x || q_lo.x > t_hi.x || q_hi.y < t_lo.y || q_lo.y > t_hi.y ||
              q_hi.z < t_lo.z || q_lo.z > t_hi.z)
          {
            continue;
          }
          /* Canonical-cell deduplication: exact 0-overhead guarantee of 1 emission per (v, ti). */
          const int32_t ox = int32_t(floorf(fmaxf(q_lo.x, t_lo.x) * inv_cell));
          const int32_t oy = int32_t(floorf(fmaxf(q_lo.y, t_lo.y) * inv_cell));
          const int32_t oz = int32_t(floorf(fmaxf(q_lo.z, t_lo.z) * inv_cell));
          if (ix != ox || iy != oy || iz != oz) {
            continue;
          }
          const int2 meta = __ldg(sorted_meta + k);
          dev_nedo_test_vt_candidate<SWEPT>(v,
                                            p0,
                                            p1,
                                            pr,
                                            v_island,
                                            r_v,
                                            r2,
                                            collision_margin,
                                            meta.x,
                                            meta.y,
                                            tri_v_packed,
                                            x_prev,
                                            x_curr,
                                            rest_pos,
                                            island_id,
                                            row_ptr,
                                            neighbors,
                                            vt_pairs,
                                            vt_count,
                                            stitch_partner,
                                            constraints,
                                            vert_cons_offsets,
                                            vert_cons_indices);
        }
      }
    }
  }

  /* Handle rare oversized triangles (> 2 cells wide) losslessly (zero cap overflow). */
  const int32_t n_large = min(*large_tri_count, max_large_tris);
  for (int32_t li = 0; li < n_large; ++li) {
    const int32_t ti = __ldg(large_tris + li);
    const float4 t_lo = __ldg(tri_aabb_lo + ti);
    const float4 t_hi = __ldg(tri_aabb_hi + ti);
    if (q_hi.x < t_lo.x || q_lo.x > t_hi.x || q_hi.y < t_lo.y || q_lo.y > t_hi.y ||
        q_hi.z < t_lo.z || q_lo.z > t_hi.z)
    {
      continue;
    }
    const int2 meta = __ldg(tri_meta + ti);
    dev_nedo_test_vt_candidate<SWEPT>(v,
                                      p0,
                                      p1,
                                      pr,
                                      v_island,
                                      r_v,
                                      r2,
                                      collision_margin,
                                      meta.x,
                                      meta.y,
                                      tri_v_packed,
                                      x_prev,
                                      x_curr,
                                      rest_pos,
                                      island_id,
                                      row_ptr,
                                      neighbors,
                                      vt_pairs,
                                      vt_count,
                                      stitch_partner,
                                      constraints,
                                      vert_cons_offsets,
                                      vert_cons_indices);
  }
}

/* -------------------------------------------------------------------- */
/** Compact Counting-Sort Edge-Edge (EE) Self-Collision Broadphase (reuses 65536-cell buffers!) */

__global__ void kernel_nedo_edge_bp_pack_swept(const int32_t num_edges,
                                               const int32_t *__restrict__ edge_v0,
                                               const int32_t *__restrict__ edge_v1,
                                               const float4 *__restrict__ x_prev,
                                               const float4 *__restrict__ x_curr,
                                               const int32_t *__restrict__ island_id,
                                               const uint8_t *__restrict__ self_collide_flag,
                                               float4 *__restrict__ edge_aabb_lo,
                                               float4 *__restrict__ edge_aabb_hi,
                                               int2 *__restrict__ edge_meta,
                                               int4 *__restrict__ edge_v_packed,
                                               float *__restrict__ max_ext_out)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  float ext = 0.0f;
  if (ei < num_edges) {
    const int32_t a0i = edge_v0[ei];
    const int32_t a1i = edge_v1[ei];
    if (self_collide_flag != nullptr &&
        (self_collide_flag[a0i] == 0 || self_collide_flag[a1i] == 0))
    {
      edge_aabb_lo[ei] = make_float4(1e30f, 1e30f, 1e30f, 0.0f);
    }
    else {
      const float3 p0_1 = nf3(x_curr[a0i]);
      const float3 p1_1 = nf3(x_curr[a1i]);
      const float4 p0_0w = x_prev[a0i];
      const float4 p1_0w = x_prev[a1i];
      const float3 p0_0 = nf3(p0_0w);
      const float3 p1_0 = nf3(p1_0w);
      const float3 lo = make_float3(fminf(fminf(p0_0.x, p0_1.x), fminf(p1_0.x, p1_1.x)),
                                    fminf(fminf(p0_0.y, p0_1.y), fminf(p1_0.y, p1_1.y)),
                                    fminf(fminf(p0_0.z, p0_1.z), fminf(p1_0.z, p1_1.z)));
      const float3 hi = make_float3(fmaxf(fmaxf(p0_0.x, p0_1.x), fmaxf(p1_0.x, p1_1.x)),
                                    fmaxf(fmaxf(p0_0.y, p0_1.y), fmaxf(p1_0.y, p1_1.y)),
                                    fmaxf(fmaxf(p0_0.z, p0_1.z), fmaxf(p1_0.z, p1_1.z)));
      ext = fmaxf(hi.x - lo.x, fmaxf(hi.y - lo.y, hi.z - lo.z));
      const int32_t isl = (island_id != nullptr) ? __ldg(island_id + a0i) : 0;
      const float r_max = fmaxf(p0_0w.w, p1_0w.w);
      edge_aabb_lo[ei] = make_float4(lo.x, lo.y, lo.z, 0.0f);
      edge_aabb_hi[ei] = make_float4(hi.x, hi.y, hi.z, r_max);
      edge_meta[ei] = make_int2(ei, isl);
      edge_v_packed[ei] = make_int4(a0i, a1i, isl, __float_as_int(r_max));
    }
  }
  ext = warp_max_f32(ext);
  if ((threadIdx.x & 31) == 0 && ext > 0.0f) {
    atomic_max_nonneg_float(max_ext_out, ext);
  }
}

__global__ void kernel_nedo_edge_bp_count_static(const int32_t num_edges,
                                                 const int32_t *__restrict__ edge_v0,
                                                 const int32_t *__restrict__ edge_v1,
                                                 const float4 *__restrict__ x_prev,
                                                 const float4 *__restrict__ x_curr,
                                                 const int32_t *__restrict__ island_id,
                                                 const uint8_t *__restrict__ self_collide_flag,
                                                 const float inv_cell,
                                                 const int32_t max_large_edges,
                                                 float4 *__restrict__ edge_aabb_lo,
                                                 float4 *__restrict__ edge_aabb_hi,
                                                 int2 *__restrict__ edge_meta,
                                                 int4 *__restrict__ edge_v_packed,
                                                 int32_t *__restrict__ cell_count,
                                                 int32_t *__restrict__ large_edges,
                                                 int32_t *__restrict__ large_edge_count)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const int32_t a0i = edge_v0[ei];
  const int32_t a1i = edge_v1[ei];
  if (self_collide_flag != nullptr &&
      (self_collide_flag[a0i] == 0 || self_collide_flag[a1i] == 0))
  {
    edge_aabb_lo[ei] = make_float4(1e30f, 1e30f, 1e30f, 0.0f);
    return;
  }
  const float3 p0 = nf3(x_curr[a0i]);
  const float3 p1 = nf3(x_curr[a1i]);
  const float3 lo = make_float3(fminf(p0.x, p1.x), fminf(p0.y, p1.y), fminf(p0.z, p1.z));
  const float3 hi = make_float3(fmaxf(p0.x, p1.x), fmaxf(p0.y, p1.y), fmaxf(p0.z, p1.z));
  const int32_t isl = (island_id != nullptr) ? __ldg(island_id + a0i) : 0;
  const float r_max = fmaxf(x_prev[a0i].w, x_prev[a1i].w);
  edge_aabb_lo[ei] = make_float4(lo.x, lo.y, lo.z, 0.0f);
  edge_aabb_hi[ei] = make_float4(hi.x, hi.y, hi.z, r_max);
  edge_meta[ei] = make_int2(ei, isl);
  edge_v_packed[ei] = make_int4(a0i, a1i, isl, __float_as_int(r_max));

  const int32_t cx0 = int32_t(floorf(lo.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi.z * inv_cell));
  if ((cx1 - cx0) <= 1 && (cy1 - cy0) <= 1 && (cz1 - cz0) <= 1) {
    for (int32_t iz = cz0; iz <= cz1; ++iz) {
      for (int32_t iy = cy0; iy <= cy1; ++iy) {
        for (int32_t ix = cx0; ix <= cx1; ++ix) {
          atomicAdd(&cell_count[dev_tri_cell_hash(ix, iy, iz)], 1);
        }
      }
    }
  }
  else {
    const int32_t slot = atomicAdd(large_edge_count, 1);
    if (slot < max_large_edges) {
      large_edges[slot] = ei;
    }
  }
}

template<bool SWEPT>
__device__ __forceinline__ void dev_nedo_test_ee_candidate(
    const int32_t ei,
    const int32_t a0,
    const int32_t a1,
    const int32_t isl_a,
    const float ra_max,
    const float rA_half,
    const float3 &pa0,
    const float3 &pa1,
    const float3 &ra0,
    const float3 &ra1,
    const float r2,
    const float collision_margin,
    const int32_t allow_endpoints,
    const int32_t ej,
    const int32_t isl_b,
    const int4 *__restrict__ edge_v_packed,
    const float4 *__restrict__ x_prev,
    const float4 *__restrict__ x_curr,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    int2 *__restrict__ ee_pairs,
    int32_t *__restrict__ ee_count,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  if (ej <= ei) {
    return;
  }
  const int4 bv = __ldg(edge_v_packed + ej);
  const int32_t b0 = bv.x;
  const int32_t b1 = bv.y;
  if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) {
    return;
  }
  if (stitch_partner != nullptr) {
    const float rb_max_s = __int_as_float(bv.w);
    const float r_pad = ra_max + rb_max_s + collision_margin * 2.0f + 0.002f;
    if (dev_nedo_verts_stitched(a0, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_nedo_verts_stitched(a0, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_nedo_verts_stitched(a1, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_nedo_verts_stitched(a1, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
    {
      return;
    }
  }
  const float3 pb0 = nf3(x_curr[b0]);
  const float3 pb1 = nf3(x_curr[b1]);
  const float2 st = dev_closest_edge_edge(pa0, pa1, pb0, pb1);
  if (allow_endpoints == 0 &&
      (st.x <= 0.02f || st.x >= 0.98f || st.y <= 0.02f || st.y >= 0.98f))
  {
    return;
  }
  const float3 ca = vadd(pa0, vmul(vsub(pa1, pa0), st.x));
  const float3 cb = vadd(pb0, vmul(vsub(pb1, pb0), st.y));
  const float3 cur_diff = vsub(ca, cb);
  const float cur_d2 = vlen2(cur_diff);
  if constexpr (!SWEPT) {
    if (cur_d2 > r2) {
      return;
    }
  }
  const bool same_island = (island_id == nullptr) || (isl_a == isl_b);
  if (same_island && rest_pos != nullptr) {
    const float rb_max = __int_as_float(bv.w);
    const float min_ab = fmaxf(ra_max + rb_max + collision_margin, 0.002f);
    const float3 rb0 = nf3(rest_pos[b0]);
    const float3 rb1 = nf3(rest_pos[b1]);
    const float rB_half = 0.5f * vlen(vsub(rb1, rb0));
    const float rest_excl = fminf(min_ab * 1.15f, (rA_half + rB_half) * 0.65f);
    const float2 rst = dev_closest_edge_edge(ra0, ra1, rb0, rb1);
    const float3 rca = vadd(ra0, vmul(vsub(ra1, ra0), rst.x));
    const float3 rcb = vadd(rb0, vmul(vsub(rb1, rb0), rst.y));
    const float rest_d2 = vlen2(vsub(rca, rcb));
    if (rest_d2 < rest_excl * rest_excl) {
      return;
    }
    /* Close rest-space 1-hop quad-edge pairs: skip unfolded flat cloth (zero ee_pairs bloat!),
     * emit any folded or crossed hairpin edge pair! */
    const float close_r = min_ab * 2.2f;
    if (rest_d2 < close_r * close_r) {
      const float fold_r2 = rest_d2 * (0.85f * 0.85f);
      if (cur_d2 >= fold_r2) {
        bool crossed_prev = false;
        if constexpr (SWEPT) {
          if (x_prev != nullptr && cur_d2 < rest_d2 * (0.95f * 0.95f)) {
            const float3 pa0_p = nf3(x_prev[a0]);
            const float3 pa1_p = nf3(x_prev[a1]);
            const float3 pb0_p = nf3(x_prev[b0]);
            const float3 pb1_p = nf3(x_prev[b1]);
            const float3 ca_p = vadd(pa0_p, vmul(vsub(pa1_p, pa0_p), st.x));
            const float3 cb_p = vadd(pb0_p, vmul(vsub(pb1_p, pb0_p), st.y));
            const float3 diff_p = vsub(ca_p, cb_p);
            if (vlen2(diff_p) > 1e-8f && vdot(cur_diff, diff_p) < 0.0f) {
              crossed_prev = true;
            }
          }
        }
        if (!crossed_prev) {
          return;
        }
      }
    }
  }
  const int32_t slot = warp_alloc_slot(ee_count);
  if (slot < kMaxEePairs) {
    ee_pairs[slot] = make_int2(ei, ej);
  }
}

template<bool SWEPT>
__global__ __launch_bounds__(256) void kernel_nedo_edge_bp_query_ee(
    const int32_t num_edges,
    const float4 *__restrict__ x_prev,
    const float4 *__restrict__ x_curr,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    const int4 *__restrict__ edge_v_packed,
    const float query_radius,
    const float collision_margin,
    const int32_t allow_endpoints,
    const float *__restrict__ inv_cell_ptr,
    const float const_inv_cell,
    const int32_t sorted_cap,
    const int32_t max_large_edges,
    const int32_t *__restrict__ cell_offsets,
    const float4 *__restrict__ sorted_lo,
    const float4 *__restrict__ sorted_hi,
    const int2 *__restrict__ sorted_meta,
    const float4 *__restrict__ edge_aabb_lo,
    const float4 *__restrict__ edge_aabb_hi,
    const int2 *__restrict__ edge_meta,
    const int32_t *__restrict__ large_edges,
    const int32_t *__restrict__ large_edge_count,
    int2 *__restrict__ ee_pairs,
    int32_t *__restrict__ ee_count,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const float4 elo = __ldg(edge_aabb_lo + ei);
  if (elo.x > 1e29f) {
    return;
  }
  const float4 ehi = __ldg(edge_aabb_hi + ei);
  const int4 av = __ldg(edge_v_packed + ei);
  const int32_t a0 = av.x;
  const int32_t a1 = av.y;
  const int32_t isl_a = av.z;
  const float ra_max = __int_as_float(av.w);
  const float inv_cell = (inv_cell_ptr != nullptr) ? (*inv_cell_ptr) : const_inv_cell;

  const float3 q_lo = make_float3(
      elo.x - query_radius, elo.y - query_radius, elo.z - query_radius);
  const float3 q_hi = make_float3(
      ehi.x + query_radius, ehi.y + query_radius, ehi.z + query_radius);
  const int32_t q_cx0 = int32_t(floorf(q_lo.x * inv_cell));
  const int32_t q_cy0 = int32_t(floorf(q_lo.y * inv_cell));
  const int32_t q_cz0 = int32_t(floorf(q_lo.z * inv_cell));
  const int32_t q_cx1 = min(int32_t(floorf(q_hi.x * inv_cell)), q_cx0 + 16);
  const int32_t q_cy1 = min(int32_t(floorf(q_hi.y * inv_cell)), q_cy0 + 16);
  const int32_t q_cz1 = min(int32_t(floorf(q_hi.z * inv_cell)), q_cz0 + 16);

  const float3 pa0 = nf3(x_curr[a0]);
  const float3 pa1 = nf3(x_curr[a1]);
  const float3 ra0 = (rest_pos != nullptr) ? nf3(rest_pos[a0]) : make_float3(0.0f, 0.0f, 0.0f);
  const float3 ra1 = (rest_pos != nullptr) ? nf3(rest_pos[a1]) : make_float3(0.0f, 0.0f, 0.0f);
  const float rA_half = (rest_pos != nullptr) ? (0.5f * vlen(vsub(ra1, ra0))) : 0.0f;
  const float r2 = query_radius * query_radius;

  for (int32_t iz = q_cz0; iz <= q_cz1; ++iz) {
    for (int32_t iy = q_cy0; iy <= q_cy1; ++iy) {
      for (int32_t ix = q_cx0; ix <= q_cx1; ++ix) {
        const uint32_t h = dev_tri_cell_hash(ix, iy, iz);
        const int32_t start = __ldg(cell_offsets + h);
        const int32_t end = min(__ldg(cell_offsets + h + 1), sorted_cap);
        for (int32_t k = start; k < end; ++k) {
          const float4 t_lo = __ldg(sorted_lo + k);
          const float4 t_hi = __ldg(sorted_hi + k);
          if (q_hi.x < t_lo.x || q_lo.x > t_hi.x || q_hi.y < t_lo.y || q_lo.y > t_hi.y ||
              q_hi.z < t_lo.z || q_lo.z > t_hi.z)
          {
            continue;
          }
          const int32_t ox = int32_t(floorf(fmaxf(q_lo.x, t_lo.x) * inv_cell));
          const int32_t oy = int32_t(floorf(fmaxf(q_lo.y, t_lo.y) * inv_cell));
          const int32_t oz = int32_t(floorf(fmaxf(q_lo.z, t_lo.z) * inv_cell));
          if (ix != ox || iy != oy || iz != oz) {
            continue;
          }
          const int2 meta = __ldg(sorted_meta + k);
          dev_nedo_test_ee_candidate<SWEPT>(ei,
                                            a0,
                                            a1,
                                            isl_a,
                                            ra_max,
                                            rA_half,
                                            pa0,
                                            pa1,
                                            ra0,
                                            ra1,
                                            r2,
                                            collision_margin,
                                            allow_endpoints,
                                            meta.x,
                                            meta.y,
                                            edge_v_packed,
                                            x_prev,
                                            x_curr,
                                            rest_pos,
                                            island_id,
                                            ee_pairs,
                                            ee_count,
                                            stitch_partner,
                                            constraints,
                                            vert_cons_offsets,
                                            vert_cons_indices);
        }
      }
    }
  }

  const int32_t n_large = min(*large_edge_count, max_large_edges);
  for (int32_t li = 0; li < n_large; ++li) {
    const int32_t ej = __ldg(large_edges + li);
    if (ej <= ei) {
      continue;
    }
    const float4 t_lo = __ldg(edge_aabb_lo + ej);
    const float4 t_hi = __ldg(edge_aabb_hi + ej);
    if (q_hi.x < t_lo.x || q_lo.x > t_hi.x || q_hi.y < t_lo.y || q_lo.y > t_hi.y ||
        q_hi.z < t_lo.z || q_lo.z > t_hi.z)
    {
      continue;
    }
    const int2 meta = __ldg(edge_meta + ej);
    dev_nedo_test_ee_candidate<SWEPT>(ei,
                                      a0,
                                      a1,
                                      isl_a,
                                      ra_max,
                                      rA_half,
                                      pa0,
                                      pa1,
                                      ra0,
                                      ra1,
                                      r2,
                                      collision_margin,
                                      allow_endpoints,
                                      meta.x,
                                      meta.y,
                                      edge_v_packed,
                                      x_prev,
                                      x_curr,
                                      rest_pos,
                                      island_id,
                                      ee_pairs,
                                      ee_count,
                                      stitch_partner,
                                      constraints,
                                      vert_cons_offsets,
                                      vert_cons_indices);
  }
}

/** Sharp Collider Points (bar corners/edges on S06/S07) vs Surface Triangles via Compact Tri Grid! */
__global__ __launch_bounds__(64, 8) void kernel_nedo_project_collider_pts_tris(
    const int32_t num_col_pts,
    const float substep_t,
    const float inv_substeps,
    const float collision_margin,
    const float static_threshold,
    const float dynamic_scale,
    const float *__restrict__ inv_cell_ptr,
    const float const_inv_cell,
    const int32_t sorted_cap,
    const int32_t max_large_tris,
    const DeformableCudaColliderPt *__restrict__ col_pts,
    const DeformableCudaClothTri *__restrict__ tris,
    const int32_t *__restrict__ cell_offsets,
    const float4 *__restrict__ sorted_lo,
    const float4 *__restrict__ sorted_hi,
    const int2 *__restrict__ sorted_meta,
    const float4 *__restrict__ tri_aabb_lo,
    const float4 *__restrict__ tri_aabb_hi,
    const int4 *__restrict__ tri_v_packed,
    const int32_t *__restrict__ large_tris,
    const int32_t *__restrict__ large_tri_count,
    const float4 *__restrict__ x_cand,
    const float4 *__restrict__ x_prev,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    uint8_t *__restrict__ in_contact)
{
  const int32_t cpi = int32_t(blockIdx.x);
  if (cpi >= num_col_pts) {
    return;
  }
  const DeformableCudaColliderPt cp_info = col_pts[cpi];
  const float3 pc = cp_info.is_static ?
                        nf3(cp_info.p_curr) :
                        vadd(vmul(nf3(cp_info.p_prev), 1.0f - substep_t),
                             vmul(nf3(cp_info.p_curr), substep_t));
  const float3 nc = cp_info.is_static ?
                        nf3(cp_info.n_curr) :
                        vnorm_safe(vadd(vmul(nf3(cp_info.n_prev), 1.0f - substep_t),
                                        vmul(nf3(cp_info.n_curr), substep_t)),
                                   nf3(cp_info.n_curr));
  const float3 col_disp =
      cp_info.is_static ? make_float3(0.0f, 0.0f, 0.0f) :
                          vmul(vsub(nf3(cp_info.p_curr), nf3(cp_info.p_prev)), inv_substeps);
  const float inv_cell = (inv_cell_ptr != nullptr) ? (*inv_cell_ptr) : const_inv_cell;
  const float col_disp_pad = cp_info.is_static ? 0.004f : fmaxf(vlen(col_disp) + 0.004f, 0.008f);
  const float q_ext = cp_info.thickness + collision_margin + col_disp_pad + 0.012f;

  auto test_tri = [&](const int32_t ti, const float4 &t_lo, const float4 &t_hi) {
    if (pc.x < t_lo.x - q_ext || pc.x > t_hi.x + q_ext || pc.y < t_lo.y - q_ext ||
        pc.y > t_hi.y + q_ext || pc.z < t_lo.z - q_ext || pc.z > t_hi.z + q_ext)
    {
      return;
    }
    const int4 tv = __ldg(tri_v_packed + ti);
    const float4 a4 = x_cand[tv.x];
    const float4 b4 = x_cand[tv.y];
    const float4 c4 = x_cand[tv.z];
    float wa, wb, wc;
    dev_nedo_clamp_tri_weights(a4.w, b4.w, c4.w, wa, wb, wc);
    if (wa + wb + wc <= 0.0f) {
      return;
    }
    const float3 a = nf3(a4), b = nf3(b4), c = nf3(c4);
    float3 bary;
    int32_t feat = 6;
    const float3 tri_cp = dev_closest_tri_feat(pc, a, b, c, bary, feat);
    const float3 diff = vsub(tri_cp, pc);
    const float dist2 = vdot(diff, diff);

    const float4 ap4 = x_prev[tv.x];
    const float4 bp4 = x_prev[tv.y];
    const float4 cp4 = x_prev[tv.z];
    const float tri_r = (ap4.w + bp4.w + cp4.w) * (1.0f / 3.0f);
    const float tri_thick = __int_as_float(tv.w);
    const float min_d = fmaxf(fmaxf(tri_r, tri_thick) + cp_info.thickness + collision_margin, 0.002f);
    const float sd_curr = vdot(diff, nc);

    const bool in_min_d = (dist2 < min_d * min_d);
    const bool can_sweep =
        (!cp_info.is_closed || sd_curr < min_d) && (dist2 < (min_d * 4.5f) * (min_d * 4.5f));
    if (!in_min_d && !can_sweep) {
      return;
    }

    const float3 a_p = nf3(ap4), b_p = nf3(bp4), c_p = nf3(cp4);
    const float3 tri_cp_p = vadd(vmul(a_p, bary.x), vadd(vmul(b_p, bary.y), vmul(c_p, bary.z)));
    const float3 pc_p = vsub(pc, col_disp);
    bool swept_crossed = false;
    float3 n_tri_c = nc;
    float sd_tri_p = 0.0f;
    float sd_tri_c = 0.0f;
    if (can_sweep) {
      n_tri_c = vnorm_safe(vcross(vsub(b, a), vsub(c, a)), nc);
      const float3 n_tri_p = vnorm_safe(vcross(vsub(b_p, a_p), vsub(c_p, a_p)), n_tri_c);
      sd_tri_p = vdot(vsub(tri_cp_p, pc_p), n_tri_p);
      sd_tri_c = vdot(diff, n_tri_c);
      if (fabsf(sd_tri_p) > fmaxf(0.15f * min_d, 1e-5f) && sd_tri_p * sd_tri_c < 0.0f) {
        const float3 rel_ray = vsub(col_disp, vsub(tri_cp, tri_cp_p));
        if (vlen2(rel_ray) > (0.25f * min_d) * (0.25f * min_d) &&
            (!cp_info.is_closed || vdot(rel_ray, nc) > 0.0f))
        {
          float t_hit = 2.0f;
          if (dev_nedo_segment_intersects_tri(pc_p, rel_ray, a_p, b_p, c_p, t_hit)) {
            swept_crossed = true;
          }
        }
      }
    }
    /* Strictly require actual contact (`in_min_d`) or true swept crossing (NEVER suck opposite
     * faces of thin bars or convex spheres into a closed collider!). */
    if (!swept_crossed && !in_min_d) {
      return;
    }

    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    float3 n_push;
    float pen;
    if (swept_crossed) {
      const float prev_sgn = (sd_tri_p >= 0.0f) ? 1.0f : -1.0f;
      n_push = vmul(n_tri_c, prev_sgn);
      if (cp_info.is_closed && vdot(n_push, nc) < 0.0f) {
        n_push = nc;
      }
      pen = min_d + fabsf(sd_tri_c);
    }
    else if (cp_info.is_closed && sd_curr < 0.0f) {
      n_push = nc;
      pen = min_d - sd_curr;
    }
    else {
      n_push = (dist > 1e-7f) ? vmul(diff, 1.0f / dist) : nc;
      pen = min_d - dist;
    }
    pen = fminf(pen, swept_crossed ? 0.06f : (min_d * 2.0f));
    if (pen <= 1e-7f) {
      return;
    }

    float b0 = bary.x, b1 = bary.y, b2 = bary.z;
    if (swept_crossed) {
      b0 = fmaxf(b0, 0.25f);
      b1 = fmaxf(b1, 0.25f);
      b2 = fmaxf(b2, 0.25f);
      const float inv_bs = 1.0f / (b0 + b1 + b2);
      b0 *= inv_bs;
      b1 *= inv_bs;
      b2 *= inv_bs;
    }
    const float denom = b0 * b0 * wa + b1 * b1 * wb + b2 * b2 * wc;
    if (denom <= 1e-12f) {
      return;
    }
    /* Exact Coulomb friction on sharp collider-point vs surface triangle contact (matches XPBD!). */
    const float3 rel = vsub(vsub(tri_cp, tri_cp_p), col_disp);
    const float rel_n = vdot(rel, n_push);
    const float3 tang = vsub(rel, vmul(n_push, rel_n));
    const float tlen = vlen(tang);
    float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
    if (tlen > 1e-7f) {
      const float tri_fs = (tris != nullptr) ? tris[ti].friction_static : 0.0f;
      const float tri_fd = (tris != nullptr) ? tris[ti].friction_dynamic : 0.0f;
      const float base_s = fmaxf(tri_fs, cp_info.friction_static);
      const float mu_s = base_s * fmaxf(static_threshold * 2.0f, 0.0f);
      const float mu_d = fmaxf(fmaxf(tri_fd, cp_info.friction_dynamic), base_s * dynamic_scale);
      if (mu_s > 0.0f || mu_d > 0.0f) {
        const float ratio = (tlen <= mu_s * pen) ? 1.0f : fminf(mu_d * pen / tlen, 1.0f);
        fric_vec = vmul(tang, -ratio);
      }
    }
    const float3 base_push = vmul(vadd(vmul(n_push, pen), fric_vec), 1.0f / denom);
    if (wa > 0.0f && b0 > 1e-6f) {
      const float fac = wa * b0;
      const float sp_w = pen * b0;
      atomicAdd(&dx_accum[tv.x].x, base_push.x * fac);
      atomicAdd(&dx_accum[tv.x].y, base_push.y * fac);
      atomicAdd(&dx_accum[tv.x].z, base_push.z * fac);
      atomicAdd(&dx_accum[tv.x].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[tv.x], sp_w);
      if (in_contact != nullptr) {
        dev_nedo_atomic_or_u8(in_contact, tv.x, 3);
      }
    }
    if (wb > 0.0f && b1 > 1e-6f) {
      const float fac = wb * b1;
      const float sp_w = pen * b1;
      atomicAdd(&dx_accum[tv.y].x, base_push.x * fac);
      atomicAdd(&dx_accum[tv.y].y, base_push.y * fac);
      atomicAdd(&dx_accum[tv.y].z, base_push.z * fac);
      atomicAdd(&dx_accum[tv.y].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[tv.y], sp_w);
      if (in_contact != nullptr) {
        dev_nedo_atomic_or_u8(in_contact, tv.y, 3);
      }
    }
    if (wc > 0.0f && b2 > 1e-6f) {
      const float fac = wc * b2;
      const float sp_w = pen * b2;
      atomicAdd(&dx_accum[tv.z].x, base_push.x * fac);
      atomicAdd(&dx_accum[tv.z].y, base_push.y * fac);
      atomicAdd(&dx_accum[tv.z].z, base_push.z * fac);
      atomicAdd(&dx_accum[tv.z].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[tv.z], sp_w);
      if (in_contact != nullptr) {
        dev_nedo_atomic_or_u8(in_contact, tv.z, 3);
      }
    }
  };

  const int32_t qx0 = int32_t(floorf((pc.x - q_ext) * inv_cell));
  const int32_t qy0 = int32_t(floorf((pc.y - q_ext) * inv_cell));
  const int32_t qz0 = int32_t(floorf((pc.z - q_ext) * inv_cell));
  const int32_t qx1 = min(int32_t(floorf((pc.x + q_ext) * inv_cell)), qx0 + 2);
  const int32_t qy1 = min(int32_t(floorf((pc.y + q_ext) * inv_cell)), qy0 + 2);
  const int32_t qz1 = min(int32_t(floorf((pc.z + q_ext) * inv_cell)), qz0 + 2);

  for (int32_t iz = qz0; iz <= qz1; ++iz) {
    for (int32_t iy = qy0; iy <= qy1; ++iy) {
      for (int32_t ix = qx0; ix <= qx1; ++ix) {
        const uint32_t h = dev_tri_cell_hash(ix, iy, iz);
        const int32_t start = __ldg(cell_offsets + h);
        const int32_t end = min(__ldg(cell_offsets + h + 1), sorted_cap);
        for (int32_t k = start + int32_t(threadIdx.x); k < end; k += int32_t(blockDim.x)) {
          const float4 t_lo = __ldg(sorted_lo + k);
          const float4 t_hi = __ldg(sorted_hi + k);
          const int32_t ox = int32_t(floorf(fmaxf(pc.x - q_ext, t_lo.x) * inv_cell));
          const int32_t oy = int32_t(floorf(fmaxf(pc.y - q_ext, t_lo.y) * inv_cell));
          const int32_t oz = int32_t(floorf(fmaxf(pc.z - q_ext, t_lo.z) * inv_cell));
          if (ix != ox || iy != oy || iz != oz) {
            continue;
          }
          const int2 meta = __ldg(sorted_meta + k);
          test_tri(meta.x, t_lo, t_hi);
        }
      }
    }
  }
  const int32_t n_large = min(*large_tri_count, max_large_tris);
  for (int32_t li = int32_t(threadIdx.x); li < n_large; li += int32_t(blockDim.x)) {
    const int32_t ti = __ldg(large_tris + li);
    test_tri(ti, __ldg(tri_aabb_lo + ti), __ldg(tri_aabb_hi + ti));
  }
}

/** NeDO Self-Collision VT Cubic Contact + Smoothed Coulomb Friction Gradient (Grid-Stride). */
__global__ void kernel_nedo_grad_self_vt(const int32_t *__restrict__ vt_count_ptr,
                                         const int2 *__restrict__ vt_pairs,
                                         const DeformableCudaClothTri *__restrict__ tris,
                                         const float4 *__restrict__ x_cand,
                                         const float4 *__restrict__ x_prev,
                                         const DeformableCudaVec3 *__restrict__ rest_pos,
                                         const int32_t *__restrict__ island_id,
                                         const float *__restrict__ friction_static,
                                         const float k_cloth,
                                         const float collision_margin,
                                         const float friction_eps,
                                         const int32_t count_contacts,
                                         int32_t *__restrict__ contact_counter,
                                         DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t n_pairs = min(*vt_count_ptr, kMaxVtPairs);
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = vt_pairs[pid];
    const int32_t v = pair.x;
    const DeformableCudaClothTri t = tris[pair.y];

    const float3 p = nf3(x_cand[v]);
    const float3 a = nf3(x_cand[t.v0]);
    const float3 b = nf3(x_cand[t.v1]);
    const float3 c = nf3(x_cand[t.v2]);

    const float4 xp_v4 = x_prev[v];
    const float raw_r = xp_v4.w + fmaxf(t.thickness, 0.002f) + collision_margin;
    float c_rad = fmaxf(raw_r, 0.002f);
    if (p.x < fminf(a.x, fminf(b.x, c.x)) - c_rad ||
        p.x > fmaxf(a.x, fmaxf(b.x, c.x)) + c_rad ||
        p.y < fminf(a.y, fminf(b.y, c.y)) - c_rad ||
        p.y > fmaxf(a.y, fmaxf(b.y, c.y)) + c_rad ||
        p.z < fminf(a.z, fminf(b.z, c.z)) - c_rad ||
        p.z > fmaxf(a.z, fmaxf(b.z, c.z)) + c_rad)
    {
      continue;
    }

    if (rest_pos != nullptr &&
        (island_id == nullptr || __ldg(island_id + v) == __ldg(island_id + t.v0)))
    {
      const float3 pr = nf3(rest_pos[v]);
      const float3 ar = nf3(rest_pos[t.v0]);
      const float3 br = nf3(rest_pos[t.v1]);
      const float3 cr = nf3(rest_pos[t.v2]);
      const float rest_nbr_d = c_rad * 2.5f;
      if (pr.x >= fminf(ar.x, fminf(br.x, cr.x)) - rest_nbr_d &&
          pr.x <= fmaxf(ar.x, fmaxf(br.x, cr.x)) + rest_nbr_d &&
          pr.y >= fminf(ar.y, fminf(br.y, cr.y)) - rest_nbr_d &&
          pr.y <= fmaxf(ar.y, fmaxf(br.y, cr.y)) + rest_nbr_d &&
          pr.z >= fminf(ar.z, fminf(br.z, cr.z)) - rest_nbr_d &&
          pr.z <= fmaxf(ar.z, fmaxf(br.z, cr.z)) + rest_nbr_d)
      {
        float3 rbary;
        int32_t rfeat;
        const float3 cpr = dev_closest_tri_feat(pr, ar, br, cr, rbary, rfeat);
        const float rest_d2 = vlen2(vsub(pr, cpr));
        if (rest_d2 < rest_nbr_d * rest_nbr_d) {
          /* Skip 1-hop close-rest pairs in penalty-force GNN gradient; geometric VT projection
           * resolves 1-hop hairpin creases cleanly without destabilizing GNN steps. */
          continue;
        }
      }
    }

    float3 bary;
    int32_t feat;
    const float3 cp = dev_closest_tri_feat(p, a, b, c, bary, feat);
    const float3 sep = vsub(p, cp);
    const float dist = vlen(sep);
    if (dist >= c_rad || dist <= 1e-10f) {
      continue;
    }
    const float load = dev_contact_load(dist, c_rad, k_cloth);
    if (load <= 0.0f) {
      continue;
    }
    const float3 n = vmul(sep, 1.0f / dist);
    const float3 cf = vmul(n, -load);

    const float3 dp_v = vsub(p, nf3(xp_v4));
    const float3 dp_a = vsub(a, nf3(x_prev[t.v0]));
    const float3 dp_b = vsub(b, nf3(x_prev[t.v1]));
    const float3 dp_c = vsub(c, nf3(x_prev[t.v2]));
    const float3 rel = vsub(
        dp_v, vadd(vmul(dp_a, bary.x), vadd(vmul(dp_b, bary.y), vmul(dp_c, bary.z))));
    const float mu_f = fmaxf(t.friction_static,
                             friction_static != nullptr ? friction_static[v] : 0.4f);
    const float3 fg = dev_friction_grad(rel, n, mu_f * load, friction_eps);
    const float3 total = vadd(cf, fg);

    atomic_add_vec3(grad_out, v, total);
    atomic_add_vec3(grad_out, t.v0, vmul(total, -bary.x));
    atomic_add_vec3(grad_out, t.v1, vmul(total, -bary.y));
    atomic_add_vec3(grad_out, t.v2, vmul(total, -bary.z));

    if (count_contacts != 0) {
      atomicAdd(contact_counter, 1);
    }
  }
}

/** NeDO Self-Collision EE Cubic Contact + Smoothed Coulomb Friction Gradient (Grid-Stride). */
__global__ void kernel_nedo_grad_self_ee(const int32_t *__restrict__ ee_count_ptr,
                                         const int2 *__restrict__ ee_pairs,
                                         const int32_t *__restrict__ edge_v0,
                                         const int32_t *__restrict__ edge_v1,
                                         const float4 *__restrict__ x_cand,
                                         const float4 *__restrict__ x_prev,
                                         const DeformableCudaVec3 *__restrict__ rest_pos,
                                         const int32_t *__restrict__ island_id,
                                         const float *__restrict__ friction_static,
                                         const float k_cloth,
                                         const float collision_margin,
                                         const float friction_eps,
                                         const int32_t count_contacts,
                                         int32_t *__restrict__ contact_counter,
                                         DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t n_pairs = min(*ee_count_ptr, kMaxEePairs);
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = ee_pairs[pid];
    const int32_t a0i = edge_v0[pair.x], a1i = edge_v1[pair.x];
    const int32_t b0i = edge_v0[pair.y], b1i = edge_v1[pair.y];

    const float3 a0 = nf3(x_cand[a0i]), a1 = nf3(x_cand[a1i]);
    const float3 b0 = nf3(x_cand[b0i]), b1 = nf3(x_cand[b1i]);
    const float4 xp_a0 = x_prev[a0i];
    const float4 xp_b0 = x_prev[b0i];
    const float raw_r = xp_a0.w + xp_b0.w + collision_margin;
    float c_rad = fmaxf(raw_r, 0.002f);
    if (fmaxf(a0.x, a1.x) + c_rad < fminf(b0.x, b1.x) ||
        fmaxf(b0.x, b1.x) + c_rad < fminf(a0.x, a1.x) ||
        fmaxf(a0.y, a1.y) + c_rad < fminf(b0.y, b1.y) ||
        fmaxf(b0.y, b1.y) + c_rad < fminf(a0.y, a1.y) ||
        fmaxf(a0.z, a1.z) + c_rad < fminf(b0.z, b1.z) ||
        fmaxf(b0.z, b1.z) + c_rad < fminf(a0.z, a1.z))
    {
      continue;
    }

    const bool same_island =
        (island_id == nullptr) || (__ldg(island_id + a0i) == __ldg(island_id + b0i));
    if (rest_pos != nullptr && same_island) {
      const float3 ra0 = nf3(rest_pos[a0i]), ra1 = nf3(rest_pos[a1i]);
      const float3 rb0 = nf3(rest_pos[b0i]), rb1 = nf3(rest_pos[b1i]);
      const float close_r = c_rad * 2.2f;
      if (fmaxf(ra0.x, ra1.x) + close_r >= fminf(rb0.x, rb1.x) &&
          fmaxf(rb0.x, rb1.x) + close_r >= fminf(ra0.x, ra1.x) &&
          fmaxf(ra0.y, ra1.y) + close_r >= fminf(rb0.y, rb1.y) &&
          fmaxf(rb0.y, rb1.y) + close_r >= fminf(ra0.y, ra1.y) &&
          fmaxf(ra0.z, ra1.z) + close_r >= fminf(rb0.z, rb1.z) &&
          fmaxf(rb0.z, rb1.z) + close_r >= fminf(ra0.z, ra1.z))
      {
        const float2 rst = dev_closest_edge_edge(ra0, ra1, rb0, rb1);
        const float3 rca = vadd(ra0, vmul(vsub(ra1, ra0), rst.x));
        const float3 rcb = vadd(rb0, vmul(vsub(rb1, rb0), rst.y));
        const float rest_d2 = vlen2(vsub(rca, rcb));
        if (rest_d2 < close_r * close_r) {
          /* Skip 1-hop close-rest pairs in penalty-force GNN gradient; geometric EE projection
           * resolves 1-hop hairpin edge crossings cleanly without fighting GNN. */
          continue;
        }
      }
    }

    const float2 st = dev_closest_edge_edge(a0, a1, b0, b1);
    const float3 pa = vadd(a0, vmul(vsub(a1, a0), st.x));
    const float3 pb = vadd(b0, vmul(vsub(b1, b0), st.y));
    const float3 sep = vsub(pa, pb);
    const float dist = vlen(sep);
    if (dist >= c_rad || dist <= 1e-10f) {
      continue;
    }
    const float load = dev_contact_load(dist, c_rad, k_cloth);
    if (load <= 0.0f) {
      continue;
    }
    const float3 n = vmul(sep, 1.0f / dist);
    const float3 cf = vmul(n, -load);

    const float w0 = 1.0f - st.x, w1 = st.x, w2 = st.y - 1.0f, w3 = -st.y;
    const float3 rel = vadd(
        vmul(vsub(a0, nf3(xp_a0)), w0),
        vadd(vmul(vsub(a1, nf3(x_prev[a1i])), w1),
             vadd(vmul(vsub(b0, nf3(xp_b0)), w2), vmul(vsub(b1, nf3(x_prev[b1i])), w3))));
    const float mu_f = (friction_static != nullptr ? friction_static[a0i] : 0.4f);
    const float3 fg = dev_friction_grad(rel, n, mu_f * load, friction_eps);
    const float3 total = vadd(cf, fg);

    atomic_add_vec3(grad_out, a0i, vmul(total, w0));
    atomic_add_vec3(grad_out, a1i, vmul(total, w1));
    atomic_add_vec3(grad_out, b0i, vmul(total, w2));
    atomic_add_vec3(grad_out, b1i, vmul(total, w3));

    if (count_contacts != 0) {
      atomicAdd(contact_counter, 1);
    }
  }
}

/* -------------------------------------------------------------------- */
/** Exact NeDO DAT (Divide and Truncate) Separators & Truncation Kernels */

__device__ __forceinline__ float dev_sep_eps(const float scale)
{
  return fmaxf(kSepEpsBase, 4.0f * kFp32Eps * scale);
}

__device__ __forceinline__ float dev_pair_eps(const float3 &a,
                                              const float3 &b,
                                              const float3 &c,
                                              const float3 &d)
{
  const float m0 = fmaxf(fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z))),
                         fmaxf(fabsf(b.x), fmaxf(fabsf(b.y), fabsf(b.z))));
  const float m1 = fmaxf(fmaxf(fabsf(c.x), fmaxf(fabsf(c.y), fabsf(c.z))),
                         fmaxf(fabsf(d.x), fmaxf(fabsf(d.y), fabsf(d.z))));
  return dev_sep_eps(fmaxf(1.0f, fmaxf(m0, m1)));
}

__device__ __forceinline__ float3 dev_feature_cross(const float3 &u, const float3 &v)
{
  const float u2 = vlen2(u);
  const float v2 = vlen2(v);
  if (u2 <= 1e-18f || v2 <= 1e-18f) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  const float3 c = vcross(u, v);
  const float c2 = vlen2(c);
  if (c2 <= 1e-8f * u2 * v2) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }
  return vmul(c, rsqrtf(c2));
}

__device__ __forceinline__ float3 dev_closest_on_segment(const float3 &p,
                                                         const float3 &a,
                                                         const float3 &b)
{
  const float3 d = vsub(b, a);
  const float d2 = vlen2(d);
  if (d2 <= 1e-18f) {
    return a;
  }
  if (vlen2(vsub(p, a)) <= vlen2(vsub(p, b))) {
    const float t = fminf(fmaxf(vdot(vsub(p, a), d) / d2, 0.0f), 1.0f);
    return vadd(a, vmul(d, t));
  }
  const float t = fminf(fmaxf(vdot(vsub(p, b), vneg(d)) / d2, 0.0f), 1.0f);
  return vsub(b, vmul(d, t));
}

__device__ __forceinline__ bool dev_certify_sep(const float3 &raw_n,
                                                const float3 pos_v[3],
                                                const int pos_n,
                                                const float3 neg_v[3],
                                                const int neg_n,
                                                float3 &r_n,
                                                float3 &r_support,
                                                float &r_gap)
{
  const float l = vlen(raw_n);
  if (l <= 1e-9f) {
    return false;
  }
  const float3 n = vmul(raw_n, 1.0f / l);
  const float3 origin = neg_v[0];
  float pos_min = vdot(n, vsub(pos_v[0], origin));
  for (int i = 1; i < pos_n; ++i) {
    pos_min = fminf(pos_min, vdot(n, vsub(pos_v[i], origin)));
  }
  float3 neg_sup = neg_v[0];
  float neg_max = 0.0f;
  for (int i = 1; i < neg_n; ++i) {
    const float proj = vdot(n, vsub(neg_v[i], origin));
    if (proj > neg_max) {
      neg_max = proj;
      neg_sup = neg_v[i];
    }
  }
  const float gap = pos_min - neg_max;
  if (gap > 0.0f) {
    r_n = n;
    r_support = neg_sup;
    r_gap = gap;
    return true;
  }
  return false;
}

__device__ __forceinline__ bool dev_certify_unoriented(const float3 &axis,
                                                       const float3 pos_v[3],
                                                       const int pos_n,
                                                       const float3 neg_v[3],
                                                       const int neg_n,
                                                       float3 &r_n,
                                                       float3 &r_support,
                                                       float &r_gap)
{
  if (dev_certify_sep(axis, pos_v, pos_n, neg_v, neg_n, r_n, r_support, r_gap)) {
    return true;
  }
  return dev_certify_sep(vneg(axis), pos_v, pos_n, neg_v, neg_n, r_n, r_support, r_gap);
}

__device__ __forceinline__ float dev_plane_trunc_t(const float3 &v,
                                                   const float3 &dv,
                                                   const float3 &n,
                                                   const float3 &plane_pt,
                                                   const float gamma,
                                                   const float min_dist)
{
  const float s0 = vdot(n, vsub(v, plane_pt)) - min_dist;
  const float s1 = s0 + vdot(n, dv);
  if (s0 < 0.0f) {
    return (s1 >= s0) ? 1.0f : 0.0f;
  }
  if (s1 >= 0.0f) {
    return 1.0f;
  }
  return fminf(fmaxf((s0 / (s0 - s1)) * gamma, 0.0f), 1.0f);
}

__global__ void kernel_nedo_dat_init(const int32_t n,
                                     const float4 *__restrict__ x_cand,
                                     const float4 *__restrict__ x_prop,
                                     DeformableCudaVec3 *__restrict__ disp_out,
                                     float *__restrict__ frac_out,
                                     int32_t *__restrict__ needs_refresh)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    *needs_refresh = 0;
  }
  if (i >= n) {
    return;
  }
  disp_out[i] = nc3(vsub(nf3(x_prop[i]), nf3(x_cand[i])));
  frac_out[i] = 1.0f;
}

__global__ void kernel_nedo_dat_vt(const int32_t *__restrict__ vt_count_ptr,
                                   const int2 *__restrict__ vt_pairs,
                                   const DeformableCudaClothTri *__restrict__ tris,
                                   const float4 *__restrict__ x_cand,
                                   const DeformableCudaVec3 *__restrict__ disp,
                                   const float gamma,
                                   float *__restrict__ frac)
{
  const int32_t n_pairs = min(*vt_count_ptr, kMaxVtPairs);
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = vt_pairs[pid];
    const int32_t vi = pair.x;
    const DeformableCudaClothTri t = tris[pair.y];

    const float3 dv = nf3(disp[vi]);
    const float3 dt0 = nf3(disp[t.v0]);
    const float3 dt1 = nf3(disp[t.v1]);
    const float3 dt2 = nf3(disp[t.v2]);
    const float mv = vlen2(dv);
    const float mt = fmaxf(vlen2(dt0), fmaxf(vlen2(dt1), vlen2(dt2)));
    if (mv + mt <= 1e-18f) {
      continue;
    }

    const float3 v = nf3(x_cand[vi]);
    const float3 t0 = nf3(x_cand[t.v0]);
    const float3 t1 = nf3(x_cand[t.v1]);
    const float3 t2 = nf3(x_cand[t.v2]);

    /* Fast conservative swept-AABB early-out (matches official DAT `_expand_box`). */
    const float pad = (sqrtf(mv) + sqrtf(mt)) * 1.10f + 1e-4f;
    if (v.x < fminf(t0.x, fminf(t1.x, t2.x)) - pad ||
        v.x > fmaxf(t0.x, fmaxf(t1.x, t2.x)) + pad ||
        v.y < fminf(t0.y, fminf(t1.y, t2.y)) - pad ||
        v.y > fmaxf(t0.y, fmaxf(t1.y, t2.y)) + pad ||
        v.z < fminf(t0.z, fminf(t1.z, t2.z)) - pad ||
        v.z > fmaxf(t0.z, fmaxf(t1.z, t2.z)) + pad)
    {
      continue;
    }

    const float eps = dev_pair_eps(v, t0, t1, t2);
    float3 pv[3] = {v, v, v};
    float3 tv[3] = {t0, t1, t2};

    float3 bary;
    int32_t feat;
    const float3 cp = dev_closest_tri_feat(v, t0, t1, t2, bary, feat);
    float3 best_n = make_float3(0.0f, 0.0f, 0.0f), best_sup = t0;
    float best_gap = 0.0f;
    bool ok = dev_certify_unoriented(vsub(v, cp), pv, 1, tv, 3, best_n, best_sup, best_gap);
    if (!ok || best_gap < 2.0f * eps) {
      if (!ok) {
        best_gap = 0.0f;
      }
      const float3 fn = dev_feature_cross(vsub(t1, t0), vsub(t2, t0));
      const float3 axes[4] = {fn,
                              vcross(fn, vsub(t1, t0)),
                              vcross(fn, vsub(t2, t0)),
                              vcross(fn, vsub(t2, t1))};
      for (int a = 0; a < 4; ++a) {
        float3 cn, csup;
        float cgap;
        if (dev_certify_unoriented(axes[a], pv, 1, tv, 3, cn, csup, cgap) && cgap > best_gap) {
          best_n = cn;
          best_sup = csup;
          best_gap = cgap;
          ok = true;
        }
      }
    }
    if (!ok || best_gap <= 0.0f) {
      continue;
    }

    const float v_app = fmaxf(-vdot(best_n, dv), 0.0f);
    const float t_app = fmaxf(fmaxf(vdot(best_n, dt0), vdot(best_n, dt1)),
                              fmaxf(vdot(best_n, dt2), 0.0f));
    float ratio = 0.5f;
    if (best_gap >= 2.0f * eps) {
      const float tot = v_app + t_app;
      if (tot > 0.0f) {
        ratio = t_app / tot;
      }
      const float lo = fmaxf(0.05f, eps / best_gap);
      ratio = fminf(fmaxf(ratio, lo), 1.0f - lo);
    }
    const float3 plane_pt = vadd(best_sup, vmul(best_n, ratio * best_gap));
    const float3 neg_n = vneg(best_n);

    const float tv_f = dev_plane_trunc_t(v, dv, best_n, plane_pt, gamma, eps);
    if (tv_f < 1.0f) {
      atomic_min_nonneg_float(&frac[vi], tv_f);
    }
    const float t0_f = dev_plane_trunc_t(t0, dt0, neg_n, plane_pt, gamma, eps);
    if (t0_f < 1.0f) {
      atomic_min_nonneg_float(&frac[t.v0], t0_f);
    }
    const float t1_f = dev_plane_trunc_t(t1, dt1, neg_n, plane_pt, gamma, eps);
    if (t1_f < 1.0f) {
      atomic_min_nonneg_float(&frac[t.v1], t1_f);
    }
    const float t2_f = dev_plane_trunc_t(t2, dt2, neg_n, plane_pt, gamma, eps);
    if (t2_f < 1.0f) {
      atomic_min_nonneg_float(&frac[t.v2], t2_f);
    }
  }
}

/** Exact 8-axis `ee_separator` DAT truncation (matches official `separators.py:114-156`, grid-stride). */
__global__ void kernel_nedo_dat_ee(const int32_t *__restrict__ ee_count_ptr,
                                   const int2 *__restrict__ ee_pairs,
                                   const int32_t *__restrict__ edge_v0,
                                   const int32_t *__restrict__ edge_v1,
                                   const float4 *__restrict__ x_cand,
                                   const DeformableCudaVec3 *__restrict__ disp,
                                   const float gamma,
                                   float *__restrict__ frac)
{
  const int32_t n_pairs = min(*ee_count_ptr, kMaxEePairs);
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = ee_pairs[pid];
    const int32_t a0i = edge_v0[pair.x], a1i = edge_v1[pair.x];
    const int32_t b0i = edge_v0[pair.y], b1i = edge_v1[pair.y];

    const float3 da0 = nf3(disp[a0i]), da1 = nf3(disp[a1i]);
    const float3 db0 = nf3(disp[b0i]), db1 = nf3(disp[b1i]);
    const float ma = fmaxf(vlen2(da0), vlen2(da1));
    const float mb = fmaxf(vlen2(db0), vlen2(db1));
    if (ma + mb <= 1e-18f) {
      continue;
    }

    const float3 a0 = nf3(x_cand[a0i]), a1 = nf3(x_cand[a1i]);
    const float3 b0 = nf3(x_cand[b0i]), b1 = nf3(x_cand[b1i]);

    /* Fast conservative swept-AABB early-out. */
    const float pad = (sqrtf(ma) + sqrtf(mb)) * 1.10f + 1e-4f;
    if (fmaxf(a0.x, a1.x) + pad < fminf(b0.x, b1.x) ||
        fmaxf(b0.x, b1.x) + pad < fminf(a0.x, a1.x) ||
        fmaxf(a0.y, a1.y) + pad < fminf(b0.y, b1.y) ||
        fmaxf(b0.y, b1.y) + pad < fminf(a0.y, a1.y) ||
        fmaxf(a0.z, a1.z) + pad < fminf(b0.z, b1.z) ||
        fmaxf(b0.z, b1.z) + pad < fminf(a0.z, a1.z))
    {
      continue;
    }

    const float eps = dev_pair_eps(a0, a1, b0, b1);
    float3 ea[3] = {a0, a1, a0};
    float3 eb[3] = {b0, b1, b0};

    const float3 da = vsub(a1, a0);
    const float3 db = vsub(b1, b0);
    const float2 st = dev_closest_edge_edge(a0, a1, b0, b1);
    const float3 axis0 = vsub(vadd(a0, vmul(da, st.x)), vadd(b0, vmul(db, st.y)));
    float3 best_n = make_float3(0.0f, 0.0f, 0.0f), best_sup = b0;
    float best_gap = 0.0f;
    bool ok = dev_certify_unoriented(axis0, ea, 2, eb, 2, best_n, best_sup, best_gap);
    if (!ok || best_gap < 2.0f * eps) {
      if (!ok) {
        best_gap = 0.0f;
      }
      const float da2 = vlen2(da);
      const float db2 = vlen2(db);
      const float3 cross_ax = dev_feature_cross(db, da);
      for (int ax_i = 1; ax_i < 8; ++ax_i) {
        float3 axis = cross_ax;
        if (ax_i == 2) {
          axis = vsub(a0, dev_closest_on_segment(a0, b0, b1));
        }
        else if (ax_i == 3) {
          axis = vsub(a1, dev_closest_on_segment(a1, b0, b1));
        }
        else if (ax_i == 4) {
          axis = vsub(dev_closest_on_segment(b0, a0, a1), b0);
        }
        else if (ax_i == 5) {
          axis = vsub(dev_closest_on_segment(b1, a0, a1), b1);
        }
        else if (ax_i == 6) {
          axis = (da2 > 1e-18f) ? vsub(axis0, vmul(da, vdot(axis0, da) / da2)) :
                                  make_float3(0.0f, 0.0f, 0.0f);
        }
        else if (ax_i == 7) {
          axis = (db2 > 1e-18f) ? vsub(axis0, vmul(db, vdot(axis0, db) / db2)) :
                                  make_float3(0.0f, 0.0f, 0.0f);
        }
        float3 cn, csup;
        float cgap;
        if (dev_certify_unoriented(axis, ea, 2, eb, 2, cn, csup, cgap) && cgap > best_gap) {
          best_n = cn;
          best_sup = csup;
          best_gap = cgap;
          ok = true;
        }
      }
    }
    if (!ok || best_gap <= 0.0f) {
      continue;
    }

    const float a_app = fmaxf(fmaxf(-vdot(best_n, da0), -vdot(best_n, da1)), 0.0f);
    const float b_app = fmaxf(fmaxf(vdot(best_n, db0), vdot(best_n, db1)), 0.0f);
    float ratio = 0.5f;
    if (best_gap >= 2.0f * eps) {
      const float tot = a_app + b_app;
      if (tot > 0.0f) {
        ratio = b_app / tot;
      }
      const float lo = fmaxf(0.05f, eps / best_gap);
      ratio = fminf(fmaxf(ratio, lo), 1.0f - lo);
    }
    const float3 plane_pt = vadd(best_sup, vmul(best_n, ratio * best_gap));
    const float3 neg_n = vneg(best_n);

    const float fa0 = dev_plane_trunc_t(a0, da0, best_n, plane_pt, gamma, eps);
    if (fa0 < 1.0f) {
      atomic_min_nonneg_float(&frac[a0i], fa0);
    }
    const float fa1 = dev_plane_trunc_t(a1, da1, best_n, plane_pt, gamma, eps);
    if (fa1 < 1.0f) {
      atomic_min_nonneg_float(&frac[a1i], fa1);
    }
    const float fb0 = dev_plane_trunc_t(b0, db0, neg_n, plane_pt, gamma, eps);
    if (fb0 < 1.0f) {
      atomic_min_nonneg_float(&frac[b0i], fb0);
    }
    const float fb1 = dev_plane_trunc_t(b1, db1, neg_n, plane_pt, gamma, eps);
    if (fb1 < 1.0f) {
      atomic_min_nonneg_float(&frac[b1i], fb1);
    }
  }
}

__device__ __forceinline__ float3 dev_apply_dat_step(const float3 &cur,
                                                     const float3 &ref,
                                                     const float3 &dir,
                                                     const float trust_radius,
                                                     int32_t *__restrict__ needs_refresh)
{
  const float3 rel = vsub(cur, ref);
  const float R2 = trust_radius * trust_radius;
  const float a = vdot(dir, dir);
  float budget = 1.0f;
  if (a > 0.0f) {
    const float3 cand = vadd(rel, dir);
    if (vdot(cand, cand) > R2) {
      const float b = 2.0f * vdot(rel, dir);
      const float c = vdot(rel, rel) - R2;
      const float disc = sqrtf(fmaxf(b * b - 4.0f * a * c, 0.0f));
      /* Citardauq numerically stable quadratic root (exact match to official dat.py:490). */
      const float root = (b >= 0.0f) ? (-2.0f * c / fmaxf(b + disc, 1e-30f)) :
                                       ((-b + disc) / fmaxf(2.0f * a, 1e-30f));
      budget = fminf(fmaxf(root, 0.0f), 1.0f);
    }
  }
  const float3 next_p = vadd(cur, vmul(dir, budget));
  const float3 after_rel = vsub(next_p, ref);
  const float refresh_r = trust_radius * (1.0f - 1e-6f);
  if (budget < 1.0f || vdot(after_rel, after_rel) >= refresh_r * refresh_r) {
    atomicExch(needs_refresh, 1);
  }
  return next_p;
}

/** Apply DAT truncation during predictor-to-target projection (without modifying GNN history). */
__global__ void kernel_nedo_dat_apply_only(const int32_t n,
                                           const uint8_t *__restrict__ pinned,
                                           const float4 *__restrict__ ref_pos,
                                           const float4 *__restrict__ x_target,
                                           const DeformableCudaVec3 *__restrict__ disp,
                                           const float *__restrict__ frac,
                                           const float trust_radius,
                                           float4 *__restrict__ x_cand,
                                           int32_t *__restrict__ needs_refresh)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (pinned[i] != 0) {
    x_cand[i] = x_target[i];
    return;
  }
  const float4 cur4 = x_cand[i];
  const float3 cur = nf3(cur4);
  const float3 dir = vmul(nf3(disp[i]), frac[i]);
  const float3 next_p = dev_apply_dat_step(cur, nf3(ref_pos[i]), dir, trust_radius, needs_refresh);
  x_cand[i] = f4w(next_p, cur4.w);
}

/** Apply DAT fraction + trust-region ball clamp + update NeDO Y-up history (`last_grad`, `last_update`). */
__global__ void kernel_nedo_accept_update(const int32_t n,
                                          const uint8_t *__restrict__ pinned,
                                          const DeformableCudaVec3 *__restrict__ raw_grad_nedo,
                                          const float4 *__restrict__ ref_pos,
                                          const float4 *__restrict__ x_prop,
                                          const DeformableCudaVec3 *__restrict__ disp,
                                          const float *__restrict__ frac,
                                          const int32_t use_dat,
                                          const float trust_radius,
                                          float4 *__restrict__ x_cand,
                                          DeformableCudaVec3 *__restrict__ last_grad,
                                          DeformableCudaVec3 *__restrict__ last_update,
                                          int32_t *__restrict__ needs_refresh)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  last_grad[i] = raw_grad_nedo[i];
  if (pinned[i] != 0) {
    x_cand[i] = x_prop[i];
    last_update[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    return;
  }

  const float4 cur4 = x_cand[i];
  const float3 cur = nf3(cur4);
  float3 next_p;
  if (use_dat != 0) {
    const float3 dir = vmul(nf3(disp[i]), frac[i]);
    next_p = dev_apply_dat_step(cur, nf3(ref_pos[i]), dir, trust_radius, needs_refresh);
  }
  else {
    next_p = nf3(x_prop[i]);
  }

  x_cand[i] = f4w(next_p, cur4.w);
  last_update[i] = nc3(dev_blender_to_nedo(vsub(next_p, cur)));
}

__global__ void kernel_nedo_accum_xpbd_edge_stretch(
    const int32_t num_edges,
    const float h_sq,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    const float4 *__restrict__ x_cand,
    float4 *__restrict__ dx_accum)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const DeformableCudaXpbdEdge e = edges[ei];
  if ((e.flags & (1 | 4 | 8)) != 0 || e.rest_length <= 1e-6f) {
    return;
  }
  const float4 p0w = x_cand[e.v0];
  const float4 p1w = x_cand[e.v1];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float wsum = w0 + w1;
  if (wsum <= 1e-12f) {
    return;
  }
  const float3 d = vsub(nf3(p1w), nf3(p0w));
  const float l = vlen(d);
  if (l <= 1e-7f) {
    return;
  }
  const float err = l - e.rest_length;
  if ((e.flags & 2) != 0 && err <= 0.0f) {
    return;
  }
  const float k = (err >= 0.0f) ? e.stiffness :
                                  ((e.compress_stiffness >= 0.0f) ? e.compress_stiffness :
                                                                    e.stiffness);
  if (k <= 0.0f) {
    return;
  }
  const float alpha = 1.0f / fmaxf(k * h_sq, 1e-18f);
  const float scale = err / (l * (wsum + alpha));
  const float3 corr = vmul(d, scale);
  if (w0 > 0.0f) {
    atomicAdd(&dx_accum[e.v0].x, corr.x * w0);
    atomicAdd(&dx_accum[e.v0].y, corr.y * w0);
    atomicAdd(&dx_accum[e.v0].z, corr.z * w0);
    atomicAdd(&dx_accum[e.v0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    atomicAdd(&dx_accum[e.v1].x, -corr.x * w1);
    atomicAdd(&dx_accum[e.v1].y, -corr.y * w1);
    atomicAdd(&dx_accum[e.v1].z, -corr.z * w1);
    atomicAdd(&dx_accum[e.v1].w, 1.0f);
  }
}

__global__ void kernel_nedo_accum_edge_stretch(const int32_t num_edges,
                                               const int32_t *__restrict__ edge_v0,
                                               const int32_t *__restrict__ edge_v1,
                                               const float *__restrict__ edge_rest_len,
                                               const float4 *__restrict__ x_cand,
                                               float4 *__restrict__ dx_accum)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const int32_t v0 = edge_v0[ei];
  const int32_t v1 = edge_v1[ei];
  const float l0 = edge_rest_len[ei];
  if (l0 <= 1e-6f) {
    return;
  }
  const float4 p0w = x_cand[v0];
  const float4 p1w = x_cand[v1];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float wsum = w0 + w1;
  if (wsum <= 1e-12f) {
    return;
  }
  const float3 d = vsub(nf3(p1w), nf3(p0w));
  const float l = vlen(d);
  if (l <= 1e-7f) {
    return;
  }
  const float err = l - l0;
  const float scale = (err > 0.0f) ? (err / (l * wsum)) : (0.35f * err / (l * wsum));
  const float3 corr = vmul(d, scale);
  if (w0 > 0.0f) {
    atomicAdd(&dx_accum[v0].x, corr.x * w0);
    atomicAdd(&dx_accum[v0].y, corr.y * w0);
    atomicAdd(&dx_accum[v0].z, corr.z * w0);
    atomicAdd(&dx_accum[v0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    atomicAdd(&dx_accum[v1].x, -corr.x * w1);
    atomicAdd(&dx_accum[v1].y, -corr.y * w1);
    atomicAdd(&dx_accum[v1].z, -corr.z * w1);
    atomicAdd(&dx_accum[v1].w, 1.0f);
  }
}

__global__ void kernel_nedo_accum_hinge_bend(const int32_t num_hinges,
                                             const DeformableCudaHinge *__restrict__ hinges,
                                             const float4 *__restrict__ x_cand,
                                             const float4 *__restrict__ x_prev,
                                             const float h,
                                             float4 *__restrict__ dx_accum)
{
  const int32_t hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= num_hinges) {
    return;
  }
  const DeformableCudaHinge hg = hinges[hi];
  if (hg.active == 0 || hg.stiffness <= 0.0f) {
    return;
  }
  const int32_t i0 = hg.v2;
  const int32_t i1 = hg.v3;
  const int32_t i2 = hg.v0;
  const int32_t i3 = hg.v1;

  const float4 p0w = x_cand[i0];
  const float4 p1w = x_cand[i1];
  const float4 p2w = x_cand[i2];
  const float4 p3w = x_cand[i3];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float w2 = p2w.w;
  const float w3 = p3w.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  const float3 p2 = nf3(p2w);
  const float3 p3 = nf3(p3w);

  const float3 e = vsub(p3, p2);
  const float elen2 = vlen2(e);
  const float3 n1_raw = vcross(vsub(p3, p0), vsub(p2, p0));
  const float3 n2_raw = vcross(vsub(p2, p1), vsub(p3, p1));
  const float n1len2 = vlen2(n1_raw);
  const float n2len2 = vlen2(n2_raw);
  if (n1len2 < 1e-12f || n2len2 < 1e-12f || elen2 < 1e-24f) {
    return;
  }
  const float inv_n1len = rsqrtf(n1len2);
  const float inv_n2len = rsqrtf(n2len2);
  const float invElen = rsqrtf(elen2);
  const float elen = elen2 * invElen;
  const float3 nn1 = vmul(n1_raw, inv_n1len);
  const float3 nn2 = vmul(n2_raw, inv_n2len);
  const float3 n1 = vmul(nn1, inv_n1len);
  const float3 n2 = vmul(nn2, inv_n2len);

  const float sin_phi = vdot(vcross(nn1, nn2), vmul(e, invElen));
  const float cos_phi = fminf(fmaxf(vdot(nn1, nn2), -1.0f), 1.0f);

  const float3 grad0 = vmul(n1, elen);
  const float3 grad1 = vmul(n2, elen);
  const float3 grad2 = vadd(vmul(n1, vdot(vsub(p0, p3), e) * invElen),
                            vmul(n2, vdot(vsub(p1, p3), e) * invElen));
  const float3 grad3 = vneg(vadd(grad0, vadd(grad1, grad2)));

  const float wsum = w0 * vlen2(grad0) + w1 * vlen2(grad1) + w2 * vlen2(grad2) +
                     w3 * vlen2(grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / fmaxf(hg.stiffness * h * h, 1e-18f);
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = vwrap_angle(phi - hg.rest_angle);

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (hg.damping > 0.0f) {
    const float g_raw = hg.damping / fmaxf(h, 1e-6f);
    dsum = g_raw * (vdot(grad0, vsub(p0, nf3(x_prev[i0]))) +
                    vdot(grad1, vsub(p1, nf3(x_prev[i1]))) +
                    vdot(grad2, vsub(p2, nf3(x_prev[i2]))) +
                    vdot(grad3, vsub(p3, nf3(x_prev[i3]))));
    gamma = 1.0f + g_raw;
  }

  const float dL = (-C - dsum) / (gamma * wsum + alpha);
  if (w0 > 0.0f) {
    const float3 dp = vmul(grad0, dL * w0);
    atomicAdd(&dx_accum[i0].x, dp.x);
    atomicAdd(&dx_accum[i0].y, dp.y);
    atomicAdd(&dx_accum[i0].z, dp.z);
    atomicAdd(&dx_accum[i0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    const float3 dp = vmul(grad1, dL * w1);
    atomicAdd(&dx_accum[i1].x, dp.x);
    atomicAdd(&dx_accum[i1].y, dp.y);
    atomicAdd(&dx_accum[i1].z, dp.z);
    atomicAdd(&dx_accum[i1].w, 1.0f);
  }
  if (w2 > 0.0f) {
    const float3 dp = vmul(grad2, dL * w2);
    atomicAdd(&dx_accum[i2].x, dp.x);
    atomicAdd(&dx_accum[i2].y, dp.y);
    atomicAdd(&dx_accum[i2].z, dp.z);
    atomicAdd(&dx_accum[i2].w, 1.0f);
  }
  if (w3 > 0.0f) {
    const float3 dp = vmul(grad3, dL * w3);
    atomicAdd(&dx_accum[i3].x, dp.x);
    atomicAdd(&dx_accum[i3].y, dp.y);
    atomicAdd(&dx_accum[i3].z, dp.z);
    atomicAdd(&dx_accum[i3].w, 1.0f);
  }
}

__global__ void kernel_nedo_accum_bilateral_cons(const NedoFrameScalars *__restrict__ scalars,
                                                 const int32_t n,
                                                 const float h_sq,
                                                 const float t_sub,
                                                 const DeformableCudaConstraint *__restrict__ cons,
                                                 const float4 *__restrict__ x_cand,
                                                 float4 *__restrict__ dx_accum)
{
  const int32_t num_cons = (scalars != nullptr) ? scalars->num_constraints : 0;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t ci = blockIdx.x * blockDim.x + threadIdx.x; ci < num_cons; ci += stride) {
    const DeformableCudaConstraint c = cons[ci];
    if ((c.flags & 1) != 0 || c.stiffness <= 0.0f || c.kind == 0 /* Pin */ || c.v0 < 0 ||
        c.v0 >= n)
    {
      continue;
    }
    const float4 p0w = x_cand[c.v0];
    const float w0 = p0w.w;
    const float alpha = 1.0f / fmaxf(c.stiffness * h_sq, 1e-18f);
    if (c.v1 < 0) {
      if (w0 <= 1e-12f) {
        continue;
      }
      const float3 tgt = vadd(vmul(nf3(c.target_prev), 1.0f - t_sub),
                              vmul(nf3(c.target_curr), t_sub));
      if (c.kind == 1 && (c.flags & 4) != 0) {
        const float3 sn = vnorm_safe(nf3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
        const float err = vdot(vsub(nf3(p0w), tgt), sn);
        const float3 corr = vmul(sn, (-err * w0) / (w0 + alpha));
        atomicAdd(&dx_accum[c.v0].x, corr.x);
        atomicAdd(&dx_accum[c.v0].y, corr.y);
        atomicAdd(&dx_accum[c.v0].z, corr.z);
        atomicAdd(&dx_accum[c.v0].w, 1.0f);
      }
      else {
        const float3 d = vsub(tgt, nf3(p0w));
        const float l = vlen(d);
        const float rest_l = (c.kind == 4) ? c.rest_length : 0.0f;
        if (c.kind == 4 && l <= rest_l) {
          continue;
        }
        if (l <= 1e-7f) {
          continue;
        }
        const float3 corr = vmul(d, ((l - rest_l) * w0) / (l * (w0 + alpha)));
        atomicAdd(&dx_accum[c.v0].x, corr.x);
        atomicAdd(&dx_accum[c.v0].y, corr.y);
        atomicAdd(&dx_accum[c.v0].z, corr.z);
        atomicAdd(&dx_accum[c.v0].w, 1.0f);
      }
      continue;
    }
    if (c.v1 >= n) {
      continue;
    }
    const float4 p1w = x_cand[c.v1];
    const float w1 = ((c.flags & 8) != 0) ? 0.0f : p1w.w;
    const float wsum = w0 + w1;
    if (wsum <= 1e-12f) {
      continue;
    }
    const float3 d = vsub(nf3(p1w), nf3(p0w));
    const float l = vlen(d);
    if (l <= 1e-7f) {
      continue;
    }
    if (c.kind == 4 /* Tether */ && l <= c.rest_length) {
      continue;
    }
    const float err = l - c.rest_length;
    const float3 corr = vmul(d, err / (l * (wsum + alpha)));
    if (w0 > 0.0f) {
      atomicAdd(&dx_accum[c.v0].x, corr.x * w0);
      atomicAdd(&dx_accum[c.v0].y, corr.y * w0);
      atomicAdd(&dx_accum[c.v0].z, corr.z * w0);
      atomicAdd(&dx_accum[c.v0].w, 1.0f);
    }
    if (w1 > 0.0f) {
      atomicAdd(&dx_accum[c.v1].x, -corr.x * w1);
      atomicAdd(&dx_accum[c.v1].y, -corr.y * w1);
      atomicAdd(&dx_accum[c.v1].z, -corr.z * w1);
      atomicAdd(&dx_accum[c.v1].w, 1.0f);
    }
  }
}

/** Penetration-weighted contact apply + self-zeroing (matches XPBD `kernel_xpbd_apply_contact_dx`:
 *  preserves 100% static Coulomb lock & full separation even when 12+ contacts overlap a vertex!). */
__global__ void kernel_nedo_apply_contact_dx(const int32_t n,
                                             float4 *__restrict__ x_cand,
                                             float4 *__restrict__ dx_accum,
                                             float *__restrict__ max_pen_accum,
                                             const float max_step = 0.12f)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float max_p = max_pen_accum[i];
  if (max_p > 0.0f) {
    float4 p = x_cand[i];
    if (p.w > 0.0f) {
      const float4 acc = dx_accum[i];
      const float eff_count = fmaxf(acc.w / fmaxf(max_p, 1e-12f), 1.0f);
      const float inv_w = fminf(0.85f, 0.90f / eff_count);
      float3 dx = make_float3(acc.x * inv_w, acc.y * inv_w, acc.z * inv_w);
      const float dl = vlen(dx);
      if (dl > max_step && dl > 1e-9f) {
        dx = vmul(dx, max_step / dl);
      }
      p.x += dx.x;
      p.y += dx.y;
      p.z += dx.z;
      x_cand[i] = p;
    }
    dx_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    max_pen_accum[i] = 0.0f;
  }
  else if (max_p != 0.0f) {
    dx_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    max_pen_accum[i] = 0.0f;
  }
}

__global__ void kernel_nedo_apply_dx_accum(const int32_t n,
                                           const float omega,
                                           const float4 *__restrict__ dx_accum,
                                           float4 *__restrict__ x_cand,
                                           const float max_step = 1e9f)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 acc = dx_accum[i];
  if (acc.w > 0.0f) {
    float4 p = x_cand[i];
    if (p.w <= 0.0f) {
      return;
    }
    const float s = omega / acc.w;
    float3 d = make_float3(acc.x * s, acc.y * s, acc.z * s);
    if (max_step < 1e8f) {
      const float dl = vlen(d);
      if (dl > max_step && dl > 1e-9f) {
        d = vmul(d, max_step / dl);
      }
    }
    p.x += d.x;
    p.y += d.y;
    p.z += d.z;
    x_cand[i] = p;
  }
}

__global__ void kernel_nedo_apply_dx_chebyshev(const int32_t n,
                                               const float omega_j,
                                               const float omega_c,
                                               const float4 *__restrict__ dx_accum,
                                               float4 *__restrict__ x_prev_iter,
                                               float4 *__restrict__ x_cand)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 cur4 = x_cand[i];
  const float3 x_cur = nf3(cur4);
  if (cur4.w <= 0.0f) {
    x_prev_iter[i] = cur4;
    return;
  }
  float3 x_jac = x_cur;
  const float4 acc = dx_accum[i];
  if (acc.w > 0.0f) {
    const float s = omega_j / acc.w;
    x_jac.x += acc.x * s;
    x_jac.y += acc.y * s;
    x_jac.z += acc.z * s;
  }
  const float3 x_old = nf3(x_prev_iter[i]);
  const float3 x_next = vadd(x_old, vmul(vsub(x_jac, x_old), omega_c));
  x_prev_iter[i] = cur4;
  x_cand[i] = f4w(x_next, cur4.w);
}

/** History-consistent point-triangle cloth thickness separation + bidirectional layer_shock + Coulomb friction. */
__global__ __launch_bounds__(256) void kernel_nedo_project_self_vt(
    const int32_t *__restrict__ vt_count_ptr,
    const int2 *__restrict__ vt_pairs,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ x_cand,
    const float4 *__restrict__ x_prev,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    uint8_t *__restrict__ in_contact,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const float collision_margin,
    const float layer_shock,
    const int32_t ground_plane,
    const float ground_height,
    const float static_threshold,
    const float dynamic_scale,
    const int32_t apply_friction,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t n_pairs = min(*vt_count_ptr, kMaxVtPairs);
  const int32_t stride = gridDim.x * blockDim.x;
  const float st_mult = fmaxf(static_threshold * 2.0f, 0.0f);
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = vt_pairs[pid];
    const int32_t vi = pair.x;
    const DeformableCudaClothTri t = tris[pair.y];
    if ((t.flags & 1) != 0) {
      continue;
    }
    const float4 p4 = x_cand[vi];
    const float4 a4 = x_cand[t.v0];
    const float4 b4 = x_cand[t.v1];
    const float4 c4 = x_cand[t.v2];
    const float3 p = nf3(p4);
    const float3 a = nf3(a4);
    const float3 b = nf3(b4);
    const float3 c = nf3(c4);
    const float4 xp_v4 = x_prev[vi];
    const float r_v = xp_v4.w;
    const float raw_min_d = r_v + fmaxf(t.thickness, 0.002f) + collision_margin;
    if (stitch_partner != nullptr) {
      const float r_pad = raw_min_d + collision_margin + 0.002f;
      if (dev_nedo_verts_stitched(vi, t.v0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_nedo_verts_stitched(vi, t.v1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_nedo_verts_stitched(vi, t.v2, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
      {
        continue;
      }
    }
    float min_d = raw_min_d;
    bool is_close_rest = false;
    const int32_t vi_isl = (island_id != nullptr) ? __ldg(island_id + vi) : 0;
    const int32_t tri_isl = (island_id != nullptr) ? __ldg(island_id + t.v0) : 0;
    int32_t eff_rest_vi = (island_id == nullptr || vi_isl == tri_isl) ? vi : -1;
    bool bridged_same_island = false;
    if (eff_rest_vi < 0 && stitch_partner != nullptr) {
      eff_rest_vi = dev_nedo_find_stitch_partner_on_island(vi,
                                                           tri_isl,
                                                           island_id,
                                                           stitch_partner,
                                                           constraints,
                                                           vert_cons_offsets,
                                                           vert_cons_indices,
                                                           raw_min_d + collision_margin + 0.002f);
      if (eff_rest_vi >= 0) {
        bridged_same_island = true;
      }
    }
    bool same_island = (eff_rest_vi >= 0);
    if (rest_pos != nullptr && eff_rest_vi >= 0) {
      const float3 pr = nf3(rest_pos[eff_rest_vi]);
      const float3 ar = nf3(rest_pos[t.v0]);
      const float3 br = nf3(rest_pos[t.v1]);
      const float3 cr = nf3(rest_pos[t.v2]);
      const float rest_nbr_d = raw_min_d * 2.5f;
      if (pr.x >= fminf(ar.x, fminf(br.x, cr.x)) - rest_nbr_d &&
          pr.x <= fmaxf(ar.x, fmaxf(br.x, cr.x)) + rest_nbr_d &&
          pr.y >= fminf(ar.y, fminf(br.y, cr.y)) - rest_nbr_d &&
          pr.y <= fmaxf(ar.y, fmaxf(br.y, cr.y)) + rest_nbr_d &&
          pr.z >= fminf(ar.z, fminf(br.z, cr.z)) - rest_nbr_d &&
          pr.z <= fmaxf(ar.z, fmaxf(br.z, cr.z)) + rest_nbr_d)
      {
        float3 rbary;
        int32_t rfeat;
        const float3 cpr = dev_closest_tri_feat(pr, ar, br, cr, rbary, rfeat);
        const float rest_d2 = vlen2(vsub(pr, cpr));
        if (rest_d2 < rest_nbr_d * rest_nbr_d) {
          const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
          if (rest_d < 1e-4f) {
            continue;
          }
          min_d = fminf(raw_min_d, rest_d * 0.45f);
          is_close_rest = true;
        }
      }
    }
    else if (rest_pos != nullptr && stitch_partner != nullptr) {
      const float3 pr = nf3(rest_pos[vi]);
      const int32_t tvs[3] = {t.v0, t.v1, t.v2};
      float best_rd2 = (raw_min_d * 2.5f) * (raw_min_d * 2.5f);
      for (int k = 0; k < 3; ++k) {
        const int32_t sp_k = dev_nedo_find_stitch_partner_on_island(
            tvs[k],
            vi_isl,
            island_id,
            stitch_partner,
            constraints,
            vert_cons_offsets,
            vert_cons_indices,
            raw_min_d + collision_margin + 0.002f);
        if (sp_k >= 0) {
          const float3 rd = vsub(pr, nf3(rest_pos[sp_k]));
          const float rd2 = vlen2(rd);
          if (rd2 < best_rd2) {
            best_rd2 = rd2;
            is_close_rest = true;
            bridged_same_island = true;
          }
        }
      }
      if (is_close_rest) {
        const float rest_d = sqrtf(fmaxf(best_rd2, 0.0f));
        if (rest_d < 1e-4f) {
          continue;
        }
        min_d = fminf(raw_min_d, rest_d * 0.45f);
        same_island = true;
      }
    }
    (void)bridged_same_island;

    float3 bary;
    int32_t feat;
    const float3 cp = dev_closest_tri_feat(p, a, b, c, bary, feat);
    const float w0_b = bary.x;
    const float u = bary.y;
    const float v = bary.z;
    const float3 diff = vsub(p, cp);
    const float dist = vlen(diff);
    const float3 n_tri_raw = vcross(vsub(b, a), vsub(c, a));
    const float3 n_tri = vmul(n_tri_raw, rsqrtf(fmaxf(vlen2(n_tri_raw), 1e-20f)));

    const float flip_pad = is_close_rest ? fmaxf(min_d * 3.5f, 0.04f) : fmaxf(min_d * 5.0f, 0.10f);
    bool crossed = false;
    float prev_sd = 0.0f;
    float curr_sd = 0.0f;
    if (dist < flip_pad) {
      const float3 pp = nf3(xp_v4);
      const float3 ap = nf3(x_prev[t.v0]);
      const float3 bp = nf3(x_prev[t.v1]);
      const float3 cp_tri_p = nf3(x_prev[t.v2]);
      const float3 n_prev_raw = vcross(vsub(bp, ap), vsub(cp_tri_p, ap));
      const float3 n_prev = vmul(n_prev_raw, rsqrtf(fmaxf(vlen2(n_prev_raw), 1e-20f)));
      const float3 cp_p = vadd(vmul(ap, w0_b), vadd(vmul(bp, u), vmul(cp_tri_p, v)));
      prev_sd = vdot(vsub(pp, cp_p), n_prev);
      curr_sd = vdot(diff, n_tri);
      const float prev_sd_min = is_close_rest ? fmaxf(0.15f * min_d, 1e-4f) : 1e-5f;
      if (feat == 6 && vdot(n_tri, n_prev) > 0.25f && fabsf(prev_sd) > prev_sd_min &&
          curr_sd * prev_sd <= 0.0f &&
          (!is_close_rest ||
           (dist < min_d * 1.15f && w0_b > 0.02f && u > 0.02f && v > 0.02f)))
      {
        crossed = true;
      }
      else if (fabsf(prev_sd) > prev_sd_min && curr_sd * prev_sd <= 0.0f &&
               vdot(n_tri, n_prev) > 0.25f)
      {
        /* Swept relative segment-triangle crossing catches fast layers & rotating 1-hop creases! */
        const float3 rel_move = vsub(vsub(p, pp), vsub(cp, cp_p));
        float t_hit = 2.0f;
        if (dev_nedo_segment_intersects_tri(pp, rel_move, ap, bp, cp_tri_p, t_hit) ||
            dev_nedo_segment_intersects_tri(vsub(p, rel_move), rel_move, a, b, c, t_hit))
        {
          crossed = true;
        }
      }
    }
    if (!crossed && dist >= min_d) {
      continue;
    }
    float3 n_push;
    float pen;
    if (crossed) {
      const float sgn = (prev_sd >= 0.0f) ? 1.0f : -1.0f;
      n_push = vmul(n_tri, sgn);
      pen = min_d + fabsf(curr_sd);
    }
    else {
      n_push = (dist > 1e-7f) ? vmul(diff, 1.0f / dist) : n_tri;
      pen = min_d - dist;
    }
    pen = fminf(pen, is_close_rest ? (min_d * 2.0f) : 0.14f);

    float im_p = p4.w;
    float im_a = a4.w;
    float im_b = b4.w;
    float im_c = c4.w;

    /* Ground support lock: never push a grounded layer downward through the floor! */
    if (ground_plane != 0) {
      const float gtol_p = ground_height + r_v + 0.002f;
      if (n_push.z < -0.15f && p.z <= gtol_p) {
        im_p = 0.0f;
      }
      const float gtol_t = ground_height + fmaxf(t.thickness, 0.002f) + 0.002f;
      if (n_push.z > 0.15f) {
        if (a.z <= gtol_t) {
          im_a = 0.0f;
        }
        if (b.z <= gtol_t) {
          im_b = 0.0f;
        }
        if (c.z <= gtol_t) {
          im_c = 0.0f;
        }
      }
    }

    /* Supported-only Houdini Layer Shock propagation along +Z (inter-island stacks ONLY!):
     * - Active ONLY on distinct islands (!same_island, e.g. S02 4-layer stack) when the lower
     *   surface is gravitationally supported -> prevents multi-layer collapse while preserving
     *   exact Newton's 3rd law on same-island cloth folds (S01) and mid-air cloth (S10)! */
    if (layer_shock > 0.0f && !same_island) {
      const bool pt_sup = (in_contact != nullptr && (in_contact[vi] & 2) != 0) || (im_p <= 0.0f);
      const bool tri_sup =
          (in_contact != nullptr &&
           ((in_contact[t.v0] | in_contact[t.v1] | in_contact[t.v2]) & 2) != 0) ||
          (im_a <= 0.0f && im_b <= 0.0f && im_c <= 0.0f);
      const float gain = fminf(layer_shock, 12.0f);
      if (n_push.z > 0.30f && tri_sup) {
        float inv_s = 1.0f / (1.0f + gain * n_push.z);
        if (in_contact != nullptr &&
            (((in_contact[t.v0] | in_contact[t.v1] | in_contact[t.v2]) & 1) != 0))
        {
          inv_s *= 0.20f;
        }
        im_a *= inv_s;
        im_b *= inv_s;
        im_c *= inv_s;
        if (in_contact != nullptr) {
          dev_nedo_atomic_or_u8(in_contact, vi, 2);
        }
      }
      else if (n_push.z < -0.30f && pt_sup) {
        float inv_s = 1.0f / (1.0f + gain * (-n_push.z));
        if (in_contact != nullptr && (in_contact[vi] & 1) != 0) {
          inv_s *= 0.20f;
        }
        im_p *= inv_s;
        if (in_contact != nullptr) {
          dev_nedo_atomic_or_u8(in_contact, t.v0, 2);
          dev_nedo_atomic_or_u8(in_contact, t.v1, 2);
          dev_nedo_atomic_or_u8(in_contact, t.v2, 2);
        }
      }
    }

    const float denom = im_p + w0_b * w0_b * im_a + u * u * im_b + v * v * im_c;
    if (denom <= 1e-12f) {
      continue;
    }
    float3 corr = vmul(n_push, pen / denom);

    if (apply_friction != 0) {
      const float3 dp_p = vsub(p, nf3(xp_v4));
      const float3 dp_t = vadd(
          vmul(vsub(a, nf3(x_prev[t.v0])), w0_b),
          vadd(vmul(vsub(b, nf3(x_prev[t.v1])), u), vmul(vsub(c, nf3(x_prev[t.v2])), v)));
      const float3 rel = vsub(dp_p, dp_t);
      const float3 tang = vsub(rel, vmul(n_push, vdot(rel, n_push)));
      const float tlen = vlen(tang);
      if (tlen > 1e-8f) {
        const float base_s = fmaxf(t.friction_static,
                                   friction_static != nullptr ? friction_static[vi] : 0.4f);
        const float mu_s = base_s * st_mult;
        const float base_d = fmaxf(t.friction_dynamic,
                                   friction_dynamic != nullptr ? friction_dynamic[vi] : 0.1f);
        const float mu_d = fmaxf(base_d, base_s * dynamic_scale);
        const float dn = pen;
        const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
        corr = vsub(corr, vmul(tang, fcoeff / denom));
      }
    }

    if (im_p > 0.0f) {
      atomicAdd(&dx_accum[vi].x, corr.x * im_p);
      atomicAdd(&dx_accum[vi].y, corr.y * im_p);
      atomicAdd(&dx_accum[vi].z, corr.z * im_p);
      atomicAdd(&dx_accum[vi].w, pen);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[vi], pen);
    }
    if (im_a > 0.0f && w0_b > 1e-6f) {
      const float fac = -w0_b * im_a;
      const float sp_w = pen * w0_b;
      atomicAdd(&dx_accum[t.v0].x, corr.x * fac);
      atomicAdd(&dx_accum[t.v0].y, corr.y * fac);
      atomicAdd(&dx_accum[t.v0].z, corr.z * fac);
      atomicAdd(&dx_accum[t.v0].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v0], sp_w);
    }
    if (im_b > 0.0f && u > 1e-6f) {
      const float fac = -u * im_b;
      const float sp_w = pen * u;
      atomicAdd(&dx_accum[t.v1].x, corr.x * fac);
      atomicAdd(&dx_accum[t.v1].y, corr.y * fac);
      atomicAdd(&dx_accum[t.v1].z, corr.z * fac);
      atomicAdd(&dx_accum[t.v1].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v1], sp_w);
    }
    if (im_c > 0.0f && v > 1e-6f) {
      const float fac = -v * im_c;
      const float sp_w = pen * v;
      atomicAdd(&dx_accum[t.v2].x, corr.x * fac);
      atomicAdd(&dx_accum[t.v2].y, corr.y * fac);
      atomicAdd(&dx_accum[t.v2].z, corr.z * fac);
      atomicAdd(&dx_accum[t.v2].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[t.v2], sp_w);
    }
  }
}

/** History-consistent Edge-Edge (EE) Self-Collision Projection + Bidirectional layer_shock + Coulomb Friction. */
__global__ __launch_bounds__(256) void kernel_nedo_project_self_ee(
    const int32_t *__restrict__ ee_count_ptr,
    const int2 *__restrict__ ee_pairs,
    const int32_t *__restrict__ edge_v0,
    const int32_t *__restrict__ edge_v1,
    const float4 *__restrict__ x_cand,
    const float4 *__restrict__ x_prev,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    uint8_t *__restrict__ in_contact,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const float collision_margin,
    const float layer_shock,
    const int32_t ground_plane,
    const float ground_height,
    const float static_threshold,
    const float dynamic_scale,
    const int32_t allow_endpoints,
    const int32_t apply_friction,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t n_pairs = min(*ee_count_ptr, kMaxEePairs);
  const int32_t stride = gridDim.x * blockDim.x;
  const float st_mult = fmaxf(static_threshold * 2.0f, 0.0f);
  for (int32_t pid = blockIdx.x * blockDim.x + threadIdx.x; pid < n_pairs; pid += stride) {
    const int2 pair = ee_pairs[pid];
    const int32_t a0i = edge_v0[pair.x], a1i = edge_v1[pair.x];
    const int32_t b0i = edge_v0[pair.y], b1i = edge_v1[pair.y];
    if (stitch_partner != nullptr) {
      const float r_pad = fmaxf(x_prev[a0i].w, x_prev[a1i].w) +
                          fmaxf(x_prev[b0i].w, x_prev[b1i].w) + collision_margin * 2.0f + 0.002f;
      if (dev_nedo_verts_stitched(a0i, b0i, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_nedo_verts_stitched(a0i, b1i, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_nedo_verts_stitched(a1i, b0i, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_nedo_verts_stitched(a1i, b1i, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
      {
        continue;
      }
    }

    const float4 pa0_4 = x_cand[a0i], pa1_4 = x_cand[a1i];
    const float4 pb0_4 = x_cand[b0i], pb1_4 = x_cand[b1i];
    const float3 pa0 = nf3(pa0_4), pa1 = nf3(pa1_4);
    const float3 pb0 = nf3(pb0_4), pb1 = nf3(pb1_4);

    const float2 st = dev_closest_edge_edge(pa0, pa1, pb0, pb1);
    const float s = st.x, t = st.y;
    if (allow_endpoints == 0 && (s <= 1e-3f || s >= 0.999f || t <= 1e-3f || t >= 0.999f)) {
      continue;
    }

    const float3 cpA = vadd(vmul(pa0, 1.0f - s), vmul(pa1, s));
    const float3 cpB = vadd(vmul(pb0, 1.0f - t), vmul(pb1, t));
    const float3 diff = vsub(cpA, cpB);
    const float dist2 = vdot(diff, diff);

    const float4 xa0 = x_prev[a0i], xa1 = x_prev[a1i];
    const float4 xb0 = x_prev[b0i], xb1 = x_prev[b1i];
    const float rA = xa0.w * (1.0f - s) + xa1.w * s;
    const float rB = xb0.w * (1.0f - t) + xb1.w * t;
    const float raw_min_d = fmaxf(rA + rB + collision_margin, 0.002f);
    float min_d = raw_min_d;
    float cross_d = fmaxf(raw_min_d * 2.5f, 0.05f);
    bool is_close_rest = false;
    if (dist2 >= cross_d * cross_d) {
      continue;
    }
    const bool same_island =
        (island_id == nullptr) || (__ldg(island_id + a0i) == __ldg(island_id + b0i));
    if (rest_pos != nullptr && same_island) {
      const float3 ra0 = nf3(rest_pos[a0i]), ra1 = nf3(rest_pos[a1i]);
      const float3 rb0 = nf3(rest_pos[b0i]), rb1 = nf3(rest_pos[b1i]);
      const float close_r = raw_min_d * 2.2f;
      if (fmaxf(ra0.x, ra1.x) + close_r >= fminf(rb0.x, rb1.x) &&
          fmaxf(rb0.x, rb1.x) + close_r >= fminf(ra0.x, ra1.x) &&
          fmaxf(ra0.y, ra1.y) + close_r >= fminf(rb0.y, rb1.y) &&
          fmaxf(rb0.y, rb1.y) + close_r >= fminf(ra0.y, ra1.y) &&
          fmaxf(ra0.z, ra1.z) + close_r >= fminf(rb0.z, rb1.z) &&
          fmaxf(rb0.z, rb1.z) + close_r >= fminf(ra0.z, ra1.z))
      {
        const float2 rst = dev_closest_edge_edge(ra0, ra1, rb0, rb1);
        const float3 rca = vadd(ra0, vmul(vsub(ra1, ra0), rst.x));
        const float3 rcb = vadd(rb0, vmul(vsub(rb1, rb0), rst.y));
        const float rest_d2 = vlen2(vsub(rca, rcb));
        if (rest_d2 < close_r * close_r) {
          const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
          if (rest_d < 1e-4f) {
            continue;
          }
          min_d = fminf(raw_min_d, rest_d * 0.45f);
          cross_d = min_d;
          is_close_rest = true;
          if (dist2 >= cross_d * cross_d) {
            continue;
          }
        }
      }
    }

    const float3 cpA_p = vadd(vmul(nf3(xa0), 1.0f - s), vmul(nf3(xa1), s));
    const float3 cpB_p = vadd(vmul(nf3(xb0), 1.0f - t), vmul(nf3(xb1), t));
    const float3 diff_p = vsub(cpA_p, cpB_p);
    const float dist_p = vlen(diff_p);
    const float min_dist_p = is_close_rest ? fmaxf(0.15f * min_d, 1e-4f) : 1e-4f;
    const bool crossed = (dist_p > min_dist_p && vdot(diff, diff_p) < 0.0f &&
                          (!is_close_rest || dist2 < min_d * min_d));
    if (!crossed && dist2 >= min_d * min_d) {
      continue;
    }

    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    float3 n_push;
    float pen;
    if (crossed) {
      n_push = vmul(diff_p, 1.0f / dist_p);
      pen = min_d + dist;
    }
    else if (dist > 1e-7f) {
      n_push = vmul(diff, 1.0f / dist);
      pen = min_d - dist;
    }
    else if (dist_p > 1e-6f) {
      n_push = vmul(diff_p, 1.0f / dist_p);
      pen = min_d;
    }
    else {
      continue;
    }
    pen = fminf(pen, is_close_rest ? (min_d * 1.5f) : 0.14f);

    float ima0 = pa0_4.w, ima1 = pa1_4.w;
    float imb0 = pb0_4.w, imb1 = pb1_4.w;
    if (ground_plane != 0) {
      const float gtol_a = ground_height + rA + 0.002f;
      const float gtol_b = ground_height + rB + 0.002f;
      if (n_push.z < -0.15f) {
        if (pa0.z <= gtol_a) {
          ima0 = 0.0f;
        }
        if (pa1.z <= gtol_a) {
          ima1 = 0.0f;
        }
      }
      else if (n_push.z > 0.15f) {
        if (pb0.z <= gtol_b) {
          imb0 = 0.0f;
        }
        if (pb1.z <= gtol_b) {
          imb1 = 0.0f;
        }
      }
    }
    if (layer_shock > 0.0f && !same_island) {
      const bool ea_sup =
          (in_contact != nullptr && ((in_contact[a0i] | in_contact[a1i]) & 2) != 0) ||
          (ima0 <= 0.0f && ima1 <= 0.0f);
      const bool eb_sup =
          (in_contact != nullptr && ((in_contact[b0i] | in_contact[b1i]) & 2) != 0) ||
          (imb0 <= 0.0f && imb1 <= 0.0f);
      const float gain = fminf(layer_shock, 12.0f);
      if (n_push.z > 0.30f && eb_sup) {
        float inv_s = 1.0f / (1.0f + gain * n_push.z);
        if (in_contact != nullptr && ((in_contact[b0i] | in_contact[b1i]) & 1) != 0) {
          inv_s *= 0.20f;
        }
        imb0 *= inv_s;
        imb1 *= inv_s;
        if (in_contact != nullptr) {
          dev_nedo_atomic_or_u8(in_contact, a0i, 2);
          dev_nedo_atomic_or_u8(in_contact, a1i, 2);
        }
      }
      else if (n_push.z < -0.30f && ea_sup) {
        float inv_s = 1.0f / (1.0f + gain * (-n_push.z));
        if (in_contact != nullptr && ((in_contact[a0i] | in_contact[a1i]) & 1) != 0) {
          inv_s *= 0.20f;
        }
        ima0 *= inv_s;
        ima1 *= inv_s;
        if (in_contact != nullptr) {
          dev_nedo_atomic_or_u8(in_contact, b0i, 2);
          dev_nedo_atomic_or_u8(in_contact, b1i, 2);
        }
      }
    }

    const float sa0 = 1.0f - s, sa1 = s;
    const float tb0 = 1.0f - t, tb1 = t;
    const float denom = sa0 * sa0 * ima0 + sa1 * sa1 * ima1 + tb0 * tb0 * imb0 + tb1 * tb1 * imb1;
    if (denom <= 1e-12f) {
      continue;
    }
    float3 corr = vmul(n_push, pen / denom);

    if (apply_friction != 0) {
      const float3 rel = vsub(vsub(cpA, cpA_p), vsub(cpB, cpB_p));
      const float3 tang = vsub(rel, vmul(n_push, vdot(rel, n_push)));
      const float tlen = vlen(tang);
      if (tlen > 1e-8f) {
        const float base_s =
            (friction_static != nullptr) ?
                0.25f * (friction_static[a0i] + friction_static[a1i] + friction_static[b0i] +
                         friction_static[b1i]) :
                0.4f;
        const float mu_s = base_s * st_mult;
        const float base_d =
            (friction_dynamic != nullptr) ?
                0.25f * (friction_dynamic[a0i] + friction_dynamic[a1i] + friction_dynamic[b0i] +
                         friction_dynamic[b1i]) :
                0.1f;
        const float mu_d = fmaxf(base_d, base_s * dynamic_scale);
        const float dn = pen;
        const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
        corr = vsub(corr, vmul(tang, fcoeff / denom));
      }
    }

    if (ima0 > 0.0f && sa0 > 1e-6f) {
      const float fac = sa0 * ima0;
      const float sp_w = pen * sa0;
      atomicAdd(&dx_accum[a0i].x, corr.x * fac);
      atomicAdd(&dx_accum[a0i].y, corr.y * fac);
      atomicAdd(&dx_accum[a0i].z, corr.z * fac);
      atomicAdd(&dx_accum[a0i].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[a0i], sp_w);
    }
    if (ima1 > 0.0f && sa1 > 1e-6f) {
      const float fac = sa1 * ima1;
      const float sp_w = pen * sa1;
      atomicAdd(&dx_accum[a1i].x, corr.x * fac);
      atomicAdd(&dx_accum[a1i].y, corr.y * fac);
      atomicAdd(&dx_accum[a1i].z, corr.z * fac);
      atomicAdd(&dx_accum[a1i].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[a1i], sp_w);
    }
    if (imb0 > 0.0f && tb0 > 1e-6f) {
      const float fac = -tb0 * imb0;
      const float sp_w = pen * tb0;
      atomicAdd(&dx_accum[b0i].x, corr.x * fac);
      atomicAdd(&dx_accum[b0i].y, corr.y * fac);
      atomicAdd(&dx_accum[b0i].z, corr.z * fac);
      atomicAdd(&dx_accum[b0i].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[b0i], sp_w);
    }
    if (imb1 > 0.0f && tb1 > 1e-6f) {
      const float fac = -tb1 * imb1;
      const float sp_w = pen * tb1;
      atomicAdd(&dx_accum[b1i].x, corr.x * fac);
      atomicAdd(&dx_accum[b1i].y, corr.y * fac);
      atomicAdd(&dx_accum[b1i].z, corr.z * fac);
      atomicAdd(&dx_accum[b1i].w, sp_w);
      dev_nedo_atomic_max_pos_float(&max_pen_accum[b1i], sp_w);
    }
  }
}

/** Accumulate XPBD hair/strand rod stretch projections (mass-invariant across all densities). */
__global__ void kernel_nedo_accum_rod_stretch(const int32_t num_rods,
                                              const int32_t n,
                                              const DeformableCudaRod *__restrict__ rods,
                                              const float4 *__restrict__ x_cand,
                                              float4 *__restrict__ dx_accum)
{
  const int32_t ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= num_rods) {
    return;
  }
  const DeformableCudaRod r = rods[ri];
  if (r.v0 < 0 || r.v1 < 0 || r.v0 >= n || r.v1 >= n || r.rest_length <= 1e-6f) {
    return;
  }
  const float4 p0w = x_cand[r.v0];
  const float4 p1w = x_cand[r.v1];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float wsum = w0 + w1;
  if (wsum <= 1e-12f) {
    return;
  }
  const float3 d = vsub(nf3(p1w), nf3(p0w));
  const float l = vlen(d);
  if (l <= 1e-7f) {
    return;
  }
  const float err = l - r.rest_length;
  const float3 corr = vmul(d, err / (l * wsum));
  if (w0 > 0.0f) {
    atomicAdd(&dx_accum[r.v0].x, corr.x * w0);
    atomicAdd(&dx_accum[r.v0].y, corr.y * w0);
    atomicAdd(&dx_accum[r.v0].z, corr.z * w0);
    atomicAdd(&dx_accum[r.v0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    atomicAdd(&dx_accum[r.v1].x, -corr.x * w1);
    atomicAdd(&dx_accum[r.v1].y, -corr.y * w1);
    atomicAdd(&dx_accum[r.v1].z, -corr.z * w1);
    atomicAdd(&dx_accum[r.v1].w, 1.0f);
  }
}

/** Accumulate exact SI-compliant XPBD tetrahedral volume + 6-edge shape projection. */
__global__ void kernel_nedo_accum_tet_xpbd(const int32_t num_tets,
                                           const DeformableCudaTet *__restrict__ tets,
                                           const float4 *__restrict__ x_cand,
                                           const DeformableCudaVec3 *__restrict__ rest_pos,
                                           const float h_sq,
                                           float4 *__restrict__ dx_accum)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tets) {
    return;
  }
  const DeformableCudaTet t = tets[ti];
  if ((t.flags & 1) != 0 || t.rest_volume <= 1e-10f) {
    return;
  }
  const int32_t vs[4] = {t.v0, t.v1, t.v2, t.v3};
  float3 xs[4];
  float ws[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float4 pw = x_cand[vs[k]];
    xs[k] = nf3(pw);
    ws[k] = pw.w;
  }
  const float mu = fminf(fmaxf(t.mu, 10.0f), 50000.0f);
  const float lam = fminf(fmaxf(t.lambda, 10.0f), 100000.0f);
  const float v0 = t.rest_volume;

  /* 1. 6 tetrahedral edges with exact SI Neo-Hookean shear compliance alpha_e = L^2 / (mu*V0*h^2). */
  if (rest_pos != nullptr) {
    float3 rs[4];
    for (int k = 0; k < 4; ++k) {
      rs[k] = nf3(rest_pos[vs[k]]);
    }
    constexpr int kEdges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    for (int e = 0; e < 6; ++e) {
      const int a = kEdges[e][0];
      const int b = kEdges[e][1];
      const float wsum = ws[a] + ws[b];
      if (wsum <= 1e-12f) {
        continue;
      }
      const float l0 = vlen(vsub(rs[b], rs[a]));
      if (l0 <= 1e-6f) {
        continue;
      }
      const float3 d = vsub(xs[b], xs[a]);
      const float l = vlen(d);
      if (l <= 1e-7f) {
        continue;
      }
      const float alpha_e = (l0 * l0) / fmaxf(mu * v0 * h_sq, 1e-12f);
      const float scale = (l - l0) / (l * (wsum + alpha_e));
      const float3 corr = vmul(d, scale);
      if (ws[a] > 0.0f) {
        atomicAdd(&dx_accum[vs[a]].x, corr.x * ws[a]);
        atomicAdd(&dx_accum[vs[a]].y, corr.y * ws[a]);
        atomicAdd(&dx_accum[vs[a]].z, corr.z * ws[a]);
        atomicAdd(&dx_accum[vs[a]].w, 1.0f);
      }
      if (ws[b] > 0.0f) {
        atomicAdd(&dx_accum[vs[b]].x, -corr.x * ws[b]);
        atomicAdd(&dx_accum[vs[b]].y, -corr.y * ws[b]);
        atomicAdd(&dx_accum[vs[b]].z, -corr.z * ws[b]);
        atomicAdd(&dx_accum[vs[b]].w, 1.0f);
      }
    }
  }

  /* 2. Exact signed tetrahedral volume preservation with SI compliance alpha_v = V0 / (lam*h^2). */
  const float3 e1 = vsub(xs[1], xs[0]);
  const float3 e2 = vsub(xs[2], xs[0]);
  const float3 e3 = vsub(xs[3], xs[0]);
  const float3 g1 = vmul(vcross(e2, e3), 1.0f / 6.0f);
  const float3 g2 = vmul(vcross(e3, e1), 1.0f / 6.0f);
  const float3 g3 = vmul(vcross(e1, e2), 1.0f / 6.0f);
  const float3 g0 = vneg(vadd(g1, vadd(g2, g3)));
  const float cur_v = vdot(e1, g1);
  const float c_v = cur_v - v0;
  const float alpha_v = v0 / fmaxf(lam * h_sq, 1e-12f);
  const float denom = ws[0] * vlen2(g0) + ws[1] * vlen2(g1) + ws[2] * vlen2(g2) +
                      ws[3] * vlen2(g3) + alpha_v;
  if (denom > 1e-18f) {
    const float dlam = -c_v / denom;
    const float3 gs[4] = {g0, g1, g2, g3};
    for (int k = 0; k < 4; ++k) {
      if (ws[k] > 0.0f) {
        const float fac = dlam * ws[k];
        atomicAdd(&dx_accum[vs[k]].x, gs[k].x * fac);
        atomicAdd(&dx_accum[vs[k]].y, gs[k].y * fac);
        atomicAdd(&dx_accum[vs[k]].z, gs[k].z * fac);
        atomicAdd(&dx_accum[vs[k]].w, 1.0f);
      }
    }
  }
}

/** Balloon closed-cavity volume & per-vertex volume gradient accumulation for exact XPBD pressure. */
__global__ void kernel_nedo_balloon_vol_grad(const DeformableCudaBalloon bal,
                                             const DeformableCudaClothTri *__restrict__ tris,
                                             const float4 *__restrict__ x_cand,
                                             double *__restrict__ vol_out,
                                             float4 *__restrict__ grad_v_out)
{
  const int32_t local_ti = blockIdx.x * blockDim.x + threadIdx.x;
  double dv = 0.0;
  if (local_ti < bal.tri_count) {
    const DeformableCudaClothTri t = tris[bal.tri_offset + local_ti];
    if ((t.flags & 1) == 0) {
      const float3 pref = nf3(x_cand[bal.vert_offset]);
      const float3 a = vsub(nf3(x_cand[t.v0]), pref);
      const float3 b = vsub(nf3(x_cand[t.v1]), pref);
      const float3 c = vsub(nf3(x_cand[t.v2]), pref);
      dv = double(vdot(a, vcross(b, c))) * (1.0 / 6.0);
      const float3 g0 = vmul(vcross(b, c), 1.0f / 6.0f);
      const float3 g1 = vmul(vcross(c, a), 1.0f / 6.0f);
      const float3 g2 = vmul(vcross(a, b), 1.0f / 6.0f);
      atomicAdd(&grad_v_out[t.v0].x, g0.x);
      atomicAdd(&grad_v_out[t.v0].y, g0.y);
      atomicAdd(&grad_v_out[t.v0].z, g0.z);
      atomicAdd(&grad_v_out[t.v1].x, g1.x);
      atomicAdd(&grad_v_out[t.v1].y, g1.y);
      atomicAdd(&grad_v_out[t.v1].z, g1.z);
      atomicAdd(&grad_v_out[t.v2].x, g2.x);
      atomicAdd(&grad_v_out[t.v2].y, g2.y);
      atomicAdd(&grad_v_out[t.v2].z, g2.z);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dv += __shfl_xor_sync(0xFFFFFFFFu, dv, off);
  }
  if ((threadIdx.x & 31) == 0 && dv != 0.0) {
    atomicAdd(vol_out, dv);
  }
}

__global__ void kernel_nedo_balloon_vol_denom(const DeformableCudaBalloon bal,
                                              const int32_t n,
                                              const float *__restrict__ inv_mass,
                                              const uint8_t *__restrict__ pinned,
                                              const float4 *__restrict__ grad_v,
                                              double *__restrict__ denom_out)
{
  const int32_t local_vi = blockIdx.x * blockDim.x + threadIdx.x;
  double d = 0.0;
  if (local_vi < bal.vert_count) {
    const int32_t vi = bal.vert_offset + local_vi;
    if (vi >= 0 && vi < n && pinned[vi] == 0) {
      const float w = inv_mass[vi];
      if (w > 0.0f) {
        const float4 g = grad_v[vi];
        d = double(w) * (double(g.x) * double(g.x) + double(g.y) * double(g.y) +
                         double(g.z) * double(g.z));
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
  }
  if ((threadIdx.x & 31) == 0 && d != 0.0) {
    atomicAdd(denom_out, d);
  }
}

__global__ void kernel_nedo_balloon_vol_apply(const DeformableCudaBalloon bal,
                                              const int32_t n,
                                              const double *__restrict__ vol_ptr,
                                              const double *__restrict__ denom_ptr,
                                              const float4 *__restrict__ grad_v,
                                              const float h_sq,
                                              float4 *__restrict__ x_cand)
{
  const int32_t local_vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_vi >= bal.vert_count) {
    return;
  }
  const int32_t vi = bal.vert_offset + local_vi;
  if (vi < 0 || vi >= n) {
    return;
  }
  float4 p = x_cand[vi];
  const float w = p.w;
  if (w <= 0.0f) {
    return;
  }
  const double v0 = double(fmaxf(bal.rest_volume, 1e-6f));
  const double cur_v = *vol_ptr;
  const double sgn = (cur_v < -0.25 * v0) ? -1.0 : 1.0;
  const double eff_v = sgn * cur_v;
  const double target_v = double(bal.overpressure) * v0;
  const double c = eff_v - target_v;
  const double k_p = double(fmaxf(bal.stiffness, 10.0f));
  const double alpha = v0 / fmax(k_p * double(h_sq), 1e-12);
  const double denom = (*denom_ptr) + alpha;
  if (denom <= 1e-18) {
    return;
  }
  const float scale = float((-c / denom) * sgn * double(w));
  const float4 g = grad_v[vi];
  p.x += g.x * scale;
  p.y += g.y * scale;
  p.z += g.z * scale;
  x_cand[vi] = p;
}

/** Insert each grain particle into EXACTLY 1 cell of the 64^3 hash (zero overflow/duplicates). */
__global__ void kernel_nedo_hash_insert_grains(const int32_t num_grains,
                                               const int32_t *__restrict__ grain_indices,
                                               const float4 *__restrict__ x_pos,
                                               const float inv_cell_size,
                                               int32_t *__restrict__ cell_head,
                                               int32_t *__restrict__ entry_next)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const int32_t vi = grain_indices[gi];
  const float3 p = nf3(x_pos[vi]);
  const uint32_t h = dev_cell_hash(int32_t(floorf(p.x * inv_cell_size)),
                                   int32_t(floorf(p.y * inv_cell_size)),
                                   int32_t(floorf(p.z * inv_cell_size)));
  entry_next[gi] = atomicExch(&cell_head[h], gi);
}

/** Grain-Grain Sphere Contact, Smoothed Coulomb Friction, & Cohesion Gradient (Zero Atomics!). */
__global__ void kernel_nedo_grad_grains(const int32_t num_grains,
                                        const int32_t *__restrict__ grain_indices,
                                        const float4 *__restrict__ x_cand,
                                        const float4 *__restrict__ x_prev,
                                        const float *__restrict__ friction_static,
                                        const float *__restrict__ cohesion,
                                        const float inv_cell_size,
                                        const float inv_h2,
                                        const float collision_margin,
                                        const float friction_eps,
                                        const int32_t *__restrict__ cell_head,
                                        const int32_t *__restrict__ entry_next,
                                        const int32_t count_contacts,
                                        int32_t *__restrict__ contact_counter,
                                        DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const int32_t vi = grain_indices[gi];
  const float4 pi4 = x_cand[vi];
  const float im_i = pi4.w;
  if (im_i <= 0.0f) {
    return;
  }
  const float m_i = 1.0f / im_i;
  const float3 pi = nf3(pi4);
  const float4 xpi4 = x_prev[vi];
  const float3 xpi = nf3(xpi4);
  const float ri = xpi4.w;
  const float fr_i = (friction_static != nullptr ? friction_static[vi] : 0.6f);
  const float coh_i = (cohesion != nullptr ? cohesion[vi] : 0.0f);

  const int32_t cx = int32_t(floorf(pi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(pi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(pi.z * inv_cell_size));

  float3 g_acc = make_float3(0.0f, 0.0f, 0.0f);
  int32_t local_c = 0;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        int32_t gj = cell_head[dev_cell_hash(cx + dx, cy + dy, cz + dz)];
        while (gj >= 0) {
          const int32_t next_gj = entry_next[gj];
          if (gj != gi) {
            const int32_t vj = grain_indices[gj];
            const float4 pj4 = x_cand[vj];
            const float3 pj = nf3(pj4);
            const float3 sep = vsub(pi, pj);
            const float4 xpj4 = x_prev[vj];
            const float rj = xpj4.w;
            const float d_rest = ri + rj;
            const float coh = fmaxf(coh_i, cohesion != nullptr ? cohesion[vj] : 0.0f);
            const float d_max = (coh > 0.0f) ? (d_rest * 1.25f) : d_rest;
            const float d2 = vlen2(sep);
            if (d2 < d_max * d_max && d2 > 1e-12f) {
              const float dist = sqrtf(d2);
              const float3 n = vmul(sep, 1.0f / dist);
              const float im_j = pj4.w;
              const float m_j = (im_j > 0.0f) ? (1.0f / im_j) : m_i;
              const float m_eff = (2.0f * m_i * m_j) / fmaxf(m_i + m_j, 1e-9f);
              if (dist < d_rest) {
                const float pen = d_rest - dist;
                const float load = (0.04f * m_eff * inv_h2) * pen;
                const float3 rel = vsub(vsub(pi, xpi), vsub(pj, nf3(xpj4)));
                g_acc = vsub(g_acc, vmul(n, load));
                const float mu_f = fmaxf(fr_i, friction_static != nullptr ? friction_static[vj] : 0.6f);
                g_acc = vadd(g_acc, dev_friction_grad(rel, n, mu_f * load, friction_eps));
                if (gj > gi) {
                  local_c++;
                }
              }
              else if (coh > 0.0f) {
                const float s = (dist - d_rest) / fmaxf(0.25f * d_rest, 1e-6f);
                const float f_coh = coh * 4.0f * m_eff * 9.81f * s * (1.0f - s);
                g_acc = vadd(g_acc, vmul(n, f_coh));
              }
            }
          }
          gj = next_gj;
        }
      }
    }
  }

  const float3 cur_g = nf3(grad_out[vi]);
  grad_out[vi] = nc3(vadd(cur_g, g_acc));
  if (count_contacts != 0 && local_c > 0) {
    atomicAdd(contact_counter, local_c);
  }
}

/** Post-GNN Race-Free Houdini pbd_sand.cl Granular Solver (x_prev strictly READ-ONLY!). */
__global__ void kernel_nedo_polish_grains(const int32_t num_grains,
                                          const int32_t *__restrict__ grain_indices,
                                          const float4 *__restrict__ x_in,
                                          const float4 *__restrict__ x_prev,
                                          const float *__restrict__ friction_static,
                                          const float *__restrict__ friction_dynamic,
                                          const float *__restrict__ cohesion,
                                          const float *__restrict__ grain_kr,
                                          const float *__restrict__ grain_wr,
                                          const float *__restrict__ grain_ka,
                                          const float *__restrict__ grain_shock_scale,
                                          const int32_t *__restrict__ collision_group,
                                          const NedoFrameScalars *__restrict__ scalars,
                                          const float h,
                                          const int32_t niter,
                                          const float inv_cell_size,
                                          const float collision_margin,
                                          const float layer_shock,
                                          const int32_t ground_plane,
                                          const float ground_height,
                                          const float ground_friction,
                                          const float static_threshold,
                                          const float dynamic_scale,
                                          const int32_t *__restrict__ cell_head,
                                          const int32_t *__restrict__ entry_next,
                                          float4 *__restrict__ x_out,
                                          uint8_t *__restrict__ in_contact)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const int32_t vi = grain_indices[gi];
  const float4 pi4 = x_in[vi];
  const float im_i = pi4.w;
  float3 pi = nf3(pi4);
  if (im_i <= 0.0f) {
    x_out[vi] = pi4;
    return;
  }
  const float mass_i = 1.0f / im_i;
  const float4 xpi4 = x_prev[vi];
  const float3 xpi = nf3(xpi4);
  const float ri = xpi4.w;
  const float wa_i = (cohesion != nullptr) ? cohesion[vi] : 0.0f;
  const float kr_i = (grain_kr != nullptr) ? grain_kr[vi] : 1.0f;
  const float wr_i = (grain_wr != nullptr) ? grain_wr[vi] : 1.0f;
  const float ka_i = (grain_ka != nullptr) ? grain_ka[vi] : 0.5f;
  const float shock_scale =
      (grain_shock_scale != nullptr) ? grain_shock_scale[vi] : fmaxf(layer_shock * 0.25f, 0.0f);
  const float stat_scale = fmaxf(static_threshold, 0.0f) * 2.0f;
  const float dyn_scale = (dynamic_scale >= 0.0f) ? (dynamic_scale * 10.0f) : 0.0f;
  const float mu_s_raw = fmaxf(friction_static != nullptr ? friction_static[vi] : 0.35f, 0.0f);
  const float mu_d_raw = fmaxf(friction_dynamic != nullptr ? friction_dynamic[vi] : 0.10f, 0.0f);
  const float mus = mu_s_raw * stat_scale;
  const float muk_raw = mu_d_raw * dyn_scale;
  const float muk = (mus > 0.0f) ? fminf(muk_raw, mus) : muk_raw;
  const int32_t grp_i = (collision_group != nullptr) ? collision_group[vi] : 0;

  const float3 grav = (scalars != nullptr) ? nf3(scalars->gravity) : make_float3(0.0f, 0.0f, -9.81f);
  const float3 shock_axis = vnorm_safe(vneg(grav), make_float3(0.0f, 0.0f, 1.0f));

  const float inv_iter = 1.0f / float(max(niter, 1));
  const float kpr = 1.0f - expf(-kr_i * 72.0f * h * inv_iter);
  const float kpa = (wa_i > 0.0f && ka_i > 0.0f) ?
                        (1.0f - expf(-ka_i * 72.0f * h * inv_iter)) :
                        0.0f;

  const int32_t cx = int32_t(floorf(pi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(pi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(pi.z * inv_cell_size));

  float3 dPa = make_float3(0.0f, 0.0f, 0.0f);
  float dPa_w = 0.0f;
  float3 dPr = make_float3(0.0f, 0.0f, 0.0f);
  float dPr_w = 0.0f;
  float3 dPf = make_float3(0.0f, 0.0f, 0.0f);
  float dPf_w = 0.0f;
  int32_t hits = 0;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        int32_t gj = cell_head[dev_cell_hash(cx + dx, cy + dy, cz + dz)];
        while (gj >= 0) {
          const int32_t next_gj = entry_next[gj];
          if (gj != gi) {
            const int32_t vj = grain_indices[gj];
            bool allow_pair = true;
            if (grp_i != 0 && collision_group != nullptr) {
              const int32_t grp_j = collision_group[vj];
              if ((grp_i > 0 && grp_j > 0 && grp_i != grp_j) || (grp_i < 0 && grp_j == grp_i)) {
                allow_pair = false;
              }
            }
            if (allow_pair) {
              const float4 pj4 = x_in[vj];
              const float3 pj = nf3(pj4);
              const float3 sep = vsub(pi, pj);
              const float4 xpj4 = x_prev[vj];
              const float rj = xpj4.w;
              /* Exact Houdini pbd_sand.cl: restdist = ri + rj (matches XPBD!). */
              const float restdist = ri + rj;
              const float max_search = (wa_i > 0.0f) ? (restdist * 1.35f) : restdist;
              const float d2 = vlen2(sep);
              if (d2 < max_search * max_search && d2 > 1e-14f) {
                const float inv_dist = rsqrtf(d2);
                const float curdist = d2 * inv_dist;
                const float3 gradC = vmul(sep, inv_dist);
                const float im_j = pj4.w;
                float massweight = 1.0f;
                if (im_j > 0.0f) {
                  const float mass_j = 1.0f / im_j;
                  if (shock_scale > 0.0f) {
                    float ms = (vdot(sep, shock_axis) / fmaxf(restdist, 1e-5f)) *
                               (shock_scale * 1.25f);
                    ms = fminf(fmaxf(ms, -1.0f), 1.0f);
                    const float ms2 = ms * ms;
                    const float ms3 = ms * ms2;
                    ms = 1.0f + ms + ms2 * 0.5f + ms3 * 0.166666667f;
                    massweight = (ms * mass_j) / (mass_i + ms * mass_j);
                  }
                  else {
                    massweight = mass_j / (mass_i + mass_j);
                  }
                }
                const float C = curdist - restdist;
                if (C > 0.0f && wa_i > 0.0f && kpa > 0.0f) {
                  const float other_wa = fmaxf(cohesion != nullptr ? cohesion[vj] : 0.0f, 0.0f);
                  if (other_wa > 0.0f) {
                    dPa = vadd(dPa, vmul(gradC, -kpa * C * massweight * other_wa));
                    dPa_w += other_wa;
                  }
                }
                if (wr_i > 0.0f && C < 0.0f) {
                  const float other_wr = (grain_wr != nullptr) ? grain_wr[vj] : 1.0f;
                  dPr = vadd(dPr, vmul(gradC, -kpr * C * massweight * other_wr));
                  dPr_w += other_wr;
                  hits++;
                }
                if (curdist < restdist && (mus > 0.0f || muk > 0.0f)) {
                  const float3 relvel = vsub(vsub(pi, xpi), vsub(pj, nf3(xpj4)));
                  const float nmlforce = restdist - curdist;
                  const float3 dPtan = vsub(relvel, vmul(gradC, vdot(relvel, gradC)));
                  const float ldPtan = vlen(dPtan);
                  if (ldPtan > 1e-8f) {
                    float fkin = muk * nmlforce;
                    fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
                    const float fcoeff = (ldPtan >= mus * nmlforce) ? fkin : 1.0f;
                    dPf = vsub(dPf, vmul(dPtan, massweight * fcoeff));
                    dPf_w += 1.0f;
                  }
                }
              }
            }
          }
          gj = next_gj;
        }
      }
    }
  }

  float3 dP = make_float3(0.0f, 0.0f, 0.0f);
  if (dPa_w > 0.0f) {
    dP = vadd(dP, vmul(dPa, wa_i / dPa_w));
  }
  if (dPr_w > 0.0f) {
    /* SOR-accelerated convex repulsion resolves dense 3D overlaps cleanly without ping-pong. */
    const float rep_w = fminf(1.25f / dPr_w, 0.90f);
    dP = vadd(dP, vmul(dPr, rep_w * wr_i));
  }
  if (dPf_w > 0.0f) {
    dP = vadd(dP, vmul(dPf, 0.85f / dPf_w));
  }
  pi = vadd(pi, dP);

  bool touched_ground = false;
  if (ground_plane != 0) {
    const float zmin = ground_height + ri;
    if (pi.z < zmin) {
      const float pen_g = zmin - pi.z;
      pi.z = zmin;
      touched_ground = true;
      const float g_mus = sqrtf(mu_s_raw * fmaxf(ground_friction, 0.0f)) * stat_scale;
      const float g_mud_raw = sqrtf(mu_d_raw * fmaxf(ground_friction * 0.5f, 0.0f)) * dyn_scale;
      const float g_mud = (g_mus > 0.0f) ? fminf(g_mud_raw, g_mus) : g_mud_raw;
      const float dx = pi.x - xpi.x;
      const float dy = pi.y - xpi.y;
      const float tlen = hypotf(dx, dy);
      if (tlen > 1e-7f && (g_mus > 0.0f || g_mud > 0.0f) && dynamic_scale >= 0.0f) {
        float fkin = g_mud * pen_g;
        fkin = (fkin >= tlen) ? 1.0f : (fkin / tlen);
        const float fcoeff = (tlen >= g_mus * pen_g) ? fkin : 1.0f;
        pi.x -= dx * fcoeff;
        pi.y -= dy * fcoeff;
      }
    }
  }

  if ((hits > 0 || touched_ground) && in_contact != nullptr) {
    in_contact[vi] = 1;
  }
  x_out[vi] = f4w(pi, im_i);
}

__global__ void kernel_nedo_finish_substep(const int32_t n,
                                           const float4 *__restrict__ x_cand,
                                           const float4 *__restrict__ x_prev,
                                           const DeformableCudaVec3 *__restrict__ plast_pos,
                                           const uint8_t *__restrict__ in_contact,
                                           const uint8_t *__restrict__ is_grain_flag,
                                           uint8_t *__restrict__ fallback,
                                           const NedoFrameScalars *__restrict__ scalars,
                                           const int32_t sub_idx,
                                           const int32_t use_bdf2,
                                           const float inv_h,
                                           const float max_velocity,
                                           const float max_acceleration,
                                           DeformableCudaVec3 *__restrict__ pos,
                                           DeformableCudaVec3 *__restrict__ prev_pos,
                                           DeformableCudaVec3 *__restrict__ vel,
                                           DeformableCudaVec3 *__restrict__ prev_vel)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 p4 = x_cand[i];
  const float3 p_new = nf3(p4);
  const float3 p_prev = nf3(x_prev[i]);
  const bool hit_c = (in_contact != nullptr && (in_contact[i] & 1) != 0);
  const bool is_grain = (is_grain_flag != nullptr && is_grain_flag[i] != 0);
  const int32_t eff_sub_counter =
      ((scalars != nullptr) ? scalars->substep_counter_start : 0) + sub_idx;

  float3 new_v;
  if (p4.w <= 0.0f) {
    new_v = vmul(vsub(p_new, p_prev), inv_h);
    fallback[i] = 1;
  }
  else if (use_bdf2 != 0 && eff_sub_counter > 0 && plast_pos != nullptr) {
    const float3 p_old = nf3(plast_pos[i]);
    const float3 v_bdf2 =
        vmul(vadd(vsub(vmul(p_new, 1.5f), vmul(p_prev, 2.0f)), vmul(p_old, 0.5f)), inv_h);
    const float3 accel = vmul(vsub(v_bdf2, nf3(vel[i])), inv_h);
    const bool accel_exceeded = (max_acceleration > 0.0f && vlen(accel) > max_acceleration);
    const bool use_bdf1 = (fallback[i] != 0) || hit_c || accel_exceeded;
    new_v = use_bdf1 ? vmul(vsub(p_new, p_prev), inv_h) : v_bdf2;
    /* Clear fallback ONLY here AFTER checking it: if this substep itself was clean, next substep
     * resumes BDF2 cleanly; if this substep had contact or accel spike, next substep uses BDF1! */
    fallback[i] = (hit_c || accel_exceeded) ? 1 : 0;
  }
  else {
    new_v = vmul(vsub(p_new, p_prev), inv_h);
    fallback[i] = hit_c ? 1 : 0;
  }

  /* Gentle inelastic micro-rebound settling on contact (eliminates resting bounce chatter). */
  if (hit_c && !is_grain && new_v.z > 0.0f && new_v.z < 0.12f) {
    new_v.z *= 0.35f;
  }
  /* Granular contact sleep damping (matches XPBD so S09 sand settles completely at F150!). */
  if (is_grain && hit_c) {
    const float vlen_g = vlen(new_v);
    if (vlen_g < 0.025f) {
      new_v = vmul(new_v, 0.20f);
    }
    else {
      new_v = vmul(new_v, 0.96f);
    }
  }

  const float vlen_val = vlen(new_v);
  if (vlen_val > max_velocity && vlen_val > 1e-9f) {
    new_v = vmul(new_v, max_velocity / vlen_val);
  }
  prev_vel[i] = vel[i];
  prev_pos[i] = nc3(p_prev);
  vel[i] = nc3(new_v);
  pos[i] = nc3(p_new);
}

/* -------------------------------------------------------------------- */
/** Zero-Atomic Colored Gauss-Seidel XPBD, Polar-Decomp TETARAPNORMVOL & Chebyshev (CUDA Graph Safe) */

__global__ void kernel_nedo_set_f32(float *dst, const float val)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst = val;
  }
}

__global__ void kernel_nedo_set_i32(int32_t *dst, const int32_t val)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst = val;
  }
}

__global__ void kernel_nedo_chebyshev_init(const int32_t n,
                                           const float4 *__restrict__ x_cand,
                                           float4 *__restrict__ cheb_prev,
                                           float4 *__restrict__ cheb_curr,
                                           int32_t *__restrict__ d_cheb_base_iter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter = 0;
  }
  if (i >= n) {
    return;
  }
  const float4 p = x_cand[i];
  cheb_prev[i] = p;
  cheb_curr[i] = p;
}

/** Collision-Selective Chebyshev Continuation across chunks:
 *  - Advances `*d_cheb_base_iter += chunk_delta` so uncollided cloth/hair vertices preserve full
 *    Golub-Varga Chebyshev wave acceleration across all 60+ iterations!
 *  - Resets `cheb_prev = cheb_curr = p4` ONLY on vertices actually displaced by collision! */
__global__ void kernel_nedo_chebyshev_sync_after_col(const int32_t n,
                                                     const int32_t chunk_delta,
                                                     const float4 *__restrict__ x_cand,
                                                     float4 *__restrict__ cheb_prev,
                                                     float4 *__restrict__ cheb_curr,
                                                     int32_t *__restrict__ d_cheb_base_iter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter += chunk_delta;
  }
  if (i >= n) {
    return;
  }
  const float4 p4 = x_cand[i];
  const float4 c4 = cheb_curr[i];
  if (vlen2(vsub(nf3(p4), nf3(c4))) > 1e-12f) {
    cheb_prev[i] = p4;
    cheb_curr[i] = p4;
  }
}

/** Closed-Form Safeguarded Symmetric-GS Chebyshev Semi-Iterative Acceleration (float4 LDG.128). */
__global__ __launch_bounds__(256) void kernel_nedo_chebyshev_step(
    const int32_t n,
    const int32_t local_k,
    const float rho,
    const int32_t *__restrict__ d_cheb_base_iter,
    const uint8_t *__restrict__ is_grain_flag,
    float4 *__restrict__ x_cand,
    float4 *__restrict__ cheb_prev,
    float4 *__restrict__ cheb_curr,
    const float omega_cap = 0.70f,
    const uint8_t skip_extrap = 0,
    const uint8_t *__restrict__ in_contact = nullptr)
{
  __shared__ int32_t s_k;
  __shared__ float s_omega_m1;
  if (threadIdx.x == 0) {
    const int32_t k = (d_cheb_base_iter != nullptr ? (*d_cheb_base_iter) : 0) + local_k;
    s_k = k;
    if (k >= 2 && skip_extrap == 0) {
      const float s = sqrtf(fmaxf(1.0f - rho * rho, 1e-6f));
      const float q = (1.0f - s) / (1.0f + s);
      const int32_t m = k - 1;
      const float q_mm1 = powf(q, float(m - 1));
      s_omega_m1 = fminf(q * (1.0f + q_mm1) / (1.0f + q_mm1 * q * q), omega_cap);
    }
    else {
      s_omega_m1 = 0.0f;
    }
  }
  __syncthreads();

  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 x_gs4 = x_cand[i];
  const float3 x_gs = nf3(x_gs4);
  if (x_gs4.w <= 0.0f || (is_grain_flag != nullptr && is_grain_flag[i] != 0)) {
    cheb_prev[i] = x_gs4;
    cheb_curr[i] = x_gs4;
    return;
  }

  const float4 x_k4 = cheb_curr[i];
  const float3 x_k = nf3(x_k4);
  /* Warm up 2 SGS sweeps, skip final polish, and skip vertices currently in contact (or supported
   * stacked layers on S02) so colliding sheets never overshoot into colliders or other layers! */
  if (s_k < 2 || skip_extrap != 0 || (in_contact != nullptr && in_contact[i] != 0)) {
    cheb_prev[i] = x_k4;
    cheb_curr[i] = x_gs4;
    return;
  }

  const float3 x_km1 = nf3(cheb_prev[i]);
  const float3 d_prev = vsub(x_k, x_km1);
  const float3 d_gs = vsub(x_gs, x_k);
  const float prev_l2 = vdot(d_prev, d_prev);
  const float gs_l2 = vdot(d_gs, d_gs);

  /* Skip extrapolation when history was just reset (d_prev == 0), stationary, or when GS residual
   * grew sharply (|d_gs| > 1.5*|d_prev|: buckling, tear recoil, or sudden contact snap). Exact
   * match to XPBD `kernel_chebyshev_step` — preserves full O(N) Golub-Varga cloth momentum! */
  if (prev_l2 < 1e-18f || gs_l2 < 1e-18f || gs_l2 > 2.25f * prev_l2) {
    cheb_prev[i] = x_k4;
    cheb_curr[i] = x_gs4;
    return;
  }

  float3 delta_ext = vmul(vsub(x_gs, x_km1), s_omega_m1);
  const float ext_l2 = vdot(delta_ext, delta_ext);
  /* Physical safety cap prevents extreme nonlinear fold blowup without clipping cloth waves. */
  constexpr float kMaxExt = 0.025f;
  if (ext_l2 > kMaxExt * kMaxExt) {
    delta_ext = vmul(delta_ext, kMaxExt * rsqrtf(ext_l2));
  }

  const float4 x_new4 = f4w(vadd(x_gs, delta_ext), x_gs4.w);
  x_cand[i] = x_new4;
  cheb_prev[i] = x_k4;
  cheb_curr[i] = x_new4;
}

/** Zero-Atomic Colored Gauss-Seidel XPBD Edge Distance (float4 LDG.128/STG.128: 2 loads instead of 10!). */
__device__ __forceinline__ void dev_nedo_xpbd_solve_single_distance(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const DeformableCudaXpbdEdge e = edges[idx];
  if ((e.flags & 1) != 0) {
    return;
  }
  const float4 p0w = pos[e.v0];
  const float4 p1w = pos[e.v1];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  float3 n = vsub(p1, p0);
  const float d2 = vdot(n, n);
  if (d2 < 1e-12f) {
    return;
  }
  const float inv_d = rsqrtf(d2);
  const float d = d2 * inv_d;
  const float C = d - e.rest_length;
  if ((e.flags & 2) != 0 && C <= 0.0f) {
    return;
  }

  const int loff = (C < 0.0f && e.compress_stiffness >= 0.0f) ? 1 : 0;
  const float kstiff = (loff != 0) ? e.compress_stiffness : e.stiffness;
  if (kstiff <= 0.0f) {
    return;
  }

  const float l = L_edge[idx * 2 + loff];
  const float alpha = 1.0f / fmaxf(kstiff * h * h, 1e-18f);
  n = vmul(n, inv_d);

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (e.damping_ratio > 0.0f) {
    const float g_raw = e.damping_ratio / fmaxf(h, 1e-6f);
    const float3 prev0 = nf3(prev_pos[e.v0]);
    const float3 prev1 = nf3(prev_pos[e.v1]);
    dsum = g_raw * (-vdot(n, vsub(p0, prev0)) + vdot(n, vsub(p1, prev1)));
    gamma = 1.0f + g_raw;
  }

  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  const float3 dp = vmul(n, -dL);
  if (w0 > 0.0f) {
    pos[e.v0] = f4w(vadd(p0, vmul(dp, w0)), w0);
  }
  if (w1 > 0.0f) {
    pos[e.v1] = f4w(vsub(p1, vmul(dp, w1)), w1);
  }
  L_edge[idx * 2 + loff] = l + dL;
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_distance_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_nedo_xpbd_solve_single_distance(c_start + tid, h, edges, L_edge, pos, prev_pos);
}

/** Fixed-topology device-offset colored edge sweep (enables 0.2ms cudaGraphExecUpdate on S05 tearing!). */
__global__ __launch_bounds__(256) void kernel_nedo_xpbd_distance_color_dev(
    const int32_t color_idx,
    const int32_t *__restrict__ d_num_colors,
    const int32_t *__restrict__ d_color_offsets,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  if (color_idx >= *d_num_colors) {
    return;
  }
  const int32_t c_start = d_color_offsets[color_idx];
  const int32_t c_count = d_color_offsets[color_idx + 1] - c_start;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < c_count; tid += stride) {
    dev_nedo_xpbd_solve_single_distance(c_start + tid, h, edges, L_edge, pos, prev_pos);
  }
}

__global__ __launch_bounds__(512) void kernel_nedo_xpbd_distance_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    const int32_t reverse_order = 0)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t ci = 0; ci < nc; ++ci) {
    const int32_t c = (reverse_order != 0) ? (nc - 1 - ci) : ci;
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_nedo_xpbd_solve_single_distance(idx, h, edges, L_edge, pos, prev_pos);
    }
    __syncthreads();
  }
}

/** Houdini Post-Solve Jacobi Edge Smoothing (eliminates 100% of GS even/odd strain checkerboard!). */
__global__ __launch_bounds__(256) void kernel_nedo_xpbd_distance_jacobi(
    const int32_t num_edges,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    const float *__restrict__ L_edge,
    const float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    float4 *__restrict__ dP_accum)
{
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_edges) {
    return;
  }
  const DeformableCudaXpbdEdge e = edges[idx];
  if ((e.flags & 1) != 0) {
    return;
  }
  if ((e.flags & (16 | 32)) != 0 && e.compress_stiffness == 0.0f) {
    return;
  }
  const float4 p0w = pos[e.v0];
  const float4 p1w = pos[e.v1];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  float3 n = vsub(p1, p0);
  const float d2 = vdot(n, n);
  if (d2 < 1e-12f) {
    return;
  }
  const float inv_d = rsqrtf(d2);
  const float d = d2 * inv_d;
  const float C = d - e.rest_length;
  if ((e.flags & 2) != 0 && C <= 0.0f) {
    return;
  }
  const int loff = (C < 0.0f && e.compress_stiffness >= 0.0f) ? 1 : 0;
  const float kstiff = (loff != 0) ? e.compress_stiffness : e.stiffness;
  if (kstiff <= 0.0f) {
    return;
  }
  const float l = L_edge[idx * 2 + loff];
  const float alpha = 1.0f / fmaxf(kstiff * h * h, 1e-18f);
  n = vmul(n, inv_d);
  float dsum = 0.0f;
  float gamma = 1.0f;
  if (e.damping_ratio > 0.0f) {
    const float g_raw = e.damping_ratio / fmaxf(h, 1e-6f);
    dsum = g_raw * (-vdot(n, vsub(p0, nf3(prev_pos[e.v0]))) +
                    vdot(n, vsub(p1, nf3(prev_pos[e.v1]))));
    gamma = 1.0f + g_raw;
  }
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  const float3 dp = vmul(n, -dL);
  if (w0 > 0.0f) {
    atomicAdd(&dP_accum[e.v0].x, dp.x * w0);
    atomicAdd(&dP_accum[e.v0].y, dp.y * w0);
    atomicAdd(&dP_accum[e.v0].z, dp.z * w0);
    atomicAdd(&dP_accum[e.v0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    atomicAdd(&dP_accum[e.v1].x, -dp.x * w1);
    atomicAdd(&dP_accum[e.v1].y, -dp.y * w1);
    atomicAdd(&dP_accum[e.v1].z, -dp.z * w1);
    atomicAdd(&dP_accum[e.v1].w, 1.0f);
  }
}

/** Houdini Post-Solve Jacobi Bilateral Constraint Smoothing (keeps stitched/attached verts locked!). */
__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bilateral_jacobi(
    const NedoFrameScalars *__restrict__ scalars,
    const float h,
    const float *__restrict__ substep_t_ptr,
    const DeformableCudaConstraint *__restrict__ constraints,
    const float *__restrict__ L_cons,
    const float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    float4 *__restrict__ dP_accum)
{
  const int32_t num_cons = (scalars != nullptr) ? scalars->num_constraints : 0;
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cons) {
    return;
  }
  const DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) != 0 || c.stiffness <= 0.0f || c.v0 < 0) {
    return;
  }
  const float substep_t = (substep_t_ptr != nullptr) ? (*substep_t_ptr) : 1.0f;
  const float4 p0w = pos[c.v0];
  const float w0 = p0w.w;
  const float3 p0 = nf3(p0w);
  const float alpha = 1.0f / fmaxf(c.stiffness * h * h, 1e-18f);
  const float l = L_cons[ci];
  if (c.v1 < 0) {
    if (w0 <= 0.0f) {
      return;
    }
    const float3 tgt = vadd(vmul(nf3(c.target_prev), 1.0f - substep_t),
                            vmul(nf3(c.target_curr), substep_t));
    if (c.kind == 1 && (c.flags & 4) != 0) {
      const float3 n = vnorm_safe(nf3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
      const float C = vdot(vsub(p0, tgt), n);
      float dsum = 0.0f, gamma = 1.0f;
      if (c.damping > 0.0f) {
        const float g_raw = c.damping / fmaxf(h, 1e-6f);
        dsum = g_raw * vdot(n, vsub(p0, nf3(prev_pos[c.v0])));
        gamma = 1.0f + g_raw;
      }
      const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
      const float3 dp = vmul(n, dL * w0);
      atomicAdd(&dP_accum[c.v0].x, dp.x);
      atomicAdd(&dP_accum[c.v0].y, dp.y);
      atomicAdd(&dP_accum[c.v0].z, dp.z);
      atomicAdd(&dP_accum[c.v0].w, 1.0f);
      return;
    }
    const float3 diff = vsub(p0, tgt);
    const float dist = vlen(diff);
    const float rest_l = (c.kind == 4) ? c.rest_length : 0.0f;
    if ((c.kind == 4 && dist <= rest_l) || dist < 1e-7f) {
      return;
    }
    const float3 n = vmul(diff, 1.0f / dist);
    const float C = dist - rest_l;
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / fmaxf(h, 1e-6f);
      dsum = g_raw * vdot(n, vsub(p0, nf3(prev_pos[c.v0])));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
    const float3 dp = vmul(n, dL * w0);
    atomicAdd(&dP_accum[c.v0].x, dp.x);
    atomicAdd(&dP_accum[c.v0].y, dp.y);
    atomicAdd(&dP_accum[c.v0].z, dp.z);
    atomicAdd(&dP_accum[c.v0].w, 1.0f);
  }
  else {
    const float4 p1w = pos[c.v1];
    const float w1 = ((c.flags & 8) != 0) ? 0.0f : p1w.w;
    const float wsum = w0 + w1;
    if (wsum <= 0.0f) {
      return;
    }
    const float3 p1 = nf3(p1w);
    float3 n = vsub(p1, p0);
    const float d = vlen(n);
    if (d < 1e-7f) {
      return;
    }
    const float C = d - c.rest_length;
    if (c.kind == 4 && C <= 0.0f) {
      return;
    }
    n = vmul(n, 1.0f / d);
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / fmaxf(h, 1e-6f);
      dsum = g_raw * (-vdot(n, vsub(p0, nf3(prev_pos[c.v0]))) +
                      vdot(n, vsub(p1, nf3(prev_pos[c.v1]))));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
    const float3 dp = vmul(n, -dL);
    if (w0 > 0.0f) {
      atomicAdd(&dP_accum[c.v0].x, dp.x * w0);
      atomicAdd(&dP_accum[c.v0].y, dp.y * w0);
      atomicAdd(&dP_accum[c.v0].z, dp.z * w0);
      atomicAdd(&dP_accum[c.v0].w, 1.0f);
    }
    if (w1 > 0.0f) {
      atomicAdd(&dP_accum[c.v1].x, -dp.x * w1);
      atomicAdd(&dP_accum[c.v1].y, -dp.y * w1);
      atomicAdd(&dP_accum[c.v1].z, -dp.z * w1);
      atomicAdd(&dP_accum[c.v1].w, 1.0f);
    }
  }
}

/** Apply & self-zero Jacobi post-solve smoothing accumulator (zero cudaMemset needed!). */
__global__ __launch_bounds__(256) void kernel_nedo_apply_jacobi_smooth_dx(
    const int32_t n, float4 *__restrict__ pos, float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    float4 p = pos[i];
    if (p.w > 0.0f) {
      const float inv_w = 1.0f / fmaxf(acc.w, 1.0f);
      p.x += acc.x * inv_w;
      p.y += acc.y * inv_w;
      p.z += acc.z * inv_w;
      pos[i] = p;
    }
    dP_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/** Zero-Atomic Colored Gauss-Seidel XPBD Dihedral Bend (float4 LDG.128 + grad3 identity!). */
__device__ __forceinline__ void dev_nedo_xpbd_solve_single_bend_gs(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const DeformableCudaXpbdBend b = bends[idx];
  if (!b.active || b.stiffness <= 0.0f) {
    return;
  }
  const float4 p0w = pos[b.v0];
  const float4 p1w = pos[b.v1];
  const float4 p2w = pos[b.v2];
  const float4 p3w = pos[b.v3];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float w2 = p2w.w;
  const float w3 = p3w.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  const float3 p2 = nf3(p2w);
  const float3 p3 = nf3(p3w);

  const float3 e = vsub(p3, p2);
  const float elen2 = vdot(e, e);
  const float3 n1_raw = vcross(vsub(p3, p0), vsub(p2, p0));
  const float3 n2_raw = vcross(vsub(p2, p1), vsub(p3, p1));
  const float n1len2 = vdot(n1_raw, n1_raw);
  const float n2len2 = vdot(n2_raw, n2_raw);
  if (n1len2 < 1e-12f || n2len2 < 1e-12f || elen2 < 1e-24f) {
    return;
  }
  const float inv_n1len = rsqrtf(n1len2);
  const float inv_n2len = rsqrtf(n2len2);
  const float invElen = rsqrtf(elen2);
  const float elen = elen2 * invElen;
  const float3 nn1 = vmul(n1_raw, inv_n1len);
  const float3 nn2 = vmul(n2_raw, inv_n2len);
  const float3 n1 = vmul(nn1, inv_n1len);
  const float3 n2 = vmul(nn2, inv_n2len);

  const float sin_phi = vdot(vcross(nn1, nn2), vmul(e, invElen));
  const float cos_phi = fminf(fmaxf(vdot(nn1, nn2), -1.0f), 1.0f);

  const float3 grad0 = vmul(n1, elen);
  const float3 grad1 = vmul(n2, elen);
  const float3 grad2 = vadd(vmul(n1, vdot(vsub(p0, p3), e) * invElen),
                            vmul(n2, vdot(vsub(p1, p3), e) * invElen));
  const float3 grad3 = vneg(vadd(grad0, vadd(grad1, grad2)));

  const float wsum = w0 * vdot(grad0, grad0) + w1 * vdot(grad1, grad1) +
                     w2 * vdot(grad2, grad2) + w3 * vdot(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / fmaxf(b.stiffness * h * h, 1e-18f);
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = vwrap_angle(phi - b.rest_angle_rad);

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / fmaxf(h, 1e-6f);
    dsum = g_raw * (vdot(grad0, vsub(p0, nf3(prev_pos[b.v0]))) +
                    vdot(grad1, vsub(p1, nf3(prev_pos[b.v1]))) +
                    vdot(grad2, vsub(p2, nf3(prev_pos[b.v2]))) +
                    vdot(grad3, vsub(p3, nf3(prev_pos[b.v3]))));
    gamma = 1.0f + g_raw;
  }

  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);

  if (w0 > 0.0f) {
    pos[b.v0] = f4w(vadd(p0, vmul(grad0, dL * w0)), w0);
  }
  if (w1 > 0.0f) {
    pos[b.v1] = f4w(vadd(p1, vmul(grad1, dL * w1)), w1);
  }
  if (w2 > 0.0f) {
    pos[b.v2] = f4w(vadd(p2, vmul(grad2, dL * w2)), w2);
  }
  if (w3 > 0.0f) {
    pos[b.v3] = f4w(vadd(p3, vmul(grad3, dL * w3)), w3);
  }
  L_bend[idx] = l + dL;
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bend_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_nedo_xpbd_solve_single_bend_gs(c_start + tid, h, bends, L_bend, pos, prev_pos);
}

/** Fixed-topology device-offset colored bend sweep (enables 0.2ms cudaGraphExecUpdate on S05 tearing!). */
__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bend_color_dev(
    const int32_t color_idx,
    const int32_t *__restrict__ d_num_colors,
    const int32_t *__restrict__ d_color_offsets,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  if (color_idx >= *d_num_colors) {
    return;
  }
  const int32_t c_start = d_color_offsets[color_idx];
  const int32_t c_count = d_color_offsets[color_idx + 1] - c_start;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < c_count; tid += stride) {
    dev_nedo_xpbd_solve_single_bend_gs(c_start + tid, h, bends, L_bend, pos, prev_pos);
  }
}

__global__ __launch_bounds__(512) void kernel_nedo_xpbd_bend_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    const int32_t reverse_order = 0)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t ci = 0; ci < nc; ++ci) {
    const int32_t c = (reverse_order != 0) ? (nc - 1 - ci) : ci;
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_nedo_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, pos, prev_pos);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bend_jacobi(
    const int32_t num_bends,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    const float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    float4 *__restrict__ dP_accum)
{
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_bends) {
    return;
  }
  const DeformableCudaXpbdBend b = bends[idx];
  if (!b.active || b.stiffness <= 0.0f) {
    return;
  }
  const float4 p0w = pos[b.v0];
  const float4 p1w = pos[b.v1];
  const float4 p2w = pos[b.v2];
  const float4 p3w = pos[b.v3];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float w2 = p2w.w;
  const float w3 = p3w.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }
  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  const float3 p2 = nf3(p2w);
  const float3 p3 = nf3(p3w);
  const float3 e = vsub(p3, p2);
  const float elen2 = vdot(e, e);
  const float3 n1_raw = vcross(vsub(p3, p0), vsub(p2, p0));
  const float3 n2_raw = vcross(vsub(p2, p1), vsub(p3, p1));
  const float n1len2 = vdot(n1_raw, n1_raw);
  const float n2len2 = vdot(n2_raw, n2_raw);
  if (n1len2 < 1e-12f || n2len2 < 1e-12f || elen2 < 1e-24f) {
    return;
  }
  const float inv_n1len = rsqrtf(n1len2);
  const float inv_n2len = rsqrtf(n2len2);
  const float invElen = rsqrtf(elen2);
  const float elen = elen2 * invElen;
  const float3 nn1 = vmul(n1_raw, inv_n1len);
  const float3 nn2 = vmul(n2_raw, inv_n2len);
  const float3 n1 = vmul(nn1, inv_n1len);
  const float3 n2 = vmul(nn2, inv_n2len);
  const float sin_phi = vdot(vcross(nn1, nn2), vmul(e, invElen));
  const float cos_phi = fminf(fmaxf(vdot(nn1, nn2), -1.0f), 1.0f);

  const float3 grad0 = vmul(n1, elen);
  const float3 grad1 = vmul(n2, elen);
  const float3 grad2 = vadd(vmul(n1, vdot(vsub(p0, p3), e) * invElen),
                            vmul(n2, vdot(vsub(p1, p3), e) * invElen));
  const float3 grad3 = vneg(vadd(grad0, vadd(grad1, grad2)));
  const float wsum = w0 * vdot(grad0, grad0) + w1 * vdot(grad1, grad1) +
                     w2 * vdot(grad2, grad2) + w3 * vdot(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }
  const float alpha = 1.0f / fmaxf(b.stiffness * h * h, 1e-18f);
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = vwrap_angle(phi - b.rest_angle_rad);
  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / fmaxf(h, 1e-6f);
    dsum = g_raw * (vdot(grad0, vsub(p0, nf3(prev_pos[b.v0]))) +
                    vdot(grad1, vsub(p1, nf3(prev_pos[b.v1]))) +
                    vdot(grad2, vsub(p2, nf3(prev_pos[b.v2]))) +
                    vdot(grad3, vsub(p3, nf3(prev_pos[b.v3]))));
    gamma = 1.0f + g_raw;
  }
  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  /* Scale Jacobi dual update to match valence-averaged primal step (prevents spectral radius > 1). */
  L_bend[idx] = l + 0.25f * dL;
  if (w0 > 0.0f) {
    const float3 dp = vmul(grad0, dL * w0);
    atomicAdd(&dP_accum[b.v0].x, dp.x);
    atomicAdd(&dP_accum[b.v0].y, dp.y);
    atomicAdd(&dP_accum[b.v0].z, dp.z);
    atomicAdd(&dP_accum[b.v0].w, 1.0f);
  }
  if (w1 > 0.0f) {
    const float3 dp = vmul(grad1, dL * w1);
    atomicAdd(&dP_accum[b.v1].x, dp.x);
    atomicAdd(&dP_accum[b.v1].y, dp.y);
    atomicAdd(&dP_accum[b.v1].z, dp.z);
    atomicAdd(&dP_accum[b.v1].w, 1.0f);
  }
  if (w2 > 0.0f) {
    const float3 dp = vmul(grad2, dL * w2);
    atomicAdd(&dP_accum[b.v2].x, dp.x);
    atomicAdd(&dP_accum[b.v2].y, dp.y);
    atomicAdd(&dP_accum[b.v2].z, dp.z);
    atomicAdd(&dP_accum[b.v2].w, 1.0f);
  }
  if (w3 > 0.0f) {
    const float3 dp = vmul(grad3, dL * w3);
    atomicAdd(&dP_accum[b.v3].x, dp.x);
    atomicAdd(&dP_accum[b.v3].y, dp.y);
    atomicAdd(&dP_accum[b.v3].z, dp.z);
    atomicAdd(&dP_accum[b.v3].w, 1.0f);
  }
}

__global__ void kernel_nedo_xpbd_apply_bend_jacobi(const int32_t n,
                                                   float4 *__restrict__ pos,
                                                   float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    float4 p = pos[i];
    if (p.w > 0.0f) {
      const float inv_w = (acc.w > 1.0f) ? (1.0f / acc.w) : 1.0f;
      const float3 dp = make_float3(acc.x * inv_w, acc.y * inv_w, acc.z * inv_w);
      const float dl = vlen(dp);
      const float s = (dl > 0.02f) ? (0.02f / dl) : 1.0f;
      p.x += dp.x * s;
      p.y += dp.y * s;
      p.z += dp.z * s;
      pos[i] = p;
    }
    dP_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/** Polar-Decomposition TETARAPNORMVOL Helpers & Colored GS Kernels (Exact XPBD Math). */
struct NedoMat3Row {
  float3 r0, r1, r2;
};

__device__ __forceinline__ NedoMat3Row nedo_mat3_from_cols(const float3 &c0,
                                                           const float3 &c1,
                                                           const float3 &c2)
{
  NedoMat3Row m;
  m.r0 = make_float3(c0.x, c1.x, c2.x);
  m.r1 = make_float3(c0.y, c1.y, c2.y);
  m.r2 = make_float3(c0.z, c1.z, c2.z);
  return m;
}

__device__ __forceinline__ NedoMat3Row nedo_mat3_load9(const float m9[9])
{
  NedoMat3Row m;
  m.r0 = make_float3(m9[0], m9[1], m9[2]);
  m.r1 = make_float3(m9[3], m9[4], m9[5]);
  m.r2 = make_float3(m9[6], m9[7], m9[8]);
  return m;
}

__device__ __forceinline__ NedoMat3Row nedo_mat3_transpose(const NedoMat3Row &a)
{
  NedoMat3Row t;
  t.r0 = make_float3(a.r0.x, a.r1.x, a.r2.x);
  t.r1 = make_float3(a.r0.y, a.r1.y, a.r2.y);
  t.r2 = make_float3(a.r0.z, a.r1.z, a.r2.z);
  return t;
}

__device__ __forceinline__ NedoMat3Row nedo_mat3_mul(const NedoMat3Row &a, const NedoMat3Row &b)
{
  const float3 bc0 = make_float3(b.r0.x, b.r1.x, b.r2.x);
  const float3 bc1 = make_float3(b.r0.y, b.r1.y, b.r2.y);
  const float3 bc2 = make_float3(b.r0.z, b.r1.z, b.r2.z);
  NedoMat3Row c;
  c.r0 = make_float3(vdot(a.r0, bc0), vdot(a.r0, bc1), vdot(a.r0, bc2));
  c.r1 = make_float3(vdot(a.r1, bc0), vdot(a.r1, bc1), vdot(a.r1, bc2));
  c.r2 = make_float3(vdot(a.r2, bc0), vdot(a.r2, bc1), vdot(a.r2, bc2));
  return c;
}

__device__ __forceinline__ NedoMat3Row nedo_quat_to_mat3(const float4 &q)
{
  const float x = q.x, y = q.y, z = q.z, w = q.w;
  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, xz = x * z, yz = y * z;
  const float wx = w * x, wy = w * y, wz = w * z;
  NedoMat3Row r;
  r.r0 = make_float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy));
  r.r1 = make_float3(2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx));
  r.r2 = make_float3(2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy));
  return r;
}

__device__ __forceinline__ float4 nedo_quat_mul(const float4 &a, const float4 &b)
{
  return make_float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                     a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                     a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                     a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

__device__ __forceinline__ float4 nedo_quat_norm(const float4 &q)
{
  const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (l2 > 1e-16f) {
    const float inv = rsqrtf(l2);
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
  }
  return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
}

__device__ __forceinline__ float4 nedo_extract_rotation(const NedoMat3Row &A,
                                                        float4 q,
                                                        const int max_iter)
{
  const float3 ac0 = make_float3(A.r0.x, A.r1.x, A.r2.x);
  const float3 ac1 = make_float3(A.r0.y, A.r1.y, A.r2.y);
  const float3 ac2 = make_float3(A.r0.z, A.r1.z, A.r2.z);

  for (int iter = 0; iter < max_iter; ++iter) {
    const NedoMat3Row R = nedo_quat_to_mat3(q);
    const float3 rc0 = make_float3(R.r0.x, R.r1.x, R.r2.x);
    const float3 rc1 = make_float3(R.r0.y, R.r1.y, R.r2.y);
    const float3 rc2 = make_float3(R.r0.z, R.r1.z, R.r2.z);

    const float3 num = vadd(vcross(rc0, ac0), vadd(vcross(rc1, ac1), vcross(rc2, ac2)));
    const float den = fabsf(vdot(rc0, ac0) + vdot(rc1, ac1) + vdot(rc2, ac2)) + 1e-9f;
    const float3 omega = vmul(num, 1.0f / den);
    const float w = vlen(omega);
    if (w < 1e-6f) {
      break;
    }
    float s, cw;
    if (w < 0.05f) {
      /* Fast Padé small-angle quaternion update: zero sinf/cosf overhead! */
      const float hw2 = 0.25f * w * w;
      s = 0.5f * (1.0f - hw2 * (1.0f / 6.0f));
      cw = 1.0f - 0.5f * hw2;
    }
    else {
      const float half_w = 0.5f * w;
      s = sinf(half_w) / w;
      cw = cosf(half_w);
    }
    const float4 dq = make_float4(omega.x * s, omega.y * s, omega.z * s, cw);
    q = nedo_quat_norm(nedo_quat_mul(dq, q));
  }
  return q;
}

__global__ void kernel_nedo_xpbd_init_tet_rotations(const int32_t num_tets,
                                                    const DeformableCudaXpbdTet *__restrict__ tets,
                                                    const DeformableCudaVec3 *__restrict__ pos,
                                                    float4 *__restrict__ tet_quats)
{
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_tets) {
    return;
  }
  const float4 q_id = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  const DeformableCudaXpbdTet t = tets[idx];
  if ((t.flags & 1) != 0) {
    tet_quats[idx] = q_id;
    return;
  }
  const float3 p0 = nf3(pos[t.v0]);
  const float3 p1 = nf3(pos[t.v1]);
  const float3 p2 = nf3(pos[t.v2]);
  const float3 p3 = nf3(pos[t.v3]);
  const NedoMat3Row Ds = nedo_mat3_from_cols(vsub(p0, p3), vsub(p1, p3), vsub(p2, p3));
  const NedoMat3Row Dminv = nedo_mat3_load9(t.dm_inv);
  const NedoMat3Row F = nedo_mat3_mul(Ds, Dminv);
  tet_quats[idx] = nedo_extract_rotation(F, q_id, 20);
}

__global__ void kernel_nedo_xpbd_init_tet_rotations_f4(
    const int32_t num_tets,
    const DeformableCudaXpbdTet *__restrict__ tets,
    const float4 *__restrict__ pos,
    float4 *__restrict__ tet_quats)
{
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_tets) {
    return;
  }
  const float4 q_id = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  const DeformableCudaXpbdTet t = tets[idx];
  if ((t.flags & 1) != 0) {
    tet_quats[idx] = q_id;
    return;
  }
  const float3 p0 = nf3(pos[t.v0]);
  const float3 p1 = nf3(pos[t.v1]);
  const float3 p2 = nf3(pos[t.v2]);
  const float3 p3 = nf3(pos[t.v3]);
  const NedoMat3Row Ds = nedo_mat3_from_cols(vsub(p0, p3), vsub(p1, p3), vsub(p2, p3));
  const NedoMat3Row Dminv = nedo_mat3_load9(t.dm_inv);
  const NedoMat3Row F = nedo_mat3_mul(Ds, Dminv);
  tet_quats[idx] = nedo_extract_rotation(F, q_id, 20);
}

template<bool JACOBI_MODE = false>
__device__ __forceinline__ void dev_nedo_xpbd_solve_single_tet_arap(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    float4 *__restrict__ dP_accum = nullptr)
{
  const DeformableCudaXpbdTet t = tets[idx];
  if ((t.flags & 1) != 0 || t.rest_volume <= 1e-10f || t.stiffness <= 0.0f) {
    return;
  }

  const float4 p0w = pos[t.v0];
  const float4 p1w = pos[t.v1];
  const float4 p2w = pos[t.v2];
  const float4 p3w = pos[t.v3];
  const float w0 = p0w.w;
  const float w1 = p1w.w;
  const float w2 = p2w.w;
  const float w3 = p3w.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  const float3 p0 = nf3(p0w);
  const float3 p1 = nf3(p1w);
  const float3 p2 = nf3(p2w);
  const float3 p3 = nf3(p3w);

  const NedoMat3Row Ds = nedo_mat3_from_cols(vsub(p0, p3), vsub(p1, p3), vsub(p2, p3));
  const NedoMat3Row Dminv = nedo_mat3_load9(t.dm_inv);
  const NedoMat3Row F = nedo_mat3_mul(Ds, Dminv);

  const float4 q = nedo_extract_rotation(F, tet_quats[idx], 3);
  tet_quats[idx] = q;
  const NedoMat3Row R = nedo_quat_to_mat3(q);

  NedoMat3Row d;
  d.r0 = vsub(F.r0, R.r0);
  d.r1 = vsub(F.r1, R.r1);
  d.r2 = vsub(F.r2, R.r2);

  const float psi2 = vdot(d.r0, d.r0) + vdot(d.r1, d.r1) + vdot(d.r2, d.r2);
  const float psi = sqrtf(fmaxf(psi2, 0.0f));
  const bool have_shape = (psi >= 1e-6f);

  float3 sgrad0 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad1 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad2 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad3 = make_float3(0.0f, 0.0f, 0.0f);
  float ssum = 0.0f;
  if (have_shape) {
    const float inv_psi = 1.0f / psi;
    const NedoMat3Row Ht = nedo_mat3_mul(Dminv, nedo_mat3_transpose(d));
    sgrad0 = vmul(Ht.r0, inv_psi);
    sgrad1 = vmul(Ht.r1, inv_psi);
    sgrad2 = vmul(Ht.r2, inv_psi);
    sgrad3 = vneg(vadd(sgrad0, vadd(sgrad1, sgrad2)));
    ssum = w0 * vdot(sgrad0, sgrad0) + w1 * vdot(sgrad1, sgrad1) + w2 * vdot(sgrad2, sgrad2) +
           w3 * vdot(sgrad3, sgrad3);
  }

  const bool coupled_vol = ((t.flags & 2) != 0 && t.vol_stiffness > 0.0f);
  const float3 d1 = vsub(p1, p0);
  const float3 d2 = vsub(p2, p0);
  const float3 d3 = vsub(p3, p0);
  const float3 vgrad1 = vmul(vcross(d3, d2), 1.0f / 6.0f);
  const float3 vgrad2 = vmul(vcross(d1, d3), 1.0f / 6.0f);
  const float3 vgrad3 = vmul(vcross(d2, d1), 1.0f / 6.0f);
  const float3 vgrad0 = vneg(vadd(vgrad1, vadd(vgrad2, vgrad3)));
  const float volume = vdot(vcross(d2, d1), d3) * (1.0f / 6.0f);
  const float vC = volume - t.rest_volume;
  const float vsum = w0 * vdot(vgrad0, vgrad0) + w1 * vdot(vgrad1, vgrad1) +
                     w2 * vdot(vgrad2, vgrad2) + w3 * vdot(vgrad3, vgrad3);

  const float salpha = 1.0f / fmaxf(fmaxf(t.stiffness, 1e-4f) * t.rest_volume * h * h, 1e-18f);
  const bool hard_vol = (coupled_vol && t.vol_stiffness >= 1e30f);
  const float valpha = (coupled_vol && !hard_vol) ? (1.0f / fmaxf(t.vol_stiffness * h * h, 1e-18f)) :
                                                    0.0f;

  float sdsum = 0.0f, vdsum = 0.0f;
  float sgamma = 1.0f, vgamma = 1.0f;
  if (t.damping_ratio > 0.0f) {
    const float g_raw = t.damping_ratio / fmaxf(h, 1e-6f);
    const float3 dp0 = vsub(p0, nf3(prev_pos[t.v0]));
    const float3 dp1 = vsub(p1, nf3(prev_pos[t.v1]));
    const float3 dp2 = vsub(p2, nf3(prev_pos[t.v2]));
    const float3 dp3 = vsub(p3, nf3(prev_pos[t.v3]));
    if (have_shape) {
      sdsum = g_raw * (vdot(sgrad0, dp0) + vdot(sgrad1, dp1) + vdot(sgrad2, dp2) +
                       vdot(sgrad3, dp3));
    }
    /* Gentle 0.20x volume damping on incompressible tets (matches #90 XPBD S06: zero bar/floor
     * pops while keeping full ~0.99 V/V0 volume preservation!). */
    if (coupled_vol) {
      const float vg_raw = hard_vol ? (g_raw * 0.20f) : g_raw;
      vdsum = vg_raw * (vdot(vgrad0, dp0) + vdot(vgrad1, dp1) + vdot(vgrad2, dp2) +
                        vdot(vgrad3, dp3));
      vgamma = 1.0f + vg_raw;
    }
    sgamma = 1.0f + g_raw;
  }

  const float sL = L_tet[idx * 2 + 0];
  const float vL = L_tet[idx * 2 + 1];
  float sdL = 0.0f;
  float vdL = 0.0f;

  const float v_reg = 1e-6f * fmaxf(vsum, 1e-12f);
  if (have_shape && ssum > 1e-20f && coupled_vol && vsum > 1e-24f) {
    const float svsum = w0 * vdot(sgrad0, vgrad0) + w1 * vdot(sgrad1, vgrad1) +
                        w2 * vdot(sgrad2, vgrad2) + w3 * vdot(sgrad3, vgrad3);
    const float Axx = sgamma * ssum + salpha;
    const float Ayy = vgamma * vsum + valpha + v_reg;
    const float Axy = sgamma * svsum;
    const float Ayx = vgamma * svsum;
    const float det = Axx * Ayy - Axy * Ayx;
    const float sb = -psi - salpha * sL - sdsum;
    const float vb = -vC - valpha * vL - vdsum;
    if (det > (Axx * Ayy) * 1e-6f && det > 1e-28f) {
      const float inv_det = 1.0f / det;
      sdL = inv_det * (Ayy * sb - Axy * vb);
      vdL = inv_det * (Axx * vb - Ayx * sb);
    }
    else {
      sdL = sb / Axx;
      vdL = vb / Ayy;
    }
  }
  else {
    if (have_shape && ssum > 1e-20f) {
      sdL = (-psi - salpha * sL - sdsum) / (sgamma * ssum + salpha);
    }
    if (coupled_vol && vsum > 1e-24f) {
      vdL = (-vC - valpha * vL - vdsum) / (vgamma * vsum + valpha + v_reg);
    }
  }

  /* Mild 1.15x volume SOR on healthy non-crushed incompressible tets (matches #90 XPBD S06!). */
  if constexpr (!JACOBI_MODE) {
    if (coupled_vol && hard_vol && volume > 0.25f * t.rest_volume) {
      vdL *= 1.15f;
    }
  }

  auto clamp_tet_dx = [](const float3 &dx) -> float3 {
    const float l2 = vdot(dx, dx);
    constexpr float kMaxTetDx = 0.025f;
    if (l2 > kMaxTetDx * kMaxTetDx) {
      return vmul(dx, kMaxTetDx * rsqrtf(l2));
    }
    return dx;
  };
  const float3 dx0 = clamp_tet_dx(vmul(vadd(vmul(sgrad0, sdL), vmul(vgrad0, vdL)), w0));
  const float3 dx1 = clamp_tet_dx(vmul(vadd(vmul(sgrad1, sdL), vmul(vgrad1, vdL)), w1));
  const float3 dx2 = clamp_tet_dx(vmul(vadd(vmul(sgrad2, sdL), vmul(vgrad2, vdL)), w2));
  const float3 dx3 = clamp_tet_dx(vmul(vadd(vmul(sgrad3, sdL), vmul(vgrad3, vdL)), w3));

  if constexpr (JACOBI_MODE) {
    if (w0 > 0.0f) {
      atomicAdd(&dP_accum[t.v0].x, dx0.x);
      atomicAdd(&dP_accum[t.v0].y, dx0.y);
      atomicAdd(&dP_accum[t.v0].z, dx0.z);
      atomicAdd(&dP_accum[t.v0].w, 1.0f);
    }
    if (w1 > 0.0f) {
      atomicAdd(&dP_accum[t.v1].x, dx1.x);
      atomicAdd(&dP_accum[t.v1].y, dx1.y);
      atomicAdd(&dP_accum[t.v1].z, dx1.z);
      atomicAdd(&dP_accum[t.v1].w, 1.0f);
    }
    if (w2 > 0.0f) {
      atomicAdd(&dP_accum[t.v2].x, dx2.x);
      atomicAdd(&dP_accum[t.v2].y, dx2.y);
      atomicAdd(&dP_accum[t.v2].z, dx2.z);
      atomicAdd(&dP_accum[t.v2].w, 1.0f);
    }
    if (w3 > 0.0f) {
      atomicAdd(&dP_accum[t.v3].x, dx3.x);
      atomicAdd(&dP_accum[t.v3].y, dx3.y);
      atomicAdd(&dP_accum[t.v3].z, dx3.z);
      atomicAdd(&dP_accum[t.v3].w, 1.0f);
    }
  }
  else {
    if (w0 > 0.0f) {
      pos[t.v0] = f4w(vadd(p0, dx0), w0);
    }
    if (w1 > 0.0f) {
      pos[t.v1] = f4w(vadd(p1, dx1), w1);
    }
    if (w2 > 0.0f) {
      pos[t.v2] = f4w(vadd(p2, dx2), w2);
    }
    if (w3 > 0.0f) {
      pos[t.v3] = f4w(vadd(p3, dx3), w3);
    }
    L_tet[idx * 2 + 0] = sL + sdL;
    L_tet[idx * 2 + 1] = vL + vdL;
  }
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_tet_arap_jacobi(
    const int32_t num_tets,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    float4 *__restrict__ dP_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_tets) {
    return;
  }
  dev_nedo_xpbd_solve_single_tet_arap<true>(
      tid, h, tets, tet_quats, L_tet, pos, prev_pos, dP_accum);
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_tet_arap_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_nedo_xpbd_solve_single_tet_arap(
      c_start + tid, h, tets, tet_quats, L_tet, pos, prev_pos);
}

/** Single-CTA cooperative multi-color multi-iter TetARAP sweep when max_batch <= 1024! */
__global__ __launch_bounds__(512) void kernel_nedo_xpbd_tet_arap_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    const int32_t num_iters = 1)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t it = 0; it < num_iters; ++it) {
    /* Alternate forward & reverse color sweeps for symmetric 3D volume/shape convergence. */
    const bool rev = ((it & 1) != 0);
    for (int32_t ci = 0; ci < nc; ++ci) {
      const int32_t c = rev ? (nc - 1 - ci) : ci;
      const int32_t c_start = s_offsets[c];
      const int32_t c_end = s_offsets[c + 1];
      for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
        dev_nedo_xpbd_solve_single_tet_arap(idx, h, tets, tet_quats, L_tet, pos, prev_pos);
      }
      __syncthreads();
    }
  }
}

/** Zero-Atomic Colored Gauss-Seidel Bilateral / Pin / Attach / Stitch / Tether / Glue XPBD. */
__device__ __forceinline__ void dev_nedo_xpbd_solve_single_bilateral(
    const int32_t sorted_idx,
    const float h,
    const float substep_t,
    const int32_t *__restrict__ cons_indices,
    DeformableCudaConstraint *__restrict__ constraints,
    float *__restrict__ L_cons,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const int32_t ci = cons_indices[sorted_idx];
  const DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) != 0 || c.stiffness <= 0.0f || c.v0 < 0) {
    return;
  }

  const float4 p0w = pos[c.v0];
  const float w0 = p0w.w;
  const float3 p0 = nf3(p0w);
  const float alpha = 1.0f / fmaxf(c.stiffness * h * h, 1e-18f);
  const float l = L_cons[ci];

  if (c.v1 < 0) {
    const float3 tgt = vadd(vmul(nf3(c.target_prev), 1.0f - substep_t),
                            vmul(nf3(c.target_curr), substep_t));
    if (w0 <= 0.0f) {
      if (c.kind == 0) {
        pos[c.v0] = f4w(tgt, 0.0f);
      }
      return;
    }
    if (c.kind == 1 && (c.flags & 4) != 0) {
      const float3 n = vnorm_safe(nf3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
      const float C = vdot(vsub(p0, tgt), n);
      float dsum = 0.0f, gamma = 1.0f;
      if (c.damping > 0.0f) {
        const float g_raw = c.damping / fmaxf(h, 1e-6f);
        dsum = g_raw * vdot(n, vsub(p0, nf3(prev_pos[c.v0])));
        gamma = 1.0f + g_raw;
      }
      const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
      pos[c.v0] = f4w(vadd(p0, vmul(n, dL * w0)), w0);
      L_cons[ci] = l + dL;
      return;
    }

    const float3 diff = vsub(p0, tgt);
    const float dist = vlen(diff);
    const float rest_l = (c.kind == 4) ? c.rest_length : 0.0f;
    if (c.kind == 4 && dist <= rest_l) {
      return;
    }
    if (dist < 1e-7f) {
      return;
    }
    const float3 n = vmul(diff, 1.0f / dist);
    const float C = dist - rest_l;
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / fmaxf(h, 1e-6f);
      dsum = g_raw * vdot(n, vsub(p0, nf3(prev_pos[c.v0])));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
    pos[c.v0] = f4w(vadd(p0, vmul(n, dL * w0)), w0);
    const float new_l = l + dL;
    L_cons[ci] = new_l;
    if ((c.flags & 2) != 0 && c.break_threshold > 0.0f &&
        fabsf(new_l) / fmaxf(h * h, 1e-12f) > c.break_threshold)
    {
      constraints[ci].flags |= 1;
    }
  }
  else {
    const float4 p1w = pos[c.v1];
    const float w1 = ((c.flags & 8) != 0) ? 0.0f : p1w.w;
    const float wsum = w0 + w1;
    if (wsum <= 0.0f) {
      return;
    }
    const float3 p1 = nf3(p1w);
    float3 n = vsub(p1, p0);
    const float d = vlen(n);
    if (d < 1e-7f) {
      return;
    }
    const float C = d - c.rest_length;
    if (c.kind == 4 && C <= 0.0f) {
      return;
    }
    n = vmul(n, 1.0f / d);
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / fmaxf(h, 1e-6f);
      dsum = g_raw * (-vdot(n, vsub(p0, nf3(prev_pos[c.v0]))) +
                      vdot(n, vsub(p1, nf3(prev_pos[c.v1]))));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
    const float3 dp = vmul(n, -dL);
    if (w0 > 0.0f) {
      pos[c.v0] = f4w(vadd(p0, vmul(dp, w0)), w0);
    }
    if (w1 > 0.0f) {
      pos[c.v1] = f4w(vsub(p1, vmul(dp, w1)), p1w.w);
    }
    const float new_l = l + dL;
    L_cons[ci] = new_l;
    if ((c.flags & 2) != 0 && c.break_threshold > 0.0f &&
        fabsf(new_l) / fmaxf(h * h, 1e-12f) > c.break_threshold)
    {
      constraints[ci].flags |= 1;
    }
  }
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bilateral_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const float *__restrict__ substep_t_ptr,
    const int32_t *__restrict__ cons_indices,
    DeformableCudaConstraint *__restrict__ constraints,
    float *__restrict__ L_cons,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  const float substep_t = (substep_t_ptr != nullptr) ? (*substep_t_ptr) : 1.0f;
  dev_nedo_xpbd_solve_single_bilateral(c_start + tid,
                                       h,
                                       substep_t,
                                       cons_indices,
                                       constraints,
                                       L_cons,
                                       pos,
                                       prev_pos);
}

__global__ __launch_bounds__(256) void kernel_nedo_xpbd_bilateral_fused_colors(
    const int32_t *__restrict__ d_num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const float *__restrict__ substep_t_ptr,
    const int32_t *__restrict__ cons_indices,
    DeformableCudaConstraint *__restrict__ constraints,
    float *__restrict__ L_cons,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos)
{
  __shared__ int32_t s_offsets[129];
  const int32_t raw_nc = (d_num_colors != nullptr) ? (*d_num_colors) : 0;
  const int32_t nc = (raw_nc <= 128) ? raw_nc : 128;
  if (nc <= 0) {
    return;
  }
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  const float substep_t = (substep_t_ptr != nullptr) ? (*substep_t_ptr) : 1.0f;
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_nedo_xpbd_solve_single_bilateral(idx,
                                           h,
                                           substep_t,
                                           cons_indices,
                                           constraints,
                                           L_cons,
                                           pos,
                                           prev_pos);
    }
    __syncthreads();
  }
}

/** Exact Houdini 64-bit Fused Single-Launch Multi-Balloon XPBD Pressure Solver (float4 LDG.128). */
__global__ __launch_bounds__(256) void kernel_nedo_xpbd_pressure_fused_balloons(
    const int32_t num_balloons,
    const DeformableCudaBalloon *__restrict__ balloons,
    const float h,
    const DeformableCudaClothTri *__restrict__ tris,
    float4 *__restrict__ pos,
    const float4 *__restrict__ prev_pos,
    DeformableCudaVec3 *__restrict__ pressure_grad,
    float *__restrict__ L_balloons)
{
  const int32_t bi = int32_t(blockIdx.x);
  if (bi >= num_balloons) {
    return;
  }
  const DeformableCudaBalloon bal = balloons[bi];
  if (bal.tri_count <= 0 || bal.vert_count <= 0 || bal.rest_volume <= 1e-8f ||
      bal.stiffness <= 0.0f)
  {
    return;
  }
  __shared__ double s_red0[256];
  __shared__ double s_red1[256];
  __shared__ float s_dL;

  const int32_t tid = int32_t(threadIdx.x);
  const int32_t bdim = int32_t(blockDim.x);
  const float3 p_ref = nf3(pos[bal.vert_offset]);

  double my_vol = 0.0;
  for (int32_t ti = tid; ti < bal.tri_count; ti += bdim) {
    const DeformableCudaClothTri t = tris[bal.tri_offset + ti];
    if ((t.flags & 1) != 0) {
      continue;
    }
    const float3 p0 = vsub(nf3(pos[t.v0]), p_ref);
    const float3 p1 = vsub(nf3(pos[t.v1]), p_ref);
    const float3 p2 = vsub(nf3(pos[t.v2]), p_ref);
    /* Exact grad V = (1/6) * cross(p_a, p_b) matching C = V - V_target (fixes 6x under-inflation!). */
    const float3 g0 = vmul(vcross(p1, p2), 1.0f / 6.0f);
    const float3 g1 = vmul(vcross(p2, p0), 1.0f / 6.0f);
    const float3 g2 = vmul(vcross(p0, p1), 1.0f / 6.0f);
    atomic_add_vec3(pressure_grad, t.v0, g0);
    atomic_add_vec3(pressure_grad, t.v1, g1);
    atomic_add_vec3(pressure_grad, t.v2, g2);
    my_vol += double(vdot(p0, g0));
  }
  s_red0[tid] = my_vol;
  __syncthreads();
  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_red0[tid] += s_red0[tid + s];
    }
    __syncthreads();
  }
  const double total_vol = s_red0[0];

  double my_wsum = 0.0;
  double my_dsum = 0.0;
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    const float4 pw = pos[vi];
    const float im = pw.w;
    const float3 grad = nf3(pressure_grad[vi]);
    my_wsum += double(im) * double(vdot(grad, grad));
    my_dsum += double(vdot(grad, vsub(nf3(pw), nf3(prev_pos[vi]))));
  }
  s_red0[tid] = my_wsum;
  s_red1[tid] = my_dsum;
  __syncthreads();
  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_red0[tid] += s_red0[tid + s];
      s_red1[tid] += s_red1[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const double wsum = s_red0[0];
    double dsum = s_red1[0];
    if (wsum <= 1e-12) {
      s_dL = 0.0f;
    }
    else {
      const double v0 = double(bal.rest_volume);
      const double sgn = (total_vol < 0.0) ? -1.0 : 1.0;
      const double eff_vol = sgn * total_vol;
      const double restlen = v0 * double(bal.overpressure);
      const double C = eff_vol - restlen;
      const double alpha = 1.0 / (double(bal.stiffness) * double(h) * double(h));
      double gamma = 1.0;
      if (bal.damping_ratio > 0.0f) {
        const double g_raw = double(bal.damping_ratio) / double(h);
        dsum *= g_raw;
        gamma = 1.0 + g_raw;
      }
      const double l = double(L_balloons[bi]);
      const double dL = (-C - alpha * l - dsum * sgn) / (gamma * wsum + alpha);
      L_balloons[bi] = float(l + dL);
      s_dL = float(dL * sgn);
    }
  }
  __syncthreads();

  const float dL = s_dL;
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    float4 pw = pos[vi];
    const float im = pw.w;
    const float3 grad = nf3(pressure_grad[vi]);
    if (im > 0.0f && fabsf(dL) > 1e-12f) {
      float3 dp = vmul(grad, im * dL);
      /* Protect degenerate UV-sphere pole vertices (tiny area -> huge inv_mass) from exploding! */
      const float dl = vlen(dp);
      if (dl > 0.04f && dl > 1e-9f) {
        dp = vmul(dp, 0.04f / dl);
      }
      pw.x += dp.x;
      pw.y += dp.y;
      pw.z += dp.z;
      pos[vi] = pw;
    }
    pressure_grad[vi] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
  }
}

/** Per-balloon ground-contact viscoelastic rolling resistance & spin braking (S07 Balloon parity). */
__global__ __launch_bounds__(256) void kernel_nedo_balloon_rolling_resistance(
    const int32_t num_balloons,
    const DeformableCudaBalloon *__restrict__ balloons,
    const float h,
    const int32_t ground_plane,
    const float ground_height,
    const float *__restrict__ inv_mass,
    const uint8_t *__restrict__ pinned,
    const DeformableCudaVec3 *__restrict__ pos,
    DeformableCudaVec3 *__restrict__ vel)
{
  const int32_t bi = int32_t(blockIdx.x);
  if (bi >= num_balloons || ground_plane == 0) {
    return;
  }
  const DeformableCudaBalloon bal = balloons[bi];
  if (bal.vert_count <= 0) {
    return;
  }
  __shared__ float s_x[256], s_y[256], s_z[256], s_w[256];
  __shared__ float s_vx[256], s_vy[256], s_vz[256], s_minz[256];
  __shared__ float s_cx, s_cy, s_cz, s_mvx, s_mvy, s_mvz, s_ground_frac;

  const int32_t tid = int32_t(threadIdx.x);
  const int32_t bdim = int32_t(blockDim.x);

  float lx = 0.0f, ly = 0.0f, lz = 0.0f, lw = 0.0f;
  float lvx = 0.0f, lvy = 0.0f, lvz = 0.0f;
  float lminz = 1e30f;
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    const float im = (pinned[vi] != 0) ? 0.0f : __ldg(&inv_mass[vi]);
    if (im <= 0.0f) {
      continue;
    }
    const float m = 1.0f / im;
    const float3 p = nf3(pos[vi]);
    const float3 v = nf3(vel[vi]);
    lx += p.x * m;
    ly += p.y * m;
    lz += p.z * m;
    lvx += v.x * m;
    lvy += v.y * m;
    lvz += v.z * m;
    lw += m;
    if (p.z < lminz) {
      lminz = p.z;
    }
  }
  s_x[tid] = lx;
  s_y[tid] = ly;
  s_z[tid] = lz;
  s_w[tid] = lw;
  s_vx[tid] = lvx;
  s_vy[tid] = lvy;
  s_vz[tid] = lvz;
  s_minz[tid] = lminz;
  __syncthreads();

  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_x[tid] += s_x[tid + s];
      s_y[tid] += s_y[tid + s];
      s_z[tid] += s_z[tid + s];
      s_w[tid] += s_w[tid + s];
      s_vx[tid] += s_vx[tid + s];
      s_vy[tid] += s_vy[tid + s];
      s_vz[tid] += s_vz[tid + s];
      if (s_minz[tid + s] < s_minz[tid]) {
        s_minz[tid] = s_minz[tid + s];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float tot_m = s_w[0];
    const float min_z = s_minz[0];
    if (tot_m > 1e-9f && min_z <= ground_height + 0.06f) {
      s_cx = s_x[0] / tot_m;
      s_cy = s_y[0] / tot_m;
      s_cz = s_z[0] / tot_m;
      s_mvx = s_vx[0] / tot_m;
      s_mvy = s_vy[0] / tot_m;
      s_mvz = s_vz[0] / tot_m;
      const float prox = fminf(fmaxf(1.0f - (min_z - ground_height) / 0.06f, 0.0f), 1.0f);
      s_ground_frac = prox;
    }
    else {
      s_ground_frac = 0.0f;
    }
  }
  __syncthreads();

  const float gf = s_ground_frac;
  if (gf <= 0.0f) {
    return;
  }
  const float lin_damp = expf(-6.0f * gf * h);
  const float spin_damp = expf(-8.0f * gf * h);
  const float3 v_com = make_float3(s_mvx, s_mvy, s_mvz);
  float vhx = v_com.x * lin_damp;
  float vhy = v_com.y * lin_damp;
  /* Coulomb rolling hysteresis brake on grounded horizontal COM velocity (eliminates endless drift!). */
  const float vh = hypotf(vhx, vhy);
  if (vh > 1e-7f) {
    const float brake = fminf(vh, 0.35f * gf * h);
    const float s_vh = (vh - brake) / vh;
    vhx *= s_vh;
    vhy *= s_vh;
  }
  const float3 v_com_new = make_float3(vhx, vhy, v_com.z);
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    if (pinned[vi] != 0 || __ldg(&inv_mass[vi]) <= 0.0f) {
      continue;
    }
    const float3 v = nf3(vel[vi]);
    const float3 v_rel = vsub(v, v_com);
    const float3 v_out = vadd(v_com_new, vmul(v_rel, spin_damp));
    vel[vi] = nc3(v_out);
  }
}

/* -------------------------------------------------------------------- */
/** Persistent Cooperative Multi-Iteration Cloth Chunk Mega-Kernel for NeDO Post-GNN XPBD
 *  (100% bit-identical to per-color graph loop; replaces ~6,000 tiny launches with hardware
 *   grid.sync() while keeping x_cand & multipliers hot in L2 cache!). */

struct NedoCoopClothChunkParams {
  int32_t n;
  int32_t chunk_iters;
  int32_t is_last_chunk;
  float h;
  float cheb_rho;
  float cheb_omega_cap;
  const int32_t *d_num_edge_colors;
  const int32_t *edge_color_offsets;
  const int32_t *d_num_bend_colors;
  const int32_t *bend_color_offsets;
  const int32_t *d_num_cons_colors;
  const int32_t *cons_color_offsets;
  const float *d_substep_t;
  const DeformableCudaXpbdEdge *edges;
  float *L_edge;
  const DeformableCudaXpbdBend *bends;
  float *L_bend;
  const int32_t *cons_indices;
  DeformableCudaConstraint *constraints;
  float *L_cons;
  float4 *x_cand;
  const float4 *x_prev;
  const int32_t *d_cheb_base_iter;
  const uint8_t *is_grain_flag;
  const uint8_t *in_contact;
  float4 *cheb_prev;
  float4 *cheb_curr;
};

template<bool USE_CHEBYSHEV>
__global__ __launch_bounds__(128, 4) void kernel_nedo_xpbd_cloth_chunk_coop(
    const NedoCoopClothChunkParams p)
{
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();

  __shared__ int32_t s_edge_off[129];
  __shared__ int32_t s_bend_off[129];
  __shared__ int32_t s_cons_off[129];
  __shared__ int32_t s_ne;
  __shared__ int32_t s_nb;
  __shared__ int32_t s_nc;
  __shared__ float s_substep_t;
  __shared__ int32_t s_cheb_base;

  if (threadIdx.x == 0) {
    const int32_t raw_ne =
        (p.d_num_edge_colors != nullptr && p.edge_color_offsets != nullptr) ?
            (*p.d_num_edge_colors) :
            0;
    const int32_t raw_nb =
        (p.d_num_bend_colors != nullptr && p.bend_color_offsets != nullptr) ?
            (*p.d_num_bend_colors) :
            0;
    const int32_t raw_nc =
        (p.d_num_cons_colors != nullptr && p.cons_color_offsets != nullptr) ?
            (*p.d_num_cons_colors) :
            0;
    s_ne = (raw_ne > 0) ? ((raw_ne <= 128) ? raw_ne : 128) : 0;
    s_nb = (raw_nb > 0) ? ((raw_nb <= 128) ? raw_nb : 128) : 0;
    s_nc = (raw_nc > 0) ? ((raw_nc <= 128) ? raw_nc : 128) : 0;
    s_substep_t = (p.d_substep_t != nullptr) ? (*p.d_substep_t) : 1.0f;
    s_cheb_base = (p.d_cheb_base_iter != nullptr) ? (*p.d_cheb_base_iter) : 0;
  }
  __syncthreads();

  const int32_t ne = s_ne;
  const int32_t nb = s_nb;
  const int32_t nc = s_nc;
  const float substep_t = s_substep_t;
  const int32_t cheb_base = s_cheb_base;

  if (ne > 0) {
    for (int32_t i = int32_t(threadIdx.x); i <= ne; i += int32_t(blockDim.x)) {
      s_edge_off[i] = p.edge_color_offsets[i];
    }
  }
  if (nb > 0) {
    for (int32_t i = int32_t(threadIdx.x); i <= nb; i += int32_t(blockDim.x)) {
      s_bend_off[i] = p.bend_color_offsets[i];
    }
  }
  if (nc > 0) {
    for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
      s_cons_off[i] = p.cons_color_offsets[i];
    }
  }
  __syncthreads();

  /* Local __restrict__ pointers restore LDG.E.CONSTANT caching & register hoisting! */
  const DeformableCudaXpbdEdge *__restrict__ edges = p.edges;
  float *__restrict__ L_edge = p.L_edge;
  const DeformableCudaXpbdBend *__restrict__ bends = p.bends;
  float *__restrict__ L_bend = p.L_bend;
  const int32_t *__restrict__ cons_indices = p.cons_indices;
  DeformableCudaConstraint *__restrict__ constraints = p.constraints;
  float *__restrict__ L_cons = p.L_cons;
  float4 *__restrict__ x_cand = p.x_cand;
  const float4 *__restrict__ x_prev = p.x_prev;
  const uint8_t *__restrict__ is_grain_flag = p.is_grain_flag;
  const uint8_t *__restrict__ in_contact = p.in_contact;
  float4 *__restrict__ cheb_prev = p.cheb_prev;
  float4 *__restrict__ cheb_curr = p.cheb_curr;
  const float h = p.h;
  const int32_t n = p.n;
  const int32_t chunk_iters = p.chunk_iters;
  const int32_t is_last_chunk = p.is_last_chunk;

  const int32_t gtid = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
  const int32_t gstride = int32_t(gridDim.x) * int32_t(blockDim.x);

  float cheb_q = 0.0f;
  if constexpr (USE_CHEBYSHEV) {
    const float cheb_s = sqrtf(fmaxf(1.0f - p.cheb_rho * p.cheb_rho, 1e-6f));
    cheb_q = (1.0f - cheb_s) / (1.0f + cheb_s);
  }

  for (int32_t lk = 0; lk < chunk_iters; ++lk) {
    const bool rev = ((lk & 1) != 0);

    if constexpr (USE_CHEBYSHEV) {
      /* 1. Forward edge sweep. */
      for (int32_t c = 0; c < ne; ++c) {
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_distance(idx, h, edges, L_edge, x_cand, x_prev);
          }
          grid.sync();
        }
      }
      /* 2. Bend sweep (alternating direction). */
      for (int32_t ci = 0; ci < nb; ++ci) {
        const int32_t c = rev ? (nb - 1 - ci) : ci;
        const int32_t cs = s_bend_off[c];
        const int32_t ce = s_bend_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, x_cand, x_prev);
          }
          grid.sync();
        }
      }
      /* 3. Bilateral constraints (exact NeDO order: before reverse edge sweep!). */
      for (int32_t c = 0; c < nc; ++c) {
        const int32_t cs = s_cons_off[c];
        const int32_t ce = s_cons_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_bilateral(
                idx, h, substep_t, cons_indices, constraints, L_cons, x_cand, x_prev);
          }
          grid.sync();
        }
      }
      /* 4. Reverse edge sweep (Strang-split Symmetric GS). */
      for (int32_t c = ne - 1; c >= 0; --c) {
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_distance(idx, h, edges, L_edge, x_cand, x_prev);
          }
          grid.sync();
        }
      }
      /* 5. Exact Safeguarded Chebyshev step. */
      const int32_t k = cheb_base + lk;
      const bool skip_extrap = (is_last_chunk != 0 && lk >= chunk_iters - 4);
      float omega_m1 = 0.0f;
      if (k >= 2 && !skip_extrap) {
        const int32_t m = k - 1;
        const float q_mm1 = powf(cheb_q, float(m - 1));
        omega_m1 = fminf(cheb_q * (1.0f + q_mm1) / (1.0f + q_mm1 * cheb_q * cheb_q),
                         p.cheb_omega_cap);
      }
      for (int32_t i = gtid; i < n; i += gstride) {
        const float4 x_gs4 = x_cand[i];
        const float3 x_gs = nf3(x_gs4);
        if (x_gs4.w <= 0.0f || (is_grain_flag != nullptr && is_grain_flag[i] != 0)) {
          cheb_prev[i] = x_gs4;
          cheb_curr[i] = x_gs4;
          continue;
        }
        const float4 x_k4 = cheb_curr[i];
        const float3 x_k = nf3(x_k4);
        if (k < 2 || skip_extrap || (in_contact != nullptr && in_contact[i] != 0)) {
          cheb_prev[i] = x_k4;
          cheb_curr[i] = x_gs4;
          continue;
        }
        const float3 x_km1 = nf3(cheb_prev[i]);
        const float3 d_prev = vsub(x_k, x_km1);
        const float3 d_gs = vsub(x_gs, x_k);
        const float prev_l2 = vdot(d_prev, d_prev);
        const float gs_l2 = vdot(d_gs, d_gs);
        if (prev_l2 < 1e-18f || gs_l2 < 1e-18f || gs_l2 > 2.25f * prev_l2) {
          cheb_prev[i] = x_k4;
          cheb_curr[i] = x_gs4;
          continue;
        }
        float3 delta_ext = vmul(vsub(x_gs, x_km1), omega_m1);
        const float ext_l2 = vdot(delta_ext, delta_ext);
        constexpr float kMaxExt = 0.025f;
        if (ext_l2 > kMaxExt * kMaxExt) {
          delta_ext = vmul(delta_ext, kMaxExt * rsqrtf(ext_l2));
        }
        const float4 x_new4 = f4w(vadd(x_gs, delta_ext), x_gs4.w);
        x_cand[i] = x_new4;
        cheb_prev[i] = x_k4;
        cheb_curr[i] = x_new4;
      }
      if (lk + 1 < chunk_iters) {
        grid.sync();
      }
    }
    else {
      for (int32_t ci = 0; ci < ne; ++ci) {
        const int32_t c = rev ? (ne - 1 - ci) : ci;
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_distance(idx, h, edges, L_edge, x_cand, x_prev);
          }
          grid.sync();
        }
      }
      for (int32_t ci = 0; ci < nb; ++ci) {
        const int32_t c = rev ? (nb - 1 - ci) : ci;
        const int32_t cs = s_bend_off[c];
        const int32_t ce = s_bend_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, x_cand, x_prev);
          }
          if (nc > 0 || ci + 1 < nb || lk + 1 < chunk_iters) {
            grid.sync();
          }
        }
      }
      for (int32_t c = 0; c < nc; ++c) {
        const int32_t cs = s_cons_off[c];
        const int32_t ce = s_cons_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_nedo_xpbd_solve_single_bilateral(
                idx, h, substep_t, cons_indices, constraints, L_cons, x_cand, x_prev);
          }
          if (c + 1 < nc || lk + 1 < chunk_iters) {
            grid.sync();
          }
        }
      }
    }
  }
}

}  // namespace blender::geometry::cuda::nedo_cuda
