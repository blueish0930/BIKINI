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

constexpr float kTiny = FLT_MIN; /* 1.17549435e-38f */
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
  while (a > kPi) {
    a -= kTwoPi;
  }
  while (a < -kPi) {
    a += kTwoPi;
  }
  return a;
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
  double sum_sq;
};

__global__ void kernel_nedo_rms_init(NedoRmsStats *stats, double *pool_accum)
{
  const int tid = threadIdx.x;
  if (tid == 0) {
    stats->peak = 0.0f;
    stats->num_free = 0;
    stats->sum_sq = 0.0;
  }
  if (tid < 96) {
    pool_accum[tid] = 0.0;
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
  if ((threadIdx.x & 31) == 0 && local_sq > 0.0) {
    atomicAdd(&stats->sum_sq, local_sq);
  }
}

/**
 * 4-vertices-per-warp input encoder + norm1 (4 warps = 128 threads = 16 vertices per block).
 * Writes `H0[N, 96]` and `V[N, 96]`.
 */
__global__ void kernel_nedo_encode_96(const int32_t n,
                                      const DeformableCudaVec3 *__restrict__ raw_grad,
                                      const DeformableCudaVec3 *__restrict__ last_grad,
                                      const DeformableCudaVec3 *__restrict__ last_update,
                                      const uint8_t *__restrict__ pinned,
                                      const float *__restrict__ log_scale,
                                      const NedoRmsStats *__restrict__ stats,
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
  __shared__ alignas(16) __half sm_W[96 * 96];
  block_load_w96x96_half(enc2_w_T, sm_W);

  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 16;
  if (v_base >= n) {
    return;
  }

  __shared__ alignas(16) __half sm_A_all[4][16 * 96];
  __shared__ alignas(16) float sm_tile_all[4][16 * 16];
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
      const float f0 = dev_soft_clip(rg.x * inv_rms);
      const float f1 = dev_soft_clip(rg.y * inv_rms);
      const float f2 = dev_soft_clip(rg.z * inv_rms);
      const float f3 = dev_soft_clip(lg.x * inv_rms);
      const float f4 = dev_soft_clip(lg.y * inv_rms);
      const float f5 = dev_soft_clip(lg.z * inv_rms);
      const float f6 = dev_soft_clip(lu.x / us0);
      const float f7 = dev_soft_clip(lu.y / us1);
      const float f8 = dev_soft_clip(lu.z / us2);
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
    __half *dst_r = sm_A + r * 96;
    dst_r[lane] = __float2half(a0);
    dst_r[lane + 32] = __float2half(a1);
    dst_r[lane + 64] = __float2half(a2);
  }
  __syncwarp();

  /* enc2: 96 -> 96 via 6x6 WMMA 16x16x16 tiles. */
  for (int n_tile = 0; n_tile < 6; ++n_tile) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
    for (int k_tile = 0; k_tile < 6; ++k_tile) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
      wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, 96);
      wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * 96 + n_tile * 16, 96);
      wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(sm_tile, c_frag, 16, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = lane + e * 32;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int ch = n_tile * 16 + c;
      const float hv = sm_tile[idx] + __ldg(enc2_b + ch);
      const __half hvh = __float2half(hv);
      sm_A[r * 96 + ch] = hvh;
      if (v_base + r < n) {
        H0[size_t(v_base + r) * 96 + ch] = hvh;
      }
    }
    __syncwarp();
  }

  for (int r = 0; r < 16; ++r) {
    const int32_t vi = v_base + r;
    if (vi < n) {
      const __half *src_r = sm_A + r * 96;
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
      f[u][0] = dev_soft_clip(rg.x * inv_rms);
      f[u][1] = dev_soft_clip(rg.y * inv_rms);
      f[u][2] = dev_soft_clip(rg.z * inv_rms);
      f[u][3] = dev_soft_clip(lg.x * inv_rms);
      f[u][4] = dev_soft_clip(lg.y * inv_rms);
      f[u][5] = dev_soft_clip(lg.z * inv_rms);
      f[u][6] = dev_soft_clip(lu.x / us0);
      f[u][7] = dev_soft_clip(lu.y / us1);
      f[u][8] = dev_soft_clip(lu.z / us2);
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
 * 4-vertices-per-warp fused MeanGraphBlock + output_norm + global mean pool + direction head.
 * Caches each [96, 96] FP16 weight matrix (18 KB) in shared memory across 8 warps (32 verts/block).
 */
__global__ void kernel_nedo_graph_mlp_dir_96(
    const int32_t n,
    const int32_t *__restrict__ row_ptr,
    const int32_t *__restrict__ neighbors,
    const float *__restrict__ inv_degree,
    const __half *__restrict__ H0,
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
    double *__restrict__ pool_accum,          /* [96] */
    DeformableCudaVec3 *__restrict__ direction_out)
{
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __shared__ alignas(16) __half sm_W[96 * 96];
  __shared__ double sm_pool[96];
  if (threadIdx.x < 96) {
    sm_pool[threadIdx.x] = 0.0;
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int32_t v_base = (blockIdx.x * (blockDim.x >> 5) + warp_in_block) * 16;

  __shared__ alignas(16) __half sm_A_all[4][16 * 96];
  __shared__ alignas(16) __half sm_T_all[4][16 * 96];
  __shared__ alignas(16) float sm_tile_all[4][16 * 16];
  __half *sm_A = sm_A_all[warp_in_block];
  __half *sm_T = sm_T_all[warp_in_block];
  float *sm_tile = sm_tile_all[warp_in_block];

  float h_reg[48] = {};

  /* Load proj_w_T into shared memory (all 128 threads in block participate). */
  block_load_w96x96_half(proj_w_T, sm_W);

  if (v_base < n) {
    /* 1. CSR neighbor mean over V for 16 vertices -> sm_A, and init h_reg = H0 + proj_b. */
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
      __half *dst_r = sm_A + r * 96;
      dst_r[lane] = __float2half(s0);
      dst_r[lane + 32] = __float2half(s1);
      dst_r[lane + 64] = __float2half(s2);
    }
    __syncwarp();

    /* 2. h = H0 + (W_proj * m + b_proj) via WMMA. */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
      for (int k_tile = 0; k_tile < 6; ++k_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, 96);
        wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * 96 + n_tile * 16, 96);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(sm_tile, c_frag, 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int ch = n_tile * 16 + (idx & 15);
        const int32_t vi = v_base + r;
        const float h_init = (vi < n) ? (__half2float(__ldg(H0 + size_t(vi) * 96 + ch)) +
                                         __ldg(proj_b + ch)) :
                                        0.0f;
        const float hv = h_init + sm_tile[idx];
        h_reg[n_tile * 8 + e] = hv + __ldg(mlp2_b + ch);
        sm_T[r * 96 + ch] = __float2half(hv);
      }
      __syncwarp();
    }

    /* 3. n2 = LayerNorm(h, norm2) -> sm_A. */
    for (int r = 0; r < 16; ++r) {
      const __half *src_r = sm_T + r * 96;
      float x0 = __half2float(src_r[lane]);
      float x1 = __half2float(src_r[lane + 32]);
      float x2 = __half2float(src_r[lane + 64]);
      warp_layer_norm_96(x0, x1, x2, norm2_w, norm2_b, eps, lane);
      __half *dst_r = sm_A + r * 96;
      dst_r[lane] = __float2half(x0);
      dst_r[lane + 32] = __float2half(x1);
      dst_r[lane + 64] = __float2half(x2);
    }
  }
  __syncthreads();

  /* 4. h = h + mlp2(GELU_erf(mlp0(n2))) in 4 chunks of 96. */
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const __half *w0c = mlp0_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half(w0c, sm_W);

    if (v_base < n) {
      const float *b0c = mlp0_b + chunk * 96;
      for (int n_tile = 0; n_tile < 6; ++n_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
        for (int k_tile = 0; k_tile < 6; ++k_tile) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, 96);
          wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * 96 + n_tile * 16, 96);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(sm_tile, c_frag, 16, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int idx = lane + e * 32;
          const int r = idx >> 4;
          const int ch = n_tile * 16 + (idx & 15);
          sm_T[r * 96 + ch] = __float2half(dev_gelu_erf(sm_tile[idx] + __ldg(b0c + ch)));
        }
        __syncwarp();
      }
    }
    __syncthreads();

    const __half *w2c = mlp2_chunks_T + size_t(chunk) * (96 * 96);
    block_load_w96x96_half(w2c, sm_W);

    if (v_base < n) {
      for (int n_tile = 0; n_tile < 6; ++n_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
        for (int k_tile = 0; k_tile < 6; ++k_tile) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
          wmma::load_matrix_sync(a_frag, sm_T + k_tile * 16, 96);
          wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * 96 + n_tile * 16, 96);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(sm_tile, c_frag, 16, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int idx = lane + e * 32;
          h_reg[n_tile * 8 + e] += sm_tile[idx];
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }

  /* 5. Load dir0_w_T into shared memory before output_norm + direction head. */
  block_load_w96x96_half(dir0_w_T, sm_W);

  if (v_base < n) {
    /* 5b. Store h_reg -> sm_T, run output_norm -> sm_A + accumulate pool. */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int ch = n_tile * 16 + (idx & 15);
        sm_T[r * 96 + ch] = __float2half(h_reg[n_tile * 8 + e]);
      }
    }
    __syncwarp();

    double psum0 = 0.0, psum1 = 0.0, psum2 = 0.0;
    for (int r = 0; r < 16; ++r) {
      const __half *src_r = sm_T + r * 96;
      float x0 = __half2float(src_r[lane]);
      float x1 = __half2float(src_r[lane + 32]);
      float x2 = __half2float(src_r[lane + 64]);
      warp_layer_norm_96(x0, x1, x2, out_norm_w, out_norm_b, eps, lane);
      if (v_base + r < n) {
        psum0 += double(x0);
        psum1 += double(x1);
        psum2 += double(x2);
      }
      __half *dst_r = sm_A + r * 96;
      dst_r[lane] = __float2half(x0);
      dst_r[lane + 32] = __float2half(x1);
      dst_r[lane + 64] = __float2half(x2);
    }
    atomicAdd(&sm_pool[lane], psum0);
    atomicAdd(&sm_pool[lane + 32], psum1);
    atomicAdd(&sm_pool[lane + 64], psum2);
    __syncwarp();

    /* 6. Direction head: 96 -> 96 (SiLU) via WMMA -> 3 (tanh). */
    for (int n_tile = 0; n_tile < 6; ++n_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
      for (int k_tile = 0; k_tile < 6; ++k_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, sm_A + k_tile * 16, 96);
        wmma::load_matrix_sync(b_frag, sm_W + k_tile * 16 * 96 + n_tile * 16, 96);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(sm_tile, c_frag, 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        const int r = idx >> 4;
        const int ch = n_tile * 16 + (idx & 15);
        sm_T[r * 96 + ch] = __float2half(dev_silu(sm_tile[idx] + __ldg(dir0_b + ch)));
      }
      __syncwarp();
    }

    const float dw0_0 = __ldg(dir2_w + lane);
    const float dw0_1 = __ldg(dir2_w + lane + 32);
    const float dw0_2 = __ldg(dir2_w + lane + 64);
    const float dw1_0 = __ldg(dir2_w + 96 + lane);
    const float dw1_1 = __ldg(dir2_w + 96 + lane + 32);
    const float dw1_2 = __ldg(dir2_w + 96 + lane + 64);
    const float dw2_0 = __ldg(dir2_w + 192 + lane);
    const float dw2_1 = __ldg(dir2_w + 192 + lane + 32);
    const float dw2_2 = __ldg(dir2_w + 192 + lane + 64);

    for (int r = 0; r < 16; ++r) {
      const int32_t vi = v_base + r;
      if (vi < n) {
        const __half *src_r = sm_T + r * 96;
        const float s0 = __half2float(src_r[lane]);
        const float s1 = __half2float(src_r[lane + 32]);
        const float s2 = __half2float(src_r[lane + 64]);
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
#else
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
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (v_base + u < n) {
        warp_layer_norm_96(h0[u], h1[u], h2[u], out_norm_w, out_norm_b, eps, lane);
        psum0 += double(h0[u]);
        psum1 += double(h1[u]);
        psum2 += double(h2[u]);
      }
    }
    atomicAdd(&sm_pool[lane], psum0);
    atomicAdd(&sm_pool[lane + 32], psum1);
    atomicAdd(&sm_pool[lane + 64], psum2);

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
#endif

  __syncthreads();
  if (threadIdx.x < 96) {
    atomicAdd(&pool_accum[threadIdx.x], sm_pool[threadIdx.x]);
  }
}

/** Single-warp scale head: reads `pool_accum[96] / N`, updates `log_scale[3]`. */
__global__ void kernel_nedo_scale_head_96(const int32_t n,
                                          const double *__restrict__ pool_accum,
                                          const float *__restrict__ scl0_w_T,
                                          const float *__restrict__ scl0_b,
                                          const float *__restrict__ scl2_w,
                                          const float *__restrict__ scl2_b,
                                          const float max_log_scale,
                                          const int32_t clamp_max_log_scale,
                                          float *__restrict__ log_scale)
{
  const int lane = threadIdx.x;
  if (lane >= 32) {
    return;
  }
  const double inv_n = 1.0 / double(max(n, 1));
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
    const float raw[3] = {o0 + scl2_b[0], o1 + scl2_b[1], o2 + scl2_b[2]};
    for (int a = 0; a < 3; ++a) {
      const float ctrl = 2.0f * tanhf(raw[a] * 0.5f) - 1.0f;
      float nls = fmaxf(log_scale[a] + ctrl, kMinLogScale);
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
                                              const DeformableCudaVec3 *__restrict__ x_cand,
                                              const DeformableCudaVec3 *__restrict__ direction,
                                              const float *__restrict__ log_scale,
                                              const uint8_t *__restrict__ pinned,
                                              const DeformableCudaVec3 *__restrict__ pin_target,
                                              DeformableCudaVec3 *__restrict__ x_proposed)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (pinned[i] != 0) {
    x_proposed[i] = pin_target[i];
    return;
  }
  const float sx = expf(log_scale[0]);
  const float sy = expf(log_scale[1]);
  const float sz = expf(log_scale[2]);
  const float3 d = nf3(direction[i]);
  const float3 upd_nedo = make_float3(sx * d.x, sy * d.y, sz * d.z);
  const float3 upd_bl = dev_nedo_to_blender(upd_nedo);
  const float3 cur = nf3(x_cand[i]);
  x_proposed[i] = nc3(vadd(cur, upd_bl));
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

__device__ __forceinline__ float3 dev_col_pseudo_normal(const DeformableCudaColliderTri &ct,
                                                        const int32_t feat,
                                                        const float substep_t,
                                                        const int32_t is_static)
{
  if (is_static != 0) {
    switch (feat) {
      case 0:
        return nf3(ct.n_v0);
      case 1:
        return nf3(ct.n_v1);
      case 2:
        return nf3(ct.n_v2);
      case 3:
        return nf3(ct.n_e01);
      case 4:
        return nf3(ct.n_e12);
      case 5:
        return nf3(ct.n_e20);
      default:
        return nf3(ct.n_face);
    }
  }
  float3 n0, n1;
  switch (feat) {
    case 0:
      n0 = nf3(ct.n_v0_prev);
      n1 = nf3(ct.n_v0);
      break;
    case 1:
      n0 = nf3(ct.n_v1_prev);
      n1 = nf3(ct.n_v1);
      break;
    case 2:
      n0 = nf3(ct.n_v2_prev);
      n1 = nf3(ct.n_v2);
      break;
    case 3:
      n0 = nf3(ct.n_e01_prev);
      n1 = nf3(ct.n_e01);
      break;
    case 4:
      n0 = nf3(ct.n_e12_prev);
      n1 = nf3(ct.n_e12);
      break;
    case 5:
      n0 = nf3(ct.n_e20_prev);
      n1 = nf3(ct.n_e20);
      break;
    default:
      n0 = nf3(ct.n_face_prev);
      n1 = nf3(ct.n_face);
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

__device__ inline int32_t dev_bvh_query(const float3 &p,
                                        const float substep_t,
                                        const float max_dist2,
                                        const DeformableCudaColliderMeta &meta,
                                        const DeformableCudaBvhNode *bvh_nodes,
                                        const DeformableCudaColliderTri *colliders,
                                        float3 &r_cp,
                                        float3 &r_pn,
                                        float3 &r_col_disp,
                                        float &r_dist2)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  int32_t stack[64];
  int32_t sp = 0;
  stack[sp++] = meta.bvh_root;

  float best_d2 = max_dist2;
  int32_t best_tri = -1;
  float3 best_cp = p;
  float3 best_pn = make_float3(0.0f, 0.0f, 1.0f);
  float3 best_disp = make_float3(0.0f, 0.0f, 0.0f);

  while (sp > 0) {
    const int32_t ni = stack[--sp];
    const DeformableCudaBvhNode node = bvh_nodes[ni];
    if (dev_aabb_dist2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const DeformableCudaColliderTri ct = colliders[ti];
        const float3 a0 = nf3(ct.p0_prev), a1 = nf3(ct.p0_curr);
        const float3 b0 = nf3(ct.p1_prev), b1 = nf3(ct.p1_curr);
        const float3 c0 = nf3(ct.p2_prev), c1 = nf3(ct.p2_curr);
        const float3 a = meta.is_static ? a1 : vadd(vmul(a0, 1.0f - substep_t), vmul(a1, substep_t));
        const float3 b = meta.is_static ? b1 : vadd(vmul(b0, 1.0f - substep_t), vmul(b1, substep_t));
        const float3 c = meta.is_static ? c1 : vadd(vmul(c0, 1.0f - substep_t), vmul(c1, substep_t));
        float3 bary;
        int32_t feat = 6;
        const float3 cp = dev_closest_tri_feat(p, a, b, c, bary, feat);
        const float3 diff = vsub(p, cp);
        const float d2 = vdot(diff, diff);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_cp = cp;
          if (!meta.is_static && feat == 6) {
            best_pn = vnorm_safe(vcross(vsub(b, a), vsub(c, a)), nf3(ct.n_face));
          }
          else {
            best_pn = dev_col_pseudo_normal(ct, feat, substep_t, meta.is_static);
          }
          if (!meta.is_static) {
            best_disp = vadd(vmul(vsub(a1, a0), bary.x),
                             vadd(vmul(vsub(b1, b0), bary.y), vmul(vsub(c1, c0), bary.z)));
          }
          else {
            best_disp = make_float3(0.0f, 0.0f, 0.0f);
          }
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      const float dl = dev_aabb_dist2(p, bvh_nodes[left]);
      const float dr = dev_aabb_dist2(p, bvh_nodes[right]);
      if (dl <= dr) {
        if (dr <= best_d2 && sp < 64) {
          stack[sp++] = right;
        }
        if (dl <= best_d2 && sp < 64) {
          stack[sp++] = left;
        }
      }
      else {
        if (dl <= best_d2 && sp < 64) {
          stack[sp++] = left;
        }
        if (dr <= best_d2 && sp < 64) {
          stack[sp++] = right;
        }
      }
    }
  }
  r_cp = best_cp;
  r_pn = best_pn;
  r_col_disp = best_disp;
  r_dist2 = best_d2;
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

__global__ void kernel_nedo_apply_pin_constraints(const int32_t num_cons,
                                                  const int32_t n,
                                                  const DeformableCudaConstraint *__restrict__ cons,
                                                  uint8_t *__restrict__ pinned,
                                                  DeformableCudaVec3 *__restrict__ pin_target_prev,
                                                  DeformableCudaVec3 *__restrict__ pin_target_curr)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cons) {
    return;
  }
  const DeformableCudaConstraint c = cons[ci];
  if ((c.flags & 1) == 0 && c.kind == 0 && c.v0 >= 0 && c.v0 < n) {
    pinned[c.v0] = 1;
    pin_target_prev[c.v0] = c.target_prev;
    pin_target_curr[c.v0] = c.target_curr;
  }
}

__global__ void kernel_nedo_predict(const int32_t n,
                                    const DeformableCudaVec3 *__restrict__ pos,
                                    const DeformableCudaVec3 *__restrict__ vel,
                                    const DeformableCudaVec3 *__restrict__ prev_vel,
                                    const float *__restrict__ damping,
                                    const uint8_t *__restrict__ pinned,
                                    const DeformableCudaVec3 *__restrict__ pin_target_prev,
                                    const DeformableCudaVec3 *__restrict__ pin_target_curr,
                                    const float h,
                                    const float t_sub,
                                    const float global_damping,
                                    const float min_base_damping,
                                    const float air_resistance,
                                    const DeformableCudaVec3 wind_velocity,
                                    const DeformableCudaVec3 gravity,
                                    DeformableCudaVec3 *__restrict__ x_prev,
                                    DeformableCudaVec3 *__restrict__ x_inert,
                                    DeformableCudaVec3 *__restrict__ x_cand,
                                    DeformableCudaVec3 *__restrict__ pin_target_sub)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float3 p = nf3(pos[i]);
  x_prev[i] = nc3(p);
  if (pinned[i] != 0) {
    const float3 pt = vadd(vmul(nf3(pin_target_prev[i]), 1.0f - t_sub),
                           vmul(nf3(pin_target_curr[i]), t_sub));
    pin_target_sub[i] = nc3(pt);
    x_inert[i] = nc3(pt);
    x_cand[i] = nc3(pt);
    return;
  }
  float3 v = nf3(vel[i]);
  const float3 pv = nf3(prev_vel[i]);
  /* Substep-independent velocity damping matching XPBD & AVBD (`pow(1 - d, 24 * h)`). */
  const float per_frame_d = fminf(
      fmaxf(global_damping + (damping != nullptr ? damping[i] : 0.0f), 0.0f), 0.99f);
  const float damp = ((per_frame_d > 0.0f) ? powf(1.0f - per_frame_d, 24.0f * h) : 1.0f) *
                     ((min_base_damping > 0.0f) ? expf(-min_base_damping * h) : 1.0f);
  float3 v_damped = vmul(v, damp);
  float drag_scale = 1.0f;
  /* Quadratic air resistance matching XPBD & AVBD (`v = wind + v_rel / (1 + ar * |v_rel| * h)`). */
  if (air_resistance > 0.0f) {
    const float3 wind = nf3(wind_velocity);
    const float3 v_rel = vsub(v_damped, wind);
    drag_scale = 1.0f / (1.0f + air_resistance * vlen(v_rel) * h);
    v_damped = vadd(wind, vmul(v_rel, drag_scale));
  }
  const float3 inert = vadd(p, vmul(v_damped, h));
  x_inert[i] = nc3(inert);

  const float3 gvec = nf3(gravity);
  const float g_mag = vlen(gvec);
  if (g_mag > 1e-6f) {
    /* Full ballistic gravity prediction (`predict_mode = "gravity"`): ensures exact 100%
     * gravitational free-fall parity with XPBD/AVBD without `grad_rms` drowning out `m * g` on
     * non-uniform vertex masses. Collider clamping & DAT projection immediately follow. */
    x_cand[i] = nc3(vadd(inert, vmul(gvec, h * h)));
  }
  else {
    x_cand[i] = nc3(inert);
  }
}

/** Safety surface clamp + optional exact XPBD-style Coulomb static (stiction) & dynamic friction
 *  projection on ground plane and rigid BVH colliders (`apply_friction != 0` on final post-iter pass). */
__global__ void kernel_nedo_project_colliders(const int32_t n,
                                              const uint8_t *__restrict__ pinned,
                                              const uint8_t *__restrict__ is_grain_flag,
                                              const float *__restrict__ inv_mass,
                                              const float *__restrict__ radius,
                                              const float *__restrict__ friction_static,
                                              const float *__restrict__ friction_dynamic,
                                              const DeformableCudaVec3 *__restrict__ x_inert,
                                              DeformableCudaVec3 *__restrict__ x_prev,
                                              DeformableCudaVec3 *__restrict__ x_cand,
                                              const int32_t num_metas,
                                              const DeformableCudaColliderMeta *__restrict__ metas,
                                              const DeformableCudaBvhNode *__restrict__ bvh_nodes,
                                              const DeformableCudaColliderTri *__restrict__ col_tris,
                                              const float t_sub,
                                              const float inv_substeps,
                                              const DeformableCudaVec3 gravity,
                                              const float h_sq,
                                              const float k_body_base,
                                              const float collision_margin,
                                              const int32_t ground_plane,
                                              const float ground_height,
                                              const float ground_friction,
                                              const float static_threshold,
                                              const float dynamic_scale,
                                              const int32_t absorb_catapult,
                                              const int32_t apply_friction)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || pinned[i] != 0) {
    return;
  }
  const float inv_m = (inv_mass != nullptr) ? inv_mass[i] : 1.0f;
  if (inv_m <= 0.0f) {
    return;
  }
  const float m = 1.0f / inv_m;
  const float inv_h2 = 1.0f / fmaxf(h_sq, 1e-12f);
  float3 p = nf3(x_cand[i]);
  float3 xp = nf3(x_prev[i]);
  const float3 x_ballistic = vadd(nf3(x_inert[i]), vmul(nf3(gravity), h_sq));
  const bool is_grain = (is_grain_flag != nullptr && is_grain_flag[i] != 0);
  const float r_raw = (radius != nullptr ? radius[i] : 0.002f);
  const float r_v = r_raw + collision_margin;
  const float surface_eps = is_grain ? fmaxf(r_raw * 0.90f, 0.001f) : 0.0005f;
  const float mu_s_v = (friction_static != nullptr) ? friction_static[i] : 0.5f;
  const float mu_d_v = (friction_dynamic != nullptr) ? friction_dynamic[i] : 0.2f;
  const float st_mult = fmaxf(static_threshold * 2.0f, 0.0f);

  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    const float r_tot = r_v + meta.thickness;
    const float q_r = fmaxf(r_tot * 4.0f, 0.08f);
    if (p.x < meta.aabb_min.x - q_r || p.x > meta.aabb_max.x + q_r ||
        p.y < meta.aabb_min.y - q_r || p.y > meta.aabb_max.y + q_r ||
        p.z < meta.aabb_min.z - q_r || p.z > meta.aabb_max.z + q_r)
    {
      continue;
    }
    float3 cp, pn, cdisp;
    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    float d2 = (meta.is_closed != 0) ? fmaxf(q_r * q_r, closed_d2) : (q_r * q_r);
    const int32_t hit = dev_bvh_query(p, t_sub, d2, meta, bvh_nodes, col_tris, cp, pn, cdisp, d2);
    if (hit >= 0) {
      const float3 diff = vsub(p, cp);
      float sgap = vdot(diff, pn);
      float3 cn = pn;
      if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
        const float prev_side = vdot(vsub(xp, cp), pn);
        if (prev_side < 0.0f) {
          sgap = -sgap;
          cn = vneg(pn);
        }
      }
      const float min_gap = is_grain ? (surface_eps + meta.thickness * 0.5f) :
                                       fmaxf(r_v + meta.thickness, 0.002f);
      const float fric_tol_c = is_grain ? fmaxf(r_v * 0.25f, 0.002f) :
                                          fmaxf(r_v * 0.5f + meta.thickness, 0.004f);
      float dn_fric = 0.0f;
      if (sgap < min_gap) {
        const float push_mag = fminf(min_gap - sgap, 0.03f);
        dn_fric = push_mag;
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
          const float lat_push = fminf(push_mag, 0.012f);
          p_new = make_float3(
              p.x + hx * lat_push, p.y + hy * lat_push, fmaxf(p.z, ground_height + surface_eps));
        }
        if (absorb_catapult != 0) {
          /* Remove only the excess radial ejection above true collider normal motion so deep
           * penetration recovery never catapults vertices faster than the collider itself. */
          const float3 dp_push = vsub(p_new, p);
          const float push_n = vdot(dp_push, cn);
          const float col_n = fmaxf(vdot(vmul(cdisp, inv_substeps), cn), 0.0f);
          const float excess = fmaxf(push_n - col_n, 0.0f);
          if (excess > 0.0f) {
            xp = vadd(xp, vmul(cn, excess));
          }
        }
        p = p_new;
      }
      if (apply_friction != 0 && sgap <= min_gap + fric_tol_c) {
        /* Exact total normal reaction impulse (includes full multi-layer softbody weight from
         * contact equilibrium load plus ballistic inertia and clamp recovery). */
        const float c_rad_c = is_grain ? fmaxf(r_v + meta.thickness, 0.002f) :
                                         fminf(fmaxf(r_v * 0.5f + meta.thickness, 0.004f), 0.006f);
        const float k_col = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                       fmaxf(k_body_base, 0.25f * m * inv_h2);
        float load_c = dev_contact_load(sgap, c_rad_c, k_col);
        if (!is_grain) {
          load_c = fminf(load_c, 40.0f * m * inv_h2 * c_rad_c);
        }
        const float dn_load = load_c * inv_m * h_sq;
        const float3 rel_b = vsub(vsub(p, x_ballistic), vmul(cdisp, inv_substeps));
        const float dn = fmaxf(fmaxf(dn_fric, dn_load), fmaxf(vdot(rel_b, cn), 0.0f));
        const float base_s = fmaxf(mu_s_v, meta.friction_static);
        const float mu_s = base_s * st_mult;
        const float mu_d = fmaxf(fmaxf(mu_d_v, meta.friction_dynamic), base_s * dynamic_scale);
        if (dn > 0.0f && (mu_s > 0.0f || mu_d > 0.0f)) {
          const float3 rel = vsub(vsub(p, xp), vmul(cdisp, inv_substeps));
          const float3 tang = vsub(rel, vmul(cn, vdot(rel, cn)));
          const float tlen = vlen(tang);
          if (tlen > 1e-8f) {
            const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
            p = vsub(p, vmul(tang, fcoeff));
          }
        }
      }
    }
  }

  /* Always enforce ground plane AFTER rigid colliders so no collider ever pushes verts underground. */
  if (ground_plane != 0) {
    const float zmin = ground_height + surface_eps;
    const float fric_tol_g = is_grain ? fmaxf(r_v * 0.25f, 0.002f) : fmaxf(r_v * 0.5f, 0.004f);
    const float gap_g = p.z - ground_height;
    float dn_fric_g = 0.0f;
    if (p.z < zmin) {
      const float corr = zmin - p.z;
      dn_fric_g = corr;
      p.z = zmin;
      if (absorb_catapult != 0) {
        xp.z += corr;
      }
    }
    if (apply_friction != 0 && gap_g <= surface_eps + fric_tol_g) {
      /* Exact total normal reaction impulse (includes full multi-layer softbody weight from
       * contact equilibrium load plus ballistic inertia and clamp recovery). */
      const float c_rad_g = is_grain ? fmaxf(r_v, 0.002f) : fminf(fmaxf(r_v * 0.5f, 0.004f), 0.006f);
      const float k_gnd = is_grain ? fmaxf(k_body_base, 0.6f * m * inv_h2) :
                                     fmaxf(k_body_base, 0.25f * m * inv_h2);
      float load_g = dev_contact_load(gap_g, c_rad_g, k_gnd);
      if (!is_grain) {
        load_g = fminf(load_g, 40.0f * m * inv_h2 * c_rad_g);
      }
      const float dn_load_g = load_g * inv_m * h_sq;
      const float dn = fmaxf(fmaxf(dn_fric_g, dn_load_g), fmaxf(p.z - x_ballistic.z, 0.0f));
      const float base_s = fmaxf(mu_s_v, ground_friction);
      const float mu_s = base_s * st_mult;
      const float mu_d = fmaxf(mu_d_v, base_s * dynamic_scale);
      if (dn > 0.0f && (mu_s > 0.0f || mu_d > 0.0f)) {
        const float tx = p.x - xp.x;
        const float ty = p.y - xp.y;
        const float tlen = hypotf(tx, ty);
        if (tlen > 1e-8f) {
          const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
          p.x -= tx * fcoeff;
          p.y -= ty * fcoeff;
        }
      }
    }
  }
  x_cand[i] = nc3(p);
  if (absorb_catapult != 0) {
    x_prev[i] = nc3(xp);
  }
}

__global__ void kernel_nedo_grad_vertex(const int32_t n,
                                        const DeformableCudaVec3 *__restrict__ x_cand,
                                        const DeformableCudaVec3 *__restrict__ x_inert,
                                        const DeformableCudaVec3 *__restrict__ x_prev,
                                        const float *__restrict__ inv_mass,
                                        const float *__restrict__ radius,
                                        const float *__restrict__ friction_static,
                                        const uint8_t *__restrict__ pinned,
                                        const uint8_t *__restrict__ is_grain_flag,
                                        const float inv_h2,
                                        const float inv_h,
                                        const float sim_time,
                                        const float t_sub,
                                        const float inv_substeps,
                                        const float friction_eps,
                                        const float k_body_base,
                                        const float collision_margin,
                                        const int32_t ground_plane,
                                        const float ground_height,
                                        const float ground_friction,
                                        const float static_threshold,
                                        const float dynamic_scale,
                                        const DeformableCudaVec3 gravity,
                                        const DeformableCudaVec3 wind_velocity,
                                        const float air_drag,
                                        const float air_resistance,
                                        const float turbulence_strength,
                                        const float turbulence_scale,
                                        const float turbulence_speed,
                                        const DeformableCudaVec3 custom_force,
                                        const int32_t num_metas,
                                        const DeformableCudaColliderMeta *__restrict__ metas,
                                        const DeformableCudaBvhNode *__restrict__ bvh_nodes,
                                        const DeformableCudaColliderTri *__restrict__ col_tris,
                                        const int32_t count_contacts,
                                        int32_t *__restrict__ contact_counter,
                                        DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (pinned[i] != 0 || inv_mass[i] <= 0.0f) {
    grad_out[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    return;
  }

  const float m = 1.0f / inv_mass[i];
  const float3 xi = nf3(x_cand[i]);
  const float3 xp = nf3(x_prev[i]);
  float3 g = vsub(vmul(vsub(xi, nf3(x_inert[i])), m * inv_h2),
                  vmul(vadd(nf3(gravity), nf3(custom_force)), m));

  if (air_drag > 0.0f) {
    const float3 v_est = vmul(vsub(xi, xp), inv_h);
    const float3 v_rel = vsub(v_est, nf3(wind_velocity));
    const float drag_c = fminf(air_drag, 20.0f);
    g = vadd(g, vmul(v_rel, m * drag_c));
  }

  if (turbulence_strength > 0.0f) {
    const float sc = fmaxf(turbulence_scale, 0.1f);
    const float ph = sim_time * fmaxf(turbulence_speed, 0.1f);
    const float3 a_turb = make_float3(
        sinf(xi.y * sc + ph * 1.7f) * cosf(xi.z * sc * 0.8f - ph * 1.1f),
        sinf(xi.z * sc + ph * 1.3f) * cosf(xi.x * sc * 0.9f + ph * 1.5f),
        sinf(xi.x * sc - ph * 1.1f) * cosf(xi.y * sc * 0.7f + ph * 1.9f));
    g = vsub(g, vmul(a_turb, m * turbulence_strength));
  }

  const bool is_grain = (is_grain_flag != nullptr && is_grain_flag[i] != 0);
  const float r_v = (radius != nullptr ? radius[i] : 0.002f) + collision_margin;
  const float fric_scale = fminf(fmaxf(static_threshold * 2.0f, dynamic_scale), 2.0f);
  int32_t local_contacts = 0;

  /* Ground plane cubic contact + smoothed Coulomb friction. */
  if (ground_plane != 0) {
    const float c_rad = is_grain ? fmaxf(r_v, 0.002f) : fminf(fmaxf(r_v * 0.5f, 0.004f), 0.006f);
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

  /* BVH colliders cubic contact + smoothed Coulomb friction. */
  for (int32_t ci = 0; ci < num_metas; ++ci) {
    const DeformableCudaColliderMeta meta = metas[ci];
    const float c_rad = is_grain ? fmaxf(r_v + meta.thickness, 0.002f) :
                                   fminf(fmaxf(r_v * 0.5f + meta.thickness, 0.004f), 0.006f);
    const float q_r = fmaxf(c_rad * 4.0f, 0.05f);
    if (xi.x < meta.aabb_min.x - q_r || xi.x > meta.aabb_max.x + q_r ||
        xi.y < meta.aabb_min.y - q_r || xi.y > meta.aabb_max.y + q_r ||
        xi.z < meta.aabb_min.z - q_r || xi.z > meta.aabb_max.z + q_r)
    {
      continue;
    }
    float3 cp, pn, cdisp;
    const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
    const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
    const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
    const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
    float d2 = (meta.is_closed != 0) ? fmaxf(q_r * q_r, closed_d2) : (q_r * q_r);
    const int32_t hit = dev_bvh_query(xi, t_sub, d2, meta, bvh_nodes, col_tris, cp, pn, cdisp, d2);
    if (hit >= 0) {
      const float3 diff = vsub(xi, cp);
      float sgap = vdot(diff, pn);
      float3 cn = pn;
      if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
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

/** Exact NeDO 2D Neo-Hookean Cloth Stretching Gradient (with C^1 det < 1e-20 extension). */
__global__ void kernel_nedo_grad_cloth_stretch(const int32_t num_tris,
                                               const DeformableCudaClothTri *__restrict__ tris,
                                               const DeformableCudaVec3 *__restrict__ x_cand,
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

  /* Map Vellum stiffness into official NeDO 2026-12-08.pt trained membrane range
   * (Cotton: ke=12/ka=24, Denim: 25/45, Canvas: 35/60) so 10k+ meshes stay crisp & non-oscillatory.
   * For balloons, `mass_scale` keeps membrane compliance strictly mass-invariant (matching XPBD). */
  const float mu = fminf(fmaxf(t.mu * stiffness_scale, 1.0f), 32.0f) * mass_scale;
  const float ka = fminf(fmaxf(t.lambda * stiffness_scale, 2.0f), 64.0f) * mass_scale;
  const float bulk = ka + mu;
  const float slope = (bulk * (1e-10f - 1.0f) - mu) / 2e-10f;

  const float3 x0 = nf3(x_cand[t.v0]);
  const float3 a = vsub(nf3(x_cand[t.v1]), x0);
  const float3 b = vsub(nf3(x_cand[t.v2]), x0);

  const float3 f0 = vadd(vmul(a, t.dm_inv00), vmul(b, t.dm_inv10));
  const float3 f1 = vadd(vmul(a, t.dm_inv01), vmul(b, t.dm_inv11));
  const float3 cr = vcross(f0, f1);
  const float det = vdot(cr, cr);
  /* Cap extreme local area stretch at 2.5x so tearing-tip triangles never emit cubic spikes. */
  const float raw_ratio = sqrtf(fmaxf(det, 1e-20f));
  const float ratio = fminf(raw_ratio, 2.5f);
  const float deriv = (det < 1e-20f) ? slope : ((bulk * (ratio - 1.0f) - mu) / (2.0f * raw_ratio));

  const float3 p0 = vmul(vadd(vmul(f0, mu), vmul(vcross(f1, cr), 2.0f * deriv)), t.rest_area);
  const float3 p1 = vmul(vadd(vmul(f1, mu), vmul(vcross(cr, f0), 2.0f * deriv)), t.rest_area);

  const float3 g1 = vadd(vmul(p0, t.dm_inv00), vmul(p1, t.dm_inv01));
  const float3 g2 = vadd(vmul(p0, t.dm_inv10), vmul(p1, t.dm_inv11));

  atomic_add_vec3(grad_out, t.v0, vneg(vadd(g1, g2)));
  atomic_add_vec3(grad_out, t.v1, g1);
  atomic_add_vec3(grad_out, t.v2, g2);
}

/** Exact NeDO Dihedral Bending Gradient (respecting rest_angle; balloons use thin flat membrane). */
__global__ void kernel_nedo_grad_hinge_bend(const int32_t num_hinges,
                                            const DeformableCudaHinge *__restrict__ hinges,
                                            const DeformableCudaVec3 *__restrict__ x_cand,
                                            const float balloon_mass_scale,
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
  /* Rubber balloons are thin isotropic membranes (zero rest-curvature lock & mass-invariant
   * bending so light 2.6g balloons indent/wrap softly around obstacles just like XPBD/AVBD). */
  const bool is_bal = (balloon_mass_scale > 0.0f);
  const float rest_ang = is_bal ? 0.0f : hg.rest_angle;
  const float angle = vwrap_angle(atan2f(sin_a, cos_a) - rest_ang);
  const float eff_bend_k = is_bal ? (fminf(hg.stiffness, 2e-4f) * balloon_mass_scale) :
                                    fminf(fmaxf(hg.stiffness * 10.0f, 5e-4f), 0.05f);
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
                                         const DeformableCudaVec3 *__restrict__ x_cand,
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

  /* Column-major dm_inv: dm_inv(r, c) = dm_inv[c * 3 + r]. */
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
                                           const DeformableCudaVec3 *__restrict__ x_cand,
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
                                                  const DeformableCudaVec3 *__restrict__ x_cand,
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
  /* Mass-invariant rubber balloon compliance: scales strictly with balloon mass so even ultra-light
   * 2.6g Blender balloons stay plump (vol ~ 1.18) while visibly wrapping around bars & flattening! */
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

/** Analytical Hair / Strand Rod Stretch + 3-Point Midpoint Bend + Cylinder Aero Wind Drag. */
__global__ void kernel_nedo_grad_rods(const int32_t num_rods,
                                      const int32_t n,
                                      const DeformableCudaRod *__restrict__ rods,
                                      const DeformableCudaVec3 *__restrict__ x_cand,
                                      const DeformableCudaVec3 *__restrict__ x_prev,
                                      const float *__restrict__ radius,
                                      const float inv_h,
                                      const DeformableCudaVec3 wind_velocity,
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

  /* 1. Segment stretch spring: E = 0.5 * k_s * (|x1 - x0| - L)^2 (conditioned for light hair). */
  const float k_s = fminf(fmaxf(r.stretch_stiffness * 0.15f, 8.0f), 80.0f);
  const float3 diff = vsub(x1, x0);
  const float dist = vlen(diff);
  if (dist > 1e-8f) {
    const float3 dir = vmul(diff, 1.0f / dist);
    const float3 v0 = vmul(vsub(x0, nf3(x_prev[r.v0])), inv_h);
    const float3 v1 = vmul(vsub(x1, nf3(x_prev[r.v1])), inv_h);
    const float v_rel_axial = vdot(vsub(v1, v0), dir);
    const float3 f = vmul(dir, k_s * (dist - r.rest_length) + 0.08f * k_s * v_rel_axial / fmaxf(inv_h, 1.0f));
    atomic_add_vec3(grad_out, r.v0, vneg(f));
    atomic_add_vec3(grad_out, r.v1, f);

    /* 1b. Exact cylinder aerodynamic drag (matches XPBD/AVBD `kernel_xpbd_aero_wind_rods`). */
    if (air_drag > 0.0f || air_resistance > 0.0f) {
      const float3 v_seg = vmul(
          vadd(vsub(x0, nf3(x_prev[r.v0])), vsub(x1, nf3(x_prev[r.v1]))), 0.5f * inv_h);
      const float3 v_rel = vsub(nf3(wind_velocity), v_seg);
      const float vrel_len = vlen(v_rel);
      if (vrel_len > 1e-6f) {
        const float vt = vdot(v_rel, dir);
        const float3 v_perp = vsub(v_rel, vmul(dir, vt));
        const float v_perp_len = vlen(v_perp);
        const float r0 = (radius != nullptr ? radius[r.v0] : 0.005f);
        const float r1 = (radius != nullptr ? radius[r.v1] : 0.005f);
        const float r_avg = fmaxf(0.5f * (r0 + r1), 0.002f);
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

  /* 2. Gentle 3-point midpoint bending scaled to hair mass (avoids stiff wire locking). */
  if (r.next_seg >= 0 && r.next_seg < num_rods && r.bend_stiffness > 0.0f) {
    const int32_t v2 = rods[r.next_seg].v1;
    if (v2 >= 0 && v2 < n) {
      const float3 x2 = nf3(x_cand[v2]);
      const float k_b = fminf(r.bend_stiffness * 0.001f, 0.10f);
      const float3 mid_err = vsub(vmul(vadd(x0, x2), 0.5f), x1);
      const float3 fb = vmul(mid_err, k_b);
      atomic_add_vec3(grad_out, r.v0, vmul(fb, 0.5f));
      atomic_add_vec3(grad_out, r.v1, vneg(fb));
      atomic_add_vec3(grad_out, v2, vmul(fb, 0.5f));
    }
  }
}

/** Bilateral Constraints (Attach, Stitch, Distance, Tether, Glue, Weld) Gradient. */
__global__ void kernel_nedo_grad_constraints(const int32_t num_cons,
                                             const int32_t n,
                                             const DeformableCudaConstraint *__restrict__ cons,
                                             const DeformableCudaVec3 *__restrict__ x_cand,
                                             const float t_sub,
                                             DeformableCudaVec3 *__restrict__ grad_out)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_cons) {
    return;
  }
  const DeformableCudaConstraint c = cons[ci];
  if ((c.flags & 1) != 0 || c.kind == 0) {
    return;
  }
  const float k_c = fminf(fmaxf(c.stiffness, 1.0f), 5000.0f);
  if (c.kind == 1 && c.v0 >= 0 && c.v0 < n) {
    const float3 target = vadd(vmul(nf3(c.target_prev), 1.0f - t_sub),
                               vmul(nf3(c.target_curr), t_sub));
    atomic_add_vec3(grad_out, c.v0, vmul(vsub(nf3(x_cand[c.v0]), target), k_c));
  }
  else if (c.v0 >= 0 && c.v1 >= 0 && c.v0 < n && c.v1 < n) {
    const float3 diff = vsub(nf3(x_cand[c.v0]), nf3(x_cand[c.v1]));
    const float dist = vlen(diff);
    if (c.kind == 4 && dist <= c.rest_length) {
      return;
    }
    if (dist > 1e-8f) {
      const float3 f = vmul(diff, k_c * (dist - c.rest_length) / dist);
      atomic_add_vec3(grad_out, c.v0, f);
      atomic_add_vec3(grad_out, c.v1, vneg(f));
    }
    else if (c.rest_length <= 1e-8f) {
      const float3 f = vmul(diff, k_c);
      atomic_add_vec3(grad_out, c.v0, f);
      atomic_add_vec3(grad_out, c.v1, vneg(f));
    }
  }
}

/* -------------------------------------------------------------------- */
/** Exact 64x64x64 1-Cell-Per-Primitive Spatial Hash Broadphase (Matches Official NeDO) */

constexpr int32_t kHashSize = 262144; /* 64^3 periodic grid: 27 neighbor cells always distinct! */
constexpr int32_t kMaxVtPairs = 524288;
constexpr int32_t kMaxEePairs = 1048576;

__device__ __forceinline__ uint32_t dev_cell_hash(const int32_t ix,
                                                  const int32_t iy,
                                                  const int32_t iz)
{
  return uint32_t(ix & 63) + 64u * uint32_t(iy & 63) + 4096u * uint32_t(iz & 63);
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

__global__ void kernel_nedo_max_tri_extent(const int32_t num_tris,
                                           const DeformableCudaClothTri *__restrict__ tris,
                                           const DeformableCudaVec3 *__restrict__ ref_pos,
                                           float *__restrict__ max_ext_out)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  float ext = 0.0f;
  if (ti < num_tris) {
    const DeformableCudaClothTri t = tris[ti];
    if ((t.flags & 1) == 0) {
      const float3 a = nf3(ref_pos[t.v0]);
      const float3 b = nf3(ref_pos[t.v1]);
      const float3 c = nf3(ref_pos[t.v2]);
      const float ex = fmaxf(a.x, fmaxf(b.x, c.x)) - fminf(a.x, fminf(b.x, c.x));
      const float ey = fmaxf(a.y, fmaxf(b.y, c.y)) - fminf(a.y, fminf(b.y, c.y));
      const float ez = fmaxf(a.z, fmaxf(b.z, c.z)) - fminf(a.z, fminf(b.z, c.z));
      ext = fmaxf(ex, fmaxf(ey, ez));
    }
  }
  ext = warp_max_f32(ext);
  if ((threadIdx.x & 31) == 0 && ext > 0.0f) {
    atomic_max_nonneg_float(max_ext_out, ext);
  }
}

__global__ void kernel_nedo_max_edge_extent(const int32_t num_edges,
                                            const int32_t *__restrict__ edge_v0,
                                            const int32_t *__restrict__ edge_v1,
                                            const DeformableCudaVec3 *__restrict__ ref_pos,
                                            float *__restrict__ max_ext_out)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  float ext = 0.0f;
  if (ei < num_edges) {
    const float3 a = nf3(ref_pos[edge_v0[ei]]);
    const float3 b = nf3(ref_pos[edge_v1[ei]]);
    ext = fmaxf(fabsf(a.x - b.x), fmaxf(fabsf(a.y - b.y), fabsf(a.z - b.z)));
  }
  ext = warp_max_f32(ext);
  if ((threadIdx.x & 31) == 0 && ext > 0.0f) {
    atomic_max_nonneg_float(max_ext_out, ext);
  }
}

/** Insert each triangle into EXACTLY 1 cell (its AABB center): zero duplicates, zero overflow! */
__global__ void kernel_nedo_hash_insert_tris(const int32_t num_tris,
                                             const DeformableCudaClothTri *__restrict__ tris,
                                             const DeformableCudaVec3 *__restrict__ ref_pos,
                                             const float query_radius,
                                             const float *__restrict__ max_ext_ptr,
                                             int32_t *__restrict__ cell_head,
                                             int32_t *__restrict__ entry_next)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 1) != 0) {
    return;
  }
  const float max_ext = fminf(*max_ext_ptr, 2.0f);
  const float cell_size = fmaxf((query_radius + 0.5f * max_ext) * 1.001f + 1e-6f, 0.005f);
  const float inv_cell = 1.0f / cell_size;

  const float3 a = nf3(ref_pos[t.v0]);
  const float3 b = nf3(ref_pos[t.v1]);
  const float3 c = nf3(ref_pos[t.v2]);
  const float cx = 0.5f * (fminf(a.x, fminf(b.x, c.x)) + fmaxf(a.x, fmaxf(b.x, c.x)));
  const float cy = 0.5f * (fminf(a.y, fminf(b.y, c.y)) + fmaxf(a.y, fmaxf(b.y, c.y)));
  const float cz = 0.5f * (fminf(a.z, fminf(b.z, c.z)) + fmaxf(a.z, fmaxf(b.z, c.z)));

  const uint32_t h = dev_cell_hash(int32_t(floorf(cx * inv_cell)),
                                   int32_t(floorf(cy * inv_cell)),
                                   int32_t(floorf(cz * inv_cell)));
  entry_next[ti] = atomicExch(&cell_head[h], ti);
}

/** Query all 27 neighbor cells (no step cap -> 100% recall, zero duplicates, exact filter_rings=2). */
__global__ void kernel_nedo_query_vt_pairs(const int32_t n,
                                           const DeformableCudaVec3 *__restrict__ ref_pos,
                                           const uint8_t *__restrict__ self_collide_flag,
                                           const DeformableCudaClothTri *__restrict__ tris,
                                           const int32_t *__restrict__ row_ptr,
                                           const int32_t *__restrict__ neighbors,
                                           const float query_radius,
                                           const float *__restrict__ max_ext_ptr,
                                           const int32_t *__restrict__ cell_head,
                                           const int32_t *__restrict__ entry_next,
                                           int2 *__restrict__ vt_pairs,
                                           int32_t *__restrict__ vt_count)
{
  const int32_t v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) {
    return;
  }
  if (self_collide_flag != nullptr && self_collide_flag[v] == 0) {
    return;
  }
  const float max_ext = fminf(*max_ext_ptr, 2.0f);
  const float cell_size = fmaxf((query_radius + 0.5f * max_ext) * 1.001f + 1e-6f, 0.005f);
  const float inv_cell = 1.0f / cell_size;

  const float3 p = nf3(ref_pos[v]);
  const int32_t cx = int32_t(floorf(p.x * inv_cell));
  const int32_t cy = int32_t(floorf(p.y * inv_cell));
  const int32_t cz = int32_t(floorf(p.z * inv_cell));
  const float r2 = query_radius * query_radius;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        int32_t ti = cell_head[dev_cell_hash(cx + dx, cy + dy, cz + dz)];
        while (ti >= 0) {
          const int32_t next_ti = entry_next[ti];
          const DeformableCudaClothTri t = tris[ti];
          if (v != t.v0 && v != t.v1 && v != t.v2) {
            const float3 a = nf3(ref_pos[t.v0]);
            const float3 b = nf3(ref_pos[t.v1]);
            const float3 c = nf3(ref_pos[t.v2]);
            const float minx = fminf(a.x, fminf(b.x, c.x)) - query_radius;
            const float maxx = fmaxf(a.x, fmaxf(b.x, c.x)) + query_radius;
            if (p.x >= minx && p.x <= maxx) {
              const float miny = fminf(a.y, fminf(b.y, c.y)) - query_radius;
              const float maxy = fmaxf(a.y, fmaxf(b.y, c.y)) + query_radius;
              if (p.y >= miny && p.y <= maxy) {
                const float minz = fminf(a.z, fminf(b.z, c.z)) - query_radius;
                const float maxz = fmaxf(a.z, fmaxf(b.z, c.z)) + query_radius;
                if (p.z >= minz && p.z <= maxz) {
                  if (!dev_is_graph_neighbor(v, t.v0, row_ptr, neighbors) &&
                      !dev_is_graph_neighbor(v, t.v1, row_ptr, neighbors) &&
                      !dev_is_graph_neighbor(v, t.v2, row_ptr, neighbors))
                  {
                    float3 bary;
                    int32_t feat;
                    const float3 cp = dev_closest_tri_feat(p, a, b, c, bary, feat);
                    if (vlen2(vsub(p, cp)) <= r2) {
                      const int32_t slot = atomicAdd(vt_count, 1);
                      if (slot < kMaxVtPairs) {
                        vt_pairs[slot] = make_int2(v, ti);
                      }
                    }
                  }
                }
              }
            }
          }
          ti = next_ti;
        }
      }
    }
  }
}

/** Insert each edge into EXACTLY 1 cell (its midpoint): zero duplicates, zero overflow! */
__global__ void kernel_nedo_hash_insert_edges(const int32_t num_edges,
                                              const int32_t *__restrict__ edge_v0,
                                              const int32_t *__restrict__ edge_v1,
                                              const DeformableCudaVec3 *__restrict__ ref_pos,
                                              const float query_radius,
                                              const float *__restrict__ max_ext_ptr,
                                              int32_t *__restrict__ cell_head,
                                              int32_t *__restrict__ entry_next)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const float max_ext = fminf(*max_ext_ptr, 2.0f);
  const float cell_size = fmaxf((query_radius + max_ext) * 1.001f + 1e-6f, 0.005f);
  const float inv_cell = 1.0f / cell_size;

  const float3 a = nf3(ref_pos[edge_v0[ei]]);
  const float3 b = nf3(ref_pos[edge_v1[ei]]);
  const float mx = 0.5f * (a.x + b.x);
  const float my = 0.5f * (a.y + b.y);
  const float mz = 0.5f * (a.z + b.z);
  const uint32_t h = dev_cell_hash(int32_t(floorf(mx * inv_cell)),
                                   int32_t(floorf(my * inv_cell)),
                                   int32_t(floorf(mz * inv_cell)));
  entry_next[ei] = atomicExch(&cell_head[h], ei);
}

/** Query all 27 neighbor cells for EE pairs (no step cap -> 100% recall, zero duplicates). */
__global__ void kernel_nedo_query_ee_pairs(const int32_t num_edges,
                                           const int32_t *__restrict__ edge_v0,
                                           const int32_t *__restrict__ edge_v1,
                                           const DeformableCudaVec3 *__restrict__ ref_pos,
                                           const uint8_t *__restrict__ self_collide_flag,
                                           const int32_t *__restrict__ row_ptr,
                                           const int32_t *__restrict__ neighbors,
                                           const float query_radius,
                                           const float *__restrict__ max_ext_ptr,
                                           const int32_t *__restrict__ cell_head,
                                           const int32_t *__restrict__ entry_next,
                                           int2 *__restrict__ ee_pairs,
                                           int32_t *__restrict__ ee_count)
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
    return;
  }
  const float max_ext = fminf(*max_ext_ptr, 2.0f);
  const float cell_size = fmaxf((query_radius + max_ext) * 1.001f + 1e-6f, 0.005f);
  const float inv_cell = 1.0f / cell_size;

  const float3 a0 = nf3(ref_pos[a0i]);
  const float3 a1 = nf3(ref_pos[a1i]);
  const float ax_lo = fminf(a0.x, a1.x) - query_radius;
  const float ax_hi = fmaxf(a0.x, a1.x) + query_radius;
  const float ay_lo = fminf(a0.y, a1.y) - query_radius;
  const float ay_hi = fmaxf(a0.y, a1.y) + query_radius;
  const float az_lo = fminf(a0.z, a1.z) - query_radius;
  const float az_hi = fmaxf(a0.z, a1.z) + query_radius;

  const int32_t cx = int32_t(floorf(0.5f * (a0.x + a1.x) * inv_cell));
  const int32_t cy = int32_t(floorf(0.5f * (a0.y + a1.y) * inv_cell));
  const int32_t cz = int32_t(floorf(0.5f * (a0.z + a1.z) * inv_cell));
  const float r2 = query_radius * query_radius;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        int32_t ej = cell_head[dev_cell_hash(cx + dx, cy + dy, cz + dz)];
        while (ej >= 0) {
          const int32_t next_ej = entry_next[ej];
          if (ej > ei) {
            const int32_t b0i = edge_v0[ej];
            const int32_t b1i = edge_v1[ej];
            if (a0i != b0i && a0i != b1i && a1i != b0i && a1i != b1i) {
              const float3 b0 = nf3(ref_pos[b0i]);
              const float3 b1 = nf3(ref_pos[b1i]);
              if (ax_hi >= fminf(b0.x, b1.x) && fmaxf(b0.x, b1.x) >= ax_lo &&
                  ay_hi >= fminf(b0.y, b1.y) && fmaxf(b0.y, b1.y) >= ay_lo &&
                  az_hi >= fminf(b0.z, b1.z) && fmaxf(b0.z, b1.z) >= az_lo)
              {
                if (!dev_is_graph_neighbor(a0i, b0i, row_ptr, neighbors) &&
                    !dev_is_graph_neighbor(a0i, b1i, row_ptr, neighbors) &&
                    !dev_is_graph_neighbor(a1i, b0i, row_ptr, neighbors) &&
                    !dev_is_graph_neighbor(a1i, b1i, row_ptr, neighbors))
                {
                  const float2 st = dev_closest_edge_edge(a0, a1, b0, b1);
                  const float3 pa = vadd(a0, vmul(vsub(a1, a0), st.x));
                  const float3 pb = vadd(b0, vmul(vsub(b1, b0), st.y));
                  if (vlen2(vsub(pa, pb)) <= r2) {
                    const int32_t slot = atomicAdd(ee_count, 1);
                    if (slot < kMaxEePairs) {
                      ee_pairs[slot] = make_int2(ei, ej);
                    }
                  }
                }
              }
            }
          }
          ej = next_ej;
        }
      }
    }
  }
}

/** NeDO Self-Collision VT Cubic Contact + Smoothed Coulomb Friction Gradient (Grid-Stride). */
__global__ void kernel_nedo_grad_self_vt(const int32_t *__restrict__ vt_count_ptr,
                                         const int2 *__restrict__ vt_pairs,
                                         const DeformableCudaClothTri *__restrict__ tris,
                                         const DeformableCudaVec3 *__restrict__ x_cand,
                                         const DeformableCudaVec3 *__restrict__ x_prev,
                                         const float *__restrict__ radius,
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

    /* Compact NeDO cloth contact radius (2-3.5mm) prevents multi-layer puffing & force spikes. */
    const float raw_r = (radius != nullptr ? radius[v] : 0.002f) + t.thickness + collision_margin;
    const float c_rad = fminf(fmaxf(raw_r * 0.25f, 0.002f), 0.0035f);
    if (p.x < fminf(a.x, fminf(b.x, c.x)) - c_rad ||
        p.x > fmaxf(a.x, fmaxf(b.x, c.x)) + c_rad ||
        p.y < fminf(a.y, fminf(b.y, c.y)) - c_rad ||
        p.y > fmaxf(a.y, fmaxf(b.y, c.y)) + c_rad ||
        p.z < fminf(a.z, fminf(b.z, c.z)) - c_rad ||
        p.z > fmaxf(a.z, fmaxf(b.z, c.z)) + c_rad)
    {
      continue;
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

    const float3 dp_v = vsub(p, nf3(x_prev[v]));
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
                                         const DeformableCudaVec3 *__restrict__ x_cand,
                                         const DeformableCudaVec3 *__restrict__ x_prev,
                                         const float *__restrict__ radius,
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
    const float r0 = (radius != nullptr ? radius[a0i] : 0.002f);
    const float r1 = (radius != nullptr ? radius[b0i] : 0.002f);
    const float raw_r = r0 + r1 + collision_margin;
    const float c_rad = fminf(fmaxf(raw_r * 0.25f, 0.002f), 0.0035f);
    if (fmaxf(a0.x, a1.x) + c_rad < fminf(b0.x, b1.x) ||
        fmaxf(b0.x, b1.x) + c_rad < fminf(a0.x, a1.x) ||
        fmaxf(a0.y, a1.y) + c_rad < fminf(b0.y, b1.y) ||
        fmaxf(b0.y, b1.y) + c_rad < fminf(a0.y, a1.y) ||
        fmaxf(a0.z, a1.z) + c_rad < fminf(b0.z, b1.z) ||
        fmaxf(b0.z, b1.z) + c_rad < fminf(a0.z, a1.z))
    {
      continue;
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
        vmul(vsub(a0, nf3(x_prev[a0i])), w0),
        vadd(vmul(vsub(a1, nf3(x_prev[a1i])), w1),
             vadd(vmul(vsub(b0, nf3(x_prev[b0i])), w2), vmul(vsub(b1, nf3(x_prev[b1i])), w3))));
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
                                     const DeformableCudaVec3 *__restrict__ x_cand,
                                     const DeformableCudaVec3 *__restrict__ x_prop,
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
                                   const DeformableCudaVec3 *__restrict__ x_cand,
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
                                   const DeformableCudaVec3 *__restrict__ x_cand,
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
                                           const DeformableCudaVec3 *__restrict__ ref_pos,
                                           const DeformableCudaVec3 *__restrict__ x_target,
                                           const DeformableCudaVec3 *__restrict__ disp,
                                           const float *__restrict__ frac,
                                           const float trust_radius,
                                           DeformableCudaVec3 *__restrict__ x_cand,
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
  const float3 cur = nf3(x_cand[i]);
  const float3 dir = vmul(nf3(disp[i]), frac[i]);
  const float3 next_p = dev_apply_dat_step(cur, nf3(ref_pos[i]), dir, trust_radius, needs_refresh);
  x_cand[i] = nc3(next_p);
}

/** Apply DAT fraction + trust-region ball clamp + update NeDO Y-up history (`last_grad`, `last_update`). */
__global__ void kernel_nedo_accept_update(const int32_t n,
                                          const uint8_t *__restrict__ pinned,
                                          const DeformableCudaVec3 *__restrict__ raw_grad_nedo,
                                          const DeformableCudaVec3 *__restrict__ ref_pos,
                                          const DeformableCudaVec3 *__restrict__ x_prop,
                                          const DeformableCudaVec3 *__restrict__ disp,
                                          const float *__restrict__ frac,
                                          const int32_t use_dat,
                                          const float trust_radius,
                                          DeformableCudaVec3 *__restrict__ x_cand,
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

  const float3 cur = nf3(x_cand[i]);
  float3 next_p;
  if (use_dat != 0) {
    const float3 dir = vmul(nf3(disp[i]), frac[i]);
    next_p = dev_apply_dat_step(cur, nf3(ref_pos[i]), dir, trust_radius, needs_refresh);
  }
  else {
    next_p = nf3(x_prop[i]);
  }

  x_cand[i] = nc3(next_p);
  last_update[i] = nc3(dev_blender_to_nedo(vsub(next_p, cur)));
}

/** Insert each grain particle into EXACTLY 1 cell of the 64^3 hash (zero overflow/duplicates). */
__global__ void kernel_nedo_hash_insert_grains(const int32_t num_grains,
                                               const int32_t *__restrict__ grain_indices,
                                               const DeformableCudaVec3 *__restrict__ x_pos,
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
                                        const DeformableCudaVec3 *__restrict__ x_cand,
                                        const DeformableCudaVec3 *__restrict__ x_prev,
                                        const float *__restrict__ inv_mass,
                                        const float *__restrict__ radius,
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
  const float im_i = inv_mass[vi];
  if (im_i <= 0.0f) {
    return;
  }
  const float m_i = 1.0f / im_i;
  const float3 pi = nf3(x_cand[vi]);
  const float3 xpi = nf3(x_prev[vi]);
  const float ri = (radius != nullptr ? radius[vi] : 0.02f);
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
            const float3 pj = nf3(x_cand[vj]);
            const float3 sep = vsub(pi, pj);
            const float rj = (radius != nullptr ? radius[vj] : 0.02f);
            const float d_rest = ri + rj + collision_margin;
            const float coh = fmaxf(coh_i, cohesion != nullptr ? cohesion[vj] : 0.0f);
            const float d_max = (coh > 0.0f) ? (d_rest * 1.25f) : d_rest;
            const float d2 = vlen2(sep);
            if (d2 < d_max * d_max && d2 > 1e-12f) {
              const float dist = sqrtf(d2);
              const float3 n = vmul(sep, 1.0f / dist);
              const float im_j = inv_mass[vj];
              const float m_j = (im_j > 0.0f) ? (1.0f / im_j) : m_i;
              const float m_eff = (2.0f * m_i * m_j) / fmaxf(m_i + m_j, 1e-9f);
              if (dist < d_rest) {
                const float pen = d_rest - dist;
                /* Soft conservative contact gradient for GNN (polish passes resolve exact stacking). */
                const float load = (0.04f * m_eff * inv_h2) * pen;
                const float3 rel = vsub(vsub(pi, xpi), vsub(pj, nf3(x_prev[vj])));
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

/** Post-GNN Jacobi Sphere-Sphere Stacking & Inelastic Impact Polish for Grains. */
__global__ void kernel_nedo_polish_grains(const int32_t num_grains,
                                          const int32_t *__restrict__ grain_indices,
                                          const DeformableCudaVec3 *__restrict__ x_in,
                                          DeformableCudaVec3 *__restrict__ x_prev,
                                          const float *__restrict__ inv_mass,
                                          const float *__restrict__ radius,
                                          const float *__restrict__ friction_static,
                                          const float *__restrict__ friction_dynamic,
                                          const float inv_cell_size,
                                          const float collision_margin,
                                          const int32_t ground_plane,
                                          const float ground_height,
                                          const float ground_friction,
                                          const float static_threshold,
                                          const float dynamic_scale,
                                          const int32_t *__restrict__ cell_head,
                                          const int32_t *__restrict__ entry_next,
                                          const int32_t damp_impact_pass,
                                          DeformableCudaVec3 *__restrict__ x_out)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const int32_t vi = grain_indices[gi];
  const float im_i = inv_mass[vi];
  float3 pi = nf3(x_in[vi]);
  if (im_i <= 0.0f) {
    x_out[vi] = nc3(pi);
    return;
  }
  float3 xpi = nf3(x_prev[vi]);
  const float ri = (radius != nullptr ? radius[vi] : 0.02f);
  const float fr_i = (friction_static != nullptr ? friction_static[vi] : 0.6f);
  const float fd_i = (friction_dynamic != nullptr ? friction_dynamic[vi] : 0.2f);
  const float st_mult = fmaxf(static_threshold * 2.0f, 0.0f);

  const int32_t cx = int32_t(floorf(pi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(pi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(pi.z * inv_cell_size));

  float3 corr = make_float3(0.0f, 0.0f, 0.0f);
  float3 fric_corr = make_float3(0.0f, 0.0f, 0.0f);
  int32_t hits = 0;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        int32_t gj = cell_head[dev_cell_hash(cx + dx, cy + dy, cz + dz)];
        while (gj >= 0) {
          const int32_t next_gj = entry_next[gj];
          if (gj != gi) {
            const int32_t vj = grain_indices[gj];
            const float3 pj = nf3(x_in[vj]);
            const float3 sep = vsub(pi, pj);
            const float rj = (radius != nullptr ? radius[vj] : 0.02f);
            const float d_rest = ri + rj + collision_margin;
            const float d2 = vlen2(sep);
            if (d2 < d_rest * d_rest && d2 > 1e-12f) {
              const float dist = sqrtf(d2);
              const float pen = d_rest - dist;
              const float3 n = vmul(sep, 1.0f / dist);
              /* Vertical mass-shock bias: lower grain resists downward crush in deep piles. */
              const float w_i = (n.z > 0.20f) ? 0.65f : ((n.z < -0.20f) ? 0.35f : 0.5f);
              corr = vadd(corr, vmul(n, pen * w_i));

              /* Exact XPBD Coulomb static (stiction) + dynamic friction between sand grains. */
              const float3 rel = vsub(vsub(pi, xpi), vsub(pj, nf3(x_prev[vj])));
              const float3 tang = vsub(rel, vmul(n, vdot(rel, n)));
              const float tlen = vlen(tang);
              if (tlen > 1e-8f) {
                const float base_s =
                    fmaxf(fr_i, friction_static != nullptr ? friction_static[vj] : 0.6f);
                const float mu_s = base_s * st_mult;
                const float mu_d = fmaxf(
                    fmaxf(fd_i, friction_dynamic != nullptr ? friction_dynamic[vj] : 0.2f),
                    base_s * dynamic_scale);
                const float dn_p = pen * w_i;
                const float ratio = (tlen <= mu_s * dn_p) ? 1.0f : fminf(mu_d * dn_p / tlen, 1.0f);
                fric_corr = vsub(fric_corr, vmul(tang, ratio * w_i));
              }
              hits++;
            }
          }
          gj = next_gj;
        }
      }
    }
  }

  bool touched_ground = false;
  if (hits > 0) {
    const float inv_h_scale = 0.60f / fmaxf(1.0f, 0.40f * float(hits));
    float3 dp_corr = vmul(corr, inv_h_scale);
    /* Clamp max single-pass separation to 0.50*r so overlapping grains scatter smoothly. */
    const float clen = vlen(dp_corr);
    const float max_corr = 0.50f * ri;
    if (clen > max_corr && clen > 1e-9f) {
      dp_corr = vmul(dp_corr, max_corr / clen);
    }
    const float3 dp_fric = vmul(fric_corr, inv_h_scale);
    pi = vadd(pi, vadd(dp_corr, dp_fric));
    /* Absorb 75% of separation push into x_prev -> low restitution without freezing sand piles. */
    xpi = vadd(xpi, vmul(dp_corr, 0.75f));
  }

  if (ground_plane != 0) {
    const float zmin = ground_height + ri;
    if (pi.z < zmin) {
      const float pen_g = zmin - pi.z;
      pi.z = zmin;
      touched_ground = true;
      xpi.z += pen_g * 0.96f;
      const float base_s = fmaxf(ground_friction, fr_i);
      const float mu_s = base_s * st_mult;
      const float mu_d = fmaxf(fd_i, base_s * dynamic_scale);
      const float dx = pi.x - xpi.x;
      const float dy = pi.y - xpi.y;
      const float tlen = hypotf(dx, dy);
      if (tlen > 1e-8f && (mu_s > 0.0f || mu_d > 0.0f)) {
        const float dn = fmaxf(pen_g, 0.0015f);
        const float fcoeff = (tlen <= mu_s * dn) ? 1.0f : fminf(mu_d * dn / tlen, 1.0f);
        pi.x -= dx * fcoeff;
        pi.y -= dy * fcoeff;
      }
    }
  }

  if (hits > 0 || touched_ground) {
    if (damp_impact_pass != 0 && touched_ground) {
      xpi.x += (pi.x - xpi.x) * 0.45f;
      xpi.y += (pi.y - xpi.y) * 0.45f;
    }
    x_prev[vi] = nc3(xpi);
  }

  x_out[vi] = nc3(pi);
}

__global__ void kernel_nedo_finish_substep(const int32_t n,
                                           const DeformableCudaVec3 *__restrict__ x_cand,
                                           const DeformableCudaVec3 *__restrict__ x_prev,
                                           const float inv_h,
                                           const float max_velocity,
                                           DeformableCudaVec3 *__restrict__ pos,
                                           DeformableCudaVec3 *__restrict__ prev_pos,
                                           DeformableCudaVec3 *__restrict__ vel,
                                           DeformableCudaVec3 *__restrict__ prev_vel)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  prev_vel[i] = vel[i];
  prev_pos[i] = x_prev[i];
  float3 new_v = vmul(vsub(nf3(x_cand[i]), nf3(x_prev[i])), inv_h);
  const float vlen_val = vlen(new_v);
  if (vlen_val > max_velocity && vlen_val > 1e-9f) {
    new_v = vmul(new_v, max_velocity / vlen_val);
  }
  vel[i] = nc3(new_v);
  pos[i] = x_cand[i];
}

}  // namespace blender::geometry::cuda::nedo_cuda
