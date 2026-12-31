/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "deformable_cuda.hh"

namespace blender::geometry::cuda {

/* -------------------------------------------------------------------- */
/** Device Vector & Symmetric 3x3 Algebra Helpers */

__device__ __forceinline__ float3 make_f3(const DeformableCudaVec3 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__device__ __forceinline__ float3 make_f3(const float4 &v)
{
  return make_float3(v.x, v.y, v.z);
}

__device__ __forceinline__ DeformableCudaVec3 to_cvec3(const float3 &v)
{
  return DeformableCudaVec3{v.x, v.y, v.z};
}

/** 16-byte per-frame dynamic parameters updated via async H2D before whole-frame CUDA Graph launch. */
struct DeformableCudaFrameParams {
  float sim_time;
  int32_t substep_counter_start;
  int32_t _pad0;
  int32_t _pad1;
};

/** GPU-internal hot collider triangle positions (36B vs 244B AoS; ~6.8x better L1 cache density). */
struct DevColTriPos {
  DeformableCudaVec3 p0, p1, p2;
};

/** GPU-internal cold collider triangle pseudo-normals (loaded ONCE for winning best_tri). */
struct DevColTriNormals {
  DeformableCudaVec3 n_face, n_face_prev;
  DeformableCudaVec3 n_e01, n_e12, n_e20;
  DeformableCudaVec3 n_v0, n_v1, n_v2;
  DeformableCudaVec3 n_e01_prev, n_e12_prev, n_e20_prev;
  DeformableCudaVec3 n_v0_prev, n_v1_prev, n_v2_prev;
};

__global__ void kernel_pack_pos_im_prev_r(const int32_t num_verts,
                                          const DeformableCudaVec3 *__restrict__ pos_in,
                                          const float *__restrict__ inv_mass,
                                          const float *__restrict__ radius,
                                          float4 *__restrict__ pos_im_out,
                                          float4 *__restrict__ prev_r_out,
                                          DeformableCudaVec3 *__restrict__ plast_pos_out)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const DeformableCudaVec3 p = pos_in[i];
  pos_im_out[i] = make_float4(p.x, p.y, p.z, inv_mass[i]);
  if (prev_r_out != nullptr) {
    prev_r_out[i] = make_float4(p.x, p.y, p.z, radius[i]);
  }
  if (plast_pos_out != nullptr) {
    plast_pos_out[i] = p;
  }
}

__global__ void kernel_unpack_pos_im(const int32_t num_verts,
                                     const float4 *__restrict__ pos_im_in,
                                     DeformableCudaVec3 *__restrict__ pos_out)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float4 p = pos_im_in[i];
  pos_out[i] = DeformableCudaVec3{p.x, p.y, p.z};
}

__global__ void kernel_unpack_collider_tris(const int32_t num_tris,
                                            const DeformableCudaColliderTri *__restrict__ src,
                                            DevColTriPos *__restrict__ pos_curr,
                                            DevColTriPos *__restrict__ pos_prev,
                                            DevColTriNormals *__restrict__ normals)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaColliderTri ct = src[ti];
  pos_curr[ti] = DevColTriPos{ct.p0_curr, ct.p1_curr, ct.p2_curr};
  pos_prev[ti] = DevColTriPos{ct.p0_prev, ct.p1_prev, ct.p2_prev};
  normals[ti] = DevColTriNormals{ct.n_face,
                                 ct.n_face_prev,
                                 ct.n_e01,
                                 ct.n_e12,
                                 ct.n_e20,
                                 ct.n_v0,
                                 ct.n_v1,
                                 ct.n_v2,
                                 ct.n_e01_prev,
                                 ct.n_e12_prev,
                                 ct.n_e20_prev,
                                 ct.n_v0_prev,
                                 ct.n_v1_prev,
                                 ct.n_v2_prev};
}

__device__ __forceinline__ float3 operator+(const float3 &a, const float3 &b)
{
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator-(const float3 &a, const float3 &b)
{
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator-(const float3 &a)
{
  return make_float3(-a.x, -a.y, -a.z);
}

__device__ __forceinline__ float3 operator*(const float3 &a, const float s)
{
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 operator*(const float s, const float3 &a)
{
  return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(const float3 &a, const float3 &b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross3(const float3 &a, const float3 &b)
{
  return make_float3(
      a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float len3(const float3 &a)
{
  return sqrtf(dot3(a, a));
}

__device__ __forceinline__ float3 norm3_safe(const float3 &a, const float3 &fallback)
{
  const float l2 = dot3(a, a);
  if (l2 > 1e-14f) {
    return a * rsqrtf(l2);
  }
  return fallback;
}

__device__ __forceinline__ float dev_wrap_angle(const float a)
{
  constexpr float TWO_PI = 6.28318530717958647692f;
  constexpr float INV_TWO_PI = 0.15915494309189533577f;
  return fmaf(-TWO_PI, rintf(a * INV_TWO_PI), a);
}

__device__ __forceinline__ void dev_atomic_max_pos_float(float *addr, const float val)
{
  if (val > 0.0f) {
    atomicMax(reinterpret_cast<uint32_t *>(addr), __float_as_uint(val));
  }
}

__device__ __forceinline__ void dev_atomic_or_u8(uint8_t *arr,
                                                 const int32_t idx,
                                                 const uint8_t val)
{
  if (val == 0) {
    return;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(arr + idx);
  const uint32_t shift = uint32_t((addr & 3u) * 8u);
  uint32_t *aligned_ptr = reinterpret_cast<uint32_t *>(addr & ~uintptr_t(3u));
  atomicOr(aligned_ptr, uint32_t(val) << shift);
}

__device__ __forceinline__ void dev_clamp_tri_weights(
    const float wa_in, const float wb_in, const float wc_in, float &wa_out, float &wb_out, float &wc_out)
{
  /* Prevent extreme UV-sphere pole inverse-mass ratios from blasting a single light vertex
   * 3x past a rigid bar during triangle-interior/collider-point push-out. */
  float wsum = 0.0f;
  int32_t wcnt = 0;
  if (wa_in > 0.0f) {
    wsum += wa_in;
    ++wcnt;
  }
  if (wb_in > 0.0f) {
    wsum += wb_in;
    ++wcnt;
  }
  if (wc_in > 0.0f) {
    wsum += wc_in;
    ++wcnt;
  }
  if (wcnt <= 1) {
    wa_out = wa_in;
    wb_out = wb_in;
    wc_out = wc_in;
    return;
  }
  const float wavg = wsum / float(wcnt);
  const float wlo = wavg * 0.35f;
  const float whi = wavg * 2.5f;
  wa_out = (wa_in > 0.0f) ? fminf(fmaxf(wa_in, wlo), whi) : 0.0f;
  wb_out = (wb_in > 0.0f) ? fminf(fmaxf(wb_in, wlo), whi) : 0.0f;
  wc_out = (wc_in > 0.0f) ? fminf(fmaxf(wc_in, wlo), whi) : 0.0f;
}

struct DevSymMat3 {
  float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f;
  float m11 = 0.0f, m12 = 0.0f, m22 = 0.0f;

  __device__ __forceinline__ void add_diag(const float d)
  {
    m00 += d;
    m11 += d;
    m22 += d;
  }

  __device__ __forceinline__ void add_outer(const float3 &v, const float s)
  {
    m00 += s * v.x * v.x;
    m01 += s * v.x * v.y;
    m02 += s * v.x * v.z;
    m11 += s * v.y * v.y;
    m12 += s * v.y * v.z;
    m22 += s * v.z * v.z;
  }
};

__device__ __forceinline__ float3 dev_solve_spd_3x3(const DevSymMat3 &H, const float3 &neg_g)
{
  /* Internal FP64 Cholesky prevents catastrophic FP32 r22 cancellation on tilted high-stiffness
   * (1e6..1e10) membrane Hessians, avoiding artificial 0.05*trace out-of-plane freezing! */
  const double h00 = double(H.m00);
  const double h01 = double(H.m01);
  const double h02 = double(H.m02);
  const double h11 = double(H.m11);
  const double h12 = double(H.m12);
  const double h22 = double(H.m22);
  const double trace = fmax(fabs(h00) + fabs(h11) + fabs(h22), 1e-12);
  const double eps = 1e-12 * trace;
  const double b0 = double(neg_g.x);
  const double b1 = double(neg_g.y);
  const double b2 = double(neg_g.z);

  double d0 = h00;
  double d1 = h11;
  double d2 = h22;

  for (int attempt = 0; attempt < 4; ++attempt) {
    if (d0 > eps) {
      const double l00 = sqrt(d0);
      const double inv_l00 = 1.0 / l00;
      const double l10 = h01 * inv_l00;
      const double l20 = h02 * inv_l00;
      const double r11 = d1 - l10 * l10;
      if (r11 > eps) {
        const double l11 = sqrt(r11);
        const double inv_l11 = 1.0 / l11;
        const double l21 = (h12 - l20 * l10) * inv_l11;
        const double r22 = d2 - l20 * l20 - l21 * l21;
        if (r22 > eps) {
          const double l22 = sqrt(r22);
          const double inv_l22 = 1.0 / l22;
          const double y0 = b0 * inv_l00;
          const double y1 = (b1 - l10 * y0) * inv_l11;
          const double y2 = (b2 - l20 * y0 - l21 * y1) * inv_l22;
          const double x2 = y2 * inv_l22;
          const double x1 = (y1 - l21 * x2) * inv_l11;
          const double x0 = (y0 - l10 * x1 - l20 * x2) * inv_l00;
          return make_float3(float(x0), float(x1), float(x2));
        }
      }
    }
    const double shift = (attempt == 0) ? (1e-5 * trace) :
                         (attempt == 1) ? (1e-3 * trace) :
                                          (5e-2 * trace);
    d0 = fmax(h00, 0.0) + shift;
    d1 = fmax(h11, 0.0) + shift;
    d2 = fmax(h22, 0.0) + shift;
  }
  return make_float3(
      float(b0 / fmax(d0, eps)), float(b1 / fmax(d1, eps)), float(b2 / fmax(d2, eps)));
}

/* -------------------------------------------------------------------- */
/** Closed-Form 3x2 SVD for Compression-Stable Isotropic Corotated Cloth */

__device__ __forceinline__ void dev_svd_3x2(const float3 &f0,
                                            const float3 &f1,
                                            float &r_s0,
                                            float &r_s1,
                                            float &r_cv,
                                            float &r_sv,
                                            float3 &r_u0,
                                            float3 &r_u1)
{
  const float a = dot3(f0, f0);
  const float b = dot3(f0, f1);
  const float c = dot3(f1, f1);
  const float tr = a + c;
  const float diff = a - c;
  const float disc = sqrtf(fmaxf(diff * diff + 4.0f * b * b, 0.0f));
  const float lam0 = fmaxf(0.5f * (tr + disc), 0.0f);
  const float lam1 = fmaxf(0.5f * (tr - disc), 0.0f);
  r_s0 = sqrtf(lam0);
  r_s1 = sqrtf(lam1);

  float theta = 0.0f;
  if (fabsf(b) > 1e-12f || diff < 0.0f) {
    theta = 0.5f * atan2f(2.0f * b, diff);
  }
  r_cv = cosf(theta);
  r_sv = sinf(theta);

  const float3 fv0 = f0 * r_cv + f1 * r_sv;
  const float3 fv1 = f1 * r_cv - f0 * r_sv;
  r_u0 = (r_s0 > 1e-5f) ? (fv0 * (1.0f / r_s0)) : make_float3(0.0f, 0.0f, 0.0f);
  r_u1 = (r_s1 > 1e-5f) ? (fv1 * (1.0f / r_s1)) : make_float3(0.0f, 0.0f, 0.0f);
}

/* -------------------------------------------------------------------- */
/** Exact Closest-Point on Triangle with Voronoi Feature ID & Segment CCD */

/* Feature IDs: 0=v0, 1=v1, 2=v2, 3=edge01, 4=edge12, 5=edge20, 6=face interior. */
__device__ __forceinline__ float3 dev_closest_point_tri_feat(const float3 &p,
                                                             const float3 &a,
                                                             const float3 &b,
                                                             const float3 &c,
                                                             float3 &r_bary,
                                                             int32_t &r_feat)
{
  const float3 ab = b - a;
  const float3 ac = c - a;
  const float3 ap = p - a;
  const float d1 = dot3(ab, ap);
  const float d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = make_float3(1.0f, 0.0f, 0.0f);
    r_feat = 0;
    return a;
  }
  const float3 bp = p - b;
  const float d3 = dot3(ab, bp);
  const float d4 = dot3(ac, bp);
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
    return a + ab * v;
  }
  const float3 cp = p - c;
  const float d5 = dot3(ab, cp);
  const float d6 = dot3(ac, cp);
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
    return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1e-12f);
    r_bary = make_float3(0.0f, 1.0f - w, w);
    r_feat = 4;
    return b + (c - b) * w;
  }
  const float denom = 1.0f / fmaxf(va + vb + vc, 1e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = make_float3(1.0f - v - w, v, w);
  r_feat = 6;
  return a + ab * v + ac * w;
}

__device__ __forceinline__ float3 dev_pseudo_normal_cold(const DevColTriNormals &cn,
                                                         const int32_t feat)
{
  switch (feat) {
    case 0:
      return make_f3(cn.n_v0);
    case 1:
      return make_f3(cn.n_v1);
    case 2:
      return make_f3(cn.n_v2);
    case 3:
      return make_f3(cn.n_e01);
    case 4:
      return make_f3(cn.n_e12);
    case 5:
      return make_f3(cn.n_e20);
    default:
      return make_f3(cn.n_face);
  }
}

__device__ __forceinline__ float3 dev_pseudo_normal_interp_cold(const DevColTriNormals &cn,
                                                                const int32_t feat,
                                                                const float substep_t)
{
  float3 n0, n1;
  switch (feat) {
    case 0:
      n0 = make_f3(cn.n_v0_prev);
      n1 = make_f3(cn.n_v0);
      break;
    case 1:
      n0 = make_f3(cn.n_v1_prev);
      n1 = make_f3(cn.n_v1);
      break;
    case 2:
      n0 = make_f3(cn.n_v2_prev);
      n1 = make_f3(cn.n_v2);
      break;
    case 3:
      n0 = make_f3(cn.n_e01_prev);
      n1 = make_f3(cn.n_e01);
      break;
    case 4:
      n0 = make_f3(cn.n_e12_prev);
      n1 = make_f3(cn.n_e12);
      break;
    case 5:
      n0 = make_f3(cn.n_e20_prev);
      n1 = make_f3(cn.n_e20);
      break;
    default:
      n0 = make_f3(cn.n_face_prev);
      n1 = make_f3(cn.n_face);
      break;
  }
  return norm3_safe(n0 * (1.0f - substep_t) + n1 * substep_t, n1);
}

__device__ __forceinline__ float3 dev_pseudo_normal(const DeformableCudaColliderTri &ct,
                                                    const int32_t feat)
{
  switch (feat) {
    case 0:
      return make_f3(ct.n_v0);
    case 1:
      return make_f3(ct.n_v1);
    case 2:
      return make_f3(ct.n_v2);
    case 3:
      return make_f3(ct.n_e01);
    case 4:
      return make_f3(ct.n_e12);
    case 5:
      return make_f3(ct.n_e20);
    default:
      return make_f3(ct.n_face);
  }
}

__device__ __forceinline__ float3 dev_pseudo_normal_interp(const DeformableCudaColliderTri &ct,
                                                           const int32_t feat,
                                                           const float substep_t)
{
  float3 n0, n1;
  switch (feat) {
    case 0:
      n0 = make_f3(ct.n_v0_prev);
      n1 = make_f3(ct.n_v0);
      break;
    case 1:
      n0 = make_f3(ct.n_v1_prev);
      n1 = make_f3(ct.n_v1);
      break;
    case 2:
      n0 = make_f3(ct.n_v2_prev);
      n1 = make_f3(ct.n_v2);
      break;
    case 3:
      n0 = make_f3(ct.n_e01_prev);
      n1 = make_f3(ct.n_e01);
      break;
    case 4:
      n0 = make_f3(ct.n_e12_prev);
      n1 = make_f3(ct.n_e12);
      break;
    case 5:
      n0 = make_f3(ct.n_e20_prev);
      n1 = make_f3(ct.n_e20);
      break;
    default:
      n0 = make_f3(ct.n_face_prev);
      n1 = make_f3(ct.n_face);
      break;
  }
  return norm3_safe(n0 * (1.0f - substep_t) + n1 * substep_t, n1);
}

__device__ __forceinline__ void dev_block_add_contacts(int32_t local_count,
                                                       int32_t *contact_counter)
{
  if (!contact_counter) {
    return;
  }
  const unsigned mask = __activemask();
  /* Warp-level reduction using shuffle (works even on divergent exit paths). */
  int32_t sum = local_count;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(mask, sum, offset);
  }
  const int lane = threadIdx.x & 31;
  /* Lowest active lane performs one atomic per warp (32x fewer global atomics!). */
  const int leader = __ffs(mask) - 1;
  if (lane == leader && sum > 0) {
    atomicAdd(contact_counter, sum);
  }
}

__device__ __forceinline__ bool dev_segment_intersects_tri(const float3 &orig,
                                                           const float3 &dir,
                                                           const float3 &v0,
                                                           const float3 &v1,
                                                           const float3 &v2,
                                                           float &r_t)
{
  const float3 e1 = v1 - v0;
  const float3 e2 = v2 - v0;
  const float3 pvec = cross3(dir, e2);
  const float det = dot3(e1, pvec);
  if (fabsf(det) < 1e-10f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  const float3 tvec = orig - v0;
  const float u = dot3(tvec, pvec) * inv_det;
  if (u < -1e-4f || u > 1.0001f) {
    return false;
  }
  const float3 qvec = cross3(tvec, e1);
  const float v = dot3(dir, qvec) * inv_det;
  if (v < -1e-4f || u + v > 1.0001f) {
    return false;
  }
  const float t = dot3(e2, qvec) * inv_det;
  if (t >= 0.0f && t <= 1.0f) {
    r_t = t;
    return true;
  }
  return false;
}

__device__ __forceinline__ float dev_point_aabb_dist2(const float3 &p,
                                                      const DeformableCudaBvhNode &n)
{
  const float dx = fmaxf(fmaxf(n.bmin_x - p.x, 0.0f), p.x - n.bmax_x);
  const float dy = fmaxf(fmaxf(n.bmin_y - p.y, 0.0f), p.y - n.bmax_y);
  const float dz = fmaxf(fmaxf(n.bmin_z - p.z, 0.0f), p.z - n.bmax_z);
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ bool dev_seg_aabb_hit(const float3 &p0,
                                                 const float3 &p1,
                                                 const DeformableCudaBvhNode &n,
                                                 const float pad)
{
  const float smin_x = fminf(p0.x, p1.x) - pad;
  const float smax_x = fmaxf(p0.x, p1.x) + pad;
  if (smax_x < n.bmin_x || smin_x > n.bmax_x) {
    return false;
  }
  const float smin_y = fminf(p0.y, p1.y) - pad;
  const float smax_y = fmaxf(p0.y, p1.y) + pad;
  if (smax_y < n.bmin_y || smin_y > n.bmax_y) {
    return false;
  }
  const float smin_z = fminf(p0.z, p1.z) - pad;
  const float smax_z = fmaxf(p0.z, p1.z) + pad;
  if (smax_z < n.bmin_z || smin_z > n.bmax_z) {
    return false;
  }
  return true;
}

constexpr int32_t BVH_SMEM_STACK_DEPTH = 48;
constexpr int32_t BVH_COL_BLOCK = 128;

/** Iterative BVH closest-triangle query (0B LMEM via shared-memory stack + Hot/Cold ColliderTri!). */
__device__ __forceinline__ int32_t dev_bvh_closest_tri_smem(
    const float3 &p,
    const float substep_t,
    const float max_dist2,
    const DeformableCudaColliderMeta &meta,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK],
    float3 &r_cp,
    float3 &r_pseudo_n,
    float &r_dist2,
    float3 *r_bary = nullptr)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  const int32_t tid = int32_t(threadIdx.x);
  int32_t sp = 0;
  s_stack[sp++][tid] = meta.bvh_root;

  float best_d2 = max_dist2;
  int32_t best_tri = -1;
  int32_t best_feat = 6;
  float3 best_cp = p;
  float3 best_bary = make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);

  while (sp > 0) {
    const int32_t ni = s_stack[--sp][tid];
    const DeformableCudaBvhNode node = bvh_nodes[ni];
    if (dev_point_aabb_dist2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const DevColTriPos pc = col_pos_curr[ti];
        float3 a, b, c;
        if (meta.is_static) {
          a = make_f3(pc.p0);
          b = make_f3(pc.p1);
          c = make_f3(pc.p2);
        }
        else {
          const DevColTriPos pp = col_pos_prev[ti];
          const float om = 1.0f - substep_t;
          a = make_f3(pp.p0) * om + make_f3(pc.p0) * substep_t;
          b = make_f3(pp.p1) * om + make_f3(pc.p1) * substep_t;
          c = make_f3(pp.p2) * om + make_f3(pc.p2) * substep_t;
        }
        float3 bary;
        int32_t feat = 6;
        const float3 cp = dev_closest_point_tri_feat(p, a, b, c, bary, feat);
        const float3 diff = p - cp;
        const float d2 = dot3(diff, diff);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_feat = feat;
          best_cp = cp;
          best_bary = bary;
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      const float dl = dev_point_aabb_dist2(p, bvh_nodes[left]);
      const float dr = dev_point_aabb_dist2(p, bvh_nodes[right]);
      if (dl <= dr) {
        if (dr <= best_d2 && sp < BVH_SMEM_STACK_DEPTH) {
          s_stack[sp++][tid] = right;
        }
        if (dl <= best_d2) {
          if (sp < BVH_SMEM_STACK_DEPTH) {
            s_stack[sp++][tid] = left;
          }
          else {
            s_stack[BVH_SMEM_STACK_DEPTH - 1][tid] = left;
          }
        }
      }
      else {
        if (dl <= best_d2 && sp < BVH_SMEM_STACK_DEPTH) {
          s_stack[sp++][tid] = left;
        }
        if (dr <= best_d2) {
          if (sp < BVH_SMEM_STACK_DEPTH) {
            s_stack[sp++][tid] = right;
          }
          else {
            s_stack[BVH_SMEM_STACK_DEPTH - 1][tid] = right;
          }
        }
      }
    }
  }

  float3 best_pn = make_float3(0.0f, 0.0f, 1.0f);
  if (best_tri >= 0) {
    const DevColTriNormals cn = col_normals[best_tri];
    if (!meta.is_static) {
      if (best_feat == 6) {
        const DevColTriPos pc = col_pos_curr[best_tri];
        const DevColTriPos pp = col_pos_prev[best_tri];
        const float om = 1.0f - substep_t;
        const float3 a = make_f3(pp.p0) * om + make_f3(pc.p0) * substep_t;
        const float3 b = make_f3(pp.p1) * om + make_f3(pc.p1) * substep_t;
        const float3 c = make_f3(pp.p2) * om + make_f3(pc.p2) * substep_t;
        best_pn = norm3_safe(cross3(b - a, c - a), make_f3(cn.n_face));
      }
      else {
        best_pn = dev_pseudo_normal_interp_cold(cn, best_feat, substep_t);
      }
    }
    else {
      best_pn = dev_pseudo_normal_cold(cn, best_feat);
    }
  }

  r_cp = best_cp;
  r_pseudo_n = best_pn;
  r_dist2 = best_d2;
  if (r_bary != nullptr) {
    *r_bary = best_bary;
  }
  return best_tri;
}

/** Swept segment vs mesh BVH check (0B LMEM via shared-memory stack + Hot/Cold ColliderTri!). */
__device__ __forceinline__ int32_t dev_bvh_segment_hit_smem(
    const float3 &p_prev,
    const float3 &p_curr,
    const float substep_t,
    const float pad,
    const DeformableCudaColliderMeta &meta,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK],
    float &r_t,
    float3 &r_hit_n,
    const float inv_sub = 0.0f,
    float3 *r_hit_pt = nullptr)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  const int32_t tid = int32_t(threadIdx.x);
  const float3 dir_world = p_curr - p_prev;
  int32_t sp = 0;
  s_stack[sp++][tid] = meta.bvh_root;

  float best_t = 2.0f;
  int32_t best_tri = -1;
  float3 best_n = make_float3(0.0f, 0.0f, 1.0f);
  float3 best_pt = p_curr;

  while (sp > 0) {
    const int32_t ni = s_stack[--sp][tid];
    const DeformableCudaBvhNode node = bvh_nodes[ni];
    if (!dev_seg_aabb_hit(p_prev, p_curr, node, pad)) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const DevColTriPos pc = col_pos_curr[ti];
        const float3 p0_c = make_f3(pc.p0);
        const float3 p1_c = make_f3(pc.p1);
        const float3 p2_c = make_f3(pc.p2);
        float3 a = p0_c, b = p1_c, c = p2_c;
        float3 seg_start = p_prev;
        float3 seg_dir = dir_world;
        if (!meta.is_static) {
          const DevColTriPos pp = col_pos_prev[ti];
          const float3 p0_p = make_f3(pp.p0);
          const float3 p1_p = make_f3(pp.p1);
          const float3 p2_p = make_f3(pp.p2);
          const float om = 1.0f - substep_t;
          a = p0_p * om + p0_c * substep_t;
          b = p1_p * om + p1_c * substep_t;
          c = p2_p * om + p2_c * substep_t;
          if (inv_sub > 0.0f) {
            const float3 tri_disp = ((p0_c - p0_p) + (p1_c - p1_p) + (p2_c - p2_p)) *
                                    (inv_sub * (1.0f / 3.0f));
            seg_start = p_prev + tri_disp;
            seg_dir = p_curr - seg_start;
          }
        }
        const float3 cr = cross3(b - a, c - a);
        const float cr2 = dot3(cr, cr);
        const float3 fn =
            (cr2 > 1e-14f) ? (cr * rsqrtf(cr2)) : make_f3(col_normals[ti].n_face);
        if (meta.is_closed && dot3(seg_dir, fn) >= 0.0f) {
          continue;
        }
        float t_hit = 2.0f;
        if (dev_segment_intersects_tri(seg_start, seg_dir, a, b, c, t_hit) && t_hit < best_t) {
          best_t = t_hit;
          best_tri = ti;
          best_n = fn;
          best_pt = seg_start + seg_dir * t_hit;
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      if (sp + 2 <= BVH_SMEM_STACK_DEPTH) {
        s_stack[sp++][tid] = right;
        s_stack[sp++][tid] = left;
      }
    }
  }
  r_t = best_t;
  r_hit_n = best_n;
  if (r_hit_pt != nullptr) {
    *r_hit_pt = best_pt;
  }
  return best_tri;
}

/** Iterative BVH closest-triangle query (closest-first stack order). */
__device__ inline int32_t dev_bvh_closest_tri(const float3 &p,
                                              const float substep_t,
                                              const float max_dist2,
                                              const DeformableCudaColliderMeta &meta,
                                              const DeformableCudaBvhNode *bvh_nodes,
                                              const DeformableCudaColliderTri *colliders,
                                              float3 &r_cp,
                                              float3 &r_pseudo_n,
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

  while (sp > 0) {
    const int32_t ni = stack[--sp];
    const DeformableCudaBvhNode node = bvh_nodes[ni];
    if (dev_point_aabb_dist2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const DeformableCudaColliderTri ct = colliders[ti];
        const float3 a = meta.is_static ?
                             make_f3(ct.p0_curr) :
                             (make_f3(ct.p0_prev) * (1.0f - substep_t) +
                              make_f3(ct.p0_curr) * substep_t);
        const float3 b = meta.is_static ?
                             make_f3(ct.p1_curr) :
                             (make_f3(ct.p1_prev) * (1.0f - substep_t) +
                              make_f3(ct.p1_curr) * substep_t);
        const float3 c = meta.is_static ?
                             make_f3(ct.p2_curr) :
                             (make_f3(ct.p2_prev) * (1.0f - substep_t) +
                              make_f3(ct.p2_curr) * substep_t);
        float3 bary;
        int32_t feat = 6;
        const float3 cp = dev_closest_point_tri_feat(p, a, b, c, bary, feat);
        const float3 diff = p - cp;
        const float d2 = dot3(diff, diff);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_cp = cp;
          if (!meta.is_static) {
            if (feat == 6) {
              best_pn = norm3_safe(cross3(b - a, c - a), make_f3(ct.n_face));
            }
            else {
              best_pn = dev_pseudo_normal_interp(ct, feat, substep_t);
            }
          }
          else {
            best_pn = dev_pseudo_normal(ct, feat);
          }
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      const float dl = dev_point_aabb_dist2(p, bvh_nodes[left]);
      const float dr = dev_point_aabb_dist2(p, bvh_nodes[right]);
      /* Push farther child first so closer child pops first. */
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
  r_pseudo_n = best_pn;
  r_dist2 = best_d2;
  return best_tri;
}

/** Swept segment vs mesh BVH check (with Galilean relative motion for animated colliders!). */
__device__ inline int32_t dev_bvh_segment_hit(const float3 &p_prev,
                                              const float3 &p_curr,
                                              const float substep_t,
                                              const float pad,
                                              const DeformableCudaColliderMeta &meta,
                                              const DeformableCudaBvhNode *bvh_nodes,
                                              const DeformableCudaColliderTri *colliders,
                                              float &r_t,
                                              float3 &r_hit_n,
                                              const float inv_sub = 0.0f,
                                              float3 *r_hit_pt = nullptr)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  const float3 dir_world = p_curr - p_prev;
  int32_t stack[64];
  int32_t sp = 0;
  stack[sp++] = meta.bvh_root;

  float best_t = 2.0f;
  int32_t best_tri = -1;
  float3 best_n = make_float3(0.0f, 0.0f, 1.0f);
  float3 best_pt = p_curr;

  while (sp > 0) {
    const int32_t ni = stack[--sp];
    const DeformableCudaBvhNode node = bvh_nodes[ni];
    /* Note: node bounds the full swept [prev, curr] collider triangle, so world-space
     * [p_prev, p_curr] intersects node whenever particle and moving triangle cross! */
    if (!dev_seg_aabb_hit(p_prev, p_curr, node, pad)) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const DeformableCudaColliderTri ct = colliders[ti];
        const float3 p0_p = make_f3(ct.p0_prev);
        const float3 p1_p = make_f3(ct.p1_prev);
        const float3 p2_p = make_f3(ct.p2_prev);
        const float3 p0_c = make_f3(ct.p0_curr);
        const float3 p1_c = make_f3(ct.p1_curr);
        const float3 p2_c = make_f3(ct.p2_curr);
        const float3 a = meta.is_static ? p0_c : (p0_p * (1.0f - substep_t) + p0_c * substep_t);
        const float3 b = meta.is_static ? p1_c : (p1_p * (1.0f - substep_t) + p1_c * substep_t);
        const float3 c = meta.is_static ? p2_c : (p2_p * (1.0f - substep_t) + p2_c * substep_t);
        float3 seg_start = p_prev;
        float3 seg_dir = dir_world;
        if (!meta.is_static && inv_sub > 0.0f) {
          const float3 tri_disp = ((p0_c - p0_p) + (p1_c - p1_p) + (p2_c - p2_p)) *
                                  (inv_sub * (1.0f / 3.0f));
          seg_start = p_prev + tri_disp;
          seg_dir = p_curr - seg_start;
        }
        const float3 fn = norm3_safe(cross3(b - a, c - a), make_f3(ct.n_face));
        if (meta.is_closed && dot3(seg_dir, fn) >= 0.0f) {
          /* Exterior closed-collider CCD only catches inward-entering trajectories! */
          continue;
        }
        float t_hit = 2.0f;
        if (dev_segment_intersects_tri(seg_start, seg_dir, a, b, c, t_hit) && t_hit < best_t) {
          best_t = t_hit;
          best_tri = ti;
          best_n = fn;
          best_pt = seg_start + seg_dir * t_hit;
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      if (sp + 2 <= 64) {
        stack[sp++] = right;
        stack[sp++] = left;
      }
    }
  }
  r_t = best_t;
  r_hit_n = best_n;
  if (r_hit_pt != nullptr) {
    *r_hit_pt = best_pt;
  }
  return best_tri;
}

__device__ __forceinline__ bool dev_sample_sdf(const float3 &p,
                                               const DeformableCudaColliderMeta &meta,
                                               const float *sdf_data,
                                               float &r_val)
{
  if (meta.sdf_offset < 0 || meta.sdf_nx < 2 || meta.sdf_ny < 2 || meta.sdf_nz < 2) {
    return false;
  }
  float3 q = p;
  if (meta.sdf_has_rigid_xform) {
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
  const float c000 = base[0];
  const float c100 = base[1];
  const float c010 = base[sx];
  const float c110 = base[sx + 1];
  const float c001 = base[sxy];
  const float c101 = base[sxy + 1];
  const float c011 = base[sxy + sx];
  const float c111 = base[sxy + sx + 1];
  const float c00 = c000 + (c100 - c000) * tx;
  const float c10 = c010 + (c110 - c010) * tx;
  const float c01 = c001 + (c101 - c001) * tx;
  const float c11 = c011 + (c111 - c011) * tx;
  const float c0 = c00 + (c10 - c00) * ty;
  const float c1 = c01 + (c11 - c01) * ty;
  r_val = c0 + (c1 - c0) * tz;
  return true;
}

/* -------------------------------------------------------------------- */
/** Spatial Hash Helper & Prefix Sum Kernels */

__device__ __forceinline__ uint32_t dev_hash_cell(const int32_t cx,
                                                  const int32_t cy,
                                                  const int32_t cz,
                                                  const uint32_t table_mask)
{
  uint32_t h = (uint32_t(cx) * 73856093u) ^ (uint32_t(cy) * 19349663u) ^
               (uint32_t(cz) * 83492791u);
  h ^= (h >> 13);
  h *= 1274126177u;
  h ^= (h >> 16);
  return h & table_mask;
}

__global__ void kernel_scan_block(const int32_t n,
                                  const int32_t *in_data,
                                  int32_t *out_data,
                                  int32_t *block_sums)
{
  /* Blelloch exclusive scan: blockDim.x = 512, processes 1024 elements per block. */
  __shared__ int32_t s_data[1024];
  const int32_t tid = threadIdx.x;
  const int32_t block_offset = blockIdx.x * 1024;
  const int32_t i0 = block_offset + tid;
  const int32_t i1 = block_offset + tid + 512;

  s_data[tid] = (i0 < n) ? in_data[i0] : 0;
  s_data[tid + 512] = (i1 < n) ? in_data[i1] : 0;
  __syncthreads();

  /* Up-sweep (reduce). */
  int32_t offset = 1;
  for (int32_t d = 512; d > 0; d >>= 1) {
    if (tid < d) {
      const int32_t ai = offset * (2 * tid + 1) - 1;
      const int32_t bi = offset * (2 * tid + 2) - 1;
      s_data[bi] += s_data[ai];
    }
    offset <<= 1;
    __syncthreads();
  }

  if (tid == 0) {
    if (block_sums) {
      block_sums[blockIdx.x] = s_data[1023];
    }
    s_data[1023] = 0;
  }
  __syncthreads();

  /* Down-sweep. */
  for (int32_t d = 1; d < 1024; d <<= 1) {
    offset >>= 1;
    if (tid < d) {
      const int32_t ai = offset * (2 * tid + 1) - 1;
      const int32_t bi = offset * (2 * tid + 2) - 1;
      const int32_t tmp = s_data[ai];
      s_data[ai] = s_data[bi];
      s_data[bi] += tmp;
    }
    __syncthreads();
  }

  if (i0 < n) {
    out_data[i0] = s_data[tid];
  }
  if (i1 < n) {
    out_data[i1] = s_data[tid + 512];
  }
}

__global__ void kernel_scan_add_block_offsets(const int32_t n,
                                              int32_t *out_data,
                                              const int32_t *block_offsets)
{
  const int32_t block_offset = blockIdx.x * 1024;
  const int32_t add_val = block_offsets[blockIdx.x];
  const int32_t i0 = block_offset + threadIdx.x;
  const int32_t i1 = block_offset + threadIdx.x + 512;
  if (i0 < n) {
    out_data[i0] += add_val;
  }
  if (i1 < n) {
    out_data[i1] += add_val;
  }
}

/* -------------------------------------------------------------------- */
/** GPU Closed-Collider 3D SDF Builder & Side Initialization */

__global__ __launch_bounds__(128, 4) void kernel_build_collider_sdf(
    const DeformableCudaColliderMeta meta,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    float *__restrict__ sdf_out)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = meta.sdf_nx * meta.sdf_ny * meta.sdf_nz;
  if (idx >= total) {
    return;
  }
  const int32_t iz = idx / (meta.sdf_nx * meta.sdf_ny);
  const int32_t rem = idx - iz * meta.sdf_nx * meta.sdf_ny;
  const int32_t iy = rem / meta.sdf_nx;
  const int32_t ix = rem - iy * meta.sdf_nx;
  const float3 p = make_float3(meta.sdf_origin.x + float(ix) / meta.sdf_inv_step.x,
                               meta.sdf_origin.y + float(iy) / meta.sdf_inv_step.y,
                               meta.sdf_origin.z + float(iz) / meta.sdf_inv_step.z);
  float3 cp, pn;
  float dist2 = 1e30f;
  const int32_t tri = dev_bvh_closest_tri_smem(
      p, 1.0f, 1e30f, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, dist2);
  float val = 1e6f;
  if (tri >= 0) {
    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    val = (!meta.is_closed || dot3(p - cp, pn) >= 0.0f) ? dist : -dist;
  }
  sdf_out[meta.sdf_offset + idx] = val;
}

__global__ __launch_bounds__(128, 4) void kernel_init_collider_sides(
    const int32_t num_verts,
    const int32_t num_metas,
    const float4 *__restrict__ pos_im,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    uint32_t *__restrict__ inside_mask)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float3 p = make_f3(pos_im[vi]);
  uint32_t mask = 0u;
  const int32_t limit = (num_metas < 32) ? num_metas : 32;
  for (int32_t k = 0; k < limit; ++k) {
    const DeformableCudaColliderMeta meta = metas[k];
    if (!meta.is_closed) {
      continue;
    }
    if (p.x < meta.aabb_min.x || p.x > meta.aabb_max.x || p.y < meta.aabb_min.y ||
        p.y > meta.aabb_max.y || p.z < meta.aabb_min.z || p.z > meta.aabb_max.z)
    {
      continue;
    }
    float3 cp, pn;
    float d2 = 1e30f;
    const int32_t tri = dev_bvh_closest_tri_smem(
        p, 1.0f, 1e30f, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, d2);
    if (tri >= 0) {
      const float dist = sqrtf(fmaxf(d2, 0.0f));
      const float sd = (dot3(p - cp, pn) >= 0.0f) ? dist : -dist;
      /* Only lock particle inside a closed shell if genuinely deep inside (avoids sucking
       * grazing surface vertices inward on Frame 0!). */
      if (sd < -(meta.thickness + 0.003f)) {
        mask |= (1u << uint32_t(k));
      }
    }
  }
  inside_mask[vi] = mask;
}

/* -------------------------------------------------------------------- */
/** Forces, Prediction, and Aero Wind */

__device__ __forceinline__ float3 dev_curl_turbulence(const float3 &p,
                                                      const float scale,
                                                      const float t)
{
  const float x = p.x * scale + t;
  const float y = p.y * scale - 0.7f * t;
  const float z = p.z * scale + 0.5f * t;
  return make_float3(sinf(y) * cosf(z) - cosf(y) * sinf(x),
                     sinf(z) * cosf(x) - cosf(z) * sinf(y),
                     sinf(x) * cosf(y) - cosf(x) * sinf(z));
}

__global__ void kernel_predict_and_forces(const int32_t num_verts,
                                          const float h,
                                          const float sim_time,
                                          const DeformableCudaParams params,
                                          const int32_t *body_id,
                                          const int32_t num_extra_forces,
                                          const DeformableCudaForce *extra_forces,
                                          DeformableCudaVec3 *pos,
                                          DeformableCudaVec3 *prev_pos,
                                          DeformableCudaVec3 *x_tilde,
                                          DeformableCudaVec3 *vel,
                                          const float *inv_mass,
                                          uint8_t *in_contact)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  in_contact[i] = 0;
  const float3 x0 = make_f3(pos[i]);
  prev_pos[i] = pos[i];
  const float im = inv_mass[i];
  if (im <= 0.0f) {
    x_tilde[i] = pos[i];
    return;
  }
  float3 v = make_f3(vel[i]);
  float3 acc = make_f3(params.gravity) + make_f3(params.custom_force);
  if (params.turbulence_strength > 0.0f) {
    acc = acc + dev_curl_turbulence(x0, params.turbulence_scale, sim_time * params.turbulence_speed) *
                    params.turbulence_strength;
  }
  if (num_extra_forces > 0 && extra_forces != nullptr) {
    const int32_t bid = body_id ? body_id[i] : -1;
    for (int32_t fi = 0; fi < num_extra_forces; ++fi) {
      const DeformableCudaForce &ef = extra_forces[fi];
      if (ef.body_id_filter >= 0 && ef.body_id_filter != bid) {
        continue;
      }
      const float3 rel = x0 - make_f3(ef.center);
      const float dist = len3(rel);
      float w = 1.0f;
      if (ef.falloff_radius > 1e-5f) {
        if (dist >= ef.falloff_radius) {
          continue;
        }
        const float u = 1.0f - dist / ef.falloff_radius;
        w = u * u * (3.0f - 2.0f * u);
      }
      if (ef.kind == 0) {
        /* Tag-filtered Gravity. */
        acc = acc + make_f3(ef.vec) * w;
      }
      else if (ef.kind == 1) {
        /* Tag-filtered Turbulence. */
        acc = acc + dev_curl_turbulence(x0, ef.scale, sim_time * ef.speed) * (ef.strength * w);
      }
      else if (ef.kind == 2) {
        /* Vortex swirl around axis + optional inward suction (matches kernel_xpbd_integrate!). */
        const float3 ax = norm3_safe(make_f3(ef.axis), make_float3(0.0f, 0.0f, 1.0f));
        const float3 radial = rel - ax * dot3(rel, ax);
        const float rlen = len3(radial);
        if (rlen > 1e-5f) {
          const float3 rdir = radial * (1.0f / rlen);
          const float3 tang = cross3(ax, rdir);
          const float core = rlen / (rlen + 0.15f);
          acc = acc + tang * (ef.strength * w * core) - rdir * (ef.pull_strength * w * core);
        }
      }
      else if (ef.kind == 3) {
        /* Radial Push (+) / Attractor (-). */
        const float3 rdir = (dist > 1e-5f) ? (rel * (1.0f / dist)) : make_float3(0.0f, 0.0f, 1.0f);
        const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
        acc = acc + rdir * (ef.strength * w * soft);
      }
      else if (ef.kind == 4) {
        /* Localized / Global Velocity Drag. */
        const float d_scale = 1.0f / (1.0f + fmaxf(ef.strength * w, 0.0f) * h);
        v = v * d_scale;
      }
      else if (ef.kind == 5) {
        /* Tag-filtered Custom Acceleration. */
        acc = acc + make_f3(ef.vec) * w;
      }
    }
  }
  if (params.air_resistance > 0.0f) {
    const float3 v_rel = v - make_f3(params.wind_velocity);
    const float v_mag = len3(v_rel);
    const float drag_scale = 1.0f / (1.0f + params.air_resistance * v_mag * h);
    v = make_f3(params.wind_velocity) + v_rel * drag_scale;
  }
  vel[i] = to_cvec3(v);
  const float3 y = x0 + v * h + acc * (h * h);
  x_tilde[i] = to_cvec3(y);
  /* Full symplectic prediction (warm_start = 1.0 for grains/free particles, blended for stiff FEM). */
  const float ws = fmaxf(params.warm_start_factor, 0.85f);
  pos[i] = to_cvec3(x0 + v * h + acc * (ws * h * h));
}

__global__ void kernel_aero_wind(const int32_t num_tris,
                                 const float h,
                                 const DeformableCudaParams params,
                                 const DeformableCudaClothTri *tris,
                                 const DeformableCudaVec3 *pos,
                                 const DeformableCudaVec3 *vel,
                                 const float *inv_mass,
                                 DeformableCudaVec3 *x_tilde)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if (t.flags & 3) {
    return;
  }
  const float3 p0 = make_f3(pos[t.v0]);
  const float3 p1 = make_f3(pos[t.v1]);
  const float3 p2 = make_f3(pos[t.v2]);
  const float3 cross_n = cross3(p1 - p0, p2 - p0);
  const float area2 = len3(cross_n);
  if (area2 < 1e-9f) {
    return;
  }
  const float3 n = cross_n * (1.0f / area2);
  const float area = 0.5f * area2;

  const float3 v_tri = (make_f3(vel[t.v0]) + make_f3(vel[t.v1]) + make_f3(vel[t.v2])) * (1.0f / 3.0f);
  const float3 v_rel = make_f3(params.wind_velocity) - v_tri;
  const float vn = dot3(v_rel, n);
  const float3 f_drag = n * (params.air_drag * area * vn * fabsf(vn));
  const float3 f_lift = (v_rel - n * vn) * (params.air_lift * area * fabsf(vn));
  const float3 f_vert = (f_drag + f_lift) * (1.0f / 3.0f);

  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  for (int k = 0; k < 3; ++k) {
    const int32_t v = vs[k];
    const float im = inv_mass[v];
    if (im > 0.0f) {
      const float3 dx = f_vert * (im * h * h);
      atomicAdd(&x_tilde[v].x, dx.x);
      atomicAdd(&x_tilde[v].y, dx.y);
      atomicAdd(&x_tilde[v].z, dx.z);
    }
  }
}

__global__ void kernel_aero_wind_rods(const int32_t num_rods,
                                      const float h,
                                      const DeformableCudaParams params,
                                      const DeformableCudaRod *rods,
                                      const DeformableCudaVec3 *pos,
                                      const DeformableCudaVec3 *vel,
                                      const float *inv_mass,
                                      const float *radius,
                                      DeformableCudaVec3 *x_tilde)
{
  const int32_t ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= num_rods) {
    return;
  }
  const DeformableCudaRod seg = rods[ri];
  const float3 p0 = make_f3(pos[seg.v0]);
  const float3 p1 = make_f3(pos[seg.v1]);
  const float3 edge = p1 - p0;
  const float seg_len = len3(edge);
  if (seg_len < 1e-6f) {
    return;
  }
  const float3 dir = edge * (1.0f / seg_len);
  const float3 v_seg = (make_f3(vel[seg.v0]) + make_f3(vel[seg.v1])) * 0.5f;
  const float3 v_rel = make_f3(params.wind_velocity) - v_seg;
  const float vt = dot3(v_rel, dir);
  const float3 v_perp = v_rel - dir * vt;
  const float v_perp_len = len3(v_perp);

  /* Cylindrical crossflow drag + light tangential skin friction (matching cloth wind units). */
  const float r_avg = fmaxf(0.5f * (radius[seg.v0] + radius[seg.v1]), 0.002f);
  const float proj_area = seg_len * (2.0f * r_avg);
  const float3 f_drag = v_perp * (params.air_drag * proj_area * v_perp_len);
  const float3 f_tan = dir * (0.1f * params.air_drag * proj_area * vt * fabsf(vt));
  const float3 f_vert = (f_drag + f_tan) * 0.5f;

  const int32_t vs[2] = {seg.v0, seg.v1};
  for (int k = 0; k < 2; ++k) {
    const int32_t v = vs[k];
    const float im = inv_mass[v];
    if (im > 0.0f) {
      const float3 dx = f_vert * (im * h * h);
      atomicAdd(&x_tilde[v].x, dx.x);
      atomicAdd(&x_tilde[v].y, dx.y);
      atomicAdd(&x_tilde[v].z, dx.z);
    }
  }
}

/* -------------------------------------------------------------------- */
/** Core Elastic AVBD Vertex-Centric Local Newton Step (NO soft penalties!) */

__device__ __forceinline__ bool dev_groups_collide(const int32_t g0, const int32_t g1)
{
  if (g0 == 0 || g1 == 0) {
    return true;
  }
  if (g0 < 0 && g1 < 0) {
    return g0 != g1;
  }
  if (g0 > 0 && g1 > 0) {
    return g0 == g1;
  }
  return true;
}

template<uint32_t STATIC_MASK>
__global__ __launch_bounds__(256) void kernel_vbd_elastic_color_step(
    const int32_t batch_start,
    const int32_t batch_count,
    const float h,
    const float substep_t,
    const float sor_omega,
    const uint32_t elem_mask,
    const DeformableCudaParams params,
    const int32_t *__restrict__ color_verts,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ inv_mass,
    const DeformableCudaClothTri *__restrict__ tris,
    const int32_t *__restrict__ vert_tri_offsets,
    const int32_t *__restrict__ vert_tri_indices,
    const DeformableCudaHinge *__restrict__ hinges,
    const int32_t *__restrict__ vert_hinge_offsets,
    const int32_t *__restrict__ vert_hinge_indices,
    const DeformableCudaTet *__restrict__ tets,
    const int32_t *__restrict__ vert_tet_offsets,
    const int32_t *__restrict__ vert_tet_indices,
    const DeformableCudaRod *__restrict__ rods,
    const int32_t *__restrict__ vert_rod_offsets,
    const int32_t *__restrict__ vert_rod_indices,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices)
{
  const int32_t local_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_idx >= batch_count) {
    return;
  }
  const int32_t vi = color_verts[batch_start + local_idx];
  const float im = inv_mass[vi];
  if (im <= 0.0f) {
    return;
  }

  const float mass = 1.0f / im;
  const float inv_h2 = 1.0f / fmaxf(h * h, 1e-10f);
  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);
  const float3 yi = make_f3(x_tilde[vi]);

  /* 1. Inertia term: m / h^2 * (x - y). */
  DevSymMat3 H;
  H.add_diag(mass * inv_h2);
  float3 g = (xi - yi) * (mass * inv_h2);

  /* 2. Cloth Membrane Triangles: Compression-Stable Isotropic 2D Corotated Linear FEM. */
  if constexpr ((STATIC_MASK & 1u) != 0u) {
  if (elem_mask & 1u) {
  const int32_t tri_begin = vert_tri_offsets[vi];
  const int32_t tri_end = vert_tri_offsets[vi + 1];
  for (int32_t e = tri_begin; e < tri_end; ++e) {
    const DeformableCudaClothTri t = tris[vert_tri_indices[e]];
    if (t.flags & 3) {
      continue;
    }
    const float3 x0 = make_f3(pos[t.v0]);
    const float3 x1 = make_f3(pos[t.v1]);
    const float3 x2 = make_f3(pos[t.v2]);
    const float3 d1 = x1 - x0;
    const float3 d2 = x2 - x0;

    const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
    const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;

    float w0 = 0.0f, w1 = 0.0f;
    if (vi == t.v0) {
      w0 = -(t.dm_inv00 + t.dm_inv10);
      w1 = -(t.dm_inv01 + t.dm_inv11);
    }
    else if (vi == t.v1) {
      w0 = t.dm_inv00;
      w1 = t.dm_inv01;
    }
    else {
      w0 = t.dm_inv10;
      w1 = t.dm_inv11;
    }

    float s0, s1, cv, sv;
    float3 u0, u1;
    dev_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);

    const float area = t.rest_area;
    const float tr_s = s0 + s1 - 2.0f;
    const float p_hat0 = 2.0f * t.mu * (s0 - 1.0f) + t.lambda * tr_s;
    const float p_hat1 = 2.0f * t.mu * (s1 - 1.0f) + t.lambda * tr_s;

    const float3 g0 = u0 * p_hat0;
    const float3 g1 = u1 * p_hat1;
    const float3 p0 = g0 * cv - g1 * sv;
    const float3 p1 = g0 * sv + g1 * cv;

    g = g + (p0 * w0 + p1 * w1) * area;

    /* Exact SPD Gauss-Newton majorized Hessian block for vertex vi. */
    const float wn2 = w0 * w0 + w1 * w1;
    H.add_diag(area * 2.0f * t.mu * wn2);
    if (t.lambda > 0.0f) {
      const float vw0 = w0 * cv + w1 * sv;
      const float vw1 = -w0 * sv + w1 * cv;
      const float3 r_dir = u0 * vw0 + u1 * vw1;
      H.add_outer(r_dir, area * t.lambda);
    }
  }
  }
  }

  /* 3. Dihedral Bending Hinges (Discrete Shells, wrapped angle + angular damping). */
  if constexpr ((STATIC_MASK & 2u) != 0u) {
  if (elem_mask & 2u) {
  const int32_t h_begin = vert_hinge_offsets[vi];
  const int32_t h_end = vert_hinge_offsets[vi + 1];
  for (int32_t e = h_begin; e < h_end; ++e) {
    const DeformableCudaHinge hg = hinges[vert_hinge_indices[e]];
    if (!hg.active || hg.stiffness <= 0.0f) {
      continue;
    }
    const float3 p0 = make_f3(pos[hg.v0]);
    const float3 p1 = make_f3(pos[hg.v1]);
    const float3 p2 = make_f3(pos[hg.v2]);
    const float3 p3 = make_f3(pos[hg.v3]);

    const float3 edge = p1 - p0;
    const float elen = len3(edge);
    if (elen < 1e-7f) {
      continue;
    }
    const float3 n1_raw = cross3(edge, p2 - p0);
    const float3 n2_raw = cross3(p3 - p0, edge);
    const float a1 = len3(n1_raw);
    const float a2 = len3(n2_raw);
    if (a1 < 1e-7f || a2 < 1e-7f) {
      continue;
    }
    const float3 n1 = n1_raw * (1.0f / a1);
    const float3 n2 = n2_raw * (1.0f / a2);

    const float cos_t = fminf(fmaxf(dot3(n1, n2), -1.0f), 1.0f);
    const float sin_t = dot3(cross3(n1, n2), edge * (1.0f / elen));
    const float theta = atan2f(sin_t, cos_t);
    const float dtheta = dev_wrap_angle(theta - hg.rest_angle);

    float3 dtheta_dx = make_float3(0.0f, 0.0f, 0.0f);
    const float inv_e = 1.0f / elen;
    if (vi == hg.v2) {
      dtheta_dx = n1 * (-elen / a1);
    }
    else if (vi == hg.v3) {
      dtheta_dx = n2 * (-elen / a2);
    }
    else if (vi == hg.v0) {
      const float c01 = dot3(p1 - p2, edge) * inv_e;
      const float c02 = dot3(p1 - p3, edge) * inv_e;
      dtheta_dx = n1 * (c01 / a1) + n2 * (c02 / a2);
    }
    else if (vi == hg.v1) {
      const float c11 = dot3(p2 - p0, edge) * inv_e;
      const float c12 = dot3(p3 - p0, edge) * inv_e;
      dtheta_dx = n1 * (c11 / a1) + n2 * (c12 / a2);
    }

    /* Rigid-motion-invariant bending angular rate: wrap(theta(x) - theta(prev_pos)). */
    float dtheta_vel = 0.0f;
    if (hg.damping > 0.0f) {
      const float3 q0 = make_f3(prev_pos[hg.v0]);
      const float3 q1 = make_f3(prev_pos[hg.v1]);
      const float3 q2 = make_f3(prev_pos[hg.v2]);
      const float3 q3 = make_f3(prev_pos[hg.v3]);
      const float3 pe = q1 - q0;
      const float pel = len3(pe);
      const float3 pn1_r = cross3(pe, q2 - q0);
      const float3 pn2_r = cross3(q3 - q0, pe);
      const float pa1 = len3(pn1_r);
      const float pa2 = len3(pn2_r);
      if (pel > 1e-7f && pa1 > 1e-7f && pa2 > 1e-7f) {
        const float3 pn1 = pn1_r * (1.0f / pa1);
        const float3 pn2 = pn2_r * (1.0f / pa2);
        const float pcos = fminf(fmaxf(dot3(pn1, pn2), -1.0f), 1.0f);
        const float psin = dot3(cross3(pn1, pn2), pe * (1.0f / pel));
        dtheta_vel = dev_wrap_angle(theta - atan2f(psin, pcos));
      }
    }

    const float kb = hg.stiffness;
    const float damp_k = (hg.damping > 0.0f) ? (kb * hg.damping / fmaxf(h, 1e-5f)) : 0.0f;
    g = g + dtheta_dx * (kb * dtheta + damp_k * dtheta_vel);
    H.add_outer(dtheta_dx, kb + damp_k);
  }
  }
  }

  /* 4. Softbody Tetrahedra (Stable Neo-Hookean FEM, Smith et al. 2018). */
  if constexpr ((STATIC_MASK & 4u) != 0u) {
  if (elem_mask & 4u) {
  const int32_t tet_begin = vert_tet_offsets[vi];
  const int32_t tet_end = vert_tet_offsets[vi + 1];
  for (int32_t e = tet_begin; e < tet_end; ++e) {
    const DeformableCudaTet tet = tets[vert_tet_indices[e]];
    if (tet.flags & 1) {
      continue;
    }
    const float3 x0 = make_f3(pos[tet.v0]);
    const float3 x1 = make_f3(pos[tet.v1]);
    const float3 x2 = make_f3(pos[tet.v2]);
    const float3 x3 = make_f3(pos[tet.v3]);

    const float3 ds0 = x1 - x0;
    const float3 ds1 = x2 - x0;
    const float3 ds2 = x3 - x0;

    const float3 f0 = ds0 * tet.dm_inv[0] + ds1 * tet.dm_inv[1] + ds2 * tet.dm_inv[2];
    const float3 f1 = ds0 * tet.dm_inv[3] + ds1 * tet.dm_inv[4] + ds2 * tet.dm_inv[5];
    const float3 f2 = ds0 * tet.dm_inv[6] + ds1 * tet.dm_inv[7] + ds2 * tet.dm_inv[8];

    const float J = fminf(fmaxf(dot3(f0, cross3(f1, f2)), -1.5f), 4.0f);
    const float tet_mu = fminf(tet.mu, 4000.0f);
    const float tet_lam = fminf(tet.lambda, 6000.0f);
    const float alpha = 1.0f + tet_mu / fmaxf(tet_lam, 1e-5f);
    const float dJ_scale = tet_lam * (J - alpha);

    const float3 cof0 = cross3(f1, f2);
    const float3 cof1 = cross3(f2, f0);
    const float3 cof2 = cross3(f0, f1);

    const float3 p0 = f0 * tet_mu + cof0 * dJ_scale;
    const float3 p1 = f1 * tet_mu + cof1 * dJ_scale;
    const float3 p2 = f2 * tet_mu + cof2 * dJ_scale;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if (vi == tet.v0) {
      w0 = -(tet.dm_inv[0] + tet.dm_inv[1] + tet.dm_inv[2]);
      w1 = -(tet.dm_inv[3] + tet.dm_inv[4] + tet.dm_inv[5]);
      w2 = -(tet.dm_inv[6] + tet.dm_inv[7] + tet.dm_inv[8]);
    }
    else if (vi == tet.v1) {
      w0 = tet.dm_inv[0];
      w1 = tet.dm_inv[3];
      w2 = tet.dm_inv[6];
    }
    else if (vi == tet.v2) {
      w0 = tet.dm_inv[1];
      w1 = tet.dm_inv[4];
      w2 = tet.dm_inv[7];
    }
    else {
      w0 = tet.dm_inv[2];
      w1 = tet.dm_inv[5];
      w2 = tet.dm_inv[8];
    }

    const float vol = tet.rest_volume;
    g = g + (p0 * w0 + p1 * w1 + p2 * w2) * vol;
    H.add_diag(vol * tet_mu * (w0 * w0 + w1 * w1 + w2 * w2));
    const float3 dJ_dx = cof0 * w0 + cof1 * w1 + cof2 * w2;
    H.add_outer(dJ_dx, vol * tet_lam);
  }
  }
  }

  /* 5. Hair / Rod Segments (Stretch + Bending). */
  if constexpr ((STATIC_MASK & 8u) != 0u) {
  if (elem_mask & 8u) {
  const int32_t rod_begin = vert_rod_offsets[vi];
  const int32_t rod_end = vert_rod_offsets[vi + 1];
  for (int32_t e = rod_begin; e < rod_end; ++e) {
    const DeformableCudaRod seg = rods[vert_rod_indices[e]];
    if (vi == seg.v0 || vi == seg.v1) {
      const int32_t other = (vi == seg.v0) ? seg.v1 : seg.v0;
      const float3 diff = xi - make_f3(pos[other]);
      const float dist = len3(diff);
      if (dist > 1e-7f) {
        const float3 dir = diff * (1.0f / dist);
        const float err = dist - seg.rest_length;
        g = g + dir * (seg.stretch_stiffness * err);
        H.add_outer(dir, seg.stretch_stiffness);
        if (err > 0.0f) {
          H.add_diag(seg.stretch_stiffness * err / dist);
        }
      }
    }
    if (seg.next_seg >= 0 && seg.bend_stiffness > 0.0f) {
      const DeformableCudaRod nxt = rods[seg.next_seg];
      const float3 p0 = make_f3(pos[seg.v0]);
      const float3 p1 = make_f3(pos[seg.v1]);
      const float3 p2 = make_f3(pos[nxt.v1]);
      const float3 mid_err = (p0 + p2) * 0.5f - p1;
      float coeff = 0.0f;
      if (vi == seg.v0 || vi == nxt.v1) {
        coeff = 0.5f;
      }
      else if (vi == seg.v1) {
        coeff = -1.0f;
      }
      if (coeff != 0.0f) {
        g = g + mid_err * (seg.bend_stiffness * coeff);
        H.add_diag(seg.bend_stiffness * coeff * coeff);
      }
    }
  }
  }
  }

  /* 6. Bilateral & Unilateral Constraints (AVBD: Pin / Attach / Stitch / Distance / Tether / Glue). */
  if constexpr ((STATIC_MASK & 16u) != 0u) {
  if (elem_mask & 16u) {
  const int32_t c_begin = vert_cons_offsets[vi];
  const int32_t c_end = vert_cons_offsets[vi + 1];
  const float inv_substeps = 1.0f / fmaxf(float(params.substeps), 1.0f);
  for (int32_t e = c_begin; e < c_end; ++e) {
    const DeformableCudaConstraint c = constraints[vert_cons_indices[e]];
    if (c.flags & 1) {
      continue;
    }
    const float beta = fminf(fmaxf(c.penalty, c.stiffness), 1e7f);
    const float damp_k = (c.damping > 0.0f) ? (c.damping * beta / fmaxf(h, 1e-5f)) : 0.0f;
    if (c.kind == 1 && (c.flags & 4)) {
      /* Attach with Slide On Surface: exact 1D normal-plane constraint (zero tangential drag!). */
      const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                            make_f3(c.target_curr) * substep_t;
      const float3 n = make_f3(c.target_normal);
      const float d = dot3(xi - target, n);
      g = g + n * (c.lambda.x + beta * d);
      H.add_outer(n, beta);
      if (damp_k > 0.0f) {
        const float3 tgt_step = (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
        const float rel_n = dot3((xi - xi_prev) - tgt_step, n);
        g = g + n * (damp_k * rel_n);
        H.add_outer(n, damp_k);
      }
    }
    else if (c.kind == 0 || c.kind == 1) {
      /* Pin / Attach (Glue) to interpolated target with implicit damping. */
      const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                            make_f3(c.target_curr) * substep_t;
      const float3 err_v = xi - target;
      g = g + make_f3(c.lambda) + err_v * beta;
      H.add_diag(beta);
      if (damp_k > 0.0f) {
        const float3 tgt_step = (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
        const float3 rel_dx = (xi - xi_prev) - tgt_step;
        g = g + rel_dx * damp_k;
        H.add_diag(damp_k);
      }
    }
    else if (c.kind == 4) {
      /* One-sided Tether (Max Distance): zero force when slack, tensile AVBD pull when taut. */
      float3 other_p;
      float3 other_prev;
      if (c.v1 >= 0) {
        const int32_t other = (vi == c.v0) ? c.v1 : c.v0;
        other_p = make_f3(pos[other]);
        other_prev = make_f3(prev_pos[other]);
      }
      else {
        other_p = make_f3(c.target_prev) * (1.0f - substep_t) + make_f3(c.target_curr) * substep_t;
        other_prev = other_p - (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
      }
      const float3 diff = xi - other_p;
      const float dist = len3(diff);
      const float err = dist - c.rest_length;
      if (err > 0.0f && dist > 1e-7f) {
        const float3 dir = diff * (1.0f / dist);
        const float eff_force = fmaxf(c.lambda.x + beta * err, 0.0f);
        g = g + dir * eff_force;
        H.add_outer(dir, beta);
        if (eff_force > 0.0f) {
          H.add_diag(eff_force / dist);
        }
        if (damp_k > 0.0f) {
          const float3 rel_dx = (xi - xi_prev) - (other_p - other_prev);
          const float rel_n = dot3(rel_dx, dir);
          g = g + dir * (damp_k * rel_n);
          H.add_outer(dir, damp_k);
        }
      }
    }
    else if (c.v0 >= 0 && c.v1 >= 0) {
      /* Stitch (2), Distance (3), or Glue (5). */
      const int32_t other = (vi == c.v0) ? c.v1 : c.v0;
      const float sign = (vi == c.v0) ? 1.0f : -1.0f;
      const float3 other_p = make_f3(pos[other]);
      const float3 diff = xi - other_p;
      const float dist = len3(diff);
      if (c.rest_length <= 1e-6f) {
        g = g + make_f3(c.lambda) * sign + diff * beta;
        H.add_diag(beta);
        if (damp_k > 0.0f) {
          const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_pos[other]));
          g = g + rel_dx * damp_k;
          H.add_diag(damp_k);
        }
      }
      else if (dist > 1e-7f) {
        const float3 dir = diff * (1.0f / dist);
        const float err = dist - c.rest_length;
        const float eff_force = c.lambda.x + beta * err;
        g = g + dir * eff_force;
        H.add_outer(dir, beta);
        if (eff_force > 0.0f) {
          H.add_diag(eff_force / dist);
        }
        if (damp_k > 0.0f) {
          const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_pos[other]));
          const float rel_n = dot3(rel_dx, dir);
          g = g + dir * (damp_k * rel_n);
          H.add_outer(dir, damp_k);
        }
      }
    }
  }
  }
  }

  /* Solve 3x3 local Newton step H * dx = -g with optional SOR relaxation and NaN/step safety. */
  const float3 dx = dev_solve_spd_3x3(H, -g) * sor_omega;
  if (!isfinite(dx.x) || !isfinite(dx.y) || !isfinite(dx.z)) {
    return;
  }
  const float max_step = fminf(fmaxf(params.max_velocity * h * 0.5f, 0.05f), 0.25f);
  const float dx_len = len3(dx);
  const float scale = (dx_len > max_step) ? (max_step / dx_len) : 1.0f;
  pos[vi] = to_cvec3(xi + dx * scale);
}

/* -------------------------------------------------------------------- */
/** AVBD Dual Update & Warm-Start Decay */

__global__ void kernel_avbd_dual_update(const int32_t num_constraints,
                                        const float h,
                                        const float substep_t,
                                        const DeformableCudaParams params,
                                        const float4 *pos,
                                        const float *inv_mass,
                                        DeformableCudaConstraint *constraints,
                                        const int32_t *d_num_constraints = nullptr)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : num_constraints;
  if (ci >= num_constraints || ci >= active_n) {
    return;
  }
  DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) || c.v0 < 0) {
    return;
  }
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float inv_h2 = inv_h * inv_h;
  const float w0 = (inv_mass != nullptr) ? inv_mass[c.v0] : 1.0f;
  const float w1 = (inv_mass != nullptr && c.v1 >= 0 && !(c.flags & 8)) ? inv_mass[c.v1] : 0.0f;
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float m_c = (c.v1 >= 0 && w1 > 0.0f) ? (2.0f / wsum) : (1.0f / wsum);
  const float m_c_h2 = m_c * inv_h2;
  const float raw_k = fmaxf(c.stiffness, 1e-4f);
  /* 1-vertex external target pins (Pin / Attach to Target, v1 < 0) have purely diagonal 3x3
   * Hessian blocks (zero inter-vertex GS locking), so allow full physical penalty & force! */
  const bool is_ext_pin = (c.v1 < 0 && (c.kind == 0 || c.kind == 1));
  const float beta_cap = fminf(raw_k,
                               is_ext_pin ? fmaxf(1e7f, 1048576.0f * m_c_h2) :
                                            (1024.0f * m_c_h2));
  const float beta = fminf(fmaxf(c.penalty, 1.0f), beta_cap);
  constexpr float omega_d = 0.80f;
  const float denom_d = 1.0f + (omega_d * beta) / raw_k;
  const float dual_cap = (is_ext_pin && !(c.flags & 2)) ?
                             1e9f :
                             (25.0f * m_c * inv_h * fmaxf(params.max_velocity, 5.0f));
  float err_mag = 0.0f;

  if (c.kind == 1 && (c.flags & 4)) {
    const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                          make_f3(c.target_curr) * substep_t;
    const float d = dot3(make_f3(pos[c.v0]) - target, make_f3(c.target_normal));
    float lam_n = (c.lambda.x + omega_d * beta * d) / denom_d;
    const float max_lam = (c.flags & 2) ? c.break_threshold : dual_cap;
    if (fabsf(lam_n) > max_lam) {
      if (c.flags & 2) {
        c.flags |= 1;
      }
      lam_n = copysignf(max_lam, lam_n);
    }
    c.lambda.x = lam_n;
    err_mag = fabsf(d);
  }
  else if (c.kind == 0 || c.kind == 1) {
    const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                          make_f3(c.target_curr) * substep_t;
    const float3 err = make_f3(pos[c.v0]) - target;
    float3 lam = (make_f3(c.lambda) + err * (omega_d * beta)) * (1.0f / denom_d);
    const float max_lam = (c.flags & 2) ? c.break_threshold : dual_cap;
    const float lam_len = len3(lam);
    if (lam_len > max_lam && lam_len > 1e-7f) {
      if (c.flags & 2) {
        c.flags |= 1;
      }
      lam = lam * (max_lam / lam_len);
    }
    c.lambda = to_cvec3(lam);
    err_mag = len3(err);
  }
  else if (c.kind == 4) {
    /* Unilateral Tether dual update: clamp lambda >= 0, zero when slack. */
    const float3 p0 = make_f3(pos[c.v0]);
    const float3 p1 = (c.v1 >= 0) ? make_f3(pos[c.v1]) :
                                    (make_f3(c.target_prev) * (1.0f - substep_t) +
                                     make_f3(c.target_curr) * substep_t);
    const float err = len3(p0 - p1) - c.rest_length;
    if (err > 0.0f) {
      float lam_s = fmaxf((c.lambda.x + omega_d * beta * err) / denom_d, 0.0f);
      const float max_lam = (c.flags & 2) ? c.break_threshold : dual_cap;
      if (lam_s > max_lam) {
        if (c.flags & 2) {
          c.flags |= 1;
        }
        lam_s = max_lam;
      }
      c.lambda.x = lam_s;
      err_mag = err;
    }
    else {
      c.lambda.x = 0.0f;
      c.penalty = fminf(raw_k, fmaxf(64.0f * m_c_h2, 1.0f));
      constraints[ci] = c;
      return;
    }
  }
  else if (c.v0 >= 0 && c.v1 >= 0) {
    const float3 diff = make_f3(pos[c.v0]) - make_f3(pos[c.v1]);
    if (c.rest_length <= 1e-6f) {
      float3 lam = (make_f3(c.lambda) + diff * (omega_d * beta)) * (1.0f / denom_d);
      const float max_lam = (c.flags & 2) ? c.break_threshold : dual_cap;
      const float lam_len = len3(lam);
      if (lam_len > max_lam && lam_len > 1e-7f) {
        if (c.flags & 2) {
          c.flags |= 1;
        }
        lam = lam * (max_lam / lam_len);
      }
      c.lambda = to_cvec3(lam);
      err_mag = len3(diff);
    }
    else {
      const float err = len3(diff) - c.rest_length;
      float lam_s = (c.lambda.x + omega_d * beta * err) / denom_d;
      const float max_lam = (c.flags & 2) ? c.break_threshold : dual_cap;
      if (fabsf(lam_s) > max_lam) {
        if (c.flags & 2) {
          c.flags |= 1;
        }
        lam_s = copysignf(max_lam, lam_s);
      }
      c.lambda.x = lam_s;
      err_mag = fabsf(err);
    }
  }

  c.penalty = (err_mag > 1e-4f) ? fminf(beta_cap, beta * 1.5f) : beta;
  constraints[ci] = c;
}

__global__ void kernel_avbd_dual_decay(const int32_t num_constraints,
                                       const float h,
                                       const DeformableCudaParams params,
                                       const float *inv_mass,
                                       DeformableCudaConstraint *constraints,
                                       const int32_t *d_num_constraints = nullptr)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : num_constraints;
  if (ci >= num_constraints || ci >= active_n) {
    return;
  }
  DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) || c.v0 < 0) {
    c.lambda = {0.0f, 0.0f, 0.0f};
    constraints[ci] = c;
    return;
  }
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float w0 = (inv_mass != nullptr) ? inv_mass[c.v0] : 1.0f;
  const float w1 = (inv_mass != nullptr && c.v1 >= 0 && !(c.flags & 8)) ? inv_mass[c.v1] : 0.0f;
  const float wsum = fmaxf(w0 + w1, 1e-12f);
  const float m_c_h2 = ((c.v1 >= 0 && w1 > 0.0f) ? (2.0f / wsum) : (1.0f / wsum)) * inv_h * inv_h;
  const bool is_ext_pin = (c.v1 < 0 && (c.kind == 0 || c.kind == 1));
  const float decay = fminf(fmaxf(params.avbd_dual_decay * 0.85f, 0.0f), 0.90f);
  c.lambda.x *= decay;
  c.lambda.y *= decay;
  c.lambda.z *= decay;
  const float init_cap = is_ext_pin ? fmaxf(1e7f, 262144.0f * m_c_h2) :
                                      fmaxf(64.0f * m_c_h2, 1.0f);
  c.penalty = fminf(fmaxf(c.stiffness, 1e-4f), init_cap);
  constraints[ci] = c;
}

__global__ void kernel_update_constraint_targets(const int32_t num_constraints,
                                                 const DeformableCudaVec3 *targets_prev,
                                                 const DeformableCudaVec3 *targets_curr,
                                                 const DeformableCudaVec3 *targets_normal,
                                                 DeformableCudaConstraint *constraints)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_constraints) {
    return;
  }
  constraints[ci].target_prev = targets_prev[ci];
  constraints[ci].target_curr = targets_curr[ci];
  if (targets_normal) {
    constraints[ci].target_normal = targets_normal[ci];
  }
}

/* -------------------------------------------------------------------- */
/** Zero-Sync Exact XPBD Balloon Pressure Projection */

__global__ void kernel_balloon_volume_and_grad(const int32_t tri_offset,
                                               const int32_t tri_count,
                                               const DeformableCudaClothTri *tris,
                                               const DeformableCudaVec3 *pos,
                                               const float *inv_mass,
                                               float *vol_out,
                                               DeformableCudaVec3 *grad_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tri_count) {
    return;
  }
  const DeformableCudaClothTri t = tris[tri_offset + i];
  if (t.flags & 1) {
    return;
  }
  const float3 p0 = make_f3(pos[t.v0]);
  const float3 p1 = make_f3(pos[t.v1]);
  const float3 p2 = make_f3(pos[t.v2]);
  atomicAdd(vol_out, dot3(p0, cross3(p1, p2)) / 6.0f);
  /* Exact volume gradient contribution dV/dp_k = (1/6) (p1-p0) x (p2-p0) per triangle vertex. */
  const float3 g_v = cross3(p1 - p0, p2 - p0) * (1.0f / 6.0f);
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  for (int k = 0; k < 3; ++k) {
    const int32_t v = vs[k];
    if (inv_mass[v] > 0.0f) {
      atomicAdd(&grad_accum[v].x, g_v.x);
      atomicAdd(&grad_accum[v].y, g_v.y);
      atomicAdd(&grad_accum[v].z, g_v.z);
    }
  }
}

__global__ void kernel_balloon_denom_sum(const int32_t vert_start,
                                         const int32_t vert_count,
                                         const float *inv_mass,
                                         const DeformableCudaVec3 *grad_accum,
                                         float *denom_out)
{
  const int32_t li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= vert_count) {
    return;
  }
  const int32_t v = vert_start + li;
  const float im = inv_mass[v];
  if (im > 0.0f) {
    const float3 g = make_f3(grad_accum[v]);
    atomicAdd(denom_out, im * dot3(g, g));
  }
}

__global__ void kernel_balloon_compute_lambda(const float rest_volume,
                                              const float overpressure,
                                              const float stiffness,
                                              const float h,
                                              const float *vol_in,
                                              const float *denom_in,
                                              float *lambda_out)
{
  const float target_vol = rest_volume * overpressure;
  const float C = (*vol_in) - target_vol;
  const float compliance = 1.0f / fmaxf(stiffness * h * h, 1e-6f);
  const float denom = fmaxf((*denom_in) + compliance, 1e-8f);
  *lambda_out = fminf(fmaxf(-C / denom, -20.0f), 20.0f);
}

__global__ void kernel_balloon_volume_project(const int32_t vert_start,
                                              const int32_t vert_count,
                                              const float *lambda_in,
                                              const float *inv_mass,
                                              DeformableCudaVec3 *grad_accum,
                                              DeformableCudaVec3 *pos)
{
  const int32_t li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= vert_count) {
    return;
  }
  const int32_t v = vert_start + li;
  const float im = inv_mass[v];
  const float3 g = make_f3(grad_accum[v]);
  if (im > 0.0f) {
    const float3 dp = g * ((*lambda_in) * im);
    /* Clamp per-iteration balloon displacement to 8mm so balloons never tunnel past thin bars! */
    const float max_step = 0.008f;
    const float dl = len3(dp);
    const float s = (dl > max_step) ? (max_step / dl) : 1.0f;
    pos[v] = to_cvec3(make_f3(pos[v]) + dp * s);
  }
  grad_accum[v] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
}

/* -------------------------------------------------------------------- */
/** Counting-Sort Uniform Spatial Grid for Grains (Coalesced, Zero Cap!) */

__global__ void kernel_grain_count(const int32_t num_grains,
                                   const float inv_cell_size,
                                   const uint32_t table_mask,
                                   const int32_t *grain_indices,
                                   const float4 *pos_im,
                                   uint32_t *grain_slot,
                                   int32_t *cell_count)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const float3 p = make_f3(pos_im[grain_indices[gi]]);
  const uint32_t slot = dev_hash_cell(int32_t(floorf(p.x * inv_cell_size)),
                                      int32_t(floorf(p.y * inv_cell_size)),
                                      int32_t(floorf(p.z * inv_cell_size)),
                                      table_mask);
  grain_slot[gi] = slot;
  atomicAdd(&cell_count[slot], 1);
}

__global__ void kernel_grain_scatter(const int32_t num_grains,
                                     const int32_t *grain_indices,
                                     const uint32_t *grain_slot,
                                     int32_t *cell_cursor,
                                     const float4 *pos_im,
                                     const float4 *prev_r,
                                     const DeformableCudaVec3 *vel,
                                     const float *inv_mass,
                                     const float *radius,
                                     const float *friction_static,
                                     const float *friction_dynamic,
                                     const float *cohesion,
                                     const int32_t *collision_group,
                                     const uint32_t *inside_mask,
                                     int32_t *sorted_orig_idx,
                                     DeformableCudaVec3 *sorted_pos,
                                     DeformableCudaVec3 *sorted_prev_pos,
                                     DeformableCudaVec3 *sorted_vel,
                                     float *sorted_im,
                                     float *sorted_rad,
                                     float *sorted_mu_s,
                                     float *sorted_mu_d,
                                     float *sorted_coh,
                                     int32_t *sorted_group,
                                     uint32_t *sorted_inside_mask,
                                     uint8_t *sorted_in_contact)
{
  const int32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= num_grains) {
    return;
  }
  const int32_t dst = atomicAdd(&cell_cursor[grain_slot[gi]], 1);
  const int32_t vi = grain_indices[gi];
  sorted_orig_idx[dst] = vi;
  const float4 p = pos_im[vi];
  const float4 pr = prev_r[vi];
  sorted_pos[dst] = DeformableCudaVec3{p.x, p.y, p.z};
  sorted_prev_pos[dst] = DeformableCudaVec3{pr.x, pr.y, pr.z};
  sorted_vel[dst] = vel[vi];
  sorted_im[dst] = inv_mass[vi];
  sorted_rad[dst] = radius[vi];
  sorted_mu_s[dst] = friction_static[vi];
  sorted_mu_d[dst] = friction_dynamic[vi];
  sorted_coh[dst] = cohesion[vi];
  sorted_group[dst] = collision_group[vi];
  sorted_inside_mask[dst] = inside_mask[vi];
  sorted_in_contact[dst] = 0;
}

__global__ void kernel_grain_scatter_back(const int32_t num_grains,
                                          const int32_t *sorted_orig_idx,
                                          const DeformableCudaVec3 *sorted_pos,
                                          const uint8_t *sorted_in_contact,
                                          float4 *pos_im,
                                          uint8_t *in_contact)
{
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains) {
    return;
  }
  const int32_t vi = sorted_orig_idx[si];
  const DeformableCudaVec3 sp = sorted_pos[si];
  pos_im[vi] = make_float4(sp.x, sp.y, sp.z, pos_im[vi].w);
  if (sorted_in_contact[si]) {
    dev_atomic_or_u8(in_contact, vi, sorted_in_contact[si]);
  }
}

/* -------------------------------------------------------------------- */
/** Hard Geometric Grain-Grain Projection + Coulomb Friction (Zero Atomics!) */

__global__ void kernel_grain_contact_jacobi(const int32_t num_grains,
                                            const float inv_cell_size,
                                            const uint32_t table_mask,
                                            const float margin,
                                            const float relax,
                                            const int32_t *cell_start,
                                            const int32_t *cell_end,
                                            const DeformableCudaVec3 *sorted_pos_in,
                                            const DeformableCudaVec3 *sorted_prev_pos,
                                            const float *sorted_im,
                                            const float *sorted_rad,
                                            const float *sorted_mu_s,
                                            const float *sorted_mu_d,
                                            const float *sorted_coh,
                                            const int32_t *sorted_group,
                                            DeformableCudaVec3 *sorted_pos_out,
                                            uint8_t *sorted_in_contact,
                                            int32_t *contact_counter)
{
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains) {
    return;
  }
  const float3 xi = make_f3(sorted_pos_in[si]);
  const float im_i = sorted_im[si];
  if (im_i <= 0.0f) {
    sorted_pos_out[si] = sorted_pos_in[si];
    return;
  }
  const float3 xi_prev = make_f3(sorted_prev_pos[si]);
  const float r_i = sorted_rad[si];
  const float mu_s_i = sorted_mu_s[si];
  const float mu_d_i = sorted_mu_d[si];
  const float coh_i = sorted_coh[si];
  const int32_t grp_i = sorted_group[si];

  const int32_t cx = int32_t(floorf(xi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(xi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(xi.z * inv_cell_size));

  float3 dx_n_sum = make_float3(0.0f, 0.0f, 0.0f);
  float sum_abs_pen = 0.0f;
  float max_pen = 0.0f;
  float3 dx_t_sum = make_float3(0.0f, 0.0f, 0.0f);
  float tan_hits = 0.0f;
  float3 dx_coh_sum = make_float3(0.0f, 0.0f, 0.0f);
  float coh_hits = 0.0f;
  int32_t local_contacts = 0;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        const uint32_t slot = dev_hash_cell(cx + dx, cy + dy, cz + dz, table_mask);
        const int32_t begin = cell_start[slot];
        const int32_t end = cell_end[slot];
        const int32_t capped_end = (end - begin > 512) ? (begin + 512) : end;
        for (int32_t sj = begin; sj < capped_end; ++sj) {
          if (sj == si || !dev_groups_collide(grp_i, sorted_group[sj])) {
            continue;
          }
          const float3 xj = make_f3(sorted_pos_in[sj]);
          const float3 diff = xi - xj;
          const float dist2 = dot3(diff, diff);
          const float r_j = sorted_rad[sj];
          const float min_d = r_i + r_j + margin;
          const float coh_ij = 0.5f * (coh_i + sorted_coh[sj]);
          const float coh_range = (coh_ij > 0.0f) ? (min_d * 1.28f) : min_d;
          if (dist2 >= coh_range * coh_range) {
            continue;
          }
          const float im_j = sorted_im[sj];
          const float w = im_i / fmaxf(im_i + im_j, 1e-12f);

          if (dist2 < min_d * min_d) {
            float dist;
            float3 n;
            if (dist2 > 1e-12f) {
              dist = sqrtf(dist2);
              n = diff * (1.0f / dist);
            }
            else {
              dist = 0.0f;
              const uint32_t s = uint32_t(si * 1664525u + sj * 1013904223u);
              const float sign = (si < sj) ? 1.0f : -1.0f;
              n = norm3_safe(make_float3(float((s & 255u)) - 127.5f,
                                         float(((s >> 8) & 255u)) - 127.5f,
                                         float(((s >> 16) & 255u)) - 127.5f) *
                                 sign,
                             make_float3(0.0f, 0.0f, sign));
            }
            const float pen = min_d - dist;
            dx_n_sum = dx_n_sum + n * (pen * w);
            sum_abs_pen += pen;
            max_pen = fmaxf(max_pen, pen);
            ++local_contacts;

            /* Static & dynamic Coulomb friction on relative substep displacement. */
            const float3 xj_prev = make_f3(sorted_prev_pos[sj]);
            const float3 rel = (xi - xi_prev) - (xj - xj_prev);
            const float3 tan = rel - n * dot3(rel, n);
            const float tlen = len3(tan);
            if (tlen > 1e-7f) {
              const float mu_s = 0.5f * (mu_s_i + sorted_mu_s[sj]);
              const float mu_d = 0.5f * (mu_d_i + sorted_mu_d[sj]);
              const float ratio = (tlen <= mu_s * pen) ? 1.0f : fminf(mu_d * pen / tlen, 1.0f);
              dx_t_sum = dx_t_sum - tan * (w * ratio);
              tan_hits += 1.0f;
            }
          }
          else if (coh_ij > 0.0f) {
            const float dist = sqrtf(dist2);
            const float3 n = diff * (1.0f / dist);
            /* Symmetric smooth tent falloff: zero at contact and zero at cutoff (no detachment snap!). */
            const float span = fmaxf(coh_range - min_d, 1e-6f);
            const float u = fminf(fmaxf((dist - min_d) / span, 0.0f), 1.0f);
            const float fade = 4.0f * u * (1.0f - u);
            const float pull = fminf(coh_ij * 0.08f * r_i * fade, 0.04f * r_i);
            dx_coh_sum = dx_coh_sum - n * (pull * w);
            coh_hits += 1.0f;
          }
        }
      }
    }
  }

  float3 out_p = xi;
  if (local_contacts > 0) {
    /* Penetration-weighted effective count + multi-contact SOR boost (zero overshoot when eff==1). */
    const float eff_count = fmaxf(sum_abs_pen / fmaxf(max_pen, 1e-12f), 1.0f);
    const float omega = (relax > 0.0f) ?
                            fminf(relax * (1.0f + 0.25f * fmaxf(eff_count - 1.0f, 0.0f)), 1.6f) :
                            1.0f;
    out_p = out_p + dx_n_sum * (omega / eff_count);
    if (relax >= 0.0f && tan_hits > 0.0f) {
      out_p = out_p + dx_t_sum * (1.0f / tan_hits);
    }
    sorted_in_contact[si] = 1;
  }
  if (relax >= 0.0f && coh_hits > 0.0f) {
    out_p = out_p + dx_coh_sum * (1.0f / coh_hits);
  }
  sorted_pos_out[si] = to_cvec3(out_p);
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ void kernel_gather_sorted_grain_vel_pos(const int32_t num_grains,
                                                   const int32_t *sorted_orig_idx,
                                                   const DeformableCudaVec3 *pos_global,
                                                   const DeformableCudaVec3 *vel_global,
                                                   DeformableCudaVec3 *sorted_pos,
                                                   DeformableCudaVec3 *sorted_vel)
{
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains) {
    return;
  }
  const int32_t vi = sorted_orig_idx[si];
  sorted_pos[si] = pos_global[vi];
  sorted_vel[si] = vel_global[vi];
}

/** Grain normal contact velocity damping + subtle XSPH cohesion (kills pile bounce & jitter!). */
__global__ void kernel_grain_contact_damping(const int32_t num_grains,
                                             const float inv_cell_size,
                                             const uint32_t table_mask,
                                             const float margin,
                                             const int32_t *cell_start,
                                             const int32_t *cell_end,
                                             const DeformableCudaVec3 *sorted_pos,
                                             const DeformableCudaVec3 *sorted_vel_in,
                                             const float *sorted_im,
                                             const float *sorted_rad,
                                             const int32_t *sorted_group,
                                             DeformableCudaVec3 *sorted_vel_out,
                                             const int32_t *sorted_orig_idx,
                                             DeformableCudaVec3 *vel_global)
{
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains) {
    return;
  }
  const float3 vi = make_f3(sorted_vel_in[si]);
  if (sorted_im[si] <= 0.0f) {
    sorted_vel_out[si] = sorted_vel_in[si];
    vel_global[sorted_orig_idx[si]] = sorted_vel_in[si];
    return;
  }
  const float3 xi = make_f3(sorted_pos[si]);
  const float r_i = sorted_rad[si];
  const int32_t grp_i = sorted_group[si];
  const int32_t cx = int32_t(floorf(xi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(xi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(xi.z * inv_cell_size));

  float3 dv_sum = make_float3(0.0f, 0.0f, 0.0f);
  float norm_hits = 0.0f;
  float tan_hits = 0.0f;
  float3 dvt_sum = make_float3(0.0f, 0.0f, 0.0f);
  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        const uint32_t slot = dev_hash_cell(cx + dx, cy + dy, cz + dz, table_mask);
        const int32_t begin = cell_start[slot];
        const int32_t end = cell_end[slot];
        const int32_t capped_end = (end - begin > 512) ? (begin + 512) : end;
        for (int32_t sj = begin; sj < capped_end; ++sj) {
          if (sj == si || !dev_groups_collide(grp_i, sorted_group[sj])) {
            continue;
          }
          const float3 diff = xi - make_f3(sorted_pos[sj]);
          const float dist2 = dot3(diff, diff);
          const float r_sum = (r_i + sorted_rad[sj] + margin) * 1.10f;
          if (dist2 < r_sum * r_sum && dist2 > 1e-12f) {
            const float3 n = diff * rsqrtf(dist2);
            const float3 vj = make_f3(sorted_vel_in[sj]);
            const float3 v_rel = vi - vj;
            const float vn = dot3(v_rel, n);
            if (vn < 0.0f) {
              dv_sum = dv_sum - n * (vn * 0.45f);
              norm_hits += 1.0f;
            }
            /* Light relative tangential dissipation for rock-solid settled piles. */
            const float3 vt = v_rel - n * vn;
            dvt_sum = dvt_sum - vt * 0.08f;
            tan_hits += 1.0f;
          }
        }
      }
    }
  }
  float3 v_out = vi;
  if (norm_hits > 0.0f) {
    v_out = v_out + dv_sum * (1.0f / norm_hits);
  }
  if (tan_hits > 0.0f) {
    v_out = v_out + dvt_sum * (1.0f / tan_hits);
  }
  sorted_vel_out[si] = to_cvec3(v_out);
  vel_global[sorted_orig_idx[si]] = to_cvec3(v_out);
}

/* -------------------------------------------------------------------- */
/** Counting-Sort Uniform Triangle Spatial Grid (Cloth Self & Multi-Layer) */

constexpr int32_t SURFACE_CAND_K = 32;

__device__ __forceinline__ bool dev_tri_cell_bounds_from_aabb(const float3 &bmin,
                                                              const float3 &bmax,
                                                              const float inv_cell_size,
                                                              const float pad,
                                                              int32_t &cmin_x,
                                                              int32_t &cmin_y,
                                                              int32_t &cmin_z,
                                                              int32_t &cmax_x,
                                                              int32_t &cmax_y,
                                                              int32_t &cmax_z)
{
  if (!isfinite(bmin.x) || !isfinite(bmin.y) || !isfinite(bmin.z) || !isfinite(bmax.x) ||
      !isfinite(bmax.y) || !isfinite(bmax.z))
  {
    return false;
  }
  cmin_x = int32_t(floorf((bmin.x - pad) * inv_cell_size));
  cmin_y = int32_t(floorf((bmin.y - pad) * inv_cell_size));
  cmin_z = int32_t(floorf((bmin.z - pad) * inv_cell_size));
  cmax_x = int32_t(floorf((bmax.x + pad) * inv_cell_size));
  cmax_y = int32_t(floorf((bmax.y + pad) * inv_cell_size));
  cmax_z = int32_t(floorf((bmax.z + pad) * inv_cell_size));
  if (cmax_x < cmin_x || cmax_y < cmin_y || cmax_z < cmin_z) {
    return false;
  }
  const int32_t nx = cmax_x - cmin_x + 1;
  const int32_t ny = cmax_y - cmin_y + 1;
  const int32_t nz = cmax_z - cmin_z + 1;
  return (nx >= 1 && ny >= 1 && nz >= 1 && nx <= 6 && ny <= 6 && nz <= 6 && nx * ny * nz <= 64);
}

__global__ void kernel_tri_hash_count(const int32_t num_tris,
                                      const float inv_cell_size,
                                      const uint32_t table_mask,
                                      const float extra_pad,
                                      const DeformableCudaClothTri *__restrict__ tris,
                                      const float4 *__restrict__ pos_im,
                                      const uint8_t *__restrict__ self_collide_flag,
                                      float4 *__restrict__ t_aabb_lo,
                                      float4 *__restrict__ t_aabb_hi,
                                      int4 *__restrict__ t_tri_verts,
                                      int32_t *__restrict__ cell_count,
                                      const uint8_t require_self_col_flag = 1)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if ((t.flags & 1) || (require_self_col_flag != 0 && !self_collide_flag[t.v0])) {
    t_aabb_lo[ti] = make_float4(1e30f, 1e30f, 1e30f, __int_as_float(-1));
    t_aabb_hi[ti] = make_float4(-1e30f, -1e30f, -1e30f, 0.0f);
    return;
  }
  const float3 a = make_f3(pos_im[t.v0]);
  const float3 b = make_f3(pos_im[t.v1]);
  const float3 c = make_f3(pos_im[t.v2]);
  /* Current-position AABB avoids 6x6x6 swept-cell overflow into brute-force overflow_tris while
   * narrow-phase still uses exact [prev_pos, pos] swept crossing CCD! */
  const float3 bmin = make_float3(fminf(a.x, fminf(b.x, c.x)),
                                  fminf(a.y, fminf(b.y, c.y)),
                                  fminf(a.z, fminf(b.z, c.z)));
  const float3 bmax = make_float3(fmaxf(a.x, fmaxf(b.x, c.x)),
                                  fmaxf(a.y, fmaxf(b.y, c.y)),
                                  fmaxf(a.z, fmaxf(b.z, c.z)));
  t_aabb_lo[ti] = make_float4(bmin.x, bmin.y, bmin.z, __int_as_float(t.body_id));
  t_aabb_hi[ti] = make_float4(bmax.x, bmax.y, bmax.z, t.thickness);
  t_tri_verts[ti] = make_int4(t.v0, t.v1, t.v2, 0);

  const float pad = t.thickness + extra_pad;
  int32_t x0, y0, z0, x1, y1, z1;
  if (!dev_tri_cell_bounds_from_aabb(bmin, bmax, inv_cell_size, pad, x0, y0, z0, x1, y1, z1)) {
    return;
  }
  for (int32_t cz = z0; cz <= z1; ++cz) {
    for (int32_t cy = y0; cy <= y1; ++cy) {
      for (int32_t cx = x0; cx <= x1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        atomicAdd(&cell_count[slot], 1);
      }
    }
  }
}

__device__ __forceinline__ int32_t dev_pack_cell_tag(const int32_t cx,
                                                     const int32_t cy,
                                                     const int32_t cz)
{
  return int32_t((uint32_t(cx) & 0x3FFu) | ((uint32_t(cy) & 0x3FFu) << 10) |
                 ((uint32_t(cz) & 0xFFFu) << 20));
}

__global__ void kernel_tri_hash_scatter(const int32_t num_tris,
                                        const float inv_cell_size,
                                        const uint32_t table_mask,
                                        const float extra_pad,
                                        const int32_t max_entries,
                                        const int32_t max_overflow,
                                        const float4 *t_aabb_lo,
                                        const float4 *t_aabb_hi,
                                        int32_t *cell_cursor,
                                        int2 *tri_entries,
                                        int32_t *overflow_tris,
                                        int32_t *overflow_cursor)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const float4 lo = t_aabb_lo[ti];
  if (__float_as_int(lo.w) < 0) {
    return;
  }
  const float4 hi = t_aabb_hi[ti];
  const float3 bmin = make_float3(lo.x, lo.y, lo.z);
  const float3 bmax = make_float3(hi.x, hi.y, hi.z);
  const float pad = hi.w + extra_pad;
  int32_t x0, y0, z0, x1, y1, z1;
  if (!dev_tri_cell_bounds_from_aabb(bmin, bmax, inv_cell_size, pad, x0, y0, z0, x1, y1, z1)) {
    const int32_t oidx = atomicAdd(overflow_cursor, 1);
    if (oidx < max_overflow) {
      overflow_tris[oidx] = ti;
    }
    return;
  }
  bool added_overflow = false;
  for (int32_t cz = z0; cz <= z1; ++cz) {
    for (int32_t cy = y0; cy <= y1; ++cy) {
      for (int32_t cx = x0; cx <= x1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        const int32_t dst = atomicAdd(&cell_cursor[slot], 1);
        if (dst < max_entries) {
          tri_entries[dst] = make_int2(ti, dev_pack_cell_tag(cx, cy, cz));
        }
        else if (!added_overflow) {
          const int32_t oidx = atomicAdd(overflow_cursor, 1);
          if (oidx < max_overflow) {
            overflow_tris[oidx] = ti;
          }
          added_overflow = true;
        }
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** Hard Point-Triangle Collision (Self-Collision, Multi-Layer Cloth, Grain-vs-Cloth) */

template<bool CheckTopo>
__device__ __forceinline__ void dev_resolve_point_tri_contact(
    const int32_t vi,
    const float3 &xi,
    const float3 &xi_prev,
    const float3 &rest_i,
    const float im_i,
    const float r_i,
    const float rest_edge_i,
    const float mu_s_i,
    const float mu_d_i,
    const int32_t body_i,
    const uint8_t is_grain_i,
    const float margin,
    const uint8_t ground_plane,
    const float ground_height,
    const DeformableCudaClothTri &t,
    const DeformableCudaVec3 *pos,
    const DeformableCudaVec3 *prev_pos,
    const DeformableCudaVec3 *rest_pos,
    const float *inv_mass,
    const uint8_t *self_collide_flag,
    DeformableCudaVec3 *dx_accum,
    float *abs_pen_accum,
    float *max_pen_accum,
    uint8_t *in_contact,
    float3 &vi_dx_sum,
    float &vi_abs_pen,
    float &vi_max_pen,
    uint8_t &vi_hit,
    int32_t &local_contacts)
{
  if (CheckTopo) {
    if ((t.flags & 1) || !self_collide_flag[t.v0]) {
      return;
    }
    if (!is_grain_i && body_i == t.body_id && (vi == t.v0 || vi == t.v1 || vi == t.v2)) {
      return;
    }
  }

  /* Quick triangle AABB reject BEFORE touching rest_pos or prev_pos! */
  const float min_d = r_i + t.thickness + margin;
  const float3 a = make_f3(pos[t.v0]);
  const float3 b = make_f3(pos[t.v1]);
  const float3 c = make_f3(pos[t.v2]);
  if (xi.x < fminf(a.x, fminf(b.x, c.x)) - min_d ||
      xi.x > fmaxf(a.x, fmaxf(b.x, c.x)) + min_d ||
      xi.y < fminf(a.y, fminf(b.y, c.y)) - min_d ||
      xi.y > fmaxf(a.y, fmaxf(b.y, c.y)) + min_d ||
      xi.z < fminf(a.z, fminf(b.z, c.z)) - min_d ||
      xi.z > fmaxf(a.z, fmaxf(b.z, c.z)) + min_d)
  {
    return;
  }

  /* Prevent self-collision on the same body within topological neighborhood. */
  if (CheckTopo && !is_grain_i && body_i == t.body_id) {
    const float excl = fmaxf(min_d * 2.15f, rest_edge_i * 2.05f);
    const float excl2 = excl * excl;
    const float3 d0 = rest_i - make_f3(rest_pos[t.v0]);
    const float3 d1 = rest_i - make_f3(rest_pos[t.v1]);
    const float3 d2 = rest_i - make_f3(rest_pos[t.v2]);
    if (dot3(d0, d0) < excl2 || dot3(d1, d1) < excl2 || dot3(d2, d2) < excl2) {
      return;
    }
  }

  float3 bary;
  int32_t feat = 6;
  const float3 cp = dev_closest_point_tri_feat(xi, a, b, c, bary, feat);
  const float3 diff = xi - cp;
  const float dist2 = dot3(diff, diff);

  const float flip_pad = min_d * 2.5f;
  bool flipped = false;
  float3 n_curr = make_float3(0.0f, 0.0f, 1.0f);
  float prev_sd = 0.0f;
  bool loaded_prev = false;
  float3 a_p, b_p, c_p;

  /* Only load prev_pos and compute normals when actually close enough to flip or collide! */
  if (dist2 < flip_pad * flip_pad && feat == 6) {
    a_p = make_f3(prev_pos[t.v0]);
    b_p = make_f3(prev_pos[t.v1]);
    c_p = make_f3(prev_pos[t.v2]);
    loaded_prev = true;
    n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
    const float3 n_prev = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_curr);
    const float3 cp_prev = a_p * bary.x + b_p * bary.y + c_p * bary.z;
    prev_sd = dot3(xi_prev - cp_prev, n_prev);
    const float curr_sd = dot3(diff, n_curr);
    if (fabsf(prev_sd) > 1e-5f &&
        ((prev_sd > 0.0f && curr_sd < 0.0f) || (prev_sd < 0.0f && curr_sd > 0.0f)))
    {
      flipped = true;
    }
  }
  if (!flipped && dist2 >= min_d * min_d) {
    return;
  }

  if (!loaded_prev) {
    a_p = make_f3(prev_pos[t.v0]);
    b_p = make_f3(prev_pos[t.v1]);
    c_p = make_f3(prev_pos[t.v2]);
    n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
  }

  const float dist = sqrtf(fmaxf(dist2, 0.0f));
  float3 n_push;
  float pen;
  if (flipped) {
    const float prev_sign = (prev_sd >= 0.0f) ? 1.0f : -1.0f;
    n_push = n_curr * prev_sign;
    pen = min_d + dist;
  }
  else {
    n_push = (dist > 1e-7f) ? (diff * (1.0f / dist)) : n_curr;
    pen = min_d - dist;
  }
  pen = fminf(pen, 0.10f);

  const float im_a_raw = inv_mass[t.v0];
  const float im_b_raw = inv_mass[t.v1];
  const float im_c_raw = inv_mass[t.v2];
  /* Floor-supported cloth transfers downward grain normal load to the ground instead of sinking
   * below ground_height and letting the heavy grain crush straight through the cloth. */
  const float ground_tol = ground_height + t.thickness + 0.0025f;
  const bool block_down = (is_grain_i != 0 && ground_plane != 0 && n_push.z > 0.15f);
  const float im_a = (block_down && a.z <= ground_tol) ? 0.0f : im_a_raw;
  const float im_b = (block_down && b.z <= ground_tol) ? 0.0f : im_b_raw;
  const float im_c = (block_down && c.z <= ground_tol) ? 0.0f : im_c_raw;
  const float w_t = bary.x * bary.x * im_a + bary.y * bary.y * im_b + bary.z * bary.z * im_c;
  const float denom = im_i + w_t;
  if (denom <= 1e-12f) {
    return;
  }
  const float inv_denom = 1.0f / denom;

  /* Relative tangential Coulomb friction. */
  const float3 tri_disp = (a - a_p) * bary.x + (b - b_p) * bary.y + (c - c_p) * bary.z;
  const float3 rel = (xi - xi_prev) - tri_disp;
  const float3 tan = rel - n_push * dot3(rel, n_push);
  const float tlen = len3(tan);
  float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
  if (tlen > 1e-7f) {
    const float mu_s = 0.5f * (mu_s_i + t.friction_static);
    const float mu_d = 0.5f * (mu_d_i + t.friction_dynamic);
    const float ratio = (tlen <= mu_s * pen) ? 1.0f : fminf(mu_d * pen / tlen, 1.0f);
    fric_vec = tan * (-ratio);
  }
  const float3 corr = n_push * pen + fric_vec;

  /* Accumulate thread-local vi contribution in registers (eliminates 5 atomics per contact!). */
  if (im_i > 0.0f) {
    const float3 dv = corr * (im_i * inv_denom);
    vi_dx_sum = vi_dx_sum + dv;
    vi_abs_pen += pen;
    vi_max_pen = fmaxf(vi_max_pen, pen);
    vi_hit = 1;
  }
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  const float bs[3] = {bary.x, bary.y, bary.z};
  const float ims[3] = {im_a, im_b, im_c};
  for (int k = 0; k < 3; ++k) {
    if (ims[k] > 0.0f && bs[k] > 1e-6f) {
      const float3 dt_v = corr * (-bs[k] * ims[k] * inv_denom);
      atomicAdd(&dx_accum[vs[k]].x, dt_v.x);
      atomicAdd(&dx_accum[vs[k]].y, dt_v.y);
      atomicAdd(&dx_accum[vs[k]].z, dt_v.z);
      const float spen = pen * bs[k];
      atomicAdd(&abs_pen_accum[vs[k]], spen);
      dev_atomic_max_pos_float(&max_pen_accum[vs[k]], spen);
      in_contact[vs[k]] = 1;
    }
  }
  ++local_contacts;
}

__global__ void kernel_surface_build_candidates(const int32_t num_verts,
                                                const float inv_cell_size,
                                                const uint32_t table_mask,
                                                const float margin,
                                                const float pair_pad,
                                                const int32_t *cell_start,
                                                const int32_t *cell_end,
                                                const int2 *tri_entries,
                                                const int32_t max_entries,
                                                const int32_t *overflow_count_ptr,
                                                const float4 *t_aabb_lo,
                                                const float4 *t_aabb_hi,
                                                const int4 *t_tri_verts,
                                                const DeformableCudaVec3 *pos,
                                                const DeformableCudaVec3 *rest_pos,
                                                const float *radius,
                                                const float *rest_edge_len,
                                                const int32_t *body_id,
                                                const int32_t *collision_group,
                                                const uint8_t *self_collide_flag,
                                                const uint8_t *is_grain_flag,
                                                int32_t *cand_tris,
                                                int32_t *cand_counts,
                                                int32_t *cand_has_overflow)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  if (!self_collide_flag[vi]) {
    cand_counts[vi] = 0;
    return;
  }
  if (is_grain_flag[vi]) {
    cand_counts[vi] = -1;
    *cand_has_overflow = 1;
    return;
  }
  if (overflow_count_ptr && *overflow_count_ptr > 0) {
    *cand_has_overflow = 1;
  }

  const float3 xi = make_f3(pos[vi]);
  const float3 rest_i = make_f3(rest_pos[vi]);
  const float r_i = radius[vi];
  const float rest_edge_i = rest_edge_len[vi];
  const int32_t body_i = body_id[vi];
  const int32_t grp_i = collision_group[vi];

  const int32_t cx = int32_t(floorf(xi.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(xi.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(xi.z * inv_cell_size));
  const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
  const int32_t begin = __ldg(&cell_start[slot]);
  const int32_t raw_end = __ldg(&cell_end[slot]);
  const int32_t end = (raw_end < max_entries) ? raw_end : max_entries;
  const int32_t capped_end = (end - begin > 512) ? (begin + 512) : end;

  const int32_t cell_tag = dev_pack_cell_tag(cx, cy, cz);
  int32_t cnt = 0;
  bool ovf = false;
  for (int32_t ei = begin; ei < capped_end; ++ei) {
    const int2 ent = __ldg(&tri_entries[ei]);
    if (ent.y != cell_tag) {
      continue;
    }
    const int32_t ti = ent.x;
    const float4 lo = __ldg(&t_aabb_lo[ti]);
    const int32_t t_body = __float_as_int(lo.w);
    if (t_body < 0) {
      continue;
    }
    const float4 hi = __ldg(&t_aabb_hi[ti]);
    const float min_d = r_i + hi.w + margin;
    const float q_d = min_d + pair_pad;
    if (xi.x < lo.x - q_d || xi.x > hi.x + q_d || xi.y < lo.y - q_d || xi.y > hi.y + q_d ||
        xi.z < lo.z - q_d || xi.z > hi.z + q_d)
    {
      continue;
    }
    const int4 tv = __ldg(&t_tri_verts[ti]);
    if (body_i != t_body && !dev_groups_collide(grp_i, __ldg(&collision_group[tv.x]))) {
      continue;
    }
    if (body_i == t_body) {
      if (vi == tv.x || vi == tv.y || vi == tv.z) {
        continue;
      }
      const float excl = fmaxf(min_d * 2.15f, rest_edge_i * 2.05f);
      const float excl2 = excl * excl;
      const float3 d0 = rest_i - make_f3(rest_pos[tv.x]);
      const float3 d1 = rest_i - make_f3(rest_pos[tv.y]);
      const float3 d2 = rest_i - make_f3(rest_pos[tv.z]);
      if (dot3(d0, d0) < excl2 || dot3(d1, d1) < excl2 || dot3(d2, d2) < excl2) {
        continue;
      }
    }
    /* Tight sphere-vs-triangle filter keeps only genuinely nearby candidates. */
    float3 bary;
    int32_t feat = 6;
    const float3 cp = dev_closest_point_tri_feat(
        xi, make_f3(pos[tv.x]), make_f3(pos[tv.y]), make_f3(pos[tv.z]), bary, feat);
    const float3 diff = xi - cp;
    if (dot3(diff, diff) > q_d * q_d) {
      continue;
    }
    if (cnt < SURFACE_CAND_K) {
      cand_tris[cnt * num_verts + vi] = ti;
      ++cnt;
    }
    else {
      ovf = true;
      break;
    }
  }
  if (ovf) {
    cand_counts[vi] = -1;
    *cand_has_overflow = 1;
  }
  else {
    cand_counts[vi] = cnt;
  }
}

__global__ void kernel_surface_contact_project_from_cands(const int32_t num_verts,
                                                          const float margin,
                                                          const uint8_t ground_plane,
                                                          const float ground_height,
                                                          const int32_t *cand_tris,
                                                          const int32_t *cand_counts,
                                                          const DeformableCudaClothTri *tris,
                                                          const DeformableCudaVec3 *pos,
                                                          const DeformableCudaVec3 *prev_pos,
                                                          const DeformableCudaVec3 *rest_pos,
                                                          const float *inv_mass,
                                                          const float *radius,
                                                          const float *rest_edge_len,
                                                          const float *friction_static,
                                                          const float *friction_dynamic,
                                                          const int32_t *body_id,
                                                          const uint8_t *self_collide_flag,
                                                          const uint8_t *is_grain_flag,
                                                          DeformableCudaVec3 *dx_accum,
                                                          float *abs_pen_accum,
                                                          float *max_pen_accum,
                                                          int32_t *contact_counter,
                                                          uint8_t *in_contact)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const int32_t cnt = cand_counts[vi];
  if (cnt <= 0) {
    return;
  }
  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);
  const float3 rest_i = make_f3(rest_pos[vi]);
  const float im_i = inv_mass[vi];
  const float r_i = radius[vi];
  const float rest_edge_i = rest_edge_len[vi];
  const float mu_s_i = friction_static[vi];
  const float mu_d_i = friction_dynamic[vi];
  const int32_t body_i = body_id[vi];
  const uint8_t is_grain_i = is_grain_flag[vi];

  float3 vi_dx_sum = make_float3(0.0f, 0.0f, 0.0f);
  float vi_abs_pen = 0.0f;
  float vi_max_pen = 0.0f;
  uint8_t vi_hit = 0;
  int32_t local_contacts = 0;

  for (int32_t j = 0; j < cnt; ++j) {
    const int32_t ti = cand_tris[j * num_verts + vi];
    dev_resolve_point_tri_contact<false>(vi,
                                         xi,
                                         xi_prev,
                                         rest_i,
                                         im_i,
                                         r_i,
                                         rest_edge_i,
                                         mu_s_i,
                                         mu_d_i,
                                         body_i,
                                         is_grain_i,
                                         margin,
                                         ground_plane,
                                         ground_height,
                                         tris[ti],
                                         pos,
                                         prev_pos,
                                         rest_pos,
                                         inv_mass,
                                         self_collide_flag,
                                         dx_accum,
                                         abs_pen_accum,
                                         max_pen_accum,
                                         in_contact,
                                         vi_dx_sum,
                                         vi_abs_pen,
                                         vi_max_pen,
                                         vi_hit,
                                         local_contacts);
  }

  if (vi_hit) {
    atomicAdd(&dx_accum[vi].x, vi_dx_sum.x);
    atomicAdd(&dx_accum[vi].y, vi_dx_sum.y);
    atomicAdd(&dx_accum[vi].z, vi_dx_sum.z);
    atomicAdd(&abs_pen_accum[vi], vi_abs_pen);
    dev_atomic_max_pos_float(&max_pen_accum[vi], vi_max_pen);
    in_contact[vi] = 1;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ void kernel_surface_contact_project(const int32_t num_verts,
                                               const float inv_cell_size,
                                               const uint32_t table_mask,
                                               const float margin,
                                               const uint8_t ground_plane,
                                               const float ground_height,
                                               const uint8_t only_grains,
                                               const int32_t *cand_counts,
                                               const int32_t *cand_has_overflow,
                                               const int32_t *cell_start,
                                               const int32_t *cell_end,
                                               const int2 *tri_entries,
                                               const int32_t max_entries,
                                               const int32_t *overflow_tris,
                                               const int32_t *overflow_count_ptr,
                                               const int32_t max_overflow,
                                               const DeformableCudaClothTri *tris,
                                               const DeformableCudaVec3 *pos,
                                               const DeformableCudaVec3 *prev_pos,
                                               const DeformableCudaVec3 *rest_pos,
                                               const float *inv_mass,
                                               const float *radius,
                                               const float *rest_edge_len,
                                               const float *friction_static,
                                               const float *friction_dynamic,
                                               const int32_t *body_id,
                                               const int32_t *collision_group,
                                               const uint8_t *self_collide_flag,
                                               const uint8_t *is_grain_flag,
                                               DeformableCudaVec3 *dx_accum,
                                               float *abs_pen_accum,
                                               float *max_pen_accum,
                                               int32_t *contact_counter,
                                               uint8_t *in_contact)
{
  if (cand_has_overflow && !(*cand_has_overflow)) {
    return;
  }
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  if (!self_collide_flag[vi]) {
    return;
  }
  if (only_grains && !is_grain_flag[vi]) {
    return;
  }
  const bool only_tri_overflow = (!only_grains && cand_counts != nullptr && cand_counts[vi] >= 0);
  const int32_t raw_ov = overflow_count_ptr ? *overflow_count_ptr : 0;
  const int32_t overflow_count = (raw_ov < max_overflow) ? raw_ov : max_overflow;
  if (only_tri_overflow && overflow_count <= 0) {
    return;
  }
  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);
  const float3 rest_i = make_f3(rest_pos[vi]);
  const float im_i = inv_mass[vi];
  const float r_i = radius[vi];
  const float rest_edge_i = rest_edge_len[vi];
  const float mu_s_i = friction_static[vi];
  const float mu_d_i = friction_dynamic[vi];
  const int32_t body_i = body_id[vi];
  const int32_t grp_i = collision_group[vi];
  const uint8_t is_grain_i = is_grain_flag[vi];

  float3 vi_dx_sum = make_float3(0.0f, 0.0f, 0.0f);
  float vi_abs_pen = 0.0f;
  float vi_max_pen = 0.0f;
  uint8_t vi_hit = 0;
  int32_t local_contacts = 0;

  if (!only_tri_overflow) {
    /* Query cell range covering particle radius + margin. */
    const float qpad = is_grain_i ? (r_i + margin) : 0.0f;
    int32_t cx0 = int32_t(floorf((xi.x - qpad) * inv_cell_size));
    int32_t cy0 = int32_t(floorf((xi.y - qpad) * inv_cell_size));
    int32_t cz0 = int32_t(floorf((xi.z - qpad) * inv_cell_size));
    int32_t cx1 = int32_t(floorf((xi.x + qpad) * inv_cell_size));
    int32_t cy1 = int32_t(floorf((xi.y + qpad) * inv_cell_size));
    int32_t cz1 = int32_t(floorf((xi.z + qpad) * inv_cell_size));
    if (cx1 - cx0 > 2) {
      const int32_t m = (cx0 + cx1) >> 1;
      cx0 = m - 1;
      cx1 = m + 1;
    }
    if (cy1 - cy0 > 2) {
      const int32_t m = (cy0 + cy1) >> 1;
      cy0 = m - 1;
      cy1 = m + 1;
    }
    if (cz1 - cz0 > 2) {
      const int32_t m = (cz0 + cz1) >> 1;
      cz0 = m - 1;
      cz1 = m + 1;
    }

    const bool single_cell = (cx0 == cx1 && cy0 == cy1 && cz0 == cz1);
    if (single_cell) {
      const uint32_t slot = dev_hash_cell(cx0, cy0, cz0, table_mask);
      const int32_t begin = cell_start[slot];
      const int32_t end = (cell_end[slot] < max_entries) ? cell_end[slot] : max_entries;
      const int32_t capped_end = (end - begin > 512) ? (begin + 512) : end;
      const int32_t cell_tag = dev_pack_cell_tag(cx0, cy0, cz0);
      for (int32_t ei = begin; ei < capped_end; ++ei) {
        const int2 ent = tri_entries[ei];
        if (ent.y != cell_tag) {
          continue;
        }
        const int32_t ti = ent.x;
        const DeformableCudaClothTri &tr = tris[ti];
        if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
          continue;
        }
        dev_resolve_point_tri_contact<true>(vi,
                                            xi,
                                            xi_prev,
                                            rest_i,
                                            im_i,
                                            r_i,
                                            rest_edge_i,
                                            mu_s_i,
                                            mu_d_i,
                                            body_i,
                                            is_grain_i,
                                            margin,
                                            ground_plane,
                                            ground_height,
                                            tr,
                                            pos,
                                            prev_pos,
                                            rest_pos,
                                            inv_mass,
                                            self_collide_flag,
                                            dx_accum,
                                            abs_pen_accum,
                                            max_pen_accum,
                                            in_contact,
                                            vi_dx_sum,
                                            vi_abs_pen,
                                            vi_max_pen,
                                            vi_hit,
                                            local_contacts);
      }
    }
    else {
      int32_t seen[24];
      int32_t seen_cnt = 0;
      for (int32_t cz = cz0; cz <= cz1; ++cz) {
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
          for (int32_t cx = cx0; cx <= cx1; ++cx) {
            const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
            const int32_t begin = cell_start[slot];
            const int32_t end = (cell_end[slot] < max_entries) ? cell_end[slot] : max_entries;
            const int32_t capped_end = (end - begin > 512) ? (begin + 512) : end;
            const int32_t cell_tag = dev_pack_cell_tag(cx, cy, cz);
            for (int32_t ei = begin; ei < capped_end; ++ei) {
              const int2 ent = tri_entries[ei];
              if (ent.y != cell_tag) {
                continue;
              }
              const int32_t ti = ent.x;
              bool dup = false;
              for (int32_t s = 0; s < seen_cnt; ++s) {
                if (seen[s] == ti) {
                  dup = true;
                  break;
                }
              }
              if (dup) {
                continue;
              }
              if (seen_cnt < 24) {
                seen[seen_cnt++] = ti;
              }
              const DeformableCudaClothTri &tr = tris[ti];
              if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
                continue;
              }
              dev_resolve_point_tri_contact<true>(vi,
                                                  xi,
                                                  xi_prev,
                                                  rest_i,
                                                  im_i,
                                                  r_i,
                                                  rest_edge_i,
                                                  mu_s_i,
                                                  mu_d_i,
                                                  body_i,
                                                  is_grain_i,
                                                  margin,
                                                  ground_plane,
                                                  ground_height,
                                                  tr,
                                                  pos,
                                                  prev_pos,
                                                  rest_pos,
                                                  inv_mass,
                                                  self_collide_flag,
                                                  dx_accum,
                                                  abs_pen_accum,
                                                  max_pen_accum,
                                                  in_contact,
                                                  vi_dx_sum,
                                                  vi_abs_pen,
                                                  vi_max_pen,
                                                  vi_hit,
                                                  local_contacts);
            }
          }
        }
      }
    }
  }

  for (int32_t oi = 0; oi < overflow_count; ++oi) {
    const int32_t ti = overflow_tris[oi];
    const DeformableCudaClothTri &tr = tris[ti];
    if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
      continue;
    }
    dev_resolve_point_tri_contact<true>(vi,
                                        xi,
                                        xi_prev,
                                        rest_i,
                                        im_i,
                                        r_i,
                                        rest_edge_i,
                                        mu_s_i,
                                        mu_d_i,
                                        body_i,
                                        is_grain_i,
                                        margin,
                                        ground_plane,
                                        ground_height,
                                        tr,
                                        pos,
                                        prev_pos,
                                        rest_pos,
                                        inv_mass,
                                        self_collide_flag,
                                        dx_accum,
                                        abs_pen_accum,
                                        max_pen_accum,
                                        in_contact,
                                        vi_dx_sum,
                                        vi_abs_pen,
                                        vi_max_pen,
                                        vi_hit,
                                        local_contacts);
  }

  if (vi_hit) {
    atomicAdd(&dx_accum[vi].x, vi_dx_sum.x);
    atomicAdd(&dx_accum[vi].y, vi_dx_sum.y);
    atomicAdd(&dx_accum[vi].z, vi_dx_sum.z);
    atomicAdd(&abs_pen_accum[vi], vi_abs_pen);
    dev_atomic_max_pos_float(&max_pen_accum[vi], vi_max_pen);
    in_contact[vi] = 1;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ void kernel_apply_surface_dx(const int32_t num_verts,
                                        const float relax,
                                        const float *inv_mass,
                                        DeformableCudaVec3 *pos,
                                        DeformableCudaVec3 *dx_accum,
                                        float *abs_pen_accum,
                                        float *max_pen_accum)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float max_p = max_pen_accum[vi];
  if (max_p > 0.0f && inv_mass[vi] > 0.0f) {
    const float eff_count = fmaxf(abs_pen_accum[vi] / fmaxf(max_p, 1e-12f), 1.0f);
    const float3 dx = make_f3(dx_accum[vi]) * (relax / eff_count);
    const float max_step = 0.08f;
    const float dl = len3(dx);
    const float s = (dl > max_step) ? (max_step / dl) : 1.0f;
    pos[vi] = to_cvec3(make_f3(pos[vi]) + dx * s);
  }
  dx_accum[vi] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
  abs_pen_accum[vi] = 0.0f;
  max_pen_accum[vi] = 0.0f;
}

/* -------------------------------------------------------------------- */
/** Hard BVH + 3D SDF Closed-Shell Collider & Ground Projection */

__device__ __forceinline__ void dev_atomic_add_rbd_wrench(
    DeformableCudaRbdWrenchAccum *wrenches,
    const int32_t bid,
    const int32_t num_bodies,
    const float3 &contact_pos,
    const float3 &body_com,
    const float3 &dx_particle,
    const float mass_i,
    const float inv_h)
{
  if (wrenches == nullptr || bid < 0 || bid >= num_bodies || mass_i <= 0.0f || inv_h <= 0.0f) {
    return;
  }
  const float dx2 = dot3(dx_particle, dx_particle);
  if (dx2 <= 1e-14f || !isfinite(dx2)) {
    return;
  }
  const float3 J = dx_particle * (-mass_i * inv_h);
  const float3 r = contact_pos - body_com;
  const float3 tau = cross3(r, J);
  if (!isfinite(J.x) || !isfinite(J.y) || !isfinite(J.z) || !isfinite(tau.x) ||
      !isfinite(tau.y) || !isfinite(tau.z))
  {
    return;
  }
  atomicAdd(&wrenches[bid].fx, J.x);
  atomicAdd(&wrenches[bid].fy, J.y);
  atomicAdd(&wrenches[bid].fz, J.z);
  atomicAdd(&wrenches[bid].tx, tau.x);
  atomicAdd(&wrenches[bid].ty, tau.y);
  atomicAdd(&wrenches[bid].tz, tau.z);
  atomicAdd(&wrenches[bid].contacts, 1);
}

__device__ __forceinline__ void dev_eval_effective_coulomb_friction(
    const float body_mu_s,
    const float body_mu_d,
    const float surf_mu_s,
    const float surf_mu_d,
    const DeformableCudaParams &params,
    float &r_mu_s,
    float &r_mu_d)
{
  if (params.dynamic_scale < 0.0f) {
    r_mu_s = 0.0f;
    r_mu_d = 0.0f;
    return;
  }
  /* Geometric mean respects friction == 0 on either body or collider (true frictionless surfaces)
   * and smoothly blends dissimilar materials without discontinuous floor jumps. */
  const float base_s = sqrtf(fmaxf(body_mu_s, 0.0f) * fmaxf(surf_mu_s, 0.0f));
  const float base_d = sqrtf(fmaxf(body_mu_d, 0.0f) * fmaxf(surf_mu_d, 0.0f));
  const float stat_scale = fmaxf(params.static_threshold, 0.0f) * 2.0f;
  const float dyn_scale = fmaxf(params.dynamic_scale, 0.0f) * 10.0f;
  r_mu_s = base_s * stat_scale;
  r_mu_d = base_d * dyn_scale;
  if (r_mu_s > 0.0f && r_mu_d > r_mu_s) {
    r_mu_d = r_mu_s;
  }
}

__device__ __forceinline__ void dev_project_single_particle_colliders_ground(
    float3 &xi,
    const float3 &xi_prev,
    const float r_i,
    const float mu_s_i,
    const float mu_d_i,
    const uint32_t side_mask,
    const float substep_t,
    const DeformableCudaParams &params,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK],
    const float *__restrict__ sdf_data,
    uint8_t &r_in_contact,
    int32_t &local_contacts,
    const float inv_mass_i = 0.0f,
    const float inv_h = 0.0f,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  const float inv_sub = 1.0f / fmaxf(float(params.substeps), 1.0f);

  for (int32_t k = 0; k < num_metas; ++k) {
    const DeformableCudaColliderMeta meta = metas[k];
    const float margin_k = r_i + meta.thickness + params.collision_margin;
    const float sticky_pad = (meta.sticky > 0.0f) ? 0.006f : 0.0f;
    const bool must_stay_inside = (meta.is_closed != 0 && k < 32 && ((side_mask & (1u << uint32_t(k))) != 0u));

    if (!must_stay_inside) {
      /* Always use swept [xi_prev, xi] AABB so fast particles never skip swept CCD on static thin meshes. */
      const float3 xlo = make_float3(
          fminf(xi.x, xi_prev.x), fminf(xi.y, xi_prev.y), fminf(xi.z, xi_prev.z));
      const float3 xhi = make_float3(
          fmaxf(xi.x, xi_prev.x), fmaxf(xi.y, xi_prev.y), fmaxf(xi.z, xi_prev.z));
      const float aabb_pad = margin_k + sticky_pad;
      if (xhi.x < meta.aabb_min.x - aabb_pad || xlo.x > meta.aabb_max.x + aabb_pad ||
          xhi.y < meta.aabb_min.y - aabb_pad || xlo.y > meta.aabb_max.y + aabb_pad ||
          xhi.z < meta.aabb_min.z - aabb_pad || xlo.z > meta.aabb_max.z + aabb_pad)
      {
        continue;
      }
    }

    const float3 xi_before_col = xi;

    if (meta.is_closed) {
      const float want_sign = must_stay_inside ? -1.0f : 1.0f;
      const float3 step_d = xi - xi_prev;
      const float step_len2 = dot3(step_d, step_d);
      const float col_sub_pad = meta.is_static ? 0.0f : (meta.sdf_motion_pad * inv_sub);
      const bool need_ccd = (!must_stay_inside &&
                             (!meta.is_static ||
                              step_len2 > (0.45f * margin_k) * (0.45f * margin_k)));
      float max_d2 = 1e30f;
      if (sdf_data != nullptr && meta.sdf_offset >= 0) {
        float sdf_v = 0.0f;
        if (dev_sample_sdf(xi, meta, sdf_data, sdf_v)) {
          const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - substep_t);
          const float signed_sdf = sdf_v * want_sign;
          const float seg_pad = (need_ccd ? sqrtf(step_len2) : 0.0f) + col_sub_pad;
          if (signed_sdf > eff_diag + margin_k + seg_pad) {
            continue;
          }
          if (!must_stay_inside && sdf_v > eff_diag + col_sub_pad) {
            max_d2 = fminf(max_d2, margin_k * margin_k);
          }
          else {
            const float bound = fabsf(sdf_v) + eff_diag + col_sub_pad + 0.001f;
            max_d2 = fminf(max_d2, bound * bound);
          }
        }
      }

      if (need_ccd) {
        float t_hit = 2.0f;
        float3 hit_n;
        float3 hit_pt = xi;
        const int32_t seg_tri = dev_bvh_segment_hit_smem(xi_prev,
                                                         xi,
                                                         substep_t,
                                                         margin_k,
                                                         meta,
                                                         bvh_nodes,
                                                         col_pos_curr,
                                                         col_pos_prev,
                                                         col_normals,
                                                         s_stack,
                                                         t_hit,
                                                         hit_n,
                                                         inv_sub,
                                                         &hit_pt);
        if (seg_tri >= 0) {
          xi = hit_pt + hit_n * margin_k;
          max_d2 = fmaxf(max_d2, (margin_k * 2.0f) * (margin_k * 2.0f));
          r_in_contact |= 3;
          ++local_contacts;
        }
      }

      float3 cp, pn, best_bary;
      float d2 = max_d2;
      const int32_t ti = dev_bvh_closest_tri_smem(
          xi, substep_t, max_d2, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, d2, &best_bary);
      if (ti < 0) {
        continue;
      }
      const float3 diff = xi - cp;
      const float dist = sqrtf(fmaxf(d2, 0.0f));
      const float signed_d = (dot3(diff, pn) >= 0.0f) ? dist : -dist;
      const float pen = margin_k - want_sign * signed_d;
      if (pen > 0.0f) {
        const float3 n_push = ((want_sign * signed_d > 0.0f) && dist > 1e-7f) ?
                                  (diff * (1.0f / dist)) :
                                  (pn * want_sign);
        float3 col_disp = make_float3(0.0f, 0.0f, 0.0f);
        if (!meta.is_static) {
          const DevColTriPos pc = col_pos_curr[ti];
          const DevColTriPos pp = col_pos_prev[ti];
          col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                      (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                      (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                     inv_sub;
        }
        float mu_s = 0.0f, mu_d = 0.0f;
        dev_eval_effective_coulomb_friction(
            mu_s_i, mu_d_i, meta.friction_static, meta.friction_dynamic, params, mu_s, mu_d);
        const float3 dp = (xi - xi_prev) - col_disp;
        const float dp_n = dot3(dp, n_push);
        const float3 dPtan = dp - n_push * dp_n;
        const float ldPtan = len3(dPtan);
        /* Exact per-pass PBD normal impulse `pen` telescopes cleanly across multi-pass collision
         * without compounding `-dp_n` K times! */
        const float ldPnml = pen;
        float fcoeff = 0.0f;
        if (ldPtan > 1e-7f && (mu_s > 0.0f || mu_d > 0.0f)) {
          float fkin = mu_d * ldPnml;
          fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
          fcoeff = (ldPtan >= mu_s * ldPnml) ? fkin : 1.0f;
        }
        if (meta.sticky > 0.0f) {
          fcoeff = fminf(1.0f, fcoeff + meta.sticky * (1.0f - fcoeff));
        }
        if (ldPtan > 1e-7f && fcoeff > 0.0f) {
          xi = xi - dPtan * fcoeff;
        }
        xi = xi + n_push * pen;
        r_in_contact |= 3;
        ++local_contacts;
      }
      else if (meta.sticky > 0.0f && pen > -sticky_pad) {
        const float3 n_push = pn * want_sign;
        float3 col_disp = make_float3(0.0f, 0.0f, 0.0f);
        if (!meta.is_static) {
          const DevColTriPos pc = col_pos_curr[ti];
          const DevColTriPos pp = col_pos_prev[ti];
          col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                      (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                      (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                     inv_sub;
        }
        const float3 dp = (xi - xi_prev) - col_disp;
        const float dp_n = dot3(dp, n_push);
        if (dp_n > 0.0f) {
          xi = xi - n_push * (dp_n * meta.sticky);
        }
        const float3 dPtan = dp - n_push * dp_n;
        xi = xi - dPtan * meta.sticky;
        r_in_contact |= 3;
      }
    }
    else {
      const float3 step_d = xi - xi_prev;
      const float step_len2 = dot3(step_d, step_d);
      const float col_sub_pad = meta.is_static ? 0.0f : (meta.sdf_motion_pad * inv_sub);
      const bool need_seg = (!meta.is_static || step_len2 > (0.5f * margin_k) * (0.5f * margin_k));
      if (sdf_data != nullptr && meta.sdf_offset >= 0) {
        float udf_v = 0.0f;
        if (dev_sample_sdf(xi, meta, sdf_data, udf_v)) {
          const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - substep_t);
          const float seg_len = (need_seg ? sqrtf(step_len2) : 0.0f) + col_sub_pad;
          if (udf_v > eff_diag + margin_k + seg_len) {
            continue;
          }
        }
      }
      if (need_seg) {
        float t_hit = 2.0f;
        float3 hit_n;
        float3 hit_pt = xi;
        const int32_t seg_tri = dev_bvh_segment_hit_smem(xi_prev,
                                                         xi,
                                                         substep_t,
                                                         margin_k,
                                                         meta,
                                                         bvh_nodes,
                                                         col_pos_curr,
                                                         col_pos_prev,
                                                         col_normals,
                                                         s_stack,
                                                         t_hit,
                                                         hit_n,
                                                         inv_sub,
                                                         &hit_pt);
        if (seg_tri >= 0) {
          const float3 rel_in = xi_prev - hit_pt;
          const float side = (dot3(rel_in, hit_n) >= 0.0f) ? 1.0f : -1.0f;
          const float3 n_push = hit_n * side;
          xi = hit_pt + n_push * margin_k;
          r_in_contact |= 3;
          ++local_contacts;
        }
      }
      float3 cp, pn, best_bary;
      const float query_r = margin_k + sticky_pad;
      float d2 = query_r * query_r;
      const int32_t ti = dev_bvh_closest_tri_smem(
          xi, substep_t, d2, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, d2, &best_bary);
      if (ti >= 0) {
        const float dist = sqrtf(fmaxf(d2, 0.0f));
        if (dist < margin_k) {
          float3 n_push = (dist > 1e-7f) ? ((xi - cp) * (1.0f / dist)) : pn;
          if (!meta.double_sided && dot3(n_push, pn) < 0.0f) {
            n_push = -n_push;
          }
          const float pen = margin_k - dist;
          float3 col_disp = make_float3(0.0f, 0.0f, 0.0f);
          if (!meta.is_static) {
            const DevColTriPos pc = col_pos_curr[ti];
            const DevColTriPos pp = col_pos_prev[ti];
            col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                        (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                        (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                       inv_sub;
          }
          const float3 rel = (xi - xi_prev) - col_disp;
          const float rel_n = dot3(rel, n_push);
          const float3 tan = rel - n_push * rel_n;
          const float tlen = len3(tan);
          float mu_s = 0.0f, mu_d = 0.0f;
          dev_eval_effective_coulomb_friction(
              mu_s_i, mu_d_i, meta.friction_static, meta.friction_dynamic, params, mu_s, mu_d);
          const float ldPnml = pen;
          float fcoeff = 0.0f;
          if (tlen > 1e-7f && (mu_s > 0.0f || mu_d > 0.0f)) {
            fcoeff = (tlen <= mu_s * ldPnml) ? 1.0f : fminf(mu_d * ldPnml / tlen, 1.0f);
          }
          if (meta.sticky > 0.0f) {
            fcoeff = fminf(1.0f, fcoeff + meta.sticky * (1.0f - fcoeff));
          }
          if (tlen > 1e-7f && fcoeff > 0.0f) {
            xi = xi - tan * fcoeff;
          }
          xi = xi + n_push * pen;
          r_in_contact |= 3;
          ++local_contacts;
        }
        else if (meta.sticky > 0.0f && dist < query_r) {
          float3 n_push = (dist > 1e-7f) ? ((xi - cp) * (1.0f / dist)) : pn;
          float3 col_disp = make_float3(0.0f, 0.0f, 0.0f);
          if (!meta.is_static) {
            const DevColTriPos pc = col_pos_curr[ti];
            const DevColTriPos pp = col_pos_prev[ti];
            col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                        (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                        (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                       inv_sub;
          }
          const float3 rel = (xi - xi_prev) - col_disp;
          const float rel_n = dot3(rel, n_push);
          if (rel_n > 0.0f) {
            xi = xi - n_push * (rel_n * meta.sticky);
          }
          const float3 tan = rel - n_push * rel_n;
          xi = xi - tan * meta.sticky;
          r_in_contact |= 3;
        }
      }
    }

    if (rbd_wrenches != nullptr && inv_mass_i > 0.0f && meta.rbd_body_id >= 0) {
      dev_atomic_add_rbd_wrench(rbd_wrenches,
                                meta.rbd_body_id,
                                num_rbd_bodies,
                                xi,
                                make_f3(meta.rbd_com),
                                xi - xi_before_col,
                                1.0f / inv_mass_i,
                                inv_h);
    }
  }

  /* Ground plane hard projection + unified Houdini Coulomb friction for BOTH XPBD & AVBD. */
  if (params.ground_plane) {
    const float pen = (params.ground_height + r_i) - xi.z;
    if (pen > 0.0f) {
      float mu_s = 0.0f, mu_d = 0.0f;
      dev_eval_effective_coulomb_friction(
          mu_s_i, mu_d_i, params.ground_friction, params.ground_friction * 0.5f, params, mu_s, mu_d);
      const float tx = xi.x - xi_prev.x;
      const float ty = xi.y - xi_prev.y;
      const float ldPtan = sqrtf(tx * tx + ty * ty);
      const float ldPnml = pen;
      if (ldPtan > 1e-7f && (mu_s > 0.0f || mu_d > 0.0f)) {
        float fkin = mu_d * ldPnml;
        fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
        const float fcoeff = (ldPtan >= mu_s * ldPnml) ? fkin : 1.0f;
        xi.x -= tx * fcoeff;
        xi.y -= ty * fcoeff;
      }
      xi.z += pen;
      r_in_contact |= 3;
      ++local_contacts;
    }
  }
}

__global__ __launch_bounds__(128, 4) void kernel_project_colliders_and_ground(
    const int32_t num_verts,
    const float substep_t,
    const DeformableCudaParams params,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    const float *__restrict__ sdf_data,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const uint32_t *__restrict__ inside_mask,
    uint8_t *__restrict__ in_contact,
    int32_t *contact_counter,
    const float inv_h = 0.0f,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 p_im = pos_im[vi];
  if (p_im.w <= 0.0f) {
    return;
  }
  float3 xi = make_f3(p_im);
  const float4 pr = prev_r[vi];
  uint8_t hit = in_contact[vi];
  int32_t local_contacts = 0;
  dev_project_single_particle_colliders_ground(xi,
                                               make_f3(pr),
                                               pr.w,
                                               __ldg(&friction_static[vi]),
                                               __ldg(&friction_dynamic[vi]),
                                               __ldg(&inside_mask[vi]),
                                               substep_t,
                                               params,
                                               num_metas,
                                               metas,
                                               bvh_nodes,
                                               col_pos_curr,
                                               col_pos_prev,
                                               col_normals,
                                               s_stack,
                                               sdf_data,
                                               hit,
                                               local_contacts,
                                               p_im.w,
                                               inv_h,
                                               num_rbd_bodies,
                                               rbd_wrenches);
  pos_im[vi] = make_float4(xi.x, xi.y, xi.z, p_im.w);
  if (local_contacts > 0) {
    hit |= 3; /* Bit 0 = in contact, Bit 1 = supported by rigid collider or ground plane. */
  }
  in_contact[vi] = hit;
  dev_block_add_contacts(local_contacts, contact_counter);
}

/** Post-velocity restitution (Physics Collider Bounce): reflects normal velocity cleanly using
 *  pre-substep incoming velocity (prev_vel) without mutating prev_pos or disrupting CCD/BDF2. */
__global__ __launch_bounds__(128, 4) void kernel_apply_collider_bounce(
    const int32_t num_verts,
    const float substep_t,
    const float inv_h,
    const DeformableCudaParams params,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    const float4 *__restrict__ pos_im,
    const DeformableCudaVec3 *__restrict__ prev_vel,
    DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ radius,
    const uint32_t *__restrict__ inside_mask,
    const uint8_t *__restrict__ in_contact)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  /* Only fire on rigid/ground contact (bit 1), never on pure cloth self-collision (bit 0 only). */
  if (vi >= num_verts || (in_contact[vi] & 2) == 0) {
    return;
  }
  const float4 p_im = pos_im[vi];
  if (p_im.w <= 0.0f) {
    return;
  }
  const float3 xi = make_f3(p_im);
  const float h_sub = (inv_h > 1e-6f) ? (1.0f / inv_h) : 0.0f;
  const float3 v_in = make_f3(prev_vel[vi]) + make_f3(params.gravity) * h_sub;
  float3 v_out = make_f3(vel[vi]);
  const float r_i = __ldg(&radius[vi]);
  const float inv_sub = 1.0f / fmaxf(float(params.substeps), 1.0f);
  bool changed = false;

  for (int32_t k = 0; k < num_metas; ++k) {
    const DeformableCudaColliderMeta meta = metas[k];
    if (meta.bounce <= 0.0f) {
      continue;
    }
    const float margin_k = r_i + meta.thickness + params.collision_margin;
    const float band = margin_k + 0.003f;
    if (xi.x < meta.aabb_min.x - band || xi.x > meta.aabb_max.x + band ||
        xi.y < meta.aabb_min.y - band || xi.y > meta.aabb_max.y + band ||
        xi.z < meta.aabb_min.z - band || xi.z > meta.aabb_max.z + band)
    {
      continue;
    }
    float3 cp, pn, best_bary;
    float d2 = band * band;
    const int32_t ti = dev_bvh_closest_tri_smem(
        xi, substep_t, d2, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, d2, &best_bary);
    if (ti < 0) {
      continue;
    }
    const float dist = sqrtf(fmaxf(d2, 0.0f));
    float3 n_push = pn;
    if (meta.is_closed) {
      const bool must_stay_inside =
          (k < 32 && ((inside_mask[vi] & (1u << uint32_t(k))) != 0u));
      n_push = must_stay_inside ? -pn : pn;
    }
    else if (dist > 1e-7f) {
      n_push = (xi - cp) * (1.0f / dist);
      if (!meta.double_sided && dot3(n_push, pn) < 0.0f) {
        n_push = -n_push;
      }
    }
    float3 col_vel = make_float3(0.0f, 0.0f, 0.0f);
    if (!meta.is_static) {
      const DevColTriPos pc = col_pos_curr[ti];
      const DevColTriPos pp = col_pos_prev[ti];
      const float3 col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                               (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                               (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                              inv_sub;
      col_vel = col_disp * inv_h;
    }
    const float vn_in = dot3(v_in - col_vel, n_push);
    if (vn_in < -0.15f) {
      const float target_vn = dot3(col_vel, n_push) - meta.bounce * vn_in;
      const float cur_vn = dot3(v_out, n_push);
      if (target_vn > cur_vn) {
        v_out = v_out + n_push * (target_vn - cur_vn);
        changed = true;
      }
    }
  }
  if (changed) {
    const float spd = len3(v_out);
    if (spd > params.max_velocity && spd > 1e-6f) {
      v_out = v_out * (params.max_velocity / spd);
    }
    vel[vi] = to_cvec3(v_out);
  }
}

__global__ __launch_bounds__(128, 4) void kernel_project_sorted_grains_colliders_ground(
    const int32_t num_grains,
    const float substep_t,
    const DeformableCudaParams params,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    const float *__restrict__ sdf_data,
    DeformableCudaVec3 *__restrict__ sorted_pos,
    const DeformableCudaVec3 *__restrict__ sorted_prev_pos,
    const float *__restrict__ sorted_im,
    const float *__restrict__ sorted_rad,
    const float *__restrict__ sorted_mu_s,
    const float *__restrict__ sorted_mu_d,
    const uint32_t *__restrict__ sorted_inside_mask,
    uint8_t *__restrict__ sorted_in_contact,
    int32_t *contact_counter,
    const float inv_h = 0.0f,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains || sorted_im[si] <= 0.0f) {
    return;
  }
  float3 xi = make_f3(sorted_pos[si]);
  uint8_t hit = sorted_in_contact[si];
  int32_t local_contacts = 0;
  dev_project_single_particle_colliders_ground(xi,
                                               make_f3(sorted_prev_pos[si]),
                                               sorted_rad[si],
                                               sorted_mu_s[si],
                                               sorted_mu_d[si],
                                               sorted_inside_mask[si],
                                               substep_t,
                                               params,
                                               num_metas,
                                               metas,
                                               bvh_nodes,
                                               col_pos_curr,
                                               col_pos_prev,
                                               col_normals,
                                               s_stack,
                                               sdf_data,
                                               hit,
                                               local_contacts,
                                               sorted_im[si],
                                               inv_h,
                                               num_rbd_bodies,
                                               rbd_wrenches);
  sorted_pos[si] = to_cvec3(xi);
  if (local_contacts > 0) {
    hit |= 3;
  }
  sorted_in_contact[si] = hit;
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** Substep-Independent Velocity Update + Contact Quiet Damping + Strain */

__global__ void kernel_update_velocities(const int32_t num_verts,
                                         const float h,
                                         const float inv_h,
                                         const float global_damping,
                                         const float max_velocity,
                                         const DeformableCudaVec3 *pos,
                                         const DeformableCudaVec3 *prev_pos,
                                         DeformableCudaVec3 *vel,
                                         DeformableCudaVec3 *prev_vel,
                                         const float *inv_mass,
                                         const float *damping,
                                         const uint8_t *in_contact,
                                         const uint8_t *is_grain_flag)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  prev_vel[i] = vel[i];
  if (inv_mass[i] <= 0.0f) {
    vel[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    return;
  }
  float3 v = (make_f3(pos[i]) - make_f3(prev_pos[i])) * inv_h;
  /* Substep-independent exponential damping referenced at 24 fps. */
  const float per_frame_d = fminf(fmaxf(global_damping + damping[i], 0.0f), 0.99f);
  const float damp = powf(1.0f - per_frame_d, h * 24.0f);
  v = v * damp;
  const float speed = len3(v);
  /* Gentle sleep threshold for settled particles already in contact kills micro-jitter
   * without freezing dynamic granular flows driven by Vortex/Wind/Radial effectors. */
  if (in_contact[i]) {
    const float sleep_v = is_grain_flag[i] ? 0.008f : 0.010f;
    if (speed < sleep_v) {
      v = v * 0.65f;
    }
  }
  if (speed > max_velocity && speed > 1e-6f) {
    v = v * (max_velocity / speed);
  }
  vel[i] = to_cvec3(v);
}

__global__ void kernel_compute_strain(const int32_t num_tris,
                                      const DeformableCudaClothTri *__restrict__ tris,
                                      const float4 *__restrict__ pos_im,
                                      float *__restrict__ strain_out,
                                      float *__restrict__ stress_out)
{
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris) {
    return;
  }
  const DeformableCudaClothTri t = tris[ti];
  if (t.flags & 3) {
    return;
  }
  const float3 x0 = make_f3(pos_im[t.v0]);
  const float3 x1 = make_f3(pos_im[t.v1]);
  const float3 x2 = make_f3(pos_im[t.v2]);
  const float3 d1 = x1 - x0;
  const float3 d2 = x2 - x0;
  const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
  const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;
  float s0, s1, cv, sv;
  float3 u0, u1;
  dev_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);
  const float mag = fmaxf(s0 - 1.0f, 0.0f);
  const float stress_val = mag * (t.mu + t.lambda);
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  for (int k = 0; k < 3; ++k) {
    atomicAdd(&strain_out[vs[k]], mag * (1.0f / 3.0f));
    atomicAdd(&stress_out[vs[k]], stress_val * (1.0f / 3.0f));
  }
}

/* -------------------------------------------------------------------- */
/** Fast Cloth Triangle Interior & Edge-Midpoint vs Collider SDF+BVH Projection
 *  Eliminates sharp horn / ridge shafts cutting across cloth triangle interiors
 *  even when all 3 cloth vertices lie outside the collider! */

/* -------------------------------------------------------------------- */
/** Native FP32 16-Byte Aligned Atomic Accumulator Helpers (Zero FP64 Stall on Ada/Ampere!) */

__device__ __forceinline__ void dev_atomic_add_f4(float4 *arr,
                                                  const int32_t idx,
                                                  const float3 &v,
                                                  const float w)
{
  atomicAdd(&arr[idx].x, v.x);
  atomicAdd(&arr[idx].y, v.y);
  atomicAdd(&arr[idx].z, v.z);
  if (w != 0.0f) {
    atomicAdd(&arr[idx].w, w);
  }
}

__global__ __launch_bounds__(128, 4) void kernel_project_cloth_tris_vs_colliders(
    const int32_t num_tris,
    const float substep_t,
    const DeformableCudaParams params,
    const int32_t num_metas,
    const DeformableCudaColliderMeta *__restrict__ metas,
    const DeformableCudaBvhNode *__restrict__ bvh_nodes,
    const DevColTriPos *__restrict__ col_pos_curr,
    const DevColTriPos *__restrict__ col_pos_prev,
    const DevColTriNormals *__restrict__ col_normals,
    const float *__restrict__ sdf_data,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    uint8_t *__restrict__ in_contact,
    int32_t *contact_counter,
    const uint32_t *__restrict__ inside_mask = nullptr)
{
  __shared__ int32_t s_stack[BVH_SMEM_STACK_DEPTH][BVH_COL_BLOCK];
  const int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
  if (ti >= num_tris || num_metas <= 0) {
    return;
  }
  const DeformableCudaClothTri tr = tris[ti];
  if (tr.flags & 1) {
    return;
  }
  const float4 a_im = pos_im[tr.v0];
  const float4 b_im = pos_im[tr.v1];
  const float4 c_im = pos_im[tr.v2];
  const float wa_raw = a_im.w;
  const float wb_raw = b_im.w;
  const float wc_raw = c_im.w;
  if (wa_raw <= 0.0f && wb_raw <= 0.0f && wc_raw <= 0.0f) {
    return;
  }
  float wa, wb, wc;
  dev_clamp_tri_weights(wa_raw, wb_raw, wc_raw, wa, wb, wc);

  const uint32_t m_v0 = (inside_mask != nullptr) ? __ldg(&inside_mask[tr.v0]) : 0u;
  const uint32_t m_v1 = (inside_mask != nullptr) ? __ldg(&inside_mask[tr.v1]) : 0u;
  const uint32_t m_v2 = (inside_mask != nullptr) ? __ldg(&inside_mask[tr.v2]) : 0u;
  const uint32_t tri_all_in = m_v0 & m_v1 & m_v2;
  const uint32_t tri_any_in = m_v0 | m_v1 | m_v2;

  const float3 a = make_f3(a_im);
  const float3 b = make_f3(b_im);
  const float3 c = make_f3(c_im);
  const float tri_r = fmaxf(
      (__ldg(&prev_r[tr.v0].w) + __ldg(&prev_r[tr.v1].w) + __ldg(&prev_r[tr.v2].w)) * (1.0f / 3.0f),
      tr.thickness);

  const float3 tmin = make_float3(fminf(a.x, fminf(b.x, c.x)),
                                  fminf(a.y, fminf(b.y, c.y)),
                                  fminf(a.z, fminf(b.z, c.z)));
  const float3 tmax = make_float3(fmaxf(a.x, fmaxf(b.x, c.x)),
                                  fmaxf(a.y, fmaxf(b.y, c.y)),
                                  fmaxf(a.z, fmaxf(b.z, c.z)));
  const float3 cen = (a + b + c) * (1.0f / 3.0f);
  float r_mid = 0.0f;
  {
    const float3 d1 = (a + b) * 0.5f - cen;
    const float3 d2 = (b + c) * 0.5f - cen;
    const float3 d3 = (c + a) * 0.5f - cen;
    r_mid = sqrtf(fmaxf(dot3(d1, d1), fmaxf(dot3(d2, d2), dot3(d3, d3))));
  }

  const float inv_sub = 1.0f / fmaxf(float(params.substeps), 1.0f);
  int32_t local_contacts = 0;

  for (int32_t k = 0; k < num_metas; ++k) {
    const DeformableCudaColliderMeta meta = metas[k];
    if (!meta.is_closed) {
      continue;
    }
    const uint32_t k_bit = (k < 32) ? (1u << uint32_t(k)) : 0u;
    const bool must_stay_inside = (k_bit != 0u) && ((tri_all_in & k_bit) != 0u);
    if (!must_stay_inside && (k_bit != 0u) && ((tri_any_in & k_bit) != 0u)) {
      /* Triangle straddles closed collider boundary at rest -> defer to per-vertex projection. */
      continue;
    }
    const float want_sign = must_stay_inside ? -1.0f : 1.0f;
    const float margin_k = tri_r + meta.thickness + params.collision_margin;
    if (!must_stay_inside &&
        (tmax.x < meta.aabb_min.x - margin_k || tmin.x > meta.aabb_max.x + margin_k ||
         tmax.y < meta.aabb_min.y - margin_k || tmin.y > meta.aabb_max.y + margin_k ||
         tmax.z < meta.aabb_min.z - margin_k || tmin.z > meta.aabb_max.z + margin_k))
    {
      continue;
    }

    /* Exact 1-Lipschitz centroid-first SDF & BVH skip: every sample point is within r_mid of cen! */
    const float eff_diag = meta.sdf_diag + meta.sdf_motion_pad * (1.0f - substep_t);
    const float cen_skip_r = margin_k + r_mid;
    const bool has_sdf = (sdf_data != nullptr && meta.sdf_offset >= 0);
    float sdf_c = 1e6f;
    bool has_sdf_c = false;
    if (has_sdf && dev_sample_sdf(cen, meta, sdf_data, sdf_c)) {
      if (sdf_c * want_sign > eff_diag + cen_skip_r) {
        continue;
      }
      has_sdf_c = true;
    }

    for (int32_t si = 0; si < 4; ++si) {
      /* Compute sample point & barycentric on-the-fly -> 0B LMEM (was 96B LMEM!). */
      float3 sp, bary;
      if (si == 0) {
        sp = cen;
        bary = make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
      }
      else if (si == 1) {
        sp = (a + b) * 0.5f;
        bary = make_float3(0.5f, 0.5f, 0.0f);
      }
      else if (si == 2) {
        sp = (b + c) * 0.5f;
        bary = make_float3(0.0f, 0.5f, 0.5f);
      }
      else {
        sp = (c + a) * 0.5f;
        bary = make_float3(0.5f, 0.0f, 0.5f);
      }

      float max_d2 = 1e30f;
      if (si == 0) {
        if (has_sdf_c) {
          const float ssdf = sdf_c * want_sign;
          if (ssdf > eff_diag + margin_k) {
            continue;
          }
          if (!must_stay_inside && sdf_c > eff_diag) {
            max_d2 = margin_k * margin_k;
          }
          else {
            const float bound = fabsf(sdf_c) + eff_diag + 0.001f;
            max_d2 = fmaxf(bound * bound, cen_skip_r * cen_skip_r);
          }
        }
        /* NOTE: When has_sdf_c == false, leave max_d2 = 1e30f so deep interior centroids are
         * NEVER skipped (signed_d * want_sign >= 0 && dist > cen_skip_r handles exterior skip). */
      }
      else if (has_sdf) {
        float sdf_v = 0.0f;
        if (dev_sample_sdf(sp, meta, sdf_data, sdf_v)) {
          const float ssdf = sdf_v * want_sign;
          if (ssdf > eff_diag + margin_k) {
            continue;
          }
          if (!must_stay_inside && sdf_v > eff_diag) {
            max_d2 = margin_k * margin_k;
          }
          else {
            const float bound = fabsf(sdf_v) + eff_diag + 0.001f;
            max_d2 = fminf(max_d2, bound * bound);
          }
        }
      }
      float3 cp, pn, best_bary;
      float d2 = max_d2;
      const int32_t cti = dev_bvh_closest_tri_smem(
          sp, substep_t, max_d2, meta, bvh_nodes, col_pos_curr, col_pos_prev, col_normals, s_stack, cp, pn, d2, &best_bary);
      if (cti < 0) {
        continue;
      }
      const float3 diff = sp - cp;
      const float dist = sqrtf(fmaxf(d2, 0.0f));
      const float signed_d = (dot3(diff, pn) >= 0.0f) ? dist : -dist;
      const float side_d = want_sign * signed_d;
      if (si == 0 && side_d >= 0.0f && dist > cen_skip_r) {
        break;
      }
      const float pen = margin_k - side_d;
      if (pen <= 1e-6f) {
        continue;
      }

      const float3 n_out = (side_d >= 0.0f && dist > 1e-7f) ? (diff * (1.0f / dist)) : (pn * want_sign);
      const float clamped_pen = fminf(pen, 0.12f);

      const float denom = bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
      if (denom <= 1e-12f) {
        continue;
      }
      const float inv_denom = 1.0f / denom;

      const float3 sp_prev = make_f3(prev_r[tr.v0]) * bary.x + make_f3(prev_r[tr.v1]) * bary.y +
                             make_f3(prev_r[tr.v2]) * bary.z;

      /* Collider friction on interior cloth triangle sample (exact barycentric velocity + pen). */
      float3 col_disp = make_float3(0.0f, 0.0f, 0.0f);
      if (!meta.is_static) {
        const DevColTriPos pc = col_pos_curr[cti];
        const DevColTriPos pp = col_pos_prev[cti];
        col_disp = ((make_f3(pc.p0) - make_f3(pp.p0)) * best_bary.x +
                    (make_f3(pc.p1) - make_f3(pp.p1)) * best_bary.y +
                    (make_f3(pc.p2) - make_f3(pp.p2)) * best_bary.z) *
                   inv_sub;
      }
      const float3 rel = (sp - sp_prev) - col_disp;
      const float rel_n = dot3(rel, n_out);
      const float3 tan = rel - n_out * rel_n;
      const float tlen = len3(tan);
      float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
      if (tlen > 1e-7f) {
        float mus = 0.0f, mud = 0.0f;
        dev_eval_effective_coulomb_friction(
            tr.friction_static, tr.friction_dynamic, meta.friction_static, meta.friction_dynamic, params, mus, mud);
        if (mus > 0.0f || mud > 0.0f) {
          const float ldPnml = clamped_pen;
          const float ratio = (tlen <= mus * ldPnml) ? 1.0f : fminf(mud * ldPnml / tlen, 1.0f);
          fric_vec = tan * (-ratio);
        }
      }
      const float3 corr = n_out * clamped_pen + fric_vec;

      if (wa > 0.0f && bary.x > 1e-6f) {
        const float sp_pen = clamped_pen * bary.x;
        dev_atomic_add_f4(dx_accum, tr.v0, corr * (bary.x * wa * inv_denom), sp_pen);
        dev_atomic_max_pos_float(&max_pen_accum[tr.v0], sp_pen);
        dev_atomic_or_u8(in_contact, tr.v0, 3);
      }
      if (wb > 0.0f && bary.y > 1e-6f) {
        const float sp_pen = clamped_pen * bary.y;
        dev_atomic_add_f4(dx_accum, tr.v1, corr * (bary.y * wb * inv_denom), sp_pen);
        dev_atomic_max_pos_float(&max_pen_accum[tr.v1], sp_pen);
        dev_atomic_or_u8(in_contact, tr.v1, 3);
      }
      if (wc > 0.0f && bary.z > 1e-6f) {
        const float sp_pen = clamped_pen * bary.z;
        dev_atomic_add_f4(dx_accum, tr.v2, corr * (bary.z * wc * inv_denom), sp_pen);
        dev_atomic_max_pos_float(&max_pen_accum[tr.v2], sp_pen);
        dev_atomic_or_u8(in_contact, tr.v2, 3);
      }
      ++local_contacts;
    }
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/** Shift AVBD inertial anchor x_tilde by collision displacement (pos - snap_pos) so
 *  inertia NEVER pulls collided vertices back into rigid colliders or other cloth sheets! */
__global__ void kernel_avbd_shift_x_tilde_delta(const int32_t num_verts,
                                                const float4 *__restrict__ pos_im,
                                                const float4 *__restrict__ snap_pos_im,
                                                DeformableCudaVec3 *__restrict__ x_tilde)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float3 dp = make_f3(pos_im[i]) - make_f3(snap_pos_im[i]);
  if (dot3(dp, dp) > 1e-16f) {
    x_tilde[i] = to_cvec3(make_f3(x_tilde[i]) + dp);
  }
}

}  // namespace blender::geometry::cuda
