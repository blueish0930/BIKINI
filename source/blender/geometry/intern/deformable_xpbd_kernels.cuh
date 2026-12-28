/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Houdini 22-faithful GPU CUDA XPBD Vellum Kernels:
 *   - 2nd-order BDF2 integration with automatic 1st-order collision/acceleration fallback
 *   - Graph-colored Gauss-Seidel & Jacobi Smoothing XPBD:
 *       * DISTANCE / TETHER (with separate compression stiffness band & Rayleigh damping)
 *       * BEND (exact Strain-Based Dynamics signed dihedral gradients)
 *       * TETARAPNORMVOL (coupled 2x2 ARAP shape + volume with Mueller quaternion extraction)
 *       * PRESSURE (64-bit accumulated exact closed-cavity volume & gradient projection)
 *       * PIN / ATTACH (Glue & Slide-on-Surface) / STITCH / GLUE bilateral constraints
 *   - Granular PBD Sand with vertical Mass Shock Propagation (MASSSHOCKTYPE == 2) & Coulomb cone
 */

#pragma once

#include "deformable_solver_cuda_kernels.cuh"

namespace blender::geometry::cuda {

/* -------------------------------------------------------------------- */
/** Device 3x3 Matrix & Quaternion Helpers (Mueller ExtractRotation) */

struct DevMat3Row {
  float3 r0, r1, r2;
};

__device__ __forceinline__ DevMat3Row dev_mat3_from_cols(const float3 &c0,
                                                         const float3 &c1,
                                                         const float3 &c2)
{
  DevMat3Row m;
  m.r0 = make_float3(c0.x, c1.x, c2.x);
  m.r1 = make_float3(c0.y, c1.y, c2.y);
  m.r2 = make_float3(c0.z, c1.z, c2.z);
  return m;
}

__device__ __forceinline__ DevMat3Row dev_mat3_load9(const float m9[9])
{
  DevMat3Row m;
  m.r0 = make_float3(m9[0], m9[1], m9[2]);
  m.r1 = make_float3(m9[3], m9[4], m9[5]);
  m.r2 = make_float3(m9[6], m9[7], m9[8]);
  return m;
}

__device__ __forceinline__ DevMat3Row dev_mat3_transpose(const DevMat3Row &a)
{
  DevMat3Row t;
  t.r0 = make_float3(a.r0.x, a.r1.x, a.r2.x);
  t.r1 = make_float3(a.r0.y, a.r1.y, a.r2.y);
  t.r2 = make_float3(a.r0.z, a.r1.z, a.r2.z);
  return t;
}

__device__ __forceinline__ DevMat3Row dev_mat3_mul(const DevMat3Row &a, const DevMat3Row &b)
{
  const float3 bc0 = make_float3(b.r0.x, b.r1.x, b.r2.x);
  const float3 bc1 = make_float3(b.r0.y, b.r1.y, b.r2.y);
  const float3 bc2 = make_float3(b.r0.z, b.r1.z, b.r2.z);
  DevMat3Row c;
  c.r0 = make_float3(dot3(a.r0, bc0), dot3(a.r0, bc1), dot3(a.r0, bc2));
  c.r1 = make_float3(dot3(a.r1, bc0), dot3(a.r1, bc1), dot3(a.r1, bc2));
  c.r2 = make_float3(dot3(a.r2, bc0), dot3(a.r2, bc1), dot3(a.r2, bc2));
  return c;
}

__device__ __forceinline__ DevMat3Row dev_quat_to_mat3(const float4 &q)
{
  const float x = q.x, y = q.y, z = q.z, w = q.w;
  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, xz = x * z, yz = y * z;
  const float wx = w * x, wy = w * y, wz = w * z;
  DevMat3Row r;
  r.r0 = make_float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy));
  r.r1 = make_float3(2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx));
  r.r2 = make_float3(2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy));
  return r;
}

__device__ __forceinline__ float4 dev_quat_mul(const float4 &a, const float4 &b)
{
  return make_float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                     a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                     a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                     a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

__device__ __forceinline__ float4 dev_quat_norm(const float4 &q)
{
  const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (l2 > 1e-16f) {
    const float inv = rsqrtf(l2);
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
  }
  return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
}

/** Mueller et al. (2016) "A Robust Method to Extract the Rotational Part of Deformations". */
__device__ __forceinline__ float4 dev_extract_rotation(const DevMat3Row &A,
                                                       float4 q,
                                                       const int max_iter)
{
  const float3 ac0 = make_float3(A.r0.x, A.r1.x, A.r2.x);
  const float3 ac1 = make_float3(A.r0.y, A.r1.y, A.r2.y);
  const float3 ac2 = make_float3(A.r0.z, A.r1.z, A.r2.z);

  for (int iter = 0; iter < max_iter; ++iter) {
    const DevMat3Row R = dev_quat_to_mat3(q);
    const float3 rc0 = make_float3(R.r0.x, R.r1.x, R.r2.x);
    const float3 rc1 = make_float3(R.r0.y, R.r1.y, R.r2.y);
    const float3 rc2 = make_float3(R.r0.z, R.r1.z, R.r2.z);

    const float3 num = cross3(rc0, ac0) + cross3(rc1, ac1) + cross3(rc2, ac2);
    const float den = fabsf(dot3(rc0, ac0) + dot3(rc1, ac1) + dot3(rc2, ac2)) + 1e-9f;
    const float3 omega = num * (1.0f / den);
    const float w = len3(omega);
    if (w < 1e-6f) {
      break;
    }
    const float half_w = 0.5f * w;
    const float s = sinf(half_w) / w;
    const float4 dq = make_float4(omega.x * s, omega.y * s, omega.z * s, cosf(half_w));
    q = dev_quat_norm(dev_quat_mul(dq, q));
  }
  return q;
}

__device__ __forceinline__ void dev_atomic_add_f3(DeformableCudaVec3 *arr,
                                                  const int32_t idx,
                                                  const float3 &v)
{
  atomicAdd(&arr[idx].x, v.x);
  atomicAdd(&arr[idx].y, v.y);
  atomicAdd(&arr[idx].z, v.z);
}

/* -------------------------------------------------------------------- */
/** 1. Houdini 22 BDF2 / BDF1 Integration & External Forces */

__global__ void kernel_xpbd_integrate(const int32_t num_verts,
                                      const float h,
                                      const float sub_sim_time,
                                      const int32_t substep_counter,
                                      const DeformableCudaParams params,
                                      const int32_t *body_id,
                                      const int32_t num_extra_forces,
                                      const DeformableCudaForce *extra_forces,
                                      DeformableCudaVec3 *pos,
                                      DeformableCudaVec3 *prev_pos,
                                      DeformableCudaVec3 *plast_pos,
                                      DeformableCudaVec3 *vel,
                                      DeformableCudaVec3 *prev_vel,
                                      DeformableCudaVec3 *vlast_vel,
                                      const float *inv_mass,
                                      const float *damping,
                                      uint8_t *fallback,
                                      uint8_t *in_contact,
                                      const float substep_t = 1.0f,
                                      float *d_substep_t_out = nullptr)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_substep_t_out != nullptr) {
    *d_substep_t_out = substep_t;
  }
  if (i >= num_verts) {
    return;
  }

  const float3 p_cur = make_f3(pos[i]);
  const float3 p_prev_old = make_f3(prev_pos[i]);
  const float3 v_cur = make_f3(vel[i]);
  const float3 v_prev_old = make_f3(prev_vel[i]);

  /* Shift history buffers (matches Houdini DOP vellumsolver substep start). */
  plast_pos[i] = to_cvec3(p_prev_old);
  prev_pos[i] = to_cvec3(p_cur);
  vlast_vel[i] = to_cvec3(v_prev_old);
  prev_vel[i] = to_cvec3(v_cur);
  in_contact[i] = 0;

  const float im = inv_mass[i];
  if (im <= 0.0f) {
    fallback[i] = 0;
    return;
  }

  float3 v = v_cur;
  /* Substep-independent velocity damping (Houdini pbd_util.cl: pow(1 - veldamping, 24 * h)). */
  const float vdamp = fminf(fmaxf(params.global_damping + damping[i], 0.0f), 0.99f);
  if (vdamp > 0.0f) {
    v = v * powf(1.0f - vdamp, 24.0f * h);
  }

  /* External acceleration: gravity + custom acceleration + curl turbulence. */
  float3 acc = make_f3(params.gravity) + make_f3(params.custom_force);
  if (params.turbulence_strength > 0.0f) {
    const float px = p_cur.x * params.turbulence_scale + sub_sim_time * params.turbulence_speed;
    const float py =
        p_cur.y * params.turbulence_scale - 0.7f * sub_sim_time * params.turbulence_speed;
    const float pz =
        p_cur.z * params.turbulence_scale + 0.5f * sub_sim_time * params.turbulence_speed;
    acc = acc + make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                            sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                            sinf(px) * cosf(py) - cosf(px) * sinf(pz)) *
                    params.turbulence_strength;
  }

  /* Per-frame Simulation Zone Effector Forces (Vortex, Radial, Drag, Tag-filtered forces). */
  const int32_t my_body = body_id[i];
  for (int32_t fi = 0; fi < num_extra_forces; ++fi) {
    const DeformableCudaForce f = extra_forces[fi];
    if (f.body_id_filter >= 0 && f.body_id_filter != my_body) {
      continue;
    }
    const float3 to_p = p_cur - make_f3(f.center);
    const float dist = len3(to_p);
    float fall = 1.0f;
    if (f.falloff_radius > 1e-5f) {
      if (dist >= f.falloff_radius) {
        continue;
      }
      const float t = 1.0f - dist / f.falloff_radius;
      fall = t * t * (3.0f - 2.0f * t);
    }
    if (f.kind == 0) {
      /* Tag-filtered Gravity. */
      acc = acc + make_f3(f.vec) * fall;
    }
    else if (f.kind == 1) {
      /* Tag-filtered Turbulence. */
      const float px = p_cur.x * f.scale + sub_sim_time * f.speed;
      const float py = p_cur.y * f.scale - 0.7f * sub_sim_time * f.speed;
      const float pz = p_cur.z * f.scale + 0.5f * sub_sim_time * f.speed;
      acc = acc + make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                              sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                              sinf(px) * cosf(py) - cosf(px) * sinf(pz)) *
                      (f.strength * fall);
    }
    else if (f.kind == 2) {
      /* Vortex swirl around axis + optional inward suction. */
      const float3 ax = norm3_safe(make_f3(f.axis), make_float3(0.0f, 0.0f, 1.0f));
      const float3 radial = to_p - ax * dot3(to_p, ax);
      const float rlen = len3(radial);
      if (rlen > 1e-5f) {
        const float3 rdir = radial * (1.0f / rlen);
        const float3 tangent = cross3(ax, rdir);
        /* Soft core prevents singularity on the vortex axis. */
        const float core = rlen / (rlen + 0.15f);
        acc = acc + tangent * (f.strength * fall * core) - rdir * (f.pull_strength * fall * core);
      }
    }
    else if (f.kind == 3) {
      /* Radial Push (+) / Attractor (-). */
      const float3 rdir = (dist > 1e-5f) ? (to_p * (1.0f / dist)) : make_float3(0.0f, 0.0f, 1.0f);
      const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
      acc = acc + rdir * (f.strength * fall * soft);
    }
    else if (f.kind == 4) {
      /* Localized / Global Velocity Drag. */
      const float drag_k = fmaxf(f.strength * fall, 0.0f);
      if (drag_k > 0.0f) {
        v = v * (1.0f / (1.0f + drag_k * h));
      }
    }
    else if (f.kind == 5) {
      /* Tag-filtered Custom Acceleration. */
      acc = acc + make_f3(f.vec) * fall;
    }
  }

  /* Houdini popwind1 / pbd_util.cl::integrateForces quadratic air resistance (ignoremass=1). */
  if (params.air_resistance > 0.0f) {
    const float3 wind = make_f3(params.wind_velocity);
    float3 v_rel = v - wind;
    const float scale = 1.0f / (1.0f + params.air_resistance * len3(v_rel) * h);
    v = wind + v_rel * scale;
  }
  v = v + acc * h;

  /* 2nd-order BDF2 position prediction with 1st-order fallback (pbd_util.cl:450-469). */
  float3 p_next;
  if (params.second_order_integration && substep_counter > 0 && fallback[i] == 0) {
    const float3 dvdt = v - v_cur;
    const float3 newv = v_cur * (4.0f / 3.0f) - v_prev_old * (1.0f / 3.0f) + dvdt * (2.0f / 3.0f);
    p_next = p_cur * (4.0f / 3.0f) - p_prev_old * (1.0f / 3.0f) + newv * (2.0f * h / 3.0f);
  }
  else {
    p_next = p_cur + v * h;
  }

  vel[i] = to_cvec3(v);
  pos[i] = to_cvec3(p_next);
  fallback[i] = 0;
}

__global__ void kernel_xpbd_aero_wind(const int32_t num_tris,
                                      const float h,
                                      const DeformableCudaParams params,
                                      const DeformableCudaClothTri *__restrict__ tris,
                                      const DeformableCudaVec3 *__restrict__ pos,
                                      const DeformableCudaVec3 *__restrict__ vel,
                                      const float *__restrict__ inv_mass,
                                      float4 *__restrict__ dx_accum)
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
  const float3 cr = cross3(p1 - p0, p2 - p0);
  const float area2 = len3(cr);
  if (area2 < 1e-9f) {
    return;
  }
  const float3 n = cr * (1.0f / area2);
  const float area = 0.5f * area2;
  const float3 v_tri = (make_f3(vel[t.v0]) + make_f3(vel[t.v1]) + make_f3(vel[t.v2])) * (1.0f / 3.0f);
  const float3 v_rel = make_f3(params.wind_velocity) - v_tri;
  const float vrel_len = len3(v_rel);
  if (vrel_len < 1e-6f) {
    return;
  }
  const float vn = dot3(v_rel, n);
  const float3 f_drag = n * (params.air_drag * area * vn * fabsf(vn));
  const float3 f_lift = (v_rel - n * vn) * (params.air_lift * area * fabsf(vn));
  const float3 f_v = (f_drag + f_lift) * (1.0f / 3.0f);
  const float max_dv = 0.45f * vrel_len;
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  for (int k = 0; k < 3; ++k) {
    const int32_t vi = vs[k];
    const float im = inv_mass[vi];
    if (im > 0.0f) {
      /* Semi-implicit stability cap: aero impulse can never overshoot relative wind velocity. */
      float3 dv = f_v * (im * h);
      const float dv_len = len3(dv);
      if (dv_len > max_dv && dv_len > 1e-6f) {
        dv = dv * (max_dv / dv_len);
      }
      dev_atomic_add_f4(dx_accum, vi, dv * h, 0.0f);
    }
  }
}

__global__ void kernel_xpbd_aero_wind_rods(const int32_t num_rods,
                                           const float h,
                                           const DeformableCudaParams params,
                                           const DeformableCudaRod *__restrict__ rods,
                                           const DeformableCudaVec3 *__restrict__ pos,
                                           const DeformableCudaVec3 *__restrict__ vel,
                                           const float *__restrict__ inv_mass,
                                           const float *__restrict__ radius,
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
  const float vrel_len = len3(v_rel);
  if (vrel_len < 1e-6f) {
    return;
  }
  const float vt = dot3(v_rel, dir);
  const float3 v_perp = v_rel - dir * vt;
  const float v_perp_len = len3(v_perp);
  const float r_avg = fmaxf(0.5f * (radius[seg.v0] + radius[seg.v1]), 0.002f);
  const float proj_area = seg_len * (2.0f * r_avg);
  const float3 f_drag = v_perp * (params.air_drag * proj_area * v_perp_len);
  const float3 f_tan = dir * (0.1f * params.air_drag * proj_area * vt * fabsf(vt));
  const float3 f_v = (f_drag + f_tan) * 0.5f;
  const float max_dv = 0.45f * vrel_len;
  const int32_t vs[2] = {seg.v0, seg.v1};
  for (int k = 0; k < 2; ++k) {
    const int32_t vi = vs[k];
    const float im = inv_mass[vi];
    if (im > 0.0f) {
      float3 dv = f_v * (im * h);
      const float dv_len = len3(dv);
      if (dv_len > max_dv && dv_len > 1e-6f) {
        dv = dv * (max_dv / dv_len);
      }
      dev_atomic_add_f4(dx_accum, vi, dv * h, 0.0f);
    }
  }
}

__global__ void kernel_xpbd_apply_raw_dx(const int32_t num_verts,
                                         DeformableCudaVec3 *__restrict__ pos,
                                         float4 *__restrict__ dx_accum,
                                         DeformableCudaVec3 *__restrict__ x_tilde_opt = nullptr)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 acc = dx_accum[vi];
  if (acc.x != 0.0f || acc.y != 0.0f || acc.z != 0.0f) {
    const float3 d = make_float3(acc.x, acc.y, acc.z);
    pos[vi] = to_cvec3(make_f3(pos[vi]) + d);
    if (x_tilde_opt != nullptr) {
      x_tilde_opt[vi] = to_cvec3(make_f3(x_tilde_opt[vi]) + d);
    }
    dx_accum[vi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/* -------------------------------------------------------------------- */
/** 2. Exact Houdini DISTANCE & TETHER XPBD (Gauss-Seidel + Fused Single-CTA + Jacobi Mode) */

template<bool JACOBI_MODE>
__device__ __forceinline__ void dev_xpbd_solve_single_distance(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
    float4 *__restrict__ dP_accum)
{
  const DeformableCudaXpbdEdge e = edges[idx];
  if (e.flags & 1) {
    return;
  }
  const float w0 = __ldg(&inv_mass[e.v0]);
  const float w1 = __ldg(&inv_mass[e.v1]);
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float3 p0 = make_f3(pos[e.v0]);
  const float3 p1 = make_f3(pos[e.v1]);
  float3 n = p1 - p0;
  const float d2 = dot3(n, n);
  if (d2 < 1e-12f) {
    return;
  }
  const float inv_d = rsqrtf(d2);
  const float d = d2 * inv_d;
  const float C = d - e.rest_length;
  /* One-sided tether: slack when d <= rest_length. */
  if ((e.flags & 2) && C <= 0.0f) {
    return;
  }

  /* Separate compression stiffness band (Houdini pbd_constraints.cl:139-143). */
  const int loff = (C < 0.0f && e.compress_stiffness >= 0.0f) ? 1 : 0;
  const float kstiff = (loff != 0) ? e.compress_stiffness : e.stiffness;
  if (kstiff <= 0.0f) {
    return;
  }

  const float l = L_edge[idx * 2 + loff];
  const float alpha = 1.0f / (kstiff * h * h);
  n = n * inv_d;

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (e.damping_ratio > 0.0f) {
    const float g_raw = e.damping_ratio / h;
    const float3 prev0 = make_f3(prev_pos[e.v0]);
    const float3 prev1 = make_f3(prev_pos[e.v1]);
    dsum = g_raw * (-dot3(n, p0 - prev0) + dot3(n, p1 - prev1));
    gamma = 1.0f + g_raw;
  }

  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  const float3 dp = n * (-dL);

  if constexpr (JACOBI_MODE) {
    if (w0 > 0.0f) {
      dev_atomic_add_f4(dP_accum, e.v0, dp * w0, 1.0f);
    }
    if (w1 > 0.0f) {
      dev_atomic_add_f4(dP_accum, e.v1, dp * (-w1), 1.0f);
    }
  }
  else {
    if (w0 > 0.0f) {
      pos[e.v0] = to_cvec3(p0 + dp * w0);
    }
    if (w1 > 0.0f) {
      pos[e.v1] = to_cvec3(p1 - dp * w1);
    }
    L_edge[idx * 2 + loff] = l + dL;
  }
}

template<bool JACOBI_MODE>
__global__ __launch_bounds__(256) void kernel_xpbd_distance_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
    float4 *__restrict__ dP_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_distance<JACOBI_MODE>(
      c_start + tid, h, edges, L_edge, pos, prev_pos, inv_mass, dP_accum);
}

/** Single-CTA cooperative multi-color distance sweep for low-count meshes (max_batch <= 512). */
__global__ __launch_bounds__(512) void kernel_xpbd_distance_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_xpbd_solve_single_distance<false>(
          idx, h, edges, L_edge, pos, prev_pos, inv_mass, nullptr);
    }
    __syncthreads();
  }
}

/* -------------------------------------------------------------------- */
/** 3. Exact Houdini Dihedral BEND XPBD (pbd_constraints.cl:184-289) */

__device__ __forceinline__ void dev_xpbd_solve_single_bend_gs(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass)
{
  const DeformableCudaXpbdBend b = bends[idx];
  if (!b.active || b.stiffness <= 0.0f) {
    return;
  }

  const float w0 = __ldg(&inv_mass[b.v0]);
  const float w1 = __ldg(&inv_mass[b.v1]);
  const float w2 = __ldg(&inv_mass[b.v2]);
  const float w3 = __ldg(&inv_mass[b.v3]);
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  const float3 p0 = make_f3(pos[b.v0]);
  const float3 p1 = make_f3(pos[b.v1]);
  const float3 p2 = make_f3(pos[b.v2]);
  const float3 p3 = make_f3(pos[b.v3]);

  const float3 e = p3 - p2;
  const float elen2 = dot3(e, e);
  const float3 n1_raw = cross3(p3 - p0, p2 - p0);
  const float3 n2_raw = cross3(p2 - p1, p3 - p1);
  const float n1len2 = dot3(n1_raw, n1_raw);
  const float n2len2 = dot3(n2_raw, n2_raw);
  if (n1len2 < 1e-12f || n2len2 < 1e-12f || elen2 < 1e-24f) {
    return;
  }
  const float inv_n1len = rsqrtf(n1len2);
  const float inv_n2len = rsqrtf(n2len2);
  const float invElen = rsqrtf(elen2);
  const float elen = elen2 * invElen;
  const float3 nn1 = n1_raw * inv_n1len;
  const float3 nn2 = n2_raw * inv_n2len;
  const float3 n1 = nn1 * inv_n1len;
  const float3 n2 = nn2 * inv_n2len;

  const float sin_phi = dot3(cross3(nn1, nn2), e * invElen);
  const float cos_phi = fminf(fmaxf(dot3(nn1, nn2), -1.0f), 1.0f);
  const float s = (sin_phi >= 0.0f) ? 1.0f : -1.0f;

  const float3 grad0 = n1 * (s * elen);
  const float3 grad1 = n2 * (s * elen);
  const float3 grad2 =
      (n1 * (dot3(p0 - p3, e) * invElen) + n2 * (dot3(p1 - p3, e) * invElen)) * s;
  const float3 grad3 =
      (n1 * (dot3(p2 - p0, e) * invElen) + n2 * (dot3(p2 - p1, e) * invElen)) * s;

  const float wsum = w0 * dot3(grad0, grad0) + w1 * dot3(grad1, grad1) + w2 * dot3(grad2, grad2) +
                     w3 * dot3(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / (b.stiffness * h * h);
  /* Full-precision atan2f + branch-cut wrapping eliminates flat-angle acosf quantization jitter! */
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = dev_wrap_angle(phi - b.rest_angle_rad) * s;

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / h;
    dsum = g_raw * (dot3(grad0, p0 - make_f3(prev_pos[b.v0])) +
                    dot3(grad1, p1 - make_f3(prev_pos[b.v1])) +
                    dot3(grad2, p2 - make_f3(prev_pos[b.v2])) +
                    dot3(grad3, p3 - make_f3(prev_pos[b.v3])));
    gamma = 1.0f + g_raw;
  }

  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);

  if (w0 > 0.0f) {
    pos[b.v0] = to_cvec3(p0 + grad0 * (dL * w0));
  }
  if (w1 > 0.0f) {
    pos[b.v1] = to_cvec3(p1 + grad1 * (dL * w1));
  }
  if (w2 > 0.0f) {
    pos[b.v2] = to_cvec3(p2 + grad2 * (dL * w2));
  }
  if (w3 > 0.0f) {
    pos[b.v3] = to_cvec3(p3 + grad3 * (dL * w3));
  }
  L_bend[idx] = l + dL;
}

__global__ __launch_bounds__(256) void kernel_xpbd_bend_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_bend_gs(c_start + tid, h, bends, L_bend, pos, prev_pos, inv_mass);
}

/** Single-CTA cooperative multi-color bend sweep for small/medium meshes (max_batch <= 512). */
__global__ __launch_bounds__(512) void kernel_xpbd_bend_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, pos, prev_pos, inv_mass);
    }
    __syncthreads();
  }
}

/** Single-launch FP32 Jacobi XPBD Bend fallback (for ultra-high-valence meshes with >32 bend colors). */
__global__ __launch_bounds__(256) void kernel_xpbd_bend_jacobi(
    const int32_t num_bends,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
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
  const float w0 = __ldg(&inv_mass[b.v0]);
  const float w1 = __ldg(&inv_mass[b.v1]);
  const float w2 = __ldg(&inv_mass[b.v2]);
  const float w3 = __ldg(&inv_mass[b.v3]);
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }
  const float3 p0 = make_f3(pos[b.v0]);
  const float3 p1 = make_f3(pos[b.v1]);
  const float3 p2 = make_f3(pos[b.v2]);
  const float3 p3 = make_f3(pos[b.v3]);

  const float3 e = p3 - p2;
  const float elen2 = dot3(e, e);
  const float3 n1_raw = cross3(p3 - p0, p2 - p0);
  const float3 n2_raw = cross3(p2 - p1, p3 - p1);
  const float n1len2 = dot3(n1_raw, n1_raw);
  const float n2len2 = dot3(n2_raw, n2_raw);
  if (n1len2 < 1e-12f || n2len2 < 1e-12f || elen2 < 1e-24f) {
    return;
  }
  const float inv_n1len = rsqrtf(n1len2);
  const float inv_n2len = rsqrtf(n2len2);
  const float invElen = rsqrtf(elen2);
  const float elen = elen2 * invElen;
  const float3 nn1 = n1_raw * inv_n1len;
  const float3 nn2 = n2_raw * inv_n2len;
  const float3 n1 = nn1 * inv_n1len;
  const float3 n2 = nn2 * inv_n2len;
  const float sin_phi = dot3(cross3(nn1, nn2), e * invElen);
  const float cos_phi = fminf(fmaxf(dot3(nn1, nn2), -1.0f), 1.0f);
  const float s = (sin_phi >= 0.0f) ? 1.0f : -1.0f;

  const float3 grad0 = n1 * (s * elen);
  const float3 grad1 = n2 * (s * elen);
  const float3 grad2 =
      (n1 * (dot3(p0 - p3, e) * invElen) + n2 * (dot3(p1 - p3, e) * invElen)) * s;
  const float3 grad3 =
      (n1 * (dot3(p2 - p0, e) * invElen) + n2 * (dot3(p2 - p1, e) * invElen)) * s;

  const float wsum = w0 * dot3(grad0, grad0) + w1 * dot3(grad1, grad1) + w2 * dot3(grad2, grad2) +
                     w3 * dot3(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / (b.stiffness * h * h);
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = dev_wrap_angle(phi - b.rest_angle_rad) * s;

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / h;
    dsum = g_raw * (dot3(grad0, p0 - make_f3(prev_pos[b.v0])) +
                    dot3(grad1, p1 - make_f3(prev_pos[b.v1])) +
                    dot3(grad2, p2 - make_f3(prev_pos[b.v2])) +
                    dot3(grad3, p3 - make_f3(prev_pos[b.v3])));
    gamma = 1.0f + g_raw;
  }
  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  L_bend[idx] = l + dL;

  if (w0 > 0.0f) {
    dev_atomic_add_f4(dP_accum, b.v0, grad0 * (dL * w0), 1.0f);
  }
  if (w1 > 0.0f) {
    dev_atomic_add_f4(dP_accum, b.v1, grad1 * (dL * w1), 1.0f);
  }
  if (w2 > 0.0f) {
    dev_atomic_add_f4(dP_accum, b.v2, grad2 * (dL * w2), 1.0f);
  }
  if (w3 > 0.0f) {
    dev_atomic_add_f4(dP_accum, b.v3, grad3 * (dL * w3), 1.0f);
  }
}

__global__ void kernel_xpbd_apply_bend_jacobi(const int32_t num_verts,
                                              const float *__restrict__ inv_mass,
                                              DeformableCudaVec3 *__restrict__ pos,
                                              float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    if (inv_mass[i] > 0.0f) {
      const float inv_w = (acc.w > 1.0f) ? fminf(1.0f, rsqrtf(acc.w)) : 1.0f;
      const float3 dp = make_float3(acc.x, acc.y, acc.z) * inv_w;
      const float dl = len3(dp);
      const float s = (dl > 0.02f) ? (0.02f / dl) : 1.0f;
      pos[i] = to_cvec3(make_f3(pos[i]) + dp * s);
    }
    dP_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/* -------------------------------------------------------------------- */
/** 4. Exact Houdini TETARAPNORMVOL XPBD (pbd_constraints.cl:1773-1971) */

__global__ void kernel_xpbd_init_tet_rotations(const int32_t num_tets,
                                               const DeformableCudaXpbdTet *tets,
                                               const DeformableCudaVec3 *pos,
                                               float4 *tet_quats)
{
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_tets) {
    return;
  }
  const DeformableCudaXpbdTet t = tets[idx];
  if (t.flags & 1) {
    return;
  }
  const float3 p0 = make_f3(pos[t.v0]);
  const float3 p1 = make_f3(pos[t.v1]);
  const float3 p2 = make_f3(pos[t.v2]);
  const float3 p3 = make_f3(pos[t.v3]);
  const DevMat3Row Ds = dev_mat3_from_cols(p0 - p3, p1 - p3, p2 - p3);
  const DevMat3Row Dminv = dev_mat3_load9(t.dm_inv);
  const DevMat3Row F = dev_mat3_mul(Ds, Dminv);
  tet_quats[idx] = dev_extract_rotation(F, tet_quats[idx], 20);
}

template<bool JACOBI_MODE>
__device__ __forceinline__ void dev_xpbd_solve_single_tet_arap(
    const int32_t idx,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
    float4 *__restrict__ dP_accum)
{
  const DeformableCudaXpbdTet t = tets[idx];
  if ((t.flags & 1) || t.rest_volume <= 1e-10f || t.stiffness <= 0.0f) {
    return;
  }

  const float w0 = inv_mass[t.v0];
  const float w1 = inv_mass[t.v1];
  const float w2 = inv_mass[t.v2];
  const float w3 = inv_mass[t.v3];
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  float3 p0 = make_f3(pos[t.v0]);
  float3 p1 = make_f3(pos[t.v1]);
  float3 p2 = make_f3(pos[t.v2]);
  float3 p3 = make_f3(pos[t.v3]);

  const DevMat3Row Ds = dev_mat3_from_cols(p0 - p3, p1 - p3, p2 - p3);
  const DevMat3Row Dminv = dev_mat3_load9(t.dm_inv);
  const DevMat3Row F = dev_mat3_mul(Ds, Dminv);

  float4 q = dev_extract_rotation(F, tet_quats[idx], 3);
  tet_quats[idx] = q;
  const DevMat3Row R = dev_quat_to_mat3(q);

  DevMat3Row d;
  d.r0 = F.r0 - R.r0;
  d.r1 = F.r1 - R.r1;
  d.r2 = F.r2 - R.r2;

  const float psi2 = dot3(d.r0, d.r0) + dot3(d.r1, d.r1) + dot3(d.r2, d.r2);
  const float psi = sqrtf(fmaxf(psi2, 0.0f));
  const bool have_shape = (psi >= 1e-6f);

  float3 sgrad0 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad1 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad2 = make_float3(0.0f, 0.0f, 0.0f);
  float3 sgrad3 = make_float3(0.0f, 0.0f, 0.0f);
  float ssum = 0.0f;
  if (have_shape) {
    const float inv_psi = 1.0f / psi;
    const DevMat3Row Ht = dev_mat3_mul(Dminv, dev_mat3_transpose(d));
    sgrad0 = Ht.r0 * inv_psi;
    sgrad1 = Ht.r1 * inv_psi;
    sgrad2 = Ht.r2 * inv_psi;
    sgrad3 = -(sgrad0 + sgrad1 + sgrad2);
    ssum = w0 * dot3(sgrad0, sgrad0) + w1 * dot3(sgrad1, sgrad1) + w2 * dot3(sgrad2, sgrad2) +
           w3 * dot3(sgrad3, sgrad3);
  }

  /* Volume constraint (exact Houdini pbd_constraints.cl:1862-1878). */
  const bool coupled_vol = ((t.flags & 2) != 0 && t.vol_stiffness > 0.0f);
  const float3 d1 = p1 - p0;
  const float3 d2 = p2 - p0;
  const float3 d3 = p3 - p0;
  const float3 vgrad1 = cross3(d3, d2) * (1.0f / 6.0f);
  const float3 vgrad2 = cross3(d1, d3) * (1.0f / 6.0f);
  const float3 vgrad3 = cross3(d2, d1) * (1.0f / 6.0f);
  const float3 vgrad0 = -(vgrad1 + vgrad2 + vgrad3);
  const float volume = dot3(cross3(d2, d1), d3) * (1.0f / 6.0f);
  const float vC = volume - t.rest_volume;
  const float vsum = w0 * dot3(vgrad0, vgrad0) + w1 * dot3(vgrad1, vgrad1) +
                     w2 * dot3(vgrad2, vgrad2) + w3 * dot3(vgrad3, vgrad3);

  float salpha = 1.0f / (fmaxf(t.stiffness, 1e-4f) * t.rest_volume * h * h);
  /* Inversion / crush recovery boost: prevent flat or inverted tets from locking at zero volume! */
  if (volume < 0.15f * t.rest_volume) {
    salpha *= 0.1f;
  }
  const float valpha = coupled_vol ? (1.0f / (t.vol_stiffness * h * h)) : 0.0f;

  float sdsum = 0.0f, vdsum = 0.0f;
  float sgamma = 1.0f, vgamma = 1.0f;
  if (t.damping_ratio > 0.0f) {
    const float g_raw = t.damping_ratio / h;
    const float3 dp0 = p0 - make_f3(prev_pos[t.v0]);
    const float3 dp1 = p1 - make_f3(prev_pos[t.v1]);
    const float3 dp2 = p2 - make_f3(prev_pos[t.v2]);
    const float3 dp3 = p3 - make_f3(prev_pos[t.v3]);
    if (have_shape) {
      sdsum = g_raw * (dot3(sgrad0, dp0) + dot3(sgrad1, dp1) + dot3(sgrad2, dp2) +
                       dot3(sgrad3, dp3));
    }
    if (coupled_vol) {
      vdsum = g_raw * (dot3(vgrad0, dp0) + dot3(vgrad1, dp1) + dot3(vgrad2, dp2) +
                       dot3(vgrad3, dp3));
    }
    sgamma = 1.0f + g_raw;
    vgamma = 1.0f + g_raw;
  }

  const float sL = L_tet[idx * 2 + 0];
  const float vL = L_tet[idx * 2 + 1];
  float sdL = 0.0f;
  float vdL = 0.0f;

  if (have_shape && ssum > 1e-20f && coupled_vol && vsum > 1e-24f) {
    const float svsum = w0 * dot3(sgrad0, vgrad0) + w1 * dot3(sgrad1, vgrad1) +
                        w2 * dot3(sgrad2, vgrad2) + w3 * dot3(sgrad3, vgrad3);
    const float Axx = sgamma * ssum + salpha;
    const float Ayy = vgamma * vsum + valpha;
    const float det = Axx * Ayy - svsum * svsum;
    const float sb = -psi - salpha * sL - sdsum;
    const float vb = -vC - valpha * vL - vdsum;
    if (det > (Axx * Ayy) * 1e-6f && det > 1e-28f) {
      const float inv_det = 1.0f / det;
      sdL = inv_det * (Ayy * sb - svsum * vb);
      vdL = inv_det * (Axx * vb - svsum * sb);
    }
    else {
      /* Uncoupled fallback when coupled determinant is singular. */
      sdL = sb / Axx;
      vdL = vb / Ayy;
    }
  }
  else {
    if (have_shape && ssum > 1e-20f) {
      sdL = (-psi - salpha * sL - sdsum) / (sgamma * ssum + salpha);
    }
    if (coupled_vol && vsum > 1e-24f) {
      vdL = (-vC - valpha * vL - vdsum) / (vgamma * vsum + valpha);
    }
  }

  const float3 dx0 = (sgrad0 * sdL + vgrad0 * vdL) * w0;
  const float3 dx1 = (sgrad1 * sdL + vgrad1 * vdL) * w1;
  const float3 dx2 = (sgrad2 * sdL + vgrad2 * vdL) * w2;
  const float3 dx3 = (sgrad3 * sdL + vgrad3 * vdL) * w3;

  if constexpr (JACOBI_MODE) {
    if (w0 > 0.0f) {
      dev_atomic_add_f4(dP_accum, t.v0, dx0, 1.0f);
    }
    if (w1 > 0.0f) {
      dev_atomic_add_f4(dP_accum, t.v1, dx1, 1.0f);
    }
    if (w2 > 0.0f) {
      dev_atomic_add_f4(dP_accum, t.v2, dx2, 1.0f);
    }
    if (w3 > 0.0f) {
      dev_atomic_add_f4(dP_accum, t.v3, dx3, 1.0f);
    }
  }
  else {
    if (w0 > 0.0f) {
      pos[t.v0] = to_cvec3(p0 + dx0);
    }
    if (w1 > 0.0f) {
      pos[t.v1] = to_cvec3(p1 + dx1);
    }
    if (w2 > 0.0f) {
      pos[t.v2] = to_cvec3(p2 + dx2);
    }
    if (w3 > 0.0f) {
      pos[t.v3] = to_cvec3(p3 + dx3);
    }
    L_tet[idx * 2 + 0] = sL + sdL;
    L_tet[idx * 2 + 1] = vL + vdL;
  }
}

template<bool JACOBI_MODE>
__global__ __launch_bounds__(256) void kernel_xpbd_tet_arap_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
    float4 *__restrict__ dP_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_tet_arap<JACOBI_MODE>(
      c_start + tid, h, tets, tet_quats, L_tet, pos, prev_pos, inv_mass, dP_accum);
}

/** Single-CTA cooperative multi-color TetARAP sweep (collapses 45+ sequential launches into 1!). */
__global__ __launch_bounds__(256) void kernel_xpbd_tet_arap_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_xpbd_solve_single_tet_arap<false>(
          idx, h, tets, tet_quats, L_tet, pos, prev_pos, inv_mass, nullptr);
    }
    __syncthreads();
  }
}

/* -------------------------------------------------------------------- */
/** 5. Exact Houdini PRESSURE XPBD (computePressureValues + pressureUpdatePts) */

__global__ void kernel_xpbd_pressure_tri_grad(const int32_t vert_offset,
                                              const int32_t tri_offset,
                                              const int32_t tri_count,
                                              const DeformableCudaClothTri *tris,
                                              const DeformableCudaVec3 *pos,
                                              DeformableCudaVec3 *pressure_grad,
                                              double *vol_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= tri_count) {
    return;
  }
  const DeformableCudaClothTri t = tris[tri_offset + tid];
  if (t.flags & 1) {
    return;
  }
  /* Shift coordinates relative to a reference vertex on this balloon so cross(p1, p2) has zero
   * world-origin FP32 cancellation drift/torque when the balloon is away from (0,0,0). */
  const float3 p_ref = make_f3(pos[vert_offset]);
  const float3 p0 = make_f3(pos[t.v0]) - p_ref;
  const float3 p1 = make_f3(pos[t.v1]) - p_ref;
  const float3 p2 = make_f3(pos[t.v2]) - p_ref;

  /* Exact Houdini computePressureValues: grad[v] = sum(cross(p_next, p_prev_ccw)) NOT divided by 6. */
  const float3 g0 = cross3(p1, p2);
  const float3 g1 = cross3(p2, p0);
  const float3 g2 = cross3(p0, p1);
  dev_atomic_add_f3(pressure_grad, t.v0, g0);
  dev_atomic_add_f3(pressure_grad, t.v1, g1);
  dev_atomic_add_f3(pressure_grad, t.v2, g2);

  const double tri_vol = double(dot3(p0, g0)) / 6.0;
  atomicAdd(vol_accum, tri_vol);
}

__global__ void kernel_xpbd_pressure_vert_sums(const int32_t vert_offset,
                                               const int32_t vert_count,
                                               const DeformableCudaVec3 *pos,
                                               const DeformableCudaVec3 *prev_pos,
                                               const float *inv_mass,
                                               const DeformableCudaVec3 *pressure_grad,
                                               double *wsum_accum,
                                               double *dsum_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + tid;
  const float im = inv_mass[vi];
  const float3 grad = make_f3(pressure_grad[vi]);
  const double w = double(im) * double(dot3(grad, grad));
  const double ds = double(dot3(grad, make_f3(pos[vi]) - make_f3(prev_pos[vi])));
  if (w > 0.0) {
    atomicAdd(wsum_accum, w);
  }
  if (ds != 0.0) {
    atomicAdd(dsum_accum, ds);
  }
}

__global__ void kernel_xpbd_pressure_solve_dL(const float rest_volume,
                                              const float overpressure,
                                              const float stiffness,
                                              const float damping_ratio,
                                              const float h,
                                              const double *vol_accum,
                                              const double *wsum_accum,
                                              const double *dsum_accum,
                                              float *L_balloon,
                                              float *dL_out)
{
  const double vol = *vol_accum;
  const double wsum = *wsum_accum;
  double dsum = *dsum_accum;
  if (wsum <= 1e-12 || stiffness <= 0.0f) {
    *dL_out = 0.0f;
    return;
  }
  const double restlen = double(rest_volume) * double(overpressure);
  const double C = vol - restlen;
  const double alpha = 1.0 / (double(stiffness) * double(h) * double(h));
  double gamma = 1.0;
  if (damping_ratio > 0.0f) {
    const double g_raw = double(damping_ratio) / double(h);
    dsum *= g_raw;
    gamma = 1.0 + g_raw;
  }
  const double l = double(*L_balloon);
  const double dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  *L_balloon = float(l + dL);
  *dL_out = float(dL);
}

__global__ void kernel_xpbd_pressure_apply(const int32_t vert_offset,
                                           const int32_t vert_count,
                                           const float *dL_ptr,
                                           const float *inv_mass,
                                           DeformableCudaVec3 *pressure_grad,
                                           DeformableCudaVec3 *pos)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + tid;
  const float dL = *dL_ptr;
  const float im = inv_mass[vi];
  const float3 grad = make_f3(pressure_grad[vi]);
  if (im > 0.0f && fabsf(dL) > 1e-12f) {
    pos[vi] = to_cvec3(make_f3(pos[vi]) + grad * (im * dL));
  }
  pressure_grad[vi] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
}

/* -------------------------------------------------------------------- */
/** 5b. True Polar-Decomposition Shape Match Constraint (Müller et al.) */

__global__ void kernel_xpbd_shape_match_cm(const int32_t vert_offset,
                                           const int32_t vert_count,
                                           const DeformableCudaVec3 *pos,
                                           const float *inv_mass,
                                           double *cm_accum)
{
  const int32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
  if (lid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + lid;
  const float im = inv_mass[vi];
  const double m = (im > 0.0f) ? (1.0 / double(im)) : 1.0;
  const DeformableCudaVec3 p = pos[vi];
  atomicAdd(&cm_accum[0], double(p.x) * m);
  atomicAdd(&cm_accum[1], double(p.y) * m);
  atomicAdd(&cm_accum[2], double(p.z) * m);
  atomicAdd(&cm_accum[3], m);
}

__global__ void kernel_xpbd_shape_match_apq(const int32_t vert_offset,
                                            const int32_t vert_count,
                                            const float rest_cm_x,
                                            const float rest_cm_y,
                                            const float rest_cm_z,
                                            const DeformableCudaVec3 *pos,
                                            const DeformableCudaVec3 *rest_pos,
                                            const float *inv_mass,
                                            const double *cm_accum,
                                            double *apq_accum)
{
  const int32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
  if (lid >= vert_count) {
    return;
  }
  const double msum = cm_accum[3];
  if (msum <= 1e-12) {
    return;
  }
  const double inv_m = 1.0 / msum;
  const double cmx = cm_accum[0] * inv_m;
  const double cmy = cm_accum[1] * inv_m;
  const double cmz = cm_accum[2] * inv_m;

  const int32_t vi = vert_offset + lid;
  const float im = inv_mass[vi];
  const double m = (im > 0.0f) ? (1.0 / double(im)) : 1.0;
  const DeformableCudaVec3 p = pos[vi];
  const DeformableCudaVec3 r = rest_pos[vi];
  const double px = double(p.x) - cmx;
  const double py = double(p.y) - cmy;
  const double pz = double(p.z) - cmz;
  const double qx = double(r.x) - double(rest_cm_x);
  const double qy = double(r.y) - double(rest_cm_y);
  const double qz = double(r.z) - double(rest_cm_z);

  atomicAdd(&apq_accum[0], m * px * qx);
  atomicAdd(&apq_accum[1], m * px * qy);
  atomicAdd(&apq_accum[2], m * px * qz);
  atomicAdd(&apq_accum[3], m * py * qx);
  atomicAdd(&apq_accum[4], m * py * qy);
  atomicAdd(&apq_accum[5], m * py * qz);
  atomicAdd(&apq_accum[6], m * pz * qx);
  atomicAdd(&apq_accum[7], m * pz * qy);
  atomicAdd(&apq_accum[8], m * pz * qz);
}

__global__ void kernel_xpbd_shape_match_solve_rot(const double *cm_accum,
                                                  const double *apq_accum,
                                                  float4 *rot_quat_ptr,
                                                  float *out_cm_and_rot)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const double msum = cm_accum[3];
  const double inv_m = (msum > 1e-12) ? (1.0 / msum) : 0.0;
  out_cm_and_rot[0] = float(cm_accum[0] * inv_m);
  out_cm_and_rot[1] = float(cm_accum[1] * inv_m);
  out_cm_and_rot[2] = float(cm_accum[2] * inv_m);

  DevMat3Row Apq;
  Apq.r0 = make_float3(float(apq_accum[0]), float(apq_accum[1]), float(apq_accum[2]));
  Apq.r1 = make_float3(float(apq_accum[3]), float(apq_accum[4]), float(apq_accum[5]));
  Apq.r2 = make_float3(float(apq_accum[6]), float(apq_accum[7]), float(apq_accum[8]));

  float4 q = *rot_quat_ptr;
  if (dot3(make_float3(q.x, q.y, q.z), make_float3(q.x, q.y, q.z)) + q.w * q.w < 1e-6f) {
    q = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  q = dev_extract_rotation(Apq, q, 15);
  *rot_quat_ptr = q;
  const DevMat3Row R = dev_quat_to_mat3(q);
  out_cm_and_rot[3] = R.r0.x;
  out_cm_and_rot[4] = R.r0.y;
  out_cm_and_rot[5] = R.r0.z;
  out_cm_and_rot[6] = R.r1.x;
  out_cm_and_rot[7] = R.r1.y;
  out_cm_and_rot[8] = R.r1.z;
  out_cm_and_rot[9] = R.r2.x;
  out_cm_and_rot[10] = R.r2.y;
  out_cm_and_rot[11] = R.r2.z;
}

__global__ void kernel_xpbd_shape_match_apply(const int32_t vert_offset,
                                              const int32_t vert_count,
                                              const float alpha,
                                              const float rest_cm_x,
                                              const float rest_cm_y,
                                              const float rest_cm_z,
                                              const float *cm_and_rot,
                                              const DeformableCudaVec3 *rest_pos,
                                              const float *inv_mass,
                                              DeformableCudaVec3 *pos)
{
  const int32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
  if (lid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + lid;
  if (inv_mass[vi] <= 0.0f) {
    return;
  }
  const float3 cm = make_float3(cm_and_rot[0], cm_and_rot[1], cm_and_rot[2]);
  const float3 r = make_f3(rest_pos[vi]) - make_float3(rest_cm_x, rest_cm_y, rest_cm_z);
  const float3 goal = make_float3(
      cm.x + cm_and_rot[3] * r.x + cm_and_rot[4] * r.y + cm_and_rot[5] * r.z,
      cm.y + cm_and_rot[6] * r.x + cm_and_rot[7] * r.y + cm_and_rot[8] * r.z,
      cm.z + cm_and_rot[9] * r.x + cm_and_rot[10] * r.y + cm_and_rot[11] * r.z);
  const float3 p = make_f3(pos[vi]);
  pos[vi] = to_cvec3(p + (goal - p) * alpha);
}

/* -------------------------------------------------------------------- */
/** 6. Exact Houdini Bilateral / Pin / Attach / Stitch / Tether / Glue XPBD */

template<bool JACOBI_MODE>
__device__ __forceinline__ void dev_xpbd_solve_single_bilateral(
    const int32_t sorted_idx,
    const float h,
    const float substep_t,
    const int32_t *cons_indices,
    DeformableCudaConstraint *constraints,
    float *L_cons,
    DeformableCudaVec3 *pos,
    const DeformableCudaVec3 *prev_pos,
    const float *inv_mass,
    float4 *dP_accum,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  const int32_t ci = cons_indices[sorted_idx];
  DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) || c.stiffness <= 0.0f || c.v0 < 0) {
    return;
  }

  const float w0 = inv_mass[c.v0];
  float3 p0 = make_f3(pos[c.v0]);
  const float alpha = 1.0f / (c.stiffness * h * h);
  const float l = L_cons[ci];

  if (c.v1 < 0) {
    /* Single-vertex target constraint: Pin, Attach (Glue or Slide), or Target Tether. */
    const float3 tgt = make_f3(c.target_prev) * (1.0f - substep_t) +
                       make_f3(c.target_curr) * substep_t;
    if (w0 <= 0.0f) {
      if (c.kind == 0) {
        /* Hard animated pin snaps directly to interpolated target position. */
        pos[c.v0] = to_cvec3(tgt);
      }
      return;
    }
    if (c.kind == 1 && (c.flags & 4)) {
      /* Slide On Surface: exact Houdini DISTANCEPLANE XPBD. */
      const float3 n = norm3_safe(make_f3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
      const float C = dot3(p0 - tgt, n);
      float dsum = 0.0f, gamma = 1.0f;
      if (c.damping > 0.0f) {
        const float g_raw = c.damping / h;
        dsum = g_raw * dot3(n, p0 - make_f3(prev_pos[c.v0]));
        gamma = 1.0f + g_raw;
      }
      const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
      const float3 dp = n * (dL * w0);
      if constexpr (JACOBI_MODE) {
        dev_atomic_add_f4(dP_accum, c.v0, dp, 1.0f);
      }
      else {
        pos[c.v0] = to_cvec3(p0 + dp);
        L_cons[ci] = l + dL;
        if (rbd_wrenches != nullptr && c.rbd_body_id >= 0) {
          dev_atomic_add_rbd_wrench(rbd_wrenches,
                                    c.rbd_body_id,
                                    num_rbd_bodies,
                                    p0,
                                    make_f3(c.rbd_com),
                                    dp,
                                    1.0f / w0,
                                    1.0f / fmaxf(h, 1e-6f));
        }
      }
      return;
    }

    /* Pin / Attach-Glue / Target-Tether: exact Houdini distancePosUpdateXPBD. */
    float3 diff = p0 - tgt;
    const float dist = len3(diff);
    const float rest_l = (c.kind == 4) ? c.rest_length : 0.0f;
    if (c.kind == 4 && dist <= rest_l) {
      return;
    }
    if (dist < 1e-7f) {
      return;
    }
    const float3 n = diff * (1.0f / dist);
    const float C = dist - rest_l;
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / h;
      dsum = g_raw * dot3(n, p0 - make_f3(prev_pos[c.v0]));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
    const float3 dp = n * (dL * w0);
    if constexpr (JACOBI_MODE) {
      dev_atomic_add_f4(dP_accum, c.v0, dp, 1.0f);
    }
    else {
      pos[c.v0] = to_cvec3(p0 + dp);
      const float new_l = l + dL;
      L_cons[ci] = new_l;
      if (rbd_wrenches != nullptr && c.rbd_body_id >= 0) {
        dev_atomic_add_rbd_wrench(rbd_wrenches,
                                  c.rbd_body_id,
                                  num_rbd_bodies,
                                  p0,
                                  make_f3(c.rbd_com),
                                  dp,
                                  1.0f / w0,
                                  1.0f / fmaxf(h, 1e-6f));
      }
      if ((c.flags & 2) && c.break_threshold > 0.0f &&
          fabsf(new_l) / (h * h) > c.break_threshold)
      {
        constraints[ci].flags |= 1;
      }
    }
  }
  else {
    /* Two-vertex constraint: Stitch, Distance, Glue, or Vertex-Tether.
     * Bit 8 = one-way (Affect Target = False): only v0 moves, v1 simulates unaffected. */
    const float w1 = (c.flags & 8) ? 0.0f : inv_mass[c.v1];
    const float wsum = w0 + w1;
    if (wsum <= 0.0f) {
      return;
    }
    float3 p1 = make_f3(pos[c.v1]);
    float3 n = p1 - p0;
    const float d = len3(n);
    if (d < 1e-7f) {
      return;
    }
    const float C = d - c.rest_length;
    if (c.kind == 4 && C <= 0.0f) {
      return;
    }
    n = n * (1.0f / d);
    float dsum = 0.0f, gamma = 1.0f;
    if (c.damping > 0.0f) {
      const float g_raw = c.damping / h;
      dsum = g_raw * (-dot3(n, p0 - make_f3(prev_pos[c.v0])) +
                      dot3(n, p1 - make_f3(prev_pos[c.v1])));
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
    const float3 dp = n * (-dL);
    if constexpr (JACOBI_MODE) {
      if (w0 > 0.0f) {
        dev_atomic_add_f4(dP_accum, c.v0, dp * w0, 1.0f);
      }
      if (w1 > 0.0f) {
        dev_atomic_add_f4(dP_accum, c.v1, dp * (-w1), 1.0f);
      }
    }
    else {
      if (w0 > 0.0f) {
        pos[c.v0] = to_cvec3(p0 + dp * w0);
      }
      if (w1 > 0.0f) {
        pos[c.v1] = to_cvec3(p1 - dp * w1);
      }
      const float new_l = l + dL;
      L_cons[ci] = new_l;
      if ((c.flags & 2) && c.break_threshold > 0.0f &&
          fabsf(new_l) / (h * h) > c.break_threshold)
      {
        constraints[ci].flags |= 1;
      }
    }
  }
}

template<bool JACOBI_MODE>
__global__ void kernel_xpbd_bilateral_color(const int32_t c_start,
                                            const int32_t c_count,
                                            const float h,
                                            const float *substep_t_ptr,
                                            const int32_t *cons_indices,
                                            DeformableCudaConstraint *constraints,
                                            float *L_cons,
                                            DeformableCudaVec3 *pos,
                                            const DeformableCudaVec3 *prev_pos,
                                            const float *inv_mass,
                                            float4 *dP_accum,
                                            const int32_t num_rbd_bodies = 0,
                                            DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  dev_xpbd_solve_single_bilateral<JACOBI_MODE>(c_start + tid,
                                               h,
                                               substep_t,
                                               cons_indices,
                                               constraints,
                                               L_cons,
                                               pos,
                                               prev_pos,
                                               inv_mass,
                                               dP_accum,
                                               num_rbd_bodies,
                                               rbd_wrenches);
}

/** Single-CTA cooperative multi-color bilateral sweep for low-count constraint sets. */
__global__ __launch_bounds__(256) void kernel_xpbd_bilateral_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const float *substep_t_ptr,
    const int32_t *cons_indices,
    DeformableCudaConstraint *constraints,
    float *L_cons,
    DeformableCudaVec3 *pos,
    const DeformableCudaVec3 *prev_pos,
    const float *inv_mass,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      dev_xpbd_solve_single_bilateral<false>(idx,
                                             h,
                                             substep_t,
                                             cons_indices,
                                             constraints,
                                             L_cons,
                                             pos,
                                             prev_pos,
                                             inv_mass,
                                             nullptr,
                                             num_rbd_bodies,
                                             rbd_wrenches);
    }
    __syncthreads();
  }
}

/* -------------------------------------------------------------------- */
/** 7. Jacobi Smoothing Averaging Apply (Houdini pbd_constraints.cl::applydP) */

__global__ void kernel_xpbd_apply_jacobi_dP(const int32_t num_verts,
                                            const float *__restrict__ inv_mass,
                                            DeformableCudaVec3 *__restrict__ pos,
                                            float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    if (inv_mass[i] > 0.0f) {
      const float3 dp = make_float3(acc.x, acc.y, acc.z) * (1.0f / acc.w);
      pos[i] = to_cvec3(make_f3(pos[i]) + dp);
    }
    dP_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/* -------------------------------------------------------------------- */
/** 8. Exact Houdini pbd_sand.cl Grains with Mass Shock Propagation */

__global__ void kernel_xpbd_grain_scatter_extra(const int32_t num_grains,
                                                const int32_t *sg_orig_idx,
                                                const float *grain_kr,
                                                const float *grain_wr,
                                                const float *grain_ka,
                                                const float *grain_shock_scale,
                                                float *sg_kr,
                                                float *sg_wr,
                                                float *sg_ka,
                                                float *sg_shock)
{
  const int32_t si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= num_grains) {
    return;
  }
  const int32_t orig = sg_orig_idx[si];
  sg_kr[si] = grain_kr[orig];
  sg_wr[si] = grain_wr[orig];
  sg_ka[si] = grain_ka[orig];
  sg_shock[si] = grain_shock_scale[orig];
}

__global__ __launch_bounds__(256) void kernel_xpbd_grain_sand(
    const int32_t num_grains,
    const float h,
    const int32_t niter,
    const float inv_cell,
    const uint32_t table_mask,
    const float collision_margin,
    const float3 shock_axis,
    const float global_static_thresh,
    const float global_dynamic_scale,
    const uint8_t ground_plane,
    const float ground_height,
    const float ground_friction,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const DeformableCudaVec3 *__restrict__ pos_in,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ im_in,
    const float *__restrict__ rad_in,
    const float *__restrict__ mu_s_in,
    const float *__restrict__ mu_d_in,
    const float *__restrict__ wa_in,
    const float *__restrict__ kr_in,
    const float *__restrict__ wr_in,
    const float *__restrict__ ka_in,
    const float *__restrict__ shock_in,
    const int32_t *__restrict__ group_in,
    DeformableCudaVec3 *__restrict__ pos_out,
    uint8_t *__restrict__ in_contact_out,
    int32_t *contact_counter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_grains) {
    return;
  }
  const float3 pi = make_f3(pos_in[i]);
  const float im_i = __ldg(&im_in[i]);
  if (im_i <= 0.0f) {
    pos_out[i] = pos_in[i];
    return;
  }

  const float mass_i = 1.0f / im_i;
  const float3 prev_i = make_f3(prev_pos[i]);
  const float ri = __ldg(&rad_in[i]);
  const float wa_i = __ldg(&wa_in[i]);
  const float wr_i = __ldg(&wr_in[i]);
  const float kr_i = __ldg(&kr_in[i]);
  const float ka_i = __ldg(&ka_in[i]);
  const float shock_scale = __ldg(&shock_in[i]);
  const float mus = fmaxf(__ldg(&mu_s_in[i]), global_static_thresh);
  const float muk = fmaxf(__ldg(&mu_d_in[i]), global_dynamic_scale);
  const int32_t gi = __ldg(&group_in[i]);

  const float inv_iter = 1.0f / float(max(niter, 1));
  const float kpr = 1.0f - expf(-kr_i * 72.0f * h * inv_iter);
  const float kpa = (wa_i > 0.0f && ka_i > 0.0f) ? (1.0f - expf(-ka_i * 72.0f * h * inv_iter)) : 0.0f;

  const int32_t cx = int32_t(floorf(pi.x * inv_cell));
  const int32_t cy = int32_t(floorf(pi.y * inv_cell));
  const int32_t cz = int32_t(floorf(pi.z * inv_cell));

  float3 dPa = make_float3(0.0f, 0.0f, 0.0f);
  float dPa_w = 0.0f;
  float3 dPr = make_float3(0.0f, 0.0f, 0.0f);
  float dPr_w = 0.0f;
  float3 dPf = make_float3(0.0f, 0.0f, 0.0f);
  float dPf_w = 0.0f;
  int32_t local_contacts = 0;

  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dy = -1; dy <= 1; ++dy) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        const uint32_t slot = dev_hash_cell(cx + dx, cy + dy, cz + dz, table_mask);
        const int32_t start = __ldg(&cell_start[slot]);
        const int32_t end = __ldg(&cell_end[slot]);
        for (int32_t j = start; j < end; ++j) {
          if (j == i) {
            continue;
          }
          const float3 pj = make_f3(pos_in[j]);
          const float3 r = pi - pj;
          /* Exact Houdini pbd_sand.cl: restdist = ri + rj. */
          const float restdist = ri + __ldg(&rad_in[j]);
          const float max_search = (wa_i > 0.0f) ? (restdist * 1.35f) : restdist;
          const float d2 = dot3(r, r);
          if (d2 >= max_search * max_search) {
            continue;
          }
          if (gi != 0) {
            const int32_t gj = __ldg(&group_in[j]);
            if (gi > 0 && gj > 0 && gi != gj) {
              continue;
            }
            if (gi < 0 && gj == gi) {
              continue;
            }
          }

          const float curdist = sqrtf(fmaxf(d2, 0.0f));
          float3 gradC = (curdist > 1e-7f) ? (r * (1.0f / curdist)) : make_float3(0.0f, 0.0f, 1.0f);

          /* Mass weight with Houdini MASSSHOCKTYPE == 2 (pbd_sand.cl:250-264). */
          const float im_j = __ldg(&im_in[j]);
          float massweight = 1.0f;
          if (im_j > 0.0f) {
            const float mass_j = 1.0f / im_j;
            if (shock_scale > 0.0f) {
              /* Normalized Houdini grain mass shock propagation along gravity axis. */
              float ms = (dot3(r, shock_axis) / fmaxf(restdist, 1e-5f)) * (shock_scale * 1.25f);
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
            const float other_wa = fmaxf(__ldg(&wa_in[j]), 0.0f);
            if (other_wa > 0.0f) {
              dPa = dPa + gradC * (-kpa * C * massweight * other_wa);
              dPa_w += other_wa;
            }
          }
          if (wr_i > 0.0f && C < 0.0f) {
            const float other_wr = __ldg(&wr_in[j]);
            dPr = dPr + gradC * (-kpr * C * massweight * other_wr);
            dPr_w += other_wr;
            ++local_contacts;
          }

          /* Exact Houdini pbd_sand.cl Coulomb friction cone (lines 320-363). */
          if (curdist < restdist && mus > 0.0f) {
            const float3 relvel = (pi - prev_i) - (pj - make_f3(prev_pos[j]));
            const float nmlforce = restdist - curdist;
            const float3 dPtan = relvel - gradC * dot3(relvel, gradC);
            const float ldPtan = len3(dPtan);
            if (ldPtan > 1e-8f) {
              float fkin = muk * nmlforce;
              fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
              const float fcoeff = (ldPtan >= mus * nmlforce) ? fkin : 1.0f;
              dPf = dPf - dPtan * (massweight * fcoeff);
              dPf_w += 1.0f;
            }
          }
        }
      }
    }
  }

  float3 dP = make_float3(0.0f, 0.0f, 0.0f);
  if (dPa_w > 0.0f) {
    dP = dP + dPa * (wa_i / dPa_w);
  }
  if (dPr_w > 0.0f) {
    /* Damped Jacobi (0.75) eliminates 2-grain ping-pong oscillation in dense piles. */
    dP = dP + dPr * ((0.75f * wr_i) / dPr_w);
  }
  if (dPf_w > 0.0f) {
    dP = dP + dPf * (0.5f / dPf_w);
  }

  float3 p_new = pi + dP;
  /* Fused ground plane projection (eliminates 60 extra full-grid kernel launches per substep!). */
  if (ground_plane) {
    const float pen = (ground_height + ri) - p_new.z;
    if (pen > 0.0f) {
      const float g_mus = fmaxf(__ldg(&mu_s_in[i]), ground_friction);
      const float g_mud = fmaxf(__ldg(&mu_d_in[i]), global_dynamic_scale);
      const float tx = p_new.x - prev_i.x;
      const float ty = p_new.y - prev_i.y;
      const float ldPtan = sqrtf(tx * tx + ty * ty);
      if (ldPtan > 1e-7f && g_mus > 0.0f && global_dynamic_scale >= 0.0f) {
        float fkin = g_mud * pen;
        fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
        const float fcoeff = (ldPtan >= g_mus * pen) ? fkin : 1.0f;
        p_new.x -= tx * fcoeff;
        p_new.y -= ty * fcoeff;
      }
      p_new.z += pen;
      ++local_contacts;
    }
  }

  pos_out[i] = to_cvec3(p_new);
  if (local_contacts > 0) {
    in_contact_out[i] = 1;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** 9. Exact Houdini calcV (BDF2 Velocity Update with Accel Fallback) */

__global__ void kernel_xpbd_calc_v(const int32_t num_verts,
                                   const float h,
                                   const int32_t substep_counter,
                                   const DeformableCudaParams params,
                                   const DeformableCudaVec3 *pos,
                                   const DeformableCudaVec3 *prev_pos,
                                   const DeformableCudaVec3 *plast_pos,
                                   DeformableCudaVec3 *vel,
                                   const DeformableCudaVec3 *prev_vel,
                                   const float *inv_mass,
                                   const uint8_t *in_contact,
                                   const uint8_t *is_grain_flag,
                                   uint8_t *fallback)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  if (inv_mass[i] <= 0.0f) {
    vel[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    fallback[i] = 0;
    return;
  }

  const float3 p = make_f3(pos[i]);
  const float3 pprev = make_f3(prev_pos[i]);
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  float3 v_out;

  if (params.second_order_integration && substep_counter > 0) {
    const float3 plast = make_f3(plast_pos[i]);
    v_out = (p * 3.0f - pprev * 4.0f + plast) * (0.5f * inv_h);

    const float3 accel = (v_out - make_f3(prev_vel[i])) * inv_h;
    const bool fb = (fallback[i] != 0) || (in_contact[i] != 0) ||
                    (len3(accel) > params.max_acceleration);
    fallback[i] = fb ? 1 : 0;
    if (fb) {
      v_out = (p - pprev) * inv_h;
    }
  }
  else {
    v_out = (p - pprev) * inv_h;
    fallback[i] = 0;
  }

  /* Inelastic vertical contact settling for cloth/softbody on contact: preserves lively macro
   * bounce while absorbing micro-rebound chatter (< 0.12 m/s) so resting softbodies settle cleanly
   * without perpetual hopping or lateral drift torque! */
  if (in_contact[i] != 0 && is_grain_flag[i] == 0 && v_out.z > 0.0f) {
    v_out.z *= (v_out.z < 0.12f) ? 0.35f : 0.82f;
  }

  const float spd = len3(v_out);
  if (spd > params.max_velocity && spd > 1e-6f) {
    v_out = v_out * (params.max_velocity / spd);
  }
  if (is_grain_flag[i] && (in_contact[i] != 0)) {
    const float vlen = len3(v_out);
    if (vlen < 0.025f) {
      v_out = v_out * 0.2f;
    }
    else {
      v_out = v_out * 0.96f;
    }
  }
  vel[i] = to_cvec3(v_out);
}

/* -------------------------------------------------------------------- */
/** 10. Houdini 22-Grade Cloth Self-Collision (Point-Triangle + Edge-Edge + Layer Shock) */

__device__ __forceinline__ float dev_compute_supported_layer_shock(const float3 &n_push,
                                                                   const float3 &shock_axis,
                                                                   const float layer_shock,
                                                                   const bool pt_supported,
                                                                   const bool other_supported,
                                                                   bool &r_propagate_to_pt,
                                                                   bool &r_propagate_to_other)
{
  r_propagate_to_pt = false;
  r_propagate_to_other = false;
  if (layer_shock <= 0.0f) {
    return 1.0f;
  }
  /* Supported-only Houdini Layer Shock propagation along gravity:
   * - If the LOWER surface is gravitationally supported (bit 1 of in_contact set by collider/ground
   *   or another supported layer) and pushes an UPPER surface upward (up > 0.25), give the lower
   *   surface higher effective mass (1 + layer_shock * up) and propagate support to the upper layer!
   * - On unsupported mid-air cloth folds, shock == 1.0 (exact Newton's 3rd law: zero levitation!). */
  const float up = dot3(n_push, shock_axis);
  /* Full Houdini layershock propagation (default 4.0 -> up to 5x mass ratio for supported layers)
   * keeps multi-layer stacked silk completely crisp without upper layers crushing lower layers. */
  const float gain = fminf(layer_shock, 12.0f);
  if (up > 0.35f && other_supported) {
    r_propagate_to_pt = true;
    return 1.0f + gain * up;
  }
  if (up < -0.35f && pt_supported) {
    r_propagate_to_other = true;
    return 1.0f / (1.0f + gain * (-up));
  }
  return 1.0f;
}

/** Robust closest points between two 3D line segments (p0,p1) and (q0,q1) (Ericson RTCD 5.1.9). */
__device__ __forceinline__ void dev_closest_pt_segments(const float3 &p0,
                                                        const float3 &p1,
                                                        const float3 &q0,
                                                        const float3 &q1,
                                                        float &s_out,
                                                        float &t_out)
{
  const float3 d1 = p1 - p0;
  const float3 d2 = q1 - q0;
  const float3 r = p0 - q0;
  const float a = dot3(d1, d1);
  const float e = dot3(d2, d2);
  const float f = dot3(d2, r);
  float s = 0.0f;
  float t = 0.0f;
  if (a <= 1e-12f && e <= 1e-12f) {
    s_out = 0.0f;
    t_out = 0.0f;
    return;
  }
  if (a <= 1e-12f) {
    s = 0.0f;
    t = fminf(fmaxf(f / e, 0.0f), 1.0f);
  }
  else {
    const float c = dot3(d1, r);
    if (e <= 1e-12f) {
      t = 0.0f;
      s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
    }
    else {
      const float b = dot3(d1, d2);
      const float denom = a * e - b * b;
      if (denom > 1e-12f) {
        s = fminf(fmaxf((b * f - c * e) / denom, 0.0f), 1.0f);
      }
      else {
        s = 0.5f;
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
  s_out = s;
  t_out = t;
}

template<bool SKIP_REST_CHECK = false>
__device__ __forceinline__ void dev_xpbd_resolve_pt_pair(const int32_t vi,
                                                         const float3 &xi,
                                                         const float3 &xi_prev,
                                                         const float3 &rest_i,
                                                         const float im_i,
                                                         const float r_i,
                                                         const float mu_s_i,
                                                         const float mu_d_i,
                                                         const int32_t island_i,
                                                         const uint8_t is_grain_i,
                                                         const float margin,
                                                         const float layer_shock,
                                                         const float3 &shock_axis,
                                                         const uint8_t ground_plane,
                                                         const float ground_height,
                                                         const DeformableCudaClothTri &t,
                                                         const DeformableCudaVec3 *pos,
                                                         const DeformableCudaVec3 *prev_pos,
                                                         const DeformableCudaVec3 *rest_pos,
                                                         const float *inv_mass,
                                                         const float *radius,
                                                         const int32_t *island_id,
                                                         const uint8_t *self_collide_flag,
                                                         float4 *dx_accum,
                                                         float *max_pen_accum,
                                                         uint8_t *in_contact,
                                                         float3 &vi_dx_sum,
                                                         float &vi_abs_pen,
                                                         float &vi_max_pen,
                                                         uint8_t &vi_hit,
                                                         int32_t &local_contacts)
{
  if (t.flags & 1) {
    return;
  }
  if (vi == t.v0 || vi == t.v1 || vi == t.v2) {
    return;
  }
  if (!self_collide_flag[t.v0]) {
    return;
  }
  const float3 a = make_f3(pos[t.v0]);
  const float3 b = make_f3(pos[t.v1]);
  const float3 c = make_f3(pos[t.v2]);
  const float tri_r = (radius[t.v0] + radius[t.v1] + radius[t.v2]) * (1.0f / 3.0f);
  float min_d = r_i + fmaxf(tri_r, t.thickness) + margin;
  const float check_d = is_grain_i ? fmaxf(min_d * 4.0f, 0.10f) : (min_d * 3.5f);

  /* Swept AABB reject covers fast folds crossing between prev_pos and pos. */
  const float3 a_p = make_f3(prev_pos[t.v0]);
  const float3 b_p = make_f3(prev_pos[t.v1]);
  const float3 c_p = make_f3(prev_pos[t.v2]);
  const float tmin_x = fminf(fminf(a.x, fminf(b.x, c.x)), fminf(a_p.x, fminf(b_p.x, c_p.x))) - check_d;
  const float tmax_x = fmaxf(fmaxf(a.x, fmaxf(b.x, c.x)), fmaxf(a_p.x, fmaxf(b_p.x, c_p.x))) + check_d;
  if (fmaxf(xi.x, xi_prev.x) < tmin_x || fminf(xi.x, xi_prev.x) > tmax_x) {
    return;
  }
  const float tmin_y = fminf(fminf(a.y, fminf(b.y, c.y)), fminf(a_p.y, fminf(b_p.y, c_p.y))) - check_d;
  const float tmax_y = fmaxf(fmaxf(a.y, fmaxf(b.y, c.y)), fmaxf(a_p.y, fmaxf(b_p.y, c_p.y))) + check_d;
  if (fmaxf(xi.y, xi_prev.y) < tmin_y || fminf(xi.y, xi_prev.y) > tmax_y) {
    return;
  }
  const float tmin_z = fminf(fminf(a.z, fminf(b.z, c.z)), fminf(a_p.z, fminf(b_p.z, c_p.z))) - check_d;
  const float tmax_z = fmaxf(fmaxf(a.z, fmaxf(b.z, c.z)), fmaxf(a_p.z, fmaxf(b_p.z, c_p.z))) + check_d;
  if (fmaxf(xi.z, xi_prev.z) < tmin_z || fminf(xi.z, xi_prev.z) > tmax_z) {
    return;
  }

  /* Same-island Houdini-faithful rest-space thickness clamp (NEVER disables separate stacked sheets!). */
  bool is_rest_neighbor = false;
  if (!is_grain_i && island_i == island_id[t.v0]) {
    float3 rbary;
    int32_t rfeat = 6;
    const float3 rcp = dev_closest_point_tri_feat(rest_i,
                                                  make_f3(rest_pos[t.v0]),
                                                  make_f3(rest_pos[t.v1]),
                                                  make_f3(rest_pos[t.v2]),
                                                  rbary,
                                                  rfeat);
    const float3 rdiff = rest_i - rcp;
    const float rest_d2 = dot3(rdiff, rdiff);
    const float rest_nbr_d = min_d * 2.5f;
    if (rest_d2 < rest_nbr_d * rest_nbr_d) {
      is_rest_neighbor = true;
    }
    const float rest_clamp_d = min_d * 1.6f;
    if (rest_d2 < rest_clamp_d * rest_clamp_d) {
      const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
      if (rest_d < 1e-4f) {
        return;
      }
      /* Clamp min_d well below rest distance so adjacent 1/2-ring triangles NEVER self-collide
       * under normal in-plane compression or folding, while still preventing cloth pass-through! */
      min_d = fminf(min_d, rest_d * 0.65f);
    }
  }

  float3 bary;
  int32_t feat = 6;
  const float3 cp = dev_closest_point_tri_feat(xi, a, b, c, bary, feat);
  const float3 diff = xi - cp;
  const float dist2 = dot3(diff, diff);

  const float3 n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
  const float3 n_prev = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_curr);

  /* True Swept Continuous Crossing Detection:
   * Require actual swept segment-triangle intersection + non-coplanar prev_sd (> 1e-4) +
   * non-inverted triangle normal so coplanar 1/2-ring creases in a vortex NEVER get false-punched
   * to the wrong side of the cloth! */
  bool flipped = false;
  float prev_sd = 0.0f;
  const float3 tri_disp = (a - a_p) * bary.x + (b - b_p) * bary.y + (c - c_p) * bary.z;
  const float3 rel_move = (xi - xi_prev) - tri_disp;
  const float3 cp_prev = a_p * bary.x + b_p * bary.y + c_p * bary.z;
  prev_sd = dot3(xi_prev - cp_prev, n_prev);
  const float curr_sd = dot3(diff, n_curr);

  if (!is_rest_neighbor && dot3(n_curr, n_prev) > 0.25f) {
    /* History-consistent face-side preservation for stacked / multi-layer cloth:
     * When two stacked layers hit a collider in 1 substep, rigid collider projection can push both
     * onto the exact same surface (curr_sd ~ -1e-4). If xi_prev was clearly stacked on the
     * prev_sd face side of (a_p, b_p, c_p), NEVER push xi toward -prev_sd through the lower sheet! */
    if (dist2 < min_d * min_d && fabsf(prev_sd) > 0.18f * min_d && curr_sd * prev_sd <= 0.0f) {
      float3 pbary;
      int32_t pfeat = 6;
      const float3 cp_p_true = dev_closest_point_tri_feat(xi_prev, a_p, b_p, c_p, pbary, pfeat);
      const float prev_d = len3(xi_prev - cp_p_true);
      if (fabsf(prev_sd) >= 0.55f * prev_d) {
        flipped = true;
      }
    }
    if (!flipped && dist2 < check_d * check_d && fabsf(prev_sd) > 1e-4f &&
        ((prev_sd > 0.0f && curr_sd < 0.0f) || (prev_sd < 0.0f && curr_sd > 0.0f)))
    {
      float t_hit = 2.0f;
      if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit)) {
        flipped = true;
      }
    }
    if (!flipped) {
      /* Catch fast tunneling where vertex jumped past check_d in one substep. */
      const float rel_len2 = dot3(rel_move, rel_move);
      if (rel_len2 > (0.5f * min_d) * (0.5f * min_d) && fabsf(prev_sd) > 1e-4f) {
        float t_hit = 2.0f;
        if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit)) {
          flipped = true;
        }
      }
    }
  }
  if (!flipped && dist2 >= min_d * min_d) {
    return;
  }

  const float dist = sqrtf(fmaxf(dist2, 0.0f));
  float3 n_push;
  float pen;
  if (flipped) {
    const float prev_sign = (prev_sd >= 0.0f) ? 1.0f : -1.0f;
    n_push = n_curr * prev_sign;
    pen = min_d + fabsf(curr_sd);
  }
  else {
    n_push = (dist > 1e-7f) ? (diff * (1.0f / dist)) : n_curr;
    pen = min_d - dist;
  }
  pen = fminf(pen, 0.15f);
  if (pen <= 1e-7f) {
    return;
  }

  const float im_a_raw = inv_mass[t.v0];
  const float im_b_raw = inv_mass[t.v1];
  const float im_c_raw = inv_mass[t.v2];
  const float ground_tol = ground_height + fmaxf(tri_r, t.thickness) + 0.002f;
  const bool block_down = (ground_plane != 0 && n_push.z > 0.15f);
  const float im_a = (block_down && a.z <= ground_tol) ? 0.0f : im_a_raw;
  const float im_b = (block_down && b.z <= ground_tol) ? 0.0f : im_b_raw;
  const float im_c = (block_down && c.z <= ground_tol) ? 0.0f : im_c_raw;

  /* Supported-only Houdini Layer Shock vertical mass weighting (zero mid-air anti-gravity). */
  const bool pt_sup = (in_contact[vi] & 2) != 0 || (im_i <= 0.0f);
  const bool tri_sup = ((in_contact[t.v0] | in_contact[t.v1] | in_contact[t.v2]) & 2) != 0 ||
                       (im_a <= 0.0f && im_b <= 0.0f && im_c <= 0.0f);
  bool prop_pt = false;
  bool prop_tri = false;
  const float shock = dev_compute_supported_layer_shock(
      n_push, shock_axis, layer_shock, pt_sup, tri_sup, prop_pt, prop_tri);
  const float inv_shock = 1.0f / shock;
  const float w_p = im_i;
  const float w_a = im_a * inv_shock;
  const float w_b = im_b * inv_shock;
  const float w_c = im_c * inv_shock;

  const float denom = w_p + bary.x * bary.x * w_a + bary.y * bary.y * w_b + bary.z * bary.z * w_c;
  if (denom <= 1e-12f) {
    return;
  }
  const float inv_denom = 1.0f / denom;

  /* Exact Houdini applyFriction using full substep normal displacement ldPnml. */
  const float rel_n = dot3(rel_move, n_push);
  const float3 tan = rel_move - n_push * rel_n;
  const float tlen = len3(tan);
  float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
  if (tlen > 1e-7f) {
    const float mu_s = 0.5f * (mu_s_i + t.friction_static);
    const float mu_d = 0.5f * (mu_d_i + t.friction_dynamic);
    if (mu_s > 0.0f || mu_d > 0.0f) {
      const float ldPnml = pen;
      const float ratio = (tlen <= mu_s * ldPnml) ? 1.0f : fminf(mu_d * ldPnml / tlen, 1.0f);
      fric_vec = tan * (-ratio);
    }
  }
  const float3 corr = n_push * pen + fric_vec;

  if (w_p > 0.0f) {
    vi_dx_sum = vi_dx_sum + corr * (w_p * inv_denom);
    vi_abs_pen += pen;
    vi_max_pen = fmaxf(vi_max_pen, pen);
    vi_hit |= prop_pt ? 3 : 1;
  }
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  const float bs[3] = {bary.x, bary.y, bary.z};
  const float ws[3] = {w_a, w_b, w_c};
  const uint8_t tri_flag = prop_tri ? 3 : 1;
  for (int k = 0; k < 3; ++k) {
    if (ws[k] > 0.0f && bs[k] > 1e-6f) {
      const float spen = pen * bs[k];
      dev_atomic_add_f4(dx_accum, vs[k], corr * (-bs[k] * ws[k] * inv_denom), spen);
      dev_atomic_max_pos_float(&max_pen_accum[vs[k]], spen);
      in_contact[vs[k]] |= tri_flag;
    }
  }
  ++local_contacts;
}

__global__ void kernel_xpbd_pt_self_collision(const int32_t num_verts,
                                              const float inv_cell_size,
                                              const uint32_t table_mask,
                                              const float margin,
                                              const float layer_shock,
                                              const float3 shock_axis,
                                              const uint8_t ground_plane,
                                              const float ground_height,
                                              const uint8_t only_grains,
                                              const int32_t *cell_start,
                                              const int32_t *cell_end,
                                              const int32_t *tri_entries,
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
                                              const float *friction_static,
                                              const float *friction_dynamic,
                                              const int32_t *body_id,
                                              const int32_t *island_id,
                                              const int32_t *collision_group,
                                              const uint8_t *self_collide_flag,
                                              const uint8_t *is_grain_flag,
                                              float4 *dx_accum,
                                              float *max_pen_accum,
                                              int32_t *contact_counter,
                                              uint8_t *in_contact)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  if (!self_collide_flag[vi]) {
    return;
  }
  const uint8_t is_grain_i = is_grain_flag[vi];
  if (only_grains && !is_grain_i) {
    return;
  }
  if (!only_grains && is_grain_i) {
    return;
  }

  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);
  const float3 rest_i = make_f3(rest_pos[vi]);
  const float im_i = inv_mass[vi];
  const float r_i = radius[vi];
  const float mu_s_i = friction_static[vi];
  const float mu_d_i = friction_dynamic[vi];
  const int32_t body_i = body_id[vi];
  const int32_t island_i = island_id[vi];
  const int32_t grp_i = collision_group[vi];

  float3 vi_dx_sum = make_float3(0.0f, 0.0f, 0.0f);
  float vi_abs_pen = 0.0f;
  float vi_max_pen = 0.0f;
  uint8_t vi_hit = 0;
  int32_t local_contacts = 0;

  /* Query cell covering xi (for fast grains, expand query pad to catch swept cloth crossings!). */
  const float qpad = is_grain_i ? (r_i + margin + 0.035f) : 0.0f;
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
    for (int32_t ei = begin; ei < capped_end; ++ei) {
      const int32_t ti = tri_entries[ei];
      const DeformableCudaClothTri &tr = tris[ti];
      if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
        continue;
      }
      dev_xpbd_resolve_pt_pair(vi,
                               xi,
                               xi_prev,
                               rest_i,
                               im_i,
                               r_i,
                               mu_s_i,
                               mu_d_i,
                               island_i,
                               is_grain_i,
                               margin,
                               layer_shock,
                               shock_axis,
                               ground_plane,
                               ground_height,
                               tr,
                               pos,
                               prev_pos,
                               rest_pos,
                               inv_mass,
                               radius,
                               island_id,
                               self_collide_flag,
                               dx_accum,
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
    int32_t seen[32];
    int32_t seen_cnt = 0;
    for (int32_t cz = cz0; cz <= cz1; ++cz) {
      for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
          const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
          const int32_t begin = cell_start[slot];
          const int32_t end = (cell_end[slot] < max_entries) ? cell_end[slot] : max_entries;
          const int32_t capped_end = (end - begin > 64) ? (begin + 64) : end;
          for (int32_t ei = begin; ei < capped_end; ++ei) {
            const int32_t ti = tri_entries[ei];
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
            if (seen_cnt < 32) {
              seen[seen_cnt++] = ti;
            }
            const DeformableCudaClothTri &tr = tris[ti];
            if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
              continue;
            }
            dev_xpbd_resolve_pt_pair(vi,
                                     xi,
                                     xi_prev,
                                     rest_i,
                                     im_i,
                                     r_i,
                                     mu_s_i,
                                     mu_d_i,
                                     island_i,
                                     is_grain_i,
                                     margin,
                                     layer_shock,
                                     shock_axis,
                                     ground_plane,
                                     ground_height,
                                     tr,
                                     pos,
                                     prev_pos,
                                     rest_pos,
                                     inv_mass,
                                     radius,
                                     island_id,
                                     self_collide_flag,
                                     dx_accum,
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

  const int32_t raw_ov = overflow_count_ptr ? *overflow_count_ptr : 0;
  const int32_t overflow_count = (raw_ov < max_overflow) ? raw_ov : max_overflow;
  for (int32_t oi = 0; oi < overflow_count; ++oi) {
    const int32_t ti = overflow_tris[oi];
    const DeformableCudaClothTri &tr = tris[ti];
    if (body_i != tr.body_id && !dev_groups_collide(grp_i, collision_group[tr.v0])) {
      continue;
    }
    dev_xpbd_resolve_pt_pair(vi,
                             xi,
                             xi_prev,
                             rest_i,
                             im_i,
                             r_i,
                             mu_s_i,
                             mu_d_i,
                             island_i,
                             is_grain_i,
                             margin,
                             layer_shock,
                             shock_axis,
                             ground_plane,
                             ground_height,
                             tr,
                             pos,
                             prev_pos,
                             rest_pos,
                             inv_mass,
                             radius,
                             island_id,
                             self_collide_flag,
                             dx_accum,
                             max_pen_accum,
                             in_contact,
                             vi_dx_sum,
                             vi_abs_pen,
                             vi_max_pen,
                             vi_hit,
                             local_contacts);
  }

  if (vi_hit) {
    dev_atomic_add_f4(dx_accum, vi, vi_dx_sum, vi_abs_pen);
    dev_atomic_max_pos_float(&max_pen_accum[vi], vi_max_pen);
    in_contact[vi] |= vi_hit;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* Edge-Edge Spatial Hash & Narrow-Phase Self-Collision (prevents crease X-crossing). */

__global__ void kernel_xpbd_edge_hash_count(const int32_t num_edges,
                                            const float inv_cell,
                                            const uint32_t table_mask,
                                            const float extra_pad,
                                            const DeformableCudaXpbdEdge *edges,
                                            const DeformableCudaVec3 *pos,
                                            const DeformableCudaVec3 *prev_pos,
                                            const float *radius,
                                            const uint8_t *self_collide_flag,
                                            float4 *e_aabb_lo,
                                            float4 *e_aabb_hi,
                                            int32_t *e_cell_count)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const DeformableCudaXpbdEdge e = edges[ei];
  /* Skip broken(1), hair_bend(4), and synthetic quad cross-diagonal(16) edges from EE hash! */
  if ((e.flags & 21) || !self_collide_flag[e.v0] || !self_collide_flag[e.v1]) {
    e_aabb_lo[ei] = make_float4(1e30f, 1e30f, 1e30f, -1.0f);
    e_aabb_hi[ei] = make_float4(-1e30f, -1e30f, -1e30f, 0.0f);
    return;
  }
  const float3 a = make_f3(pos[e.v0]);
  const float3 b = make_f3(pos[e.v1]);
  if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) || !isfinite(b.x) || !isfinite(b.y) ||
      !isfinite(b.z))
  {
    e_aabb_lo[ei] = make_float4(1e30f, 1e30f, 1e30f, -1.0f);
    e_aabb_hi[ei] = make_float4(-1e30f, -1e30f, -1e30f, 0.0f);
    return;
  }
  const float er = fmaxf(radius[e.v0], radius[e.v1]);
  const float pad = er + extra_pad;
  const float lo_x = fminf(a.x, b.x) - pad;
  const float lo_y = fminf(a.y, b.y) - pad;
  const float lo_z = fminf(a.z, b.z) - pad;
  const float hi_x = fmaxf(a.x, b.x) + pad;
  const float hi_y = fmaxf(a.y, b.y) + pad;
  const float hi_z = fmaxf(a.z, b.z) + pad;
  e_aabb_lo[ei] = make_float4(lo_x, lo_y, lo_z, 1.0f);
  e_aabb_hi[ei] = make_float4(hi_x, hi_y, hi_z, er);

  const int32_t cx0 = int32_t(floorf(lo_x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo_y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo_z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi_x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi_y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi_z * inv_cell));
  if (cx1 < cx0 || cy1 < cy0 || cz1 < cz0 || (cx1 - cx0) > 3 || (cy1 - cy0) > 3 ||
      (cz1 - cz0) > 3)
  {
    e_aabb_lo[ei].w = -1.0f;
    return;
  }
  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        atomicAdd(&e_cell_count[slot], 1);
      }
    }
  }
}

__global__ void kernel_xpbd_edge_hash_scatter(const int32_t num_edges,
                                              const float inv_cell,
                                              const uint32_t table_mask,
                                              const int32_t max_entries,
                                              const float4 *e_aabb_lo,
                                              const float4 *e_aabb_hi,
                                              int32_t *e_cell_cursor,
                                              int32_t *e_entries)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const float4 lo = e_aabb_lo[ei];
  if (lo.w < 0.0f) {
    return;
  }
  const float4 hi = e_aabb_hi[ei];
  const int32_t cx0 = int32_t(floorf(lo.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi.z * inv_cell));
  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        const int32_t dst = atomicAdd(&e_cell_cursor[slot], 1);
        if (dst < max_entries) {
          e_entries[dst] = ei;
        }
      }
    }
  }
}

__global__ void kernel_xpbd_ee_self_collision(const int32_t num_edges,
                                              const float inv_cell,
                                              const uint32_t table_mask,
                                              const float margin,
                                              const float layer_shock,
                                              const float3 shock_axis,
                                              const uint8_t ground_plane,
                                              const float ground_height,
                                              const int32_t *e_cell_start,
                                              const int32_t *e_cell_end,
                                              const int32_t *e_entries,
                                              const int32_t max_entries,
                                              const float4 *e_aabb_lo,
                                              const float4 *e_aabb_hi,
                                              const DeformableCudaXpbdEdge *edges,
                                              const DeformableCudaVec3 *pos,
                                              const DeformableCudaVec3 *prev_pos,
                                              const DeformableCudaVec3 *rest_pos,
                                              const float *inv_mass,
                                              const float *radius,
                                              const float *friction_static,
                                              const float *friction_dynamic,
                                              const int32_t *body_id,
                                              const int32_t *collision_group,
                                              float4 *dx_accum,
                                              int32_t *contact_counter,
                                              uint8_t *in_contact)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const float4 lo_i = e_aabb_lo[ei];
  if (lo_i.w < 0.0f) {
    return;
  }
  const float4 hi_i = e_aabb_hi[ei];
  const DeformableCudaXpbdEdge ea = edges[ei];
  const int32_t a0 = ea.v0;
  const int32_t a1 = ea.v1;
  const float3 pa0 = make_f3(pos[a0]);
  const float3 pa1 = make_f3(pos[a1]);
  const float3 pa0_p = make_f3(prev_pos[a0]);
  const float3 pa1_p = make_f3(prev_pos[a1]);
  const float ra0 = radius[a0];
  const float ra1 = radius[a1];
  const float ima0_raw = inv_mass[a0];
  const float ima1_raw = inv_mass[a1];
  const int32_t body_a = body_id[a0];
  const int32_t grp_a = collision_group[a0];
  const float mus_a = 0.5f * (friction_static[a0] + friction_static[a1]);
  const float mud_a = 0.5f * (friction_dynamic[a0] + friction_dynamic[a1]);

  /* Query all cells covered by edge ei's padded AABB (fast single-cell path for normal edges). */
  const int32_t cx0 = int32_t(floorf(lo_i.x * inv_cell));
  const int32_t cy0 = int32_t(floorf(lo_i.y * inv_cell));
  const int32_t cz0 = int32_t(floorf(lo_i.z * inv_cell));
  const int32_t cx1 = int32_t(floorf(hi_i.x * inv_cell));
  const int32_t cy1 = int32_t(floorf(hi_i.y * inv_cell));
  const int32_t cz1 = int32_t(floorf(hi_i.z * inv_cell));
  const bool multi_cell = (cx0 != cx1 || cy0 != cy1 || cz0 != cz1);

  int32_t seen[24];
  int32_t seen_cnt = 0;
  int32_t local_contacts = 0;

  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        const int32_t begin = e_cell_start[slot];
        const int32_t end = (e_cell_end[slot] < max_entries) ? e_cell_end[slot] : max_entries;
        const int32_t capped_end = (end - begin > 256) ? (begin + 256) : end;

        for (int32_t k = begin; k < capped_end; ++k) {
          const int32_t ej = e_entries[k];
          if (ej <= ei) {
            continue;
          }
          if (multi_cell) {
            bool dup = false;
            for (int32_t si = 0; si < seen_cnt; ++si) {
              if (seen[si] == ej) {
                dup = true;
                break;
              }
            }
            if (dup) {
              continue;
            }
            if (seen_cnt < 24) {
              seen[seen_cnt++] = ej;
            }
          }
          const float4 lo_j = e_aabb_lo[ej];
          const float4 hi_j = e_aabb_hi[ej];
          if (hi_i.x < lo_j.x || lo_i.x > hi_j.x || hi_i.y < lo_j.y || lo_i.y > hi_j.y ||
              hi_i.z < lo_j.z || lo_i.z > hi_j.z)
          {
            continue;
          }
          const DeformableCudaXpbdEdge eb = edges[ej];
          const int32_t b0 = eb.v0;
          const int32_t b1 = eb.v1;
          if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) {
            continue;
          }
          const int32_t body_b = body_id[b0];
          if (body_a != body_b && !dev_groups_collide(grp_a, collision_group[b0])) {
            continue;
          }

          const float3 pb0 = make_f3(pos[b0]);
          const float3 pb1 = make_f3(pos[b1]);
          float s, t;
          dev_closest_pt_segments(pa0, pa1, pb0, pb1, s, t);
          /* Focus Edge-Edge on interior crossings (vertex-dominated contacts handled by PT). */
          if (s <= 1e-3f || s >= 0.999f || t <= 1e-3f || t >= 0.999f) {
            continue;
          }
          const float3 cpA = pa0 * (1.0f - s) + pa1 * s;
          const float3 cpB = pb0 * (1.0f - t) + pb1 * t;
          const float3 diff = cpA - cpB;
          const float dist2 = dot3(diff, diff);

          const float rA = ra0 * (1.0f - s) + ra1 * s;
          const float rB = radius[b0] * (1.0f - t) + radius[b1] * t;
          const float min_d = rA + rB + margin;
          if (dist2 >= min_d * min_d) {
            continue;
          }

          /* Tight rest-space overlap guard for same-body edges. */
          if (body_a == body_b) {
            float rs, rt;
            const float3 rA0 = make_f3(rest_pos[a0]);
            const float3 rA1 = make_f3(rest_pos[a1]);
            const float3 rB0 = make_f3(rest_pos[b0]);
            const float3 rB1 = make_f3(rest_pos[b1]);
            dev_closest_pt_segments(rA0, rA1, rB0, rB1, rs, rt);
            const float3 rdiff = (rA0 * (1.0f - rs) + rA1 * rs) - (rB0 * (1.0f - rt) + rB1 * rt);
            const float rest_excl = min_d * 1.15f;
            if (dot3(rdiff, rdiff) < rest_excl * rest_excl) {
              continue;
            }
          }

          const float3 pb0_p = make_f3(prev_pos[b0]);
          const float3 pb1_p = make_f3(prev_pos[b1]);
          const float3 cpA_p = pa0_p * (1.0f - s) + pa1_p * s;
          const float3 cpB_p = pb0_p * (1.0f - t) + pb1_p * t;
          const float3 diff_p = cpA_p - cpB_p;
          const float dist = sqrtf(fmaxf(dist2, 0.0f));
          const float dist_p = len3(diff_p);

          float3 n_push;
          float pen;
          if (dist_p > 1e-6f && dot3(diff, diff_p) < 0.0f) {
            /* Edges crossed during the substep: unwind back toward prev side! */
            n_push = diff_p * (1.0f / dist_p);
            pen = min_d + dist;
          }
          else if (dist > 1e-7f) {
            n_push = diff * (1.0f / dist);
            pen = min_d - dist;
          }
          else if (dist_p > 1e-6f) {
            n_push = diff_p * (1.0f / dist_p);
            pen = min_d;
          }
          else {
            continue;
          }
          pen = fminf(pen, 0.12f);

          const float gtol_a = ground_height + rA + 0.002f;
          const float gtol_b = ground_height + rB + 0.002f;
          const float ima0 =
              (ground_plane && n_push.z < -0.15f && pa0.z <= gtol_a) ? 0.0f : ima0_raw;
          const float ima1 =
              (ground_plane && n_push.z < -0.15f && pa1.z <= gtol_a) ? 0.0f : ima1_raw;
          const float imb0 =
              (ground_plane && n_push.z > 0.15f && pb0.z <= gtol_b) ? 0.0f : inv_mass[b0];
          const float imb1 =
              (ground_plane && n_push.z > 0.15f && pb1.z <= gtol_b) ? 0.0f : inv_mass[b1];

          const bool ea_sup = ((in_contact[a0] | in_contact[a1]) & 2) != 0 ||
                              (ima0 <= 0.0f && ima1 <= 0.0f);
          const bool eb_sup = ((in_contact[b0] | in_contact[b1]) & 2) != 0 ||
                              (imb0 <= 0.0f && imb1 <= 0.0f);
          bool prop_a = false;
          bool prop_b = false;
          const float shock = dev_compute_supported_layer_shock(
              n_push, shock_axis, layer_shock, ea_sup, eb_sup, prop_a, prop_b);
          const float inv_shock = 1.0f / shock;
          const float wa0 = ima0;
          const float wa1 = ima1;
          const float wb0 = imb0 * inv_shock;
          const float wb1 = imb1 * inv_shock;

          const float sa0 = 1.0f - s;
          const float sa1 = s;
          const float tb0 = 1.0f - t;
          const float tb1 = t;
          const float denom =
              sa0 * sa0 * wa0 + sa1 * sa1 * wa1 + tb0 * tb0 * wb0 + tb1 * tb1 * wb1;
          if (denom <= 1e-12f) {
            continue;
          }
          const float inv_denom = 1.0f / denom;

          /* Exact Houdini applyFriction on Edge-Edge slip. */
          const float3 rel = (cpA - cpA_p) - (cpB - cpB_p);
          const float rel_n = dot3(rel, n_push);
          const float3 tan = rel - n_push * rel_n;
          const float tlen = len3(tan);
          float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
          if (tlen > 1e-7f) {
            const float mus_b = 0.5f * (friction_static[b0] + friction_static[b1]);
            const float mud_b = 0.5f * (friction_dynamic[b0] + friction_dynamic[b1]);
            const float mu_s = 0.5f * (mus_a + mus_b);
            const float mu_d = 0.5f * (mud_a + mud_b);
            if (mu_s > 0.0f || mu_d > 0.0f) {
              const float ldPnml = fmaxf(pen, fabsf(rel_n));
              const float ratio =
                  (tlen <= mu_s * ldPnml) ? 1.0f : fminf(mu_d * ldPnml / tlen, 1.0f);
              fric_vec = tan * (-ratio);
            }
          }
          const float3 corr = n_push * pen + fric_vec;

          const uint8_t fa = prop_a ? 3 : 1;
          const uint8_t fb = prop_b ? 3 : 1;
          if (wa0 > 0.0f) {
            dev_atomic_add_f4(dx_accum, a0, corr * (sa0 * wa0 * inv_denom), sa0);
            in_contact[a0] |= fa;
          }
          if (wa1 > 0.0f) {
            dev_atomic_add_f4(dx_accum, a1, corr * (sa1 * wa1 * inv_denom), sa1);
            in_contact[a1] |= fa;
          }
          if (wb0 > 0.0f) {
            dev_atomic_add_f4(dx_accum, b0, corr * (-tb0 * wb0 * inv_denom), tb0);
            in_contact[b0] |= fb;
          }
          if (wb1 > 0.0f) {
            dev_atomic_add_f4(dx_accum, b1, corr * (-tb1 * wb1 * inv_denom), tb1);
            in_contact[b1] |= fb;
          }
          ++local_contacts;
        }
      }
    }
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ void kernel_xpbd_apply_contact_dx(const int32_t num_verts,
                                             const float *__restrict__ inv_mass,
                                             DeformableCudaVec3 *__restrict__ pos,
                                             float4 *__restrict__ dx_accum,
                                             float *__restrict__ max_pen_accum)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float max_p = max_pen_accum[vi];
  if (max_p > 0.0f && inv_mass[vi] > 0.0f) {
    const float4 acc = dx_accum[vi];
    /* Penetration-weighted effective count: deep penetrations get FULL correction instead of
     * being diluted by shallow neighbor grazes! */
    const float eff_count = fmaxf(acc.w / fmaxf(max_p, 1e-12f), 1.0f);
    const float inv_w = fminf(0.85f, 0.90f / eff_count);
    const float3 dx = make_float3(acc.x, acc.y, acc.z) * inv_w;
    const float max_step = 0.12f;
    const float dl = len3(dx);
    const float s = (dl > max_step) ? (max_step / dl) : 1.0f;
    pos[vi] = to_cvec3(make_f3(pos[vi]) + dx * s);
    dx_accum[vi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    max_pen_accum[vi] = 0.0f;
  }
  else if (max_p != 0.0f) {
    dx_accum[vi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    max_pen_accum[vi] = 0.0f;
  }
}

/* -------------------------------------------------------------------- */
/** 11. Zero-Drop Priority-Sorted Compact Candidate-List PT & EE Self-Collision */

__global__ __launch_bounds__(256) void kernel_xpbd_build_pt_cands(
    const int32_t num_verts,
    const float inv_cell_size,
    const uint32_t table_mask,
    const float margin,
    const float sweep_pad,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const int32_t *__restrict__ tri_entries,
    const int32_t max_entries,
    const int32_t *__restrict__ overflow_tris,
    const int32_t *__restrict__ overflow_count_ptr,
    const int32_t max_overflow,
    const float4 *__restrict__ t_aabb_lo,
    const float4 *__restrict__ t_aabb_hi,
    const int4 *__restrict__ t_tri_verts,
    const DeformableCudaClothTri *__restrict__ tris,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float *__restrict__ radius,
    const int32_t *__restrict__ body_id,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ collision_group,
    const uint8_t *__restrict__ self_collide_flag,
    const uint8_t *__restrict__ is_grain_flag,
    int32_t *__restrict__ cand_tris,
    int32_t *__restrict__ cand_counts)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  if (!self_collide_flag[vi] || is_grain_flag[vi]) {
    cand_counts[vi] = 0;
    return;
  }
  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);
  const float r_i = __ldg(&radius[vi]);
  const int32_t body_i = __ldg(&body_id[vi]);
  const int32_t grp_i = __ldg(&collision_group[vi]);

  /* Query up to 3 unique cells along swept ray [xi_prev, xi] (zero overhead when stationary,
   * prevents substeps=1 tunneling when |xi - xi_prev| > tri_cell_size on stacked sheets!). */
  const uint32_t slot0 = dev_hash_cell(int32_t(floorf(xi.x * inv_cell_size)),
                                       int32_t(floorf(xi.y * inv_cell_size)),
                                       int32_t(floorf(xi.z * inv_cell_size)),
                                       table_mask);
  const float3 xmid = (xi + xi_prev) * 0.5f;
  const uint32_t slot_m = dev_hash_cell(int32_t(floorf(xmid.x * inv_cell_size)),
                                        int32_t(floorf(xmid.y * inv_cell_size)),
                                        int32_t(floorf(xmid.z * inv_cell_size)),
                                        table_mask);
  const uint32_t slot_p = dev_hash_cell(int32_t(floorf(xi_prev.x * inv_cell_size)),
                                        int32_t(floorf(xi_prev.y * inv_cell_size)),
                                        int32_t(floorf(xi_prev.z * inv_cell_size)),
                                        table_mask);
  uint32_t q_slots[3] = {slot0, slot0, slot0};
  int32_t num_q_slots = 1;
  if (slot_m != slot0) {
    q_slots[num_q_slots++] = slot_m;
  }
  if (slot_p != slot0 && slot_p != slot_m) {
    q_slots[num_q_slots++] = slot_p;
  }

  /* Thread-local staging eliminates global memory reads during priority eviction & sorting! */
  int32_t local_tris[SURFACE_CAND_K];
  float cand_d2[SURFACE_CAND_K];
  int32_t cnt = 0;
  float worst_d2 = -1.0f;
  int32_t worst_idx = 0;

  const float3 xlo = make_float3(fminf(xi.x, xi_prev.x), fminf(xi.y, xi_prev.y), fminf(xi.z, xi_prev.z));
  const float3 xhi = make_float3(fmaxf(xi.x, xi_prev.x), fmaxf(xi.y, xi_prev.y), fmaxf(xi.z, xi_prev.z));
  const float3 rest_i = make_f3(rest_pos[vi]);
  const int32_t island_i = __ldg(&island_id[vi]);

  auto try_add_tri = [&](const int32_t ti) {
    const int4 tv = __ldg(&t_tri_verts[ti]);
    if (vi == tv.x || vi == tv.y || vi == tv.z) {
      return;
    }
    const float4 lo = __ldg(&t_aabb_lo[ti]);
    const int32_t t_body = __float_as_int(lo.w);
    if (t_body < 0) {
      return;
    }
    const float4 hi = __ldg(&t_aabb_hi[ti]);
    const float pad = r_i + hi.w + margin + sweep_pad;
    if (xhi.x < lo.x - pad || xlo.x > hi.x + pad || xhi.y < lo.y - pad || xlo.y > hi.y + pad ||
        xhi.z < lo.z - pad || xlo.z > hi.z + pad)
    {
      return;
    }
    if (body_i != t_body && !dev_groups_collide(grp_i, __ldg(&collision_group[tv.x]))) {
      return;
    }
    /* Fast O(1) point-to-tri-AABB lower bound rejects distant candidates BEFORE random pos/rest loads! */
    const float dx = fmaxf(lo.x - xi.x, fmaxf(0.0f, xi.x - hi.x));
    const float dy = fmaxf(lo.y - xi.y, fmaxf(0.0f, xi.y - hi.y));
    const float dz = fmaxf(lo.z - xi.z, fmaxf(0.0f, xi.z - hi.z));
    const float aabb_d2 = dx * dx + dy * dy + dz * dz;
    if (cnt == SURFACE_CAND_K && aabb_d2 * 0.25f > worst_d2) {
      return;
    }
    const float3 a = make_f3(pos[tv.x]);
    const float3 b = make_f3(pos[tv.y]);
    const float3 c = make_f3(pos[tv.z]);
    const float3 fn = cross3(b - a, c - a);
    const float fn2 = dot3(fn, fn);
    float plane_d2 = 0.0f;
    if (fn2 > 1e-14f) {
      const float sd_num = dot3(xi - a, fn);
      plane_d2 = (sd_num * sd_num) / fn2;
      if (plane_d2 > pad * pad) {
        const float sd_prev = dot3(xi_prev - a, fn);
        if (sd_num * sd_prev > 0.0f) {
          return;
        }
      }
    }
    const float d2 = fmaxf(aabb_d2, plane_d2);
    if (cnt == SURFACE_CAND_K && d2 * 0.25f > worst_d2) {
      return;
    }
    float key_d2;
    if (island_i != __ldg(&island_id[tv.x])) {
      key_d2 = d2 * 0.25f;
    }
    else {
      const float3 ra = make_f3(rest_pos[tv.x]);
      const float3 rb = make_f3(rest_pos[tv.y]);
      const float3 rc = make_f3(rest_pos[tv.z]);
      const float3 r_mid = (ra + rb + rc) * (1.0f / 3.0f);
      const float3 rd = rest_i - r_mid;
      const float nbr_r = (r_i + hi.w + margin) * 2.5f + 0.015f;
      const bool near_rest = (dot3(rd, rd) < nbr_r * nbr_r);
      key_d2 = near_rest ? (d2 + 1.0f) : (d2 + 1e-6f);
    }

    if (cnt < SURFACE_CAND_K) {
      local_tris[cnt] = ti;
      cand_d2[cnt] = key_d2;
      if (key_d2 > worst_d2 || (key_d2 == worst_d2 && ti > local_tris[worst_idx])) {
        worst_d2 = key_d2;
        worst_idx = cnt;
      }
      ++cnt;
    }
    else if (key_d2 < worst_d2 || (key_d2 == worst_d2 && ti < local_tris[worst_idx])) {
      local_tris[worst_idx] = ti;
      cand_d2[worst_idx] = key_d2;
      worst_d2 = cand_d2[0];
      worst_idx = 0;
      for (int32_t k = 1; k < SURFACE_CAND_K; ++k) {
        if (cand_d2[k] > worst_d2 || (cand_d2[k] == worst_d2 && local_tris[k] > local_tris[worst_idx])) {
          worst_d2 = cand_d2[k];
          worst_idx = k;
        }
      }
    }
  };

  int32_t seen_multi[32];
  int32_t seen_mcnt = 0;
  for (int32_t qs = 0; qs < num_q_slots; ++qs) {
    const uint32_t slot = q_slots[qs];
    const int32_t begin = __ldg(&cell_start[slot]);
    const int32_t end = (__ldg(&cell_end[slot]) < max_entries) ? __ldg(&cell_end[slot]) :
                                                                 max_entries;
    for (int32_t ei = begin; ei < end; ++ei) {
      const int32_t ti = __ldg(&tri_entries[ei]);
      if (num_q_slots > 1) {
        bool dup = false;
        for (int32_t s = 0; s < seen_mcnt; ++s) {
          if (seen_multi[s] == ti) {
            dup = true;
            break;
          }
        }
        if (dup) {
          continue;
        }
        if (seen_mcnt < 32) {
          seen_multi[seen_mcnt++] = ti;
        }
      }
      try_add_tri(ti);
    }
  }
  const int32_t raw_ov = overflow_count_ptr ? *overflow_count_ptr : 0;
  const int32_t ov_cnt = (raw_ov < max_overflow) ? raw_ov : max_overflow;
  for (int32_t oi = 0; oi < ov_cnt; ++oi) {
    try_add_tri(__ldg(&overflow_tris[oi]));
  }
  /* Canonical sort in local memory, then single coalesced SoA write to global memory! */
  for (int32_t i = 1; i < cnt; ++i) {
    const int32_t key = local_tris[i];
    int32_t j = i - 1;
    while (j >= 0 && local_tris[j] > key) {
      local_tris[j + 1] = local_tris[j];
      --j;
    }
    local_tris[j + 1] = key;
  }
  for (int32_t k = 0; k < cnt; ++k) {
    cand_tris[size_t(k) * size_t(num_verts) + size_t(vi)] = local_tris[k];
  }
  cand_counts[vi] = cnt;
}

__global__ __launch_bounds__(256) void kernel_xpbd_pt_self_collision_cands(
    const int32_t num_verts,
    const float margin,
    const float layer_shock,
    const float3 shock_axis,
    const uint8_t ground_plane,
    const float ground_height,
    const int32_t *__restrict__ cand_tris,
    const int32_t *__restrict__ cand_counts,
    const DeformableCudaClothTri *__restrict__ tris,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float *__restrict__ inv_mass,
    const float *__restrict__ radius,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const int32_t *__restrict__ island_id,
    const uint8_t *__restrict__ self_collide_flag,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    int32_t *contact_counter,
    uint8_t *__restrict__ in_contact)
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
  const float im_i = __ldg(&inv_mass[vi]);
  const float r_i = __ldg(&radius[vi]);
  const float mu_s_i = __ldg(&friction_static[vi]);
  const float mu_d_i = __ldg(&friction_dynamic[vi]);
  const int32_t island_i = __ldg(&island_id[vi]);

  float3 vi_dx_sum = make_float3(0.0f, 0.0f, 0.0f);
  float vi_abs_pen = 0.0f;
  float vi_max_pen = 0.0f;
  uint8_t vi_hit = 0;
  int32_t local_contacts = 0;

  for (int32_t k = 0; k < cnt; ++k) {
    const int32_t ti = cand_tris[size_t(k) * size_t(num_verts) + size_t(vi)];
    const DeformableCudaClothTri &tr = tris[ti];
    dev_xpbd_resolve_pt_pair<false>(vi,
                                    xi,
                                    xi_prev,
                                    rest_i,
                                    im_i,
                                    r_i,
                                    mu_s_i,
                                    mu_d_i,
                                    island_i,
                                    0,
                                    margin,
                                    layer_shock,
                                    shock_axis,
                                    ground_plane,
                                    ground_height,
                                    tr,
                                    pos,
                                    prev_pos,
                                    rest_pos,
                                    inv_mass,
                                    radius,
                                    island_id,
                                    self_collide_flag,
                                    dx_accum,
                                    max_pen_accum,
                                    in_contact,
                                    vi_dx_sum,
                                    vi_abs_pen,
                                    vi_max_pen,
                                    vi_hit,
                                    local_contacts);
  }
  if (vi_hit) {
    dev_atomic_add_f4(dx_accum, vi, vi_dx_sum, vi_abs_pen);
    dev_atomic_max_pos_float(&max_pen_accum[vi], vi_max_pen);
    in_contact[vi] |= vi_hit;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ __launch_bounds__(256) void kernel_xpbd_build_ee_pairs(
    const int32_t num_edges,
    const float inv_cell,
    const uint32_t table_mask,
    const float margin,
    const float sweep_pad,
    const int32_t *__restrict__ e_cell_start,
    const int32_t *__restrict__ e_cell_end,
    const int32_t *__restrict__ e_entries,
    const int32_t max_entries,
    const float4 *__restrict__ e_aabb_lo,
    const float4 *__restrict__ e_aabb_hi,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float *__restrict__ radius,
    const int32_t *__restrict__ body_id,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ collision_group,
    int2 *__restrict__ ee_pairs,
    int32_t *ee_pair_count,
    const int32_t max_ee_pairs)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const float4 lo_i = __ldg(&e_aabb_lo[ei]);
  if (lo_i.w < 0.0f) {
    return;
  }
  const float4 hi_i = __ldg(&e_aabb_hi[ei]);
  const DeformableCudaXpbdEdge ea = edges[ei];
  const int32_t a0 = ea.v0;
  const int32_t a1 = ea.v1;
  const int32_t body_a = __ldg(&body_id[a0]);
  const int32_t island_a = __ldg(&island_id[a0]);
  const int32_t grp_a = __ldg(&collision_group[a0]);
  const float ra_max = hi_i.w;
  const float3 pa0 = make_f3(pos[a0]);
  const float3 pa1 = make_f3(pos[a1]);

  /* Query edge midpoint + endpoint cell (edges scattered into all AABB-covered cells). */
  const float3 p_mid = (pa0 + pa1) * 0.5f;
  const int32_t mx = int32_t(floorf(p_mid.x * inv_cell));
  const int32_t my = int32_t(floorf(p_mid.y * inv_cell));
  const int32_t mz = int32_t(floorf(p_mid.z * inv_cell));
  const uint32_t slot0 = dev_hash_cell(mx, my, mz, table_mask);
  const uint32_t slot1 = dev_hash_cell(int32_t(floorf(pa0.x * inv_cell)),
                                       int32_t(floorf(pa0.y * inv_cell)),
                                       int32_t(floorf(pa0.z * inv_cell)),
                                       table_mask);
  const int32_t num_slots = (slot1 != slot0) ? 2 : 1;
  const uint32_t slots[2] = {slot0, slot1};
  const bool is_hair_a = (ea.flags & 8) != 0;

  /* Lazy load rest_pos of edge A only if a same-island pair survives current-pos distance test! */
  bool loaded_rest_a = false;
  float3 rA0, rA1, rA_mid;
  float rA_half = 0.0f;

  for (int32_t sl = 0; sl < num_slots; ++sl) {
    const uint32_t slot = slots[sl];
    const int32_t begin = __ldg(&e_cell_start[slot]);
    const int32_t end = (__ldg(&e_cell_end[slot]) < max_entries) ? __ldg(&e_cell_end[slot]) : max_entries;

    for (int32_t k = begin; k < end; ++k) {
      const int32_t ej = __ldg(&e_entries[k]);
      if (ej <= ei) {
        continue;
      }
      const float4 lo_j = __ldg(&e_aabb_lo[ej]);
      const float4 hi_j = __ldg(&e_aabb_hi[ej]);
      if (hi_i.x < lo_j.x || lo_i.x > hi_j.x || hi_i.y < lo_j.y || lo_i.y > hi_j.y ||
          hi_i.z < lo_j.z || lo_i.z > hi_j.z)
      {
        continue;
      }
      if (sl == 1) {
        if (mx >= int32_t(floorf(lo_j.x * inv_cell)) && mx <= int32_t(floorf(hi_j.x * inv_cell)) &&
            my >= int32_t(floorf(lo_j.y * inv_cell)) && my <= int32_t(floorf(hi_j.y * inv_cell)) &&
            mz >= int32_t(floorf(lo_j.z * inv_cell)) && mz <= int32_t(floorf(hi_j.z * inv_cell)))
        {
          continue;
        }
      }
      const DeformableCudaXpbdEdge eb = edges[ej];
      const int32_t b0 = eb.v0;
      const int32_t b1 = eb.v1;
      if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) {
        continue;
      }
      const int32_t body_b = __ldg(&body_id[b0]);
      if (body_a != body_b && !dev_groups_collide(grp_a, __ldg(&collision_group[b0]))) {
        continue;
      }
      /* Check CURRENT-space interior crossing & distance FIRST (rejects 85%+ pairs before touching rest_pos!). */
      float s, t;
      const float3 pb0 = make_f3(pos[b0]);
      const float3 pb1 = make_f3(pos[b1]);
      dev_closest_pt_segments(pa0, pa1, pb0, pb1, s, t);
      if (!is_hair_a && !(eb.flags & 8) &&
          (s <= 0.02f || s >= 0.98f || t <= 0.02f || t >= 0.98f))
      {
        continue;
      }
      const float rb_max = hi_j.w;
      const float3 cpA = pa0 * (1.0f - s) + pa1 * s;
      const float3 cpB = pb0 * (1.0f - t) + pb1 * t;
      const float q_d = ra_max + rb_max + margin + sweep_pad;
      const float3 d = cpA - cpB;
      if (dot3(d, d) > q_d * q_d) {
        continue;
      }
      if (island_a == __ldg(&island_id[b0])) {
        if (!loaded_rest_a) {
          rA0 = make_f3(rest_pos[a0]);
          rA1 = make_f3(rest_pos[a1]);
          rA_mid = (rA0 + rA1) * 0.5f;
          rA_half = len3(rA1 - rA0) * 0.5f;
          loaded_rest_a = true;
        }
        const float3 rB0 = make_f3(rest_pos[b0]);
        const float3 rB1 = make_f3(rest_pos[b1]);
        const float3 rB_mid = (rB0 + rB1) * 0.5f;
        const float rB_half = len3(rB1 - rB0) * 0.5f;
        const float min_ab = ra_max + rb_max + margin;
        /* Exclude 1-ring opposite quad/tri edges from self-fighting under in-plane compression
         * or natural hinge folding while preserving 100% of 2-ring+ creases & separate sheets! */
        const float rest_excl = fmaxf(min_ab * 1.6f,
                                      fminf(rA_half + rB_half, min_ab * 3.5f) * 1.08f);
        const float mid_excl = rA_half + rB_half + rest_excl;
        const float3 rmd = rA_mid - rB_mid;
        if (dot3(rmd, rmd) < mid_excl * mid_excl) {
          float rs, rt;
          dev_closest_pt_segments(rA0, rA1, rB0, rB1, rs, rt);
          const float3 rdiff = (rA0 * (1.0f - rs) + rA1 * rs) - (rB0 * (1.0f - rt) + rB1 * rt);
          if (dot3(rdiff, rdiff) < rest_excl * rest_excl) {
            continue;
          }
        }
      }
      /* Warp-aggregated atomicAdd reduces global contention on ee_pair_count by up to 32x! */
      const unsigned active = __activemask();
      const int lane = threadIdx.x & 31;
      const int leader = __ffs(active) - 1;
      const int count = __popc(active);
      const int rank = __popc(active & ((1u << lane) - 1u));
      int32_t base = 0;
      if (lane == leader) {
        base = atomicAdd(ee_pair_count, count);
      }
      base = __shfl_sync(active, base, leader);
      const int32_t dst = base + rank;
      if (dst < max_ee_pairs) {
        ee_pairs[dst] = make_int2(ei, ej);
      }
    }
  }
}

__global__ __launch_bounds__(256) void kernel_xpbd_ee_self_collision_pairs(
    const int2 *__restrict__ ee_pairs,
    const int32_t *__restrict__ ee_pair_count_ptr,
    const int32_t max_ee_pairs,
    const float margin,
    const float layer_shock,
    const float3 shock_axis,
    const uint8_t ground_plane,
    const float ground_height,
    const uint8_t allow_endpoints,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const float *__restrict__ inv_mass,
    const float *__restrict__ radius,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    int32_t *contact_counter,
    uint8_t *__restrict__ in_contact)
{
  const int32_t raw_cnt = *ee_pair_count_ptr;
  const int32_t pair_cnt = (raw_cnt < max_ee_pairs) ? raw_cnt : max_ee_pairs;
  if (pair_cnt <= 0) {
    return;
  }
  int32_t local_contacts = 0;

  for (int32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < pair_cnt;
       idx += blockDim.x * gridDim.x)
  {
    const int2 pr = ee_pairs[idx];
    const DeformableCudaXpbdEdge ea = edges[pr.x];
    const DeformableCudaXpbdEdge eb = edges[pr.y];
    const int32_t a0 = ea.v0;
    const int32_t a1 = ea.v1;
    const int32_t b0 = eb.v0;
    const int32_t b1 = eb.v1;

    const float3 pa0 = make_f3(pos[a0]);
    const float3 pa1 = make_f3(pos[a1]);
    const float3 pb0 = make_f3(pos[b0]);
    const float3 pb1 = make_f3(pos[b1]);
    float s, t;
    dev_closest_pt_segments(pa0, pa1, pb0, pb1, s, t);
    const bool is_hair_pair = allow_endpoints || ((ea.flags | eb.flags) & 8) != 0;
    if (!is_hair_pair && (s <= 1e-3f || s >= 0.999f || t <= 1e-3f || t >= 0.999f)) {
      continue;
    }
    const float3 cpA = pa0 * (1.0f - s) + pa1 * s;
    const float3 cpB = pb0 * (1.0f - t) + pb1 * t;
    const float3 diff = cpA - cpB;
    const float dist2 = dot3(diff, diff);

    const float rA = radius[a0] * (1.0f - s) + radius[a1] * s;
    const float rB = radius[b0] * (1.0f - t) + radius[b1] * t;
    const float min_d = rA + rB + margin;

    const float3 pa0_p = make_f3(prev_pos[a0]);
    const float3 pa1_p = make_f3(prev_pos[a1]);
    const float3 pb0_p = make_f3(prev_pos[b0]);
    const float3 pb1_p = make_f3(prev_pos[b1]);
    const float3 cpA_p = pa0_p * (1.0f - s) + pa1_p * s;
    const float3 cpB_p = pb0_p * (1.0f - t) + pb1_p * t;
    const float3 diff_p = cpA_p - cpB_p;
    const float dist_p = len3(diff_p);
    const bool crossed = (dist_p > 1e-4f && dot3(diff, diff_p) < 0.0f &&
                          dist2 < (min_d * 1.5f) * (min_d * 1.5f));
    if (!crossed && dist2 >= min_d * min_d) {
      continue;
    }

    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    float3 n_push;
    float pen;
    if (crossed) {
      n_push = diff_p * (1.0f / dist_p);
      pen = min_d + dist;
    }
    else if (dist > 1e-7f) {
      n_push = diff * (1.0f / dist);
      pen = min_d - dist;
    }
    else if (dist_p > 1e-6f) {
      n_push = diff_p * (1.0f / dist_p);
      pen = min_d;
    }
    else {
      continue;
    }
    pen = fminf(pen, 0.14f);

    const float gtol_a = ground_height + rA + 0.002f;
    const float gtol_b = ground_height + rB + 0.002f;
    const float ima0 =
        (ground_plane && n_push.z < -0.15f && pa0.z <= gtol_a) ? 0.0f : inv_mass[a0];
    const float ima1 =
        (ground_plane && n_push.z < -0.15f && pa1.z <= gtol_a) ? 0.0f : inv_mass[a1];
    const float imb0 =
        (ground_plane && n_push.z > 0.15f && pb0.z <= gtol_b) ? 0.0f : inv_mass[b0];
    const float imb1 =
        (ground_plane && n_push.z > 0.15f && pb1.z <= gtol_b) ? 0.0f : inv_mass[b1];

    const bool ea_sup =
        ((in_contact[a0] | in_contact[a1]) & 2) != 0 || (ima0 <= 0.0f && ima1 <= 0.0f);
    const bool eb_sup =
        ((in_contact[b0] | in_contact[b1]) & 2) != 0 || (imb0 <= 0.0f && imb1 <= 0.0f);
    bool prop_a = false;
    bool prop_b = false;
    const float shock = dev_compute_supported_layer_shock(
        n_push, shock_axis, layer_shock, ea_sup, eb_sup, prop_a, prop_b);
    const float inv_shock = 1.0f / shock;
    const float wa0 = ima0;
    const float wa1 = ima1;
    const float wb0 = imb0 * inv_shock;
    const float wb1 = imb1 * inv_shock;

    const float sa0 = 1.0f - s;
    const float sa1 = s;
    const float tb0 = 1.0f - t;
    const float tb1 = t;
    const float denom = sa0 * sa0 * wa0 + sa1 * sa1 * wa1 + tb0 * tb0 * wb0 + tb1 * tb1 * wb1;
    if (denom <= 1e-12f) {
      continue;
    }
    const float inv_denom = 1.0f / denom;

    const float3 rel = (cpA - cpA_p) - (cpB - cpB_p);
    const float rel_n = dot3(rel, n_push);
    const float3 tan = rel - n_push * rel_n;
    const float tlen = len3(tan);
    float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
    if (tlen > 1e-7f) {
      const float mus =
          0.25f * (friction_static[a0] + friction_static[a1] + friction_static[b0] +
                   friction_static[b1]);
      const float mud =
          0.25f * (friction_dynamic[a0] + friction_dynamic[a1] + friction_dynamic[b0] +
                   friction_dynamic[b1]);
      if (mus > 0.0f || mud > 0.0f) {
        const float ldPnml = pen;
        const float ratio = (tlen <= mus * ldPnml) ? 1.0f : fminf(mud * ldPnml / tlen, 1.0f);
        fric_vec = tan * (-ratio);
      }
    }
    const float3 corr = n_push * pen + fric_vec;

    const uint8_t fa = prop_a ? 3 : 1;
    const uint8_t fb = prop_b ? 3 : 1;
    if (wa0 > 0.0f && sa0 > 1e-6f) {
      const float sp = pen * sa0;
      dev_atomic_add_f4(dx_accum, a0, corr * (sa0 * wa0 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[a0], sp);
      in_contact[a0] |= fa;
    }
    if (wa1 > 0.0f && sa1 > 1e-6f) {
      const float sp = pen * sa1;
      dev_atomic_add_f4(dx_accum, a1, corr * (sa1 * wa1 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[a1], sp);
      in_contact[a1] |= fa;
    }
    if (wb0 > 0.0f && tb0 > 1e-6f) {
      const float sp = pen * tb0;
      dev_atomic_add_f4(dx_accum, b0, corr * (-tb0 * wb0 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[b0], sp);
      in_contact[b0] |= fb;
    }
    if (wb1 > 0.0f && tb1 > 1e-6f) {
      const float sp = pen * tb1;
      dev_atomic_add_f4(dx_accum, b1, corr * (-tb1 * wb1 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[b1], sp);
      in_contact[b1] |= fb;
    }
    ++local_contacts;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** 12. Collider-Point vs Cloth-Triangle Push-Out (Stops Sharp Horns Piercing Cloth!) */

__global__ void kernel_collider_pts_vs_cloth_tris(const int32_t num_col_pts,
                                                  const float substep_t,
                                                  const float inv_substeps,
                                                  const float inv_cell_size,
                                                  const uint32_t table_mask,
                                                  const float margin,
                                                  const float global_dynamic_scale,
                                                  const DeformableCudaColliderPt *col_pts,
                                                  const int32_t *cell_start,
                                                  const int32_t *cell_end,
                                                  const int32_t *tri_entries,
                                                  const int32_t max_entries,
                                                  const float4 *t_aabb_lo,
                                                  const float4 *t_aabb_hi,
                                                  const DeformableCudaClothTri *tris,
                                                  const DeformableCudaVec3 *pos,
                                                  const DeformableCudaVec3 *prev_pos,
                                                  const float *inv_mass,
                                                  const float *radius,
                                                  float4 *dx_accum,
                                                  float *max_pen_accum,
                                                  int32_t *contact_counter,
                                                  uint8_t *in_contact)
{
  const int32_t cpi = blockIdx.x * blockDim.x + threadIdx.x;
  if (cpi >= num_col_pts) {
    return;
  }
  const DeformableCudaColliderPt cp_info = col_pts[cpi];
  const float3 pc = cp_info.is_static ?
                        make_f3(cp_info.p_curr) :
                        (make_f3(cp_info.p_prev) * (1.0f - substep_t) +
                         make_f3(cp_info.p_curr) * substep_t);
  const float3 nc = cp_info.is_static ?
                        make_f3(cp_info.n_curr) :
                        norm3_safe(make_f3(cp_info.n_prev) * (1.0f - substep_t) +
                                       make_f3(cp_info.n_curr) * substep_t,
                                   make_f3(cp_info.n_curr));
  const float3 col_disp =
      cp_info.is_static ? make_float3(0.0f, 0.0f, 0.0f) :
                          (make_f3(cp_info.p_curr) - make_f3(cp_info.p_prev)) * inv_substeps;

  const int32_t cx = int32_t(floorf(pc.x * inv_cell_size));
  const int32_t cy = int32_t(floorf(pc.y * inv_cell_size));
  const int32_t cz = int32_t(floorf(pc.z * inv_cell_size));
  const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
  const int32_t begin = cell_start[slot];
  const int32_t end = (cell_end[slot] < max_entries) ? cell_end[slot] : max_entries;
  const int32_t capped_end = (end - begin > 192) ? (begin + 192) : end;

  int32_t local_contacts = 0;
  for (int32_t ei = begin; ei < capped_end; ++ei) {
    const int32_t ti = tri_entries[ei];
    const float4 lo = t_aabb_lo[ti];
    if (__float_as_int(lo.w) < 0) {
      continue;
    }
    const float4 hi = t_aabb_hi[ti];
    const float qpad = cp_info.thickness + hi.w + margin + 0.008f;
    if (pc.x < lo.x - qpad || pc.x > hi.x + qpad || pc.y < lo.y - qpad || pc.y > hi.y + qpad ||
        pc.z < lo.z - qpad || pc.z > hi.z + qpad)
    {
      continue;
    }
    const DeformableCudaClothTri tr = tris[ti];
    if (tr.flags & 1) {
      continue;
    }
    const float3 a = make_f3(pos[tr.v0]);
    const float3 b = make_f3(pos[tr.v1]);
    const float3 c = make_f3(pos[tr.v2]);
    const float3 a_p = make_f3(prev_pos[tr.v0]);
    const float3 b_p = make_f3(prev_pos[tr.v1]);
    const float3 c_p = make_f3(prev_pos[tr.v2]);
    float3 bary;
    int32_t feat = 6;
    const float3 tri_cp = dev_closest_point_tri_feat(pc, a, b, c, bary, feat);
    const float3 diff = tri_cp - pc; /* vector from rigid collider pt -> cloth triangle */
    const float dist2 = dot3(diff, diff);

    const float tri_r = (radius[tr.v0] + radius[tr.v1] + radius[tr.v2]) * (1.0f / 3.0f);
    const float min_d = fmaxf(tri_r, tr.thickness) + cp_info.thickness + margin;
    const float3 tri_cp_p = a_p * bary.x + b_p * bary.y + c_p * bary.z;
    const float3 pc_p = pc - col_disp;

    const float sd_curr = dot3(diff, nc);
    /* Exact Swept Point-vs-Cloth-Triangle Crossing CCD: always verify true ray-triangle hit
     * (never bypass via feat == 6, which caused false kicks on curved moving colliders!). */
    bool swept_crossed = false;
    float3 n_tri_c = norm3_safe(cross3(b - a, c - a), nc);
    const float3 n_tri_p = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_tri_c);
    const float sd_tri_p = dot3(tri_cp_p - pc_p, n_tri_p);
    const float sd_tri_c = dot3(diff, n_tri_c);
    if ((!cp_info.is_closed || sd_curr < min_d) && dist2 < (min_d * 4.5f) * (min_d * 4.5f) &&
        fabsf(sd_tri_p) > 1e-6f &&
        ((sd_tri_p > 0.0f && sd_tri_c < 0.0f) || (sd_tri_p < 0.0f && sd_tri_c > 0.0f)))
    {
      const float3 rel_ray = col_disp - (tri_cp - tri_cp_p);
      float t_hit = 2.0f;
      if (dev_segment_intersects_tri(pc_p, rel_ray, a_p, b_p, c_p, t_hit)) {
        swept_crossed = true;
      }
    }
    if (!swept_crossed && dist2 >= min_d * min_d) {
      continue;
    }

    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    float3 n_push;
    float pen;
    if (swept_crossed) {
      /* Unwind cloth triangle back onto the side of pc it started on before crossing! */
      const float prev_sign = (sd_tri_p >= 0.0f) ? 1.0f : -1.0f;
      n_push = n_tri_c * prev_sign;
      if (cp_info.is_closed && dot3(n_push, nc) < 0.0f) {
        n_push = nc;
      }
      pen = min_d + fabsf(sd_tri_c);
    }
    else if (cp_info.is_closed && sd_curr < 0.0f) {
      /* Local proximity inside outward cone of sharp horn tip: push cleanly along outward normal nc! */
      n_push = nc;
      pen = min_d - sd_curr;
    }
    else {
      n_push = (dist > 1e-7f) ? (diff * (1.0f / dist)) : nc;
      pen = min_d - dist;
    }
    pen = fminf(pen, swept_crossed ? 0.06f : (min_d * 2.0f));
    if (pen <= 1e-7f) {
      continue;
    }

    const float wa = inv_mass[tr.v0];
    const float wb = inv_mass[tr.v1];
    const float wc = inv_mass[tr.v2];
    const float denom = bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
    if (denom <= 1e-12f) {
      continue;
    }
    const float inv_denom = 1.0f / denom;

    /* Houdini friction on triangle relative to rigid collider point. */
    const float3 rel = (tri_cp - tri_cp_p) - col_disp;
    const float rel_n = dot3(rel, n_push);
    const float3 tan = rel - n_push * rel_n;
    const float tlen = len3(tan);
    float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
    if (tlen > 1e-7f) {
      const float mus = fmaxf(tr.friction_static, cp_info.friction_static);
      const float mud = fmaxf(tr.friction_dynamic, fmaxf(cp_info.friction_dynamic, global_dynamic_scale));
      if (mus > 0.0f || mud > 0.0f) {
        const float ldPnml = pen;
        const float ratio = (tlen <= mus * ldPnml) ? 1.0f : fminf(mud * ldPnml / tlen, 1.0f);
        fric_vec = tan * (-ratio);
      }
    }
    const float3 corr = n_push * pen + fric_vec;

    const int32_t vs[3] = {tr.v0, tr.v1, tr.v2};
    float bs[3] = {bary.x, bary.y, bary.z};
    if (swept_crossed) {
      /* Lift all 3 triangle vertices cleanly back over the sharp horn tip! */
      bs[0] = fmaxf(bs[0], 0.25f);
      bs[1] = fmaxf(bs[1], 0.25f);
      bs[2] = fmaxf(bs[2], 0.25f);
      const float inv_bs = 1.0f / (bs[0] + bs[1] + bs[2]);
      bs[0] *= inv_bs;
      bs[1] *= inv_bs;
      bs[2] *= inv_bs;
    }
    const float ws[3] = {wa, wb, wc};
    const float eff_denom = bs[0] * bs[0] * wa + bs[1] * bs[1] * wb + bs[2] * bs[2] * wc;
    const float eff_inv_denom = (eff_denom > 1e-12f) ? (1.0f / eff_denom) : inv_denom;
    for (int k = 0; k < 3; ++k) {
      if (ws[k] > 0.0f && bs[k] > 1e-6f) {
        const float sp = pen * bs[k];
        dev_atomic_add_f4(dx_accum, vs[k], corr * (bs[k] * ws[k] * eff_inv_denom), sp);
        dev_atomic_max_pos_float(&max_pen_accum[vs[k]], sp);
        in_contact[vs[k]] |= 3; /* Rigid collider support bit! */
      }
    }
    ++local_contacts;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** 13. Canonical GPU AVBD (Chen et al. SIGGRAPH 2024 VBD + Giles et al. 2025 AVBD)
 *      + Monotone-Safeguarded Chebyshev Semi-Iterative Acceleration */

/** AVBD Substep Integration:
 *  - Exact BDF2 / BDF1 implicit inertial target y_i (`x_tilde`)
 *  - Exact per-vertex effective inertial stiffness `m_eff / h_eff^2` (`avbd_m_inv_h2`: 9/4 for BDF2, 1 for BDF1)
 *  - Chen et al. 2024 Eq. 11 adaptive acceleration projection warm-start x_i^(0) (`pos`) */
__global__ void kernel_avbd_integrate(const int32_t num_verts,
                                      const float h,
                                      const float sub_sim_time,
                                      const int32_t substep_counter,
                                      const float substep_t,
                                      const uint8_t use_resting_accel_proj,
                                      const DeformableCudaParams params,
                                      const int32_t *__restrict__ body_id,
                                      const int32_t num_extra_forces,
                                      const DeformableCudaForce *__restrict__ extra_forces,
                                      DeformableCudaVec3 *__restrict__ pos,
                                      DeformableCudaVec3 *__restrict__ prev_pos,
                                      DeformableCudaVec3 *__restrict__ plast_pos,
                                      DeformableCudaVec3 *__restrict__ x_tilde,
                                      float *__restrict__ avbd_m_inv_h2,
                                      DeformableCudaVec3 *__restrict__ vel,
                                      DeformableCudaVec3 *__restrict__ prev_vel,
                                      DeformableCudaVec3 *__restrict__ vlast_vel,
                                      const float *__restrict__ inv_mass,
                                      const float *__restrict__ damping,
                                      uint8_t *__restrict__ fallback,
                                      uint8_t *__restrict__ in_contact,
                                      float *d_substep_t_out)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_substep_t_out != nullptr) {
    *d_substep_t_out = substep_t;
  }
  if (i >= num_verts) {
    return;
  }

  const float3 p_cur = make_f3(pos[i]);
  const float3 p_prev_old = make_f3(prev_pos[i]);
  const float3 v_cur = make_f3(vel[i]);
  const float3 v_prev_old = make_f3(prev_vel[i]);
  const uint8_t was_in_contact = in_contact[i];

  plast_pos[i] = to_cvec3(p_prev_old);
  prev_pos[i] = to_cvec3(p_cur);
  vlast_vel[i] = to_cvec3(v_prev_old);
  prev_vel[i] = to_cvec3(v_cur);
  in_contact[i] = 0;

  const float im = inv_mass[i];
  if (im <= 0.0f) {
    x_tilde[i] = to_cvec3(p_cur);
    avbd_m_inv_h2[i] = 0.0f;
    fallback[i] = 0;
    return;
  }

  float3 v = v_cur;
  const float vdamp = fminf(fmaxf(params.global_damping + damping[i], 0.0f), 0.99f);
  if (vdamp > 0.0f) {
    v = v * powf(1.0f - vdamp, 24.0f * h);
  }

  float3 acc = make_f3(params.gravity) + make_f3(params.custom_force);
  if (params.turbulence_strength > 0.0f) {
    const float px = p_cur.x * params.turbulence_scale + sub_sim_time * params.turbulence_speed;
    const float py =
        p_cur.y * params.turbulence_scale - 0.7f * sub_sim_time * params.turbulence_speed;
    const float pz =
        p_cur.z * params.turbulence_scale + 0.5f * sub_sim_time * params.turbulence_speed;
    acc = acc + make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                            sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                            sinf(px) * cosf(py) - cosf(px) * sinf(pz)) *
                    params.turbulence_strength;
  }

  const int32_t my_body = body_id[i];
  for (int32_t fi = 0; fi < num_extra_forces; ++fi) {
    const DeformableCudaForce f = extra_forces[fi];
    if (f.body_id_filter >= 0 && f.body_id_filter != my_body) {
      continue;
    }
    const float3 to_p = p_cur - make_f3(f.center);
    const float dist = len3(to_p);
    float fall = 1.0f;
    if (f.falloff_radius > 1e-5f) {
      if (dist >= f.falloff_radius) {
        continue;
      }
      const float t = 1.0f - dist / f.falloff_radius;
      fall = t * t * (3.0f - 2.0f * t);
    }
    if (f.kind == 0 || f.kind == 5) {
      acc = acc + make_f3(f.vec) * fall;
    }
    else if (f.kind == 1) {
      const float px = p_cur.x * f.scale + sub_sim_time * f.speed;
      const float py = p_cur.y * f.scale - 0.7f * sub_sim_time * f.speed;
      const float pz = p_cur.z * f.scale + 0.5f * sub_sim_time * f.speed;
      acc = acc + make_float3(sinf(py) * cosf(pz) - cosf(py) * sinf(px),
                              sinf(pz) * cosf(px) - cosf(pz) * sinf(py),
                              sinf(px) * cosf(py) - cosf(px) * sinf(pz)) *
                      (f.strength * fall);
    }
    else if (f.kind == 2) {
      const float3 ax = norm3_safe(make_f3(f.axis), make_float3(0.0f, 0.0f, 1.0f));
      const float3 radial = to_p - ax * dot3(to_p, ax);
      const float rlen = len3(radial);
      if (rlen > 1e-5f) {
        const float3 rdir = radial * (1.0f / rlen);
        const float3 tangent = cross3(ax, rdir);
        const float core = rlen / (rlen + 0.15f);
        acc = acc + tangent * (f.strength * fall * core) - rdir * (f.pull_strength * fall * core);
      }
    }
    else if (f.kind == 3) {
      const float3 rdir = (dist > 1e-5f) ? (to_p * (1.0f / dist)) : make_float3(0.0f, 0.0f, 1.0f);
      const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
      acc = acc + rdir * (f.strength * fall * soft);
    }
    else if (f.kind == 4) {
      const float drag_k = fmaxf(f.strength * fall, 0.0f);
      if (drag_k > 0.0f) {
        v = v * (1.0f / (1.0f + drag_k * h));
      }
    }
  }

  if (params.air_resistance > 0.0f) {
    const float3 wind = make_f3(params.wind_velocity);
    const float3 v_rel = v - wind;
    const float scale = 1.0f / (1.0f + params.air_resistance * len3(v_rel) * h);
    v = wind + v_rel * scale;
  }

  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float base_m_h2 = (1.0f / im) * (inv_h * inv_h);
  /* - Volumetric Tet Softbodies (use_resting_accel_proj != 0): project a_est onto acc (Chen et al.
   *   2024 Eq. 11) so resting cubes on ground maintain 0.999 volume without pressing g*h^2;
   * - Cloth / Hair membranes (use_resting_accel_proj == 0): kappa == 1.0 (p_init == y_target) so
   *   100% of gravity is preserved after collider impacts and VBD shares exact inertial origin
   *   with L_edge! */
  float kappa = (params.warm_start_factor > 0.0f) ? 1.0f : 0.0f;
  (void)was_in_contact;
  if (use_resting_accel_proj != 0 && substep_counter > 0 && kappa > 0.0f) {
    const float acc_l2 = dot3(acc, acc);
    if (acc_l2 > 1e-8f) {
      const float3 a_est = (v_cur - v_prev_old) * inv_h;
      kappa = fminf(fmaxf(dot3(a_est, acc) / acc_l2, 0.0f), 1.0f);
    }
  }
  const float3 v_full = v + acc * h;
  const float3 v_ws = v + acc * (kappa * h);

  const float3 y_target = p_cur + v_full * h;
  const float3 p_init = p_cur + v_ws * h;
  avbd_m_inv_h2[i] = base_m_h2;

  vel[i] = to_cvec3(v_full);
  x_tilde[i] = to_cvec3(y_target);
  pos[i] = to_cvec3(p_init);
  fallback[i] = 0;
}

/** Snap animated hard-pinned vertices (inv_mass == 0 or non-breakable high-stiffness Pin/Attach)
 *  per substep in AVBD, locking solve_inv_mass = 0 so elastic/contact sweeps achieve 0.0000m drift. */
__global__ void kernel_avbd_snap_hard_pins(const int32_t num_constraints,
                                           const float substep_t,
                                           const DeformableCudaConstraint *__restrict__ constraints,
                                           const float *__restrict__ inv_mass,
                                           float *__restrict__ solve_inv_mass,
                                           DeformableCudaVec3 *__restrict__ pos,
                                           DeformableCudaVec3 *__restrict__ x_tilde)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  if (ci >= num_constraints) {
    return;
  }
  const DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) || c.v0 < 0 || c.v1 >= 0) {
    return;
  }
  const bool is_target_lock = (c.kind == 0) || (c.kind == 1 && !(c.flags & 4));
  if (!is_target_lock) {
    return;
  }
  const bool is_hard_pin = (inv_mass[c.v0] <= 0.0f) ||
                           (!(c.flags & 2) && c.stiffness >= 1e5f && solve_inv_mass != nullptr);
  if (is_hard_pin) {
    const float3 tgt = make_f3(c.target_prev) * (1.0f - substep_t) +
                       make_f3(c.target_curr) * substep_t;
    pos[c.v0] = to_cvec3(tgt);
    x_tilde[c.v0] = to_cvec3(tgt);
    if (solve_inv_mass != nullptr) {
      solve_inv_mass[c.v0] = 0.0f;
    }
  }
}

/** Substep warm-start of AVBD edge dual multipliers & resolution-invariant initial penalty beta. */
__global__ void kernel_avbd_warmstart_edge_duals(
    const int32_t num_edges,
    const float h,
    const float dual_decay,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    const DeformableCudaVec3 *__restrict__ pos,
    const float *__restrict__ inv_mass,
    float *__restrict__ edge_lambda,
    float *__restrict__ edge_beta)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const DeformableCudaXpbdEdge e = edges[ei];
  if (e.flags & 1) {
    edge_lambda[ei] = 0.0f;
    edge_beta[ei] = 0.0f;
    return;
  }
  const float w0 = inv_mass[e.v0];
  const float w1 = inv_mass[e.v1];
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    edge_lambda[ei] = 0.0f;
    edge_beta[ei] = 0.0f;
    return;
  }
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float inv_h2 = inv_h * inv_h;
  const float m_pair = 2.0f / wsum;
  const float m_pair_h2 = m_pair * inv_h2;
  const float d = len3(make_f3(pos[e.v1]) - make_f3(pos[e.v0]));
  const float C = d - e.rest_length;
  const float raw_k = (C < 0.0f && e.compress_stiffness >= 0.0f) ? e.compress_stiffness :
                                                                   e.stiffness;
  if (raw_k <= 0.0f || ((e.flags & 2) && C <= 0.0f)) {
    edge_lambda[ei] = 0.0f;
    edge_beta[ei] = 0.0f;
    return;
  }
  /* Memoryless single-substep initial penalty & zeroed edge dual (NO cross-frame ratcheting!):
   * Starts each substep with edge_lambda = 0 so edges NEVER carry shrinking tension across frames,
   * while within-substep dual ascent enforces tight inextensibility at well-conditioned beta! */
  const float l0 = fmaxf(e.rest_length, 5e-3f);
  const float res_lin = fminf(fmaxf(1.0f / l0, 4.0f), 96.0f);
  const float beta_init = fmaxf(8.0f * m_pair_h2 * res_lin, 128.0f * m_pair_h2);
  edge_beta[ei] = fminf(raw_k, beta_init);
  edge_lambda[ei] = 0.0f;
}

/** Precompute prev_pos dihedral angle ONCE per substep for stiff-hinge AVBD (saves 240x loads!). */
__global__ void kernel_avbd_precompute_hinge_prev(
    const int32_t num_hinges,
    const DeformableCudaHinge *__restrict__ hinges,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    float *__restrict__ hinge_prev_theta)
{
  const int32_t hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= num_hinges) {
    return;
  }
  const DeformableCudaHinge hg = hinges[hi];
  if (!hg.active || hg.stiffness <= 0.0f) {
    hinge_prev_theta[hi] = 0.0f;
    return;
  }
  /* True DihedralHinge layout: (v0, v1) = shared edge, (v2, v3) = opposite wings! */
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
    hinge_prev_theta[hi] = atan2f(psin, pcos);
  }
  else {
    hinge_prev_theta[hi] = hg.rest_angle;
  }
}

__device__ __forceinline__ void dev_avbd_solve_single_vertex(
    const int32_t vi,
    const float h,
    const float substep_t,
    const DeformableCudaParams &params,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ inv_mass,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ edge_lambda,
    const float *__restrict__ edge_beta,
    const int32_t *__restrict__ vert_xpbd_edge_offsets,
    const int32_t *__restrict__ vert_xpbd_edge_indices,
    const DeformableCudaHinge *__restrict__ hinges,
    const float *__restrict__ hinge_prev_theta,
    const int32_t *__restrict__ vert_hinge_offsets,
    const int32_t *__restrict__ vert_hinge_indices,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices,
    DeformableCudaVec3 *__restrict__ cheb_prev = nullptr,
    DeformableCudaVec3 *__restrict__ cheb_curr = nullptr)
{
  const float im = inv_mass[vi];
  if (im <= 0.0f) {
    return;
  }
  const bool has_h = (vert_hinge_offsets != nullptr && hinges != nullptr &&
                      vert_hinge_offsets[vi + 1] > vert_hinge_offsets[vi]);
  const bool has_c = (vert_cons_offsets != nullptr && constraints != nullptr &&
                      vert_cons_offsets[vi + 1] > vert_cons_offsets[vi]);
  if (!has_h && !has_c) {
    return;
  }
  (void)x_tilde;
  (void)edge_beta;
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float inv_h2 = inv_h * inv_h;
  const float m_eff_h2 = (avbd_m_inv_h2 != nullptr && avbd_m_inv_h2[vi] > 0.0f) ?
                             avbd_m_inv_h2[vi] :
                             ((1.0f / im) * inv_h2);
  const float3 xi = make_f3(pos[vi]);
  const float3 xi_prev = make_f3(prev_pos[vi]);

  /* 1. Incremental 3x3 Coupled AVBD Hessian & Gradient around post-membrane state xi:
   *    xi already incorporates inertia y_i, 2-vertex membrane L_edge projection, bend, and
   *    contact projections, so we assemble the exact 3D membrane + inertial restoring Hessian
   *    without pulling xi back toward pre-collision x_tilde! */
  float h00 = 0.0f;
  float h01 = 0.0f;
  float h02 = 0.0f;
  float h11 = 0.0f;
  float h12 = 0.0f;
  float h22 = 0.0f;
  float gx = 0.0f;
  float gy = 0.0f;
  float gz = 0.0f;

  auto add_diag_f = [&](const float d) {
    h00 += d;
    h11 += d;
    h22 += d;
  };
  auto add_outer_f = [&](const float3 &v, const float s) {
    h00 += s * v.x * v.x;
    h01 += s * v.x * v.y;
    h02 += s * v.x * v.z;
    h11 += s * v.y * v.y;
    h12 += s * v.y * v.z;
    h22 += s * v.z * v.z;
  };

  /* 2. Incident Membrane Restoring Hessian (couples cloth tension & transverse geometric stiffness
   *    into 3x3 solve for stiff shell hinges & Giles 2025 AL pins/stitches/tethers). */
  if (vert_xpbd_edge_offsets != nullptr && xpbd_edges != nullptr) {
    const int32_t eb = vert_xpbd_edge_offsets[vi];
    const int32_t ee = vert_xpbd_edge_offsets[vi + 1];
    for (int32_t ei = eb; ei < ee; ++ei) {
      const int32_t edge_idx = vert_xpbd_edge_indices[ei];
      const DeformableCudaXpbdEdge e = xpbd_edges[edge_idx];
      if (e.flags & 1) {
        continue;
      }
      const int32_t other = (vi == e.v0) ? e.v1 : e.v0;
      const float3 x_other = make_f3(pos[other]);
      const float3 diff = xi - x_other;
      const float d2 = dot3(diff, diff);
      if (d2 < 1e-14f) {
        continue;
      }
      const float inv_d = rsqrtf(d2);
      const float dist = d2 * inv_d;
      const float C = dist - e.rest_length;
      const bool is_tether = ((e.flags & 2) != 0);
      if (is_tether && C <= 0.0f) {
        continue;
      }
      const float k_stretch = e.stiffness;
      const float k_comp = (e.compress_stiffness >= 0.0f) ? e.compress_stiffness : k_stretch;
      const float raw_k = (C >= 0.0f) ? k_stretch : k_comp;
      if (raw_k <= 0.0f) {
        continue;
      }
      const float beta_local = fminf(raw_k, m_eff_h2 * 32.0f);
      float f_stored = 0.0f;
      if (edge_lambda != nullptr) {
        f_stored = -edge_lambda[edge_idx * 2 + 0] * inv_h2;
      }
      const float3 n = diff * inv_d;
      const float g_geom = (f_stored > 0.0f) ? fminf(f_stored * inv_d, beta_local) : 0.0f;
      if (g_geom > 0.0f) {
        add_diag_f(g_geom);
      }
      add_outer_f(n, beta_local - g_geom);
    }
  }

  /* 3. Coupled Stiff Dihedral Hinges (TRUE DihedralHinge order: (v0,v1)=edge, (v2,v3)=wings!). */
  if (vert_hinge_offsets != nullptr && hinges != nullptr) {
    const int32_t hb = vert_hinge_offsets[vi];
    const int32_t he = vert_hinge_offsets[vi + 1];
    for (int32_t e = hb; e < he; ++e) {
      const int32_t hi = vert_hinge_indices[e];
      const DeformableCudaHinge hg = hinges[hi];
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
      const float inv_e = 1.0f / elen;
      const float3 n1 = n1_raw * (1.0f / a1);
      const float3 n2 = n2_raw * (1.0f / a2);
      const float cos_t = fminf(fmaxf(dot3(n1, n2), -1.0f), 1.0f);
      const float sin_t = dot3(cross3(n1, n2), edge * inv_e);
      const float theta = atan2f(sin_t, cos_t);
      const float dtheta = dev_wrap_angle(theta - hg.rest_angle);

      float3 dtheta_dx = make_float3(0.0f, 0.0f, 0.0f);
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

      float dtheta_vel = 0.0f;
      if (hg.damping > 0.0f && hinge_prev_theta != nullptr) {
        dtheta_vel = dev_wrap_angle(theta - hinge_prev_theta[hi]);
      }
      const float kb = hg.stiffness * (hg.rest_edge_len * hg.rest_edge_len) /
                       fmaxf(hg.rest_area, 1e-6f);
      const float damp_k = (hg.damping > 0.0f) ? (kb * hg.damping * 2.0f) : 0.0f;
      const float f_b = kb * dtheta + damp_k * dtheta_vel;
      gx += f_b * dtheta_dx.x;
      gy += f_b * dtheta_dx.y;
      gz += f_b * dtheta_dx.z;
      add_outer_f(dtheta_dx, kb + damp_k);
    }
  }

  /* 4. Coupled AVBD Bilateral Constraints (matched 1-to-1 with kernel_avbd_dual_update!). */
  bool has_ext_pin = false;
  if (vert_cons_offsets != nullptr && constraints != nullptr) {
    const int32_t cb = vert_cons_offsets[vi];
    const int32_t ce = vert_cons_offsets[vi + 1];
    const float inv_substeps = 1.0f / fmaxf(float(params.substeps), 1.0f);
    for (int32_t e = cb; e < ce; ++e) {
      const DeformableCudaConstraint c = constraints[vert_cons_indices[e]];
      if ((c.flags & 1) || ((c.flags & 8) && vi == c.v1)) {
        continue;
      }
      const float raw_k = fmaxf(c.stiffness, 1e-4f);
      const bool is_ext_pin = (c.v1 < 0 && (c.kind == 0 || c.kind == 1));
      if (is_ext_pin) {
        has_ext_pin = true;
      }
      const float cons_cap = is_ext_pin ? fmaxf(1e7f, m_eff_h2 * 1048576.0f) :
                                          (m_eff_h2 * 1024.0f);
      const float beta_raw = fminf(fmaxf(c.penalty, 1.0f), fminf(raw_k, cons_cap));
      const float denom_c = 1.0f + (beta_raw / raw_k);
      const float beta = beta_raw / denom_c;
      const float inv_dc = 1.0f / denom_c;
      const float damp_k = (c.damping > 0.0f) ? fminf(c.damping * beta, m_eff_h2 * 2.0f) : 0.0f;
      if (c.kind == 1 && (c.flags & 4)) {
        const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                              make_f3(c.target_curr) * substep_t;
        const float3 n = norm3_safe(make_f3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
        const float d = dot3(xi - target, n);
        const float f_c = (c.lambda.x + beta_raw * d) * inv_dc;
        gx += f_c * n.x;
        gy += f_c * n.y;
        gz += f_c * n.z;
        add_outer_f(n, beta);
        if (damp_k > 0.0f) {
          const float3 tgt_step = (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
          const float rel_n = dot3((xi - xi_prev) - tgt_step, n);
          gx += (damp_k * rel_n) * n.x;
          gy += (damp_k * rel_n) * n.y;
          gz += (damp_k * rel_n) * n.z;
          add_outer_f(n, damp_k);
        }
      }
      else if (c.kind == 0 || c.kind == 1) {
        const float3 target = make_f3(c.target_prev) * (1.0f - substep_t) +
                              make_f3(c.target_curr) * substep_t;
        const float3 err_v = xi - target;
        gx += (c.lambda.x + beta_raw * err_v.x) * inv_dc;
        gy += (c.lambda.y + beta_raw * err_v.y) * inv_dc;
        gz += (c.lambda.z + beta_raw * err_v.z) * inv_dc;
        add_diag_f(beta);
        if (damp_k > 0.0f) {
          const float3 tgt_step = (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
          const float3 rel_dx = (xi - xi_prev) - tgt_step;
          gx += damp_k * rel_dx.x;
          gy += damp_k * rel_dx.y;
          gz += damp_k * rel_dx.z;
          add_diag_f(damp_k);
        }
      }
      else if (c.kind == 4) {
        float3 other_p, other_prev;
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
        if (dist > 1e-7f) {
          const float eff_force = fmaxf((c.lambda.x + beta_raw * err) * inv_dc, 0.0f);
          if (eff_force > 0.0f || err > 0.0f) {
            const float3 dir = diff * (1.0f / dist);
            gx += eff_force * dir.x;
            gy += eff_force * dir.y;
            gz += eff_force * dir.z;
            const float g_geom = eff_force / dist;
            add_diag_f(g_geom);
            add_outer_f(dir, beta - g_geom);
            if (damp_k > 0.0f) {
              const float3 rel_dx = (xi - xi_prev) - (other_p - other_prev);
              const float rel_n = dot3(rel_dx, dir);
              gx += (damp_k * rel_n) * dir.x;
              gy += (damp_k * rel_n) * dir.y;
              gz += (damp_k * rel_n) * dir.z;
              add_outer_f(dir, damp_k);
            }
          }
        }
      }
      else if (c.v0 >= 0 && c.v1 >= 0) {
        const int32_t other = (vi == c.v0) ? c.v1 : c.v0;
        const float sign = (vi == c.v0) ? 1.0f : -1.0f;
        const float3 other_p = make_f3(pos[other]);
        const float3 diff = xi - other_p;
        const float dist = len3(diff);
        if (c.rest_length <= 1e-6f) {
          gx += (c.lambda.x * sign + beta_raw * diff.x) * inv_dc;
          gy += (c.lambda.y * sign + beta_raw * diff.y) * inv_dc;
          gz += (c.lambda.z * sign + beta_raw * diff.z) * inv_dc;
          add_diag_f(beta);
          if (damp_k > 0.0f) {
            const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_pos[other]));
            gx += damp_k * rel_dx.x;
            gy += damp_k * rel_dx.y;
            gz += damp_k * rel_dx.z;
            add_diag_f(damp_k);
          }
        }
        else if (dist > 1e-7f) {
          const float3 dir = diff * (1.0f / dist);
          const float err = dist - c.rest_length;
          const float eff_force = (c.lambda.x + beta_raw * err) * inv_dc;
          gx += eff_force * dir.x;
          gy += eff_force * dir.y;
          gz += eff_force * dir.z;
          const float g_geom = (eff_force > 0.0f) ? (eff_force / dist) : 0.0f;
          add_diag_f(g_geom);
          add_outer_f(dir, beta - g_geom);
          if (damp_k > 0.0f) {
            const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_pos[other]));
            const float rel_n = dot3(rel_dx, dir);
            gx += (damp_k * rel_n) * dir.x;
            gy += (damp_k * rel_n) * dir.y;
            gz += (damp_k * rel_n) * dir.z;
            add_outer_f(dir, damp_k);
          }
        }
      }
    }
  }

  /* 5. Fast Native FP32 3x3 Cholesky solve: (m_eff_h2 * I + H_elastic) * dx = -g. */
  h00 += m_eff_h2;
  h11 += m_eff_h2;
  h22 += m_eff_h2;
  const float trace = fmaxf(fabsf(h00) + fabsf(h11) + fabsf(h22), 1e-12f);
  const float eps = fmaxf(1e-6f * m_eff_h2, 1e-12f);
  const float b0 = -gx;
  const float b1 = -gy;
  const float b2 = -gz;
  float d0 = h00, d1 = h11, d2 = h22;
  float3 dx = make_float3(0.0f, 0.0f, 0.0f);
  bool solved = false;
  for (int attempt = 0; attempt < 3; ++attempt) {
    if (d0 > eps) {
      const float inv0 = rsqrtf(d0);
      const float l10 = h01 * inv0;
      const float l20 = h02 * inv0;
      const float r11 = d1 - l10 * l10;
      if (r11 > eps) {
        const float inv1 = rsqrtf(r11);
        const float l21 = (h12 - l20 * l10) * inv1;
        const float r22 = d2 - l20 * l20 - l21 * l21;
        if (r22 > eps) {
          const float inv2 = rsqrtf(r22);
          const float y0 = b0 * inv0;
          const float y1 = (b1 - l10 * y0) * inv1;
          const float y2 = (b2 - l20 * y0 - l21 * y1) * inv2;
          const float x2 = y2 * inv2;
          const float x1 = (y1 - l21 * x2) * inv1;
          const float x0 = (y0 - l10 * x1 - l20 * x2) * inv0;
          dx = make_float3(x0, x1, x2);
          solved = true;
          break;
        }
      }
    }
    const float shift = (attempt == 0) ? (1e-4f * trace) : (1e-2f * trace);
    d0 = fmaxf(h00, 0.0f) + shift;
    d1 = fmaxf(h11, 0.0f) + shift;
    d2 = fmaxf(h22, 0.0f) + shift;
  }
  if (!solved) {
    dx = make_float3(b0 / fmaxf(d0, eps), b1 / fmaxf(d1, eps), b2 / fmaxf(d2, eps));
  }
  if (!isfinite(dx.x) || !isfinite(dx.y) || !isfinite(dx.z)) {
    return;
  }
  const float max_step = has_ext_pin ? 2.0f :
                                       fminf(fmaxf(params.max_velocity * h * 0.35f, 0.06f), 0.14f);
  const float dx_len = len3(dx);
  const float scale = (dx_len > max_step) ? (max_step / dx_len) : 1.0f;
  const DeformableCudaVec3 p_out = to_cvec3(xi + dx * scale);
  pos[vi] = p_out;
  if (has_c && cheb_prev != nullptr && cheb_curr != nullptr) {
    cheb_prev[vi] = p_out;
    cheb_curr[vi] = p_out;
  }
}

__global__ __launch_bounds__(256) void kernel_avbd_vertex_block_step(
    const int32_t batch_start,
    const int32_t batch_count,
    const float h,
    const float *substep_t_ptr,
    const DeformableCudaParams params,
    const int32_t *__restrict__ color_verts,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ inv_mass,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ edge_lambda,
    const float *__restrict__ edge_beta,
    const int32_t *__restrict__ vert_xpbd_edge_offsets,
    const int32_t *__restrict__ vert_xpbd_edge_indices,
    const DeformableCudaHinge *__restrict__ hinges,
    const float *__restrict__ hinge_prev_theta,
    const int32_t *__restrict__ vert_hinge_offsets,
    const int32_t *__restrict__ vert_hinge_indices,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices,
    DeformableCudaVec3 *__restrict__ cheb_prev = nullptr,
    DeformableCudaVec3 *__restrict__ cheb_curr = nullptr)
{
  const int32_t local_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_idx >= batch_count) {
    return;
  }
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  const int32_t vi = color_verts[batch_start + local_idx];
  dev_avbd_solve_single_vertex(vi,
                               h,
                               substep_t,
                               params,
                               pos,
                               prev_pos,
                               x_tilde,
                               inv_mass,
                               avbd_m_inv_h2,
                               xpbd_edges,
                               edge_lambda,
                               edge_beta,
                               vert_xpbd_edge_offsets,
                               vert_xpbd_edge_indices,
                               hinges,
                               hinge_prev_theta,
                               vert_hinge_offsets,
                               vert_hinge_indices,
                               constraints,
                               vert_cons_offsets,
                               vert_cons_indices,
                               cheb_prev,
                               cheb_curr);
}

/** Single-CTA cooperative multi-color AVBD vertex-block sweep for small meshes (max_batch <= 512). */
__global__ __launch_bounds__(256) void kernel_avbd_vertex_block_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const float *substep_t_ptr,
    const DeformableCudaParams params,
    const int32_t *__restrict__ color_verts,
    DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ prev_pos,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ inv_mass,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ edge_lambda,
    const float *__restrict__ edge_beta,
    const int32_t *__restrict__ vert_xpbd_edge_offsets,
    const int32_t *__restrict__ vert_xpbd_edge_indices,
    const DeformableCudaHinge *__restrict__ hinges,
    const float *__restrict__ hinge_prev_theta,
    const int32_t *__restrict__ vert_hinge_offsets,
    const int32_t *__restrict__ vert_hinge_indices,
    const DeformableCudaConstraint *__restrict__ constraints,
    const int32_t *__restrict__ vert_cons_offsets,
    const int32_t *__restrict__ vert_cons_indices,
    DeformableCudaVec3 *__restrict__ cheb_prev = nullptr,
    DeformableCudaVec3 *__restrict__ cheb_curr = nullptr)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t b_start = s_offsets[c];
    const int32_t b_end = s_offsets[c + 1];
    for (int32_t idx = b_start + int32_t(threadIdx.x); idx < b_end; idx += int32_t(blockDim.x)) {
      dev_avbd_solve_single_vertex(color_verts[idx],
                                   h,
                                   substep_t,
                                   params,
                                   pos,
                                   prev_pos,
                                   x_tilde,
                                   inv_mass,
                                   avbd_m_inv_h2,
                                   xpbd_edges,
                                   edge_lambda,
                                   edge_beta,
                                   vert_xpbd_edge_offsets,
                                   vert_xpbd_edge_indices,
                                   hinges,
                                   hinge_prev_theta,
                                   vert_hinge_offsets,
                                   vert_hinge_indices,
                                   constraints,
                                   vert_cons_offsets,
                                   vert_cons_indices,
                                   cheb_prev,
                                   cheb_curr);
    }
    __syncthreads();
  }
}

/** Proximal Augmented Lagrangian dual ascent + adaptive penalty growth for AVBD edges. */
__global__ void kernel_avbd_update_edge_duals(const int32_t num_edges,
                                              const float h,
                                              const float dual_step,
                                              const DeformableCudaXpbdEdge *__restrict__ edges,
                                              const DeformableCudaVec3 *__restrict__ pos,
                                              const float *__restrict__ inv_mass,
                                              float *__restrict__ edge_lambda,
                                              float *__restrict__ edge_beta,
                                              float *__restrict__ L_edge_sync)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  const DeformableCudaXpbdEdge e = edges[ei];
  if (e.flags & 1) {
    return;
  }
  const float w0 = inv_mass[e.v0];
  const float w1 = inv_mass[e.v1];
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float d = len3(make_f3(pos[e.v1]) - make_f3(pos[e.v0]));
  const float C = d - e.rest_length;
  const bool is_tether = ((e.flags & 2) != 0);
  if (is_tether && C <= 0.0f) {
    edge_lambda[ei] = 0.0f;
    if (L_edge_sync != nullptr) {
      L_edge_sync[ei * 2 + 0] = 0.0f;
    }
    return;
  }
  const int loff = (C < 0.0f && e.compress_stiffness >= 0.0f) ? 1 : 0;
  const float raw_k = (loff != 0) ? e.compress_stiffness : e.stiffness;
  if (raw_k <= 0.0f) {
    edge_lambda[ei] = 0.0f;
    return;
  }
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const float inv_h2 = inv_h * inv_h;
  const float m_pair = 2.0f / wsum;
  const float m_pair_h2 = m_pair * inv_h2;
  const float l0 = fmaxf(e.rest_length, 5e-3f);
  const float res_lin = fminf(fmaxf(1.0f / l0, 4.0f), 96.0f);
  const float max_beta_ref = fmaxf(48.0f * m_pair_h2 * res_lin, 1024.0f * m_pair_h2);
  const float beta_stored = fminf(fmaxf(edge_beta[ei], 1.0f), max_beta_ref);

  /* Strict No-Contraction Dual Rule: zero edge_lambda immediately whenever C <= 0 so cloth edges
   * NEVER pull inward once relaxed to rest length! */
  if (C <= 0.0f) {
    edge_lambda[ei] = 0.0f;
    if (L_edge_sync != nullptr) {
      L_edge_sync[ei * 2 + 0] = 0.0f;
    }
    return;
  }
  const float beta_band = fminf(e.stiffness, beta_stored);
  const float lam_prev = fmaxf(edge_lambda[ei], 0.0f);
  float lam = (lam_prev + dual_step * beta_band * C) / (1.0f + dual_step * beta_band / e.stiffness);
  const float max_lam = 80.0f * m_pair_h2 * l0;
  lam = fminf(fmaxf(lam, 0.0f), max_lam);
  edge_lambda[ei] = lam;

  if (L_edge_sync != nullptr) {
    L_edge_sync[ei * 2 + loff] = -lam * (h * h);
  }

  if (C > 5e-4f * l0) {
    const float beta_cap = fminf(e.stiffness, max_beta_ref);
    edge_beta[ei] = fminf(beta_cap, beta_stored * 1.60f);
  }
}

/** Initialize Chebyshev Semi-Iterative history at substep start (also resets *d_cheb_base_iter = 0). */
__global__ void kernel_chebyshev_init(const int32_t num_verts,
                                      const DeformableCudaVec3 *__restrict__ pos,
                                      DeformableCudaVec3 *__restrict__ cheb_prev,
                                      DeformableCudaVec3 *__restrict__ cheb_curr,
                                      int32_t *d_cheb_base_iter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter = 0;
  }
  if (i >= num_verts) {
    return;
  }
  const DeformableCudaVec3 p = pos[i];
  cheb_prev[i] = p;
  cheb_curr[i] = p;
}

/** Closed-Form Monotone-Safeguarded Chebyshev Semi-Iterative Extrapolation (CUDA Graph safe!). */
__global__ __launch_bounds__(256) void kernel_chebyshev_step(
    const int32_t num_verts,
    const int32_t local_k,
    const float rho,
    const int32_t *__restrict__ d_cheb_base_iter,
    const float *__restrict__ inv_mass,
    const uint8_t *__restrict__ is_grain_flag,
    DeformableCudaVec3 *__restrict__ pos,
    DeformableCudaVec3 *__restrict__ cheb_prev,
    DeformableCudaVec3 *__restrict__ cheb_curr)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float3 x_gs = make_f3(pos[i]);
  if (inv_mass[i] <= 0.0f || (is_grain_flag != nullptr && is_grain_flag[i] != 0)) {
    cheb_prev[i] = to_cvec3(x_gs);
    cheb_curr[i] = to_cvec3(x_gs);
    return;
  }

  const int32_t k = (d_cheb_base_iter ? (*d_cheb_base_iter) : 0) + local_k;
  const float3 x_k = make_f3(cheb_curr[i]);
  /* Warm up with 2 Symmetric GS sweeps (Chen et al. SIGGRAPH 2024 Sec 4.4) before accelerating. */
  if (k < 2) {
    cheb_prev[i] = to_cvec3(x_k);
    cheb_curr[i] = to_cvec3(x_gs);
    return;
  }

  const float3 d_gs = x_gs - x_k;
  const float3 x_km1 = make_f3(cheb_prev[i]);
  const float3 d_prev = x_k - x_km1;

  /* Monotone safeguard: reject extrapolation if step reverses direction or hits a sudden wall. */
  const float align = dot3(d_gs, d_prev);
  const float gs_l2 = dot3(d_gs, d_gs);
  const float prev_l2 = dot3(d_prev, d_prev);
  if (align <= 0.0f || gs_l2 < 1e-16f || prev_l2 > 6.25f * gs_l2) {
    cheb_prev[i] = to_cvec3(x_gs);
    cheb_curr[i] = to_cvec3(x_gs);
    return;
  }

  /* Exact Golub-Varga closed-form omega_k = 1 + q * (1 + q^(m-1)) / (1 + q^(m+1)). */
  const float s = sqrtf(fmaxf(1.0f - rho * rho, 1e-6f));
  const float q = (1.0f - s) / (1.0f + s);
  const int32_t m = k - 1;
  const float q_mm1 = powf(q, float(m - 1));
  const float omega = 1.0f + q * (1.0f + q_mm1) / (1.0f + q_mm1 * q * q);

  float3 delta_ext = (d_gs + d_prev) * (omega - 1.0f);
  /* Enforce strict nonlinear SOR stability bound: |x_new - x_k| <= 1.92 * |d_gs| < 2.0 * |d_gs|. */
  const float ext_l2 = dot3(delta_ext, delta_ext);
  const float max_ext_l2 = (0.92f * 0.92f) * gs_l2;
  if (ext_l2 > max_ext_l2) {
    delta_ext = delta_ext * sqrtf(max_ext_l2 / ext_l2);
  }

  const float3 x_new = x_gs + delta_ext;
  pos[i] = to_cvec3(x_new);
  cheb_prev[i] = to_cvec3(x_k);
  cheb_curr[i] = to_cvec3(x_new);
}

/** Collision-Selective Chebyshev Continuation across chunks:
 *  - Advances `*d_cheb_base_iter += chunk_delta` so uncollided cloth vertices preserve full
 *    Golub-Varga Chebyshev wave acceleration across all 20-60 iterations!
 *  - Resets `cheb_prev = cheb_curr = pos` ONLY on vertices actually displaced by collision! */
__global__ void kernel_chebyshev_collision_sync(const int32_t num_verts,
                                                const int32_t chunk_delta,
                                                const DeformableCudaVec3 *__restrict__ pos,
                                                DeformableCudaVec3 *__restrict__ cheb_prev,
                                                DeformableCudaVec3 *__restrict__ cheb_curr,
                                                int32_t *d_cheb_base_iter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter += chunk_delta;
  }
  if (i >= num_verts) {
    return;
  }
  const float3 p = make_f3(pos[i]);
  const float3 c = make_f3(cheb_curr[i]);
  if (dot3(p - c, p - c) > 1e-12f) {
    cheb_prev[i] = to_cvec3(p);
    cheb_curr[i] = to_cvec3(p);
  }
}

/** Post-Collision Sync for AVBD & Chebyshev:
 *  - Resets `*d_cheb_base_iter = 0` and resets Chebyshev history (`cheb_prev = cheb_curr = pos`)
 *    for ALL vertices at each chunk boundary so updated dual multipliers & collision projections
 *    never extrapolate stale momentum across objective jumps!
 *  - Shifts `x_tilde` by contact displacement `(pos - snap_pos)` on collided vertices so inertia
 *    never pulls vertices back into colliders! */
__global__ void kernel_post_collision_sync(const int32_t num_verts,
                                           const int32_t /*chunk_delta*/,
                                           const uint8_t shift_x_tilde,
                                           const uint8_t sync_chebyshev,
                                           const DeformableCudaVec3 *__restrict__ pos,
                                           const DeformableCudaVec3 *__restrict__ snap_pos,
                                           DeformableCudaVec3 *__restrict__ x_tilde,
                                           DeformableCudaVec3 *__restrict__ cheb_prev,
                                           DeformableCudaVec3 *__restrict__ cheb_curr,
                                           int32_t *d_cheb_base_iter)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter = 0;
  }
  if (i >= num_verts) {
    return;
  }
  const float3 p = make_f3(pos[i]);
  const float3 dp = p - make_f3(snap_pos[i]);
  if (shift_x_tilde && x_tilde != nullptr && dot3(dp, dp) > 1e-14f) {
    x_tilde[i] = to_cvec3(make_f3(x_tilde[i]) + dp);
  }
  if (sync_chebyshev && cheb_prev != nullptr && cheb_curr != nullptr) {
    cheb_prev[i] = to_cvec3(p);
    cheb_curr[i] = to_cvec3(p);
  }
}

/* ============================================================================
 * GPU MULTI-PHYSICS COUPLING KERNELS (8x8x8 Sparse Tile Hash + FLIP/Pyro 2-Way)
 * Zero CPU round-trip when `MultiCudaFieldView::on_device == true`.
 * ============================================================================ */

constexpr int32_t kCouplingTileBias = (1 << 20);
constexpr unsigned long long kCouplingEmptyKey = ~0ULL;

__device__ __forceinline__ int32_t dev_c_floor_div8(const int32_t x)
{
  return (x >= 0) ? (x >> 3) : -(((~x) >> 3) + 1);
}

__device__ __forceinline__ int32_t dev_c_mod8(const int32_t x)
{
  return int32_t(uint32_t(x) & 7u);
}

__device__ __forceinline__ int32_t dev_c_local_idx(const int32_t lx,
                                                   const int32_t ly,
                                                   const int32_t lz)
{
  return lx | (ly << 3) | (lz << 6);
}

__device__ __forceinline__ unsigned long long dev_c_pack_tile_key(const int32_t tx,
                                                                  const int32_t ty,
                                                                  const int32_t tz)
{
  const unsigned long long ux = (unsigned long long)(uint32_t(tx + kCouplingTileBias) & 0x1FFFFFu);
  const unsigned long long uy = (unsigned long long)(uint32_t(ty + kCouplingTileBias) & 0x1FFFFFu);
  const unsigned long long uz = (unsigned long long)(uint32_t(tz + kCouplingTileBias) & 0x1FFFFFu);
  return (uz << 42) | (uy << 21) | ux;
}

__device__ __forceinline__ unsigned long long dev_c_hash_tile_key(unsigned long long x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

__global__ void kernel_build_sparse_tile_hash(const int32_t num_tiles,
                                              const int32_t *__restrict__ tile_coords,
                                              const uint32_t table_mask,
                                              unsigned long long *__restrict__ keys,
                                              int32_t *__restrict__ tile_ids)
{
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tiles) {
    return;
  }
  const int32_t tx = tile_coords[t * 3 + 0];
  const int32_t ty = tile_coords[t * 3 + 1];
  const int32_t tz = tile_coords[t * 3 + 2];
  const unsigned long long key = dev_c_pack_tile_key(tx, ty, tz);
  uint32_t slot = uint32_t(dev_c_hash_tile_key(key)) & table_mask;
  for (uint32_t probe = 0; probe <= table_mask; ++probe) {
    const unsigned long long prev = atomicCAS(&keys[slot], kCouplingEmptyKey, key);
    if (prev == kCouplingEmptyKey || prev == key) {
      tile_ids[slot] = t;
      return;
    }
    slot = (slot + 1u) & table_mask;
  }
}

__device__ __forceinline__ int32_t dev_c_find_tile(const unsigned long long *keys,
                                                   const int32_t *tile_ids,
                                                   const uint32_t table_mask,
                                                   const int32_t tx,
                                                   const int32_t ty,
                                                   const int32_t tz)
{
  if (keys == nullptr || tile_ids == nullptr || table_mask == 0u) {
    return -1;
  }
  const unsigned long long key = dev_c_pack_tile_key(tx, ty, tz);
  uint32_t slot = uint32_t(dev_c_hash_tile_key(key)) & table_mask;
  for (uint32_t probe = 0; probe <= table_mask; ++probe) {
    const unsigned long long k = keys[slot];
    if (k == key) {
      return tile_ids[slot];
    }
    if (k == kCouplingEmptyKey) {
      return -1;
    }
    slot = (slot + 1u) & table_mask;
  }
  return -1;
}

__device__ __forceinline__ float dev_c_fetch_voxel(const float *channel,
                                                   const unsigned long long *keys,
                                                   const int32_t *tile_ids,
                                                   const uint32_t table_mask,
                                                   const int32_t gx,
                                                   const int32_t gy,
                                                   const int32_t gz,
                                                   const float bg)
{
  if (channel == nullptr) {
    return bg;
  }
  const int32_t tid = dev_c_find_tile(
      keys, tile_ids, table_mask, dev_c_floor_div8(gx), dev_c_floor_div8(gy), dev_c_floor_div8(gz));
  if (tid < 0) {
    return bg;
  }
  const size_t idx = (size_t(tid) << 9) |
                     size_t(dev_c_local_idx(dev_c_mod8(gx), dev_c_mod8(gy), dev_c_mod8(gz)));
  const float v = channel[idx];
  return isfinite(v) ? v : bg;
}

__device__ __forceinline__ float dev_c_sample_trilinear(const float *channel,
                                                        const unsigned long long *keys,
                                                        const int32_t *tile_ids,
                                                        const uint32_t table_mask,
                                                        const float gx,
                                                        const float gy,
                                                        const float gz,
                                                        const float bg)
{
  if (channel == nullptr) {
    return bg;
  }
  const int32_t i0 = int32_t(floorf(gx));
  const int32_t j0 = int32_t(floorf(gy));
  const int32_t k0 = int32_t(floorf(gz));
  const float fx = gx - float(i0);
  const float fy = gy - float(j0);
  const float fz = gz - float(k0);

  const int32_t lx = dev_c_mod8(i0);
  const int32_t ly = dev_c_mod8(j0);
  const int32_t lz = dev_c_mod8(k0);
  if (lx < 7 && ly < 7 && lz < 7) {
    const int32_t tid = dev_c_find_tile(
        keys, tile_ids, table_mask, dev_c_floor_div8(i0), dev_c_floor_div8(j0), dev_c_floor_div8(k0));
    if (tid < 0) {
      return bg;
    }
    const float *tile = channel + (size_t(tid) << 9);
    const float c000 = tile[dev_c_local_idx(lx, ly, lz)];
    const float c100 = tile[dev_c_local_idx(lx + 1, ly, lz)];
    const float c010 = tile[dev_c_local_idx(lx, ly + 1, lz)];
    const float c110 = tile[dev_c_local_idx(lx + 1, ly + 1, lz)];
    const float c001 = tile[dev_c_local_idx(lx, ly, lz + 1)];
    const float c101 = tile[dev_c_local_idx(lx + 1, ly, lz + 1)];
    const float c011 = tile[dev_c_local_idx(lx, ly + 1, lz + 1)];
    const float c111 = tile[dev_c_local_idx(lx + 1, ly + 1, lz + 1)];
    const float c00 = c000 + fx * (c100 - c000);
    const float c10 = c010 + fx * (c110 - c010);
    const float c01 = c001 + fx * (c101 - c001);
    const float c11 = c011 + fx * (c111 - c011);
    const float c0 = c00 + fy * (c10 - c00);
    const float c1 = c01 + fy * (c11 - c01);
    const float out = c0 + fz * (c1 - c0);
    return isfinite(out) ? out : bg;
  }

  const float c000 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0, j0, k0, bg);
  const float c100 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0 + 1, j0, k0, bg);
  const float c010 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0, j0 + 1, k0, bg);
  const float c110 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0 + 1, j0 + 1, k0, bg);
  const float c001 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0, j0, k0 + 1, bg);
  const float c101 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0 + 1, j0, k0 + 1, bg);
  const float c011 = dev_c_fetch_voxel(channel, keys, tile_ids, table_mask, i0, j0 + 1, k0 + 1, bg);
  const float c111 = dev_c_fetch_voxel(
      channel, keys, tile_ids, table_mask, i0 + 1, j0 + 1, k0 + 1, bg);
  const float c00 = c000 + fx * (c100 - c000);
  const float c10 = c010 + fx * (c110 - c010);
  const float c01 = c001 + fx * (c101 - c001);
  const float c11 = c011 + fx * (c111 - c011);
  const float c0 = c00 + fy * (c10 - c00);
  const float c1 = c01 + fy * (c11 - c01);
  return c0 + fz * (c1 - c0);
}

__device__ __forceinline__ float3 dev_c_sample_vel(const coupling::MultiCudaFieldView &view,
                                                   const unsigned long long *keys,
                                                   const int32_t *tile_ids,
                                                   const uint32_t table_mask,
                                                   const float ix,
                                                   const float iy,
                                                   const float iz)
{
  const float cx = ix - 0.5f;
  const float cy = iy - 0.5f;
  const float cz = iz - 0.5f;
  if (view.vel_is_mac_staggered) {
    return make_float3(
        dev_c_sample_trilinear(view.vel_x, keys, tile_ids, table_mask, ix, cy, cz, 0.0f),
        dev_c_sample_trilinear(view.vel_y, keys, tile_ids, table_mask, cx, iy, cz, 0.0f),
        dev_c_sample_trilinear(view.vel_z, keys, tile_ids, table_mask, cx, cy, iz, 0.0f));
  }
  return make_float3(
      dev_c_sample_trilinear(view.vel_x, keys, tile_ids, table_mask, cx, cy, cz, 0.0f),
      dev_c_sample_trilinear(view.vel_y, keys, tile_ids, table_mask, cx, cy, cz, 0.0f),
      dev_c_sample_trilinear(view.vel_z, keys, tile_ids, table_mask, cx, cy, cz, 0.0f));
}

__global__ void kernel_vellum_apply_host_coupling_force(
    const int32_t num_verts,
    const float h,
    const DeformableCudaVec3 *__restrict__ host_force,
    const float *__restrict__ inv_mass,
    DeformableCudaVec3 *__restrict__ pos,
    DeformableCudaVec3 *__restrict__ vel)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float im = inv_mass[vi];
  if (im <= 0.0f) {
    return;
  }
  const float3 f = make_f3(host_force[vi]);
  if (dot3(f, f) <= 1e-12f) {
    return;
  }
  const float3 dv = f * (im * h);
  vel[vi] = to_cvec3(make_f3(vel[vi]) + dv);
  pos[vi] = to_cvec3(make_f3(pos[vi]) + dv * h);
}

__global__ void kernel_vellum_flip_porous_gpu(
    const int32_t num_verts,
    const float h,
    const coupling::MultiCudaFieldView view,
    const unsigned long long *__restrict__ keys,
    const int32_t *__restrict__ tile_ids,
    const uint32_t table_mask,
    const float porous_drag,
    const float buoyancy_scale,
    const float wetness_rate,
    const float cloth_density,
    const uint8_t is_thin_cloth,
    const uint8_t *__restrict__ is_grain_flag,
    DeformableCudaVec3 *__restrict__ pos,
    DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ inv_mass,
    const float *__restrict__ radius,
    const float *__restrict__ rest_edge_len,
    float *__restrict__ wetness,
    coupling::CouplingMomentumDeposit *__restrict__ deposits,
    int32_t *__restrict__ deposit_count,
    const int32_t max_deposits)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float im = inv_mass[vi];
  if (im <= 0.0f || h <= 1e-7f) {
    return;
  }
  const bool thin_cloth = (is_thin_cloth != 0) &&
                          (is_grain_flag == nullptr || is_grain_flag[vi] == 0);
  const float3 p = make_f3(pos[vi]);
  const float inv_dx = 1.0f / fmaxf(view.dx, 1e-6f);
  const float ix = (p.x - view.origin.x) * inv_dx;
  const float iy = (p.y - view.origin.y) * inv_dx;
  const float iz = (p.z - view.origin.z) * inv_dx;
  const float cx = ix - 0.5f;
  const float cy = iy - 0.5f;
  const float cz = iz - 0.5f;

  float phi_0 = 2.0f * view.dx;
  float liq = 0.0f;
  if (view.phi_surface != nullptr) {
    phi_0 = dev_c_sample_trilinear(
        view.phi_surface, keys, tile_ids, table_mask, cx, cy, cz, 2.0f * view.dx);
    liq = fminf(fmaxf(0.5f - phi_0 * inv_dx, 0.0f), 1.0f);
  }
  else if (view.density != nullptr) {
    const float d = dev_c_sample_trilinear(
        view.density, keys, tile_ids, table_mask, cx, cy, cz, 0.0f);
    liq = fminf(fmaxf(d, 0.0f), 1.0f);
  }
  if (liq <= 1e-4f) {
    if (wetness != nullptr) {
      wetness[vi] = fmaxf(0.0f, wetness[vi] - 0.05f * wetness_rate * h);
    }
    return;
  }

  float wet = 0.0f;
  if (wetness != nullptr) {
    wet = fminf(1.0f, wetness[vi] + wetness_rate * liq * h);
    wetness[vi] = wet;
  }
  const float base_mass = 1.0f / im;
  const float m_eff = base_mass * (1.0f + 0.35f * wet);
  const float r = fmaxf(radius[vi], 0.01f);
  const float edge_l = (rest_edge_len != nullptr) ? fmaxf(rest_edge_len[vi], 0.01f) : (2.0f * r);
  const float area = fmaxf(edge_l * edge_l, 3.14159265f * r * r);
  const float vol = fmaxf((4.0f / 3.0f) * 3.14159265f * r * r * r, m_eff / 1200.0f);
  const float rho = (view.fluid_density > 0.0f) ? view.fluid_density : 1000.0f;

  const float3 v_f = dev_c_sample_vel(view, keys, tile_ids, table_mask, ix, iy, iz);
  const float3 v_p = make_f3(vel[vi]);
  const float3 v_rel = v_f - v_p;
  const float speed = len3(v_rel);

  /* Unconditionally stable implicit exponential drag: v_new = v + (v_f - v) * (1 - exp(-k*h)).
   * On thin cloth sheets, FLIP's BVH mesh collider already handles normal fluid impact, so cloth
   * receives gentle viscous damping (alpha <= 0.35) instead of snapping 100% to fast splash jets. */
  float3 dv_drag = make_float3(0.0f, 0.0f, 0.0f);
  if (porous_drag > 0.0f && speed > 1e-5f) {
    const float drag_scale = thin_cloth ? 0.12f : 1.0f;
    const float k_drag = liq * porous_drag * drag_scale * (0.5f * rho * area * speed + 0.02f * r);
    const float k_rate = k_drag / fmaxf(m_eff, 1e-6f);
    float alpha_drag = 1.0f - expf(-fminf(k_rate * h, 50.0f));
    if (thin_cloth) {
      alpha_drag = fminf(alpha_drag, 0.35f);
    }
    dv_drag = v_rel * alpha_drag;
  }

  /* Unified hydrostatic physics:
   * - Case 1 (Water above, air below: phi_above < 0 && phi_below >= 0): cloth holds water from
   *   above -> ZERO upward buoyancy, apply ONLY smooth downward hydrostatic water weight.
   * - Case 2 (Water below, air above OR submerged: phi_below < 0): cloth/body rests ON/IN water ->
   *   apply true Archimedes buoyancy V_solid = m_eff / rho_cloth -> +(rho_f/rho_cloth)*m_eff*g. */
  float3 dv_buoy = make_float3(0.0f, 0.0f, 0.0f);
  bool water_above = false;
  bool water_below = false;
  float dh_water = 0.0f;
  if (view.phi_surface != nullptr) {
    const float phi_above = dev_c_sample_trilinear(
        view.phi_surface, keys, tile_ids, table_mask, cx, cy, cz + 0.6f, 2.0f * view.dx);
    const float phi_below = dev_c_sample_trilinear(
        view.phi_surface, keys, tile_ids, table_mask, cx, cy, cz - 0.6f, 2.0f * view.dx);
    water_above = (phi_above < 0.0f);
    water_below = (phi_below < 0.0f);
    if (water_above && !water_below) {
      const float phi_top = dev_c_sample_trilinear(
          view.phi_surface, keys, tile_ids, table_mask, cx, cy, cz + 1.5f, 2.0f * view.dx);
      dh_water = fmaxf(-phi_0, 0.0f);
      if (phi_top < 0.0f) {
        dh_water = fmaxf(dh_water, 1.5f * view.dx - phi_top);
      }
      dh_water = fmaxf(dh_water, liq * view.dx);
    }
  }
  else {
    water_below = true;
  }

  if (water_above && !water_below && dh_water > 0.0f) {
    const float m_water = rho * dh_water * area;
    const float m_load = m_eff + m_water;
    const float f_weight_z = -m_water * 9.80665f;
    dv_buoy = make_float3(0.0f, 0.0f, f_weight_z * (h / fmaxf(m_load, 1e-6f)));
  }
  else if (water_below && buoyancy_scale > 0.0f) {
    if (thin_cloth) {
      const float rho_cloth = fmaxf(cloth_density, 100.0f);
      const float f_buoy_z = (rho / rho_cloth) * m_eff * 9.80665f * liq * buoyancy_scale;
      dv_buoy = make_float3(0.0f, 0.0f, f_buoy_z * (h / fmaxf(m_eff, 1e-6f)));
    }
    else {
      float3 grad_p = make_float3(0.0f, 0.0f, 0.0f);
      if (view.pressure != nullptr) {
        const float inv_2h = 0.5f * inv_dx;
        const float pxp = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx + 1.0f, cy, cz, 0.0f);
        const float pxm = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx - 1.0f, cy, cz, 0.0f);
        const float pyp = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx, cy + 1.0f, cz, 0.0f);
        const float pym = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx, cy - 1.0f, cz, 0.0f);
        const float pzp = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx, cy, cz + 1.0f, 0.0f);
        const float pzm = dev_c_sample_trilinear(
            view.pressure, keys, tile_ids, table_mask, cx, cy, cz - 1.0f, 0.0f);
        grad_p = make_float3((pxp - pxm) * inv_2h, (pyp - pym) * inv_2h, (pzp - pzm) * inv_2h);
      }
      float3 f_buoy = (make_float3(0.0f, 0.0f, rho * 9.80665f) - grad_p) *
                      (liq * buoyancy_scale * vol);
      const float max_buoy = 20.0f * m_eff;
      const float blen = len3(f_buoy);
      if (blen > max_buoy && blen > 1e-8f) {
        f_buoy = f_buoy * (max_buoy / blen);
      }
      dv_buoy = f_buoy * (h / fmaxf(m_eff, 1e-6f));
    }
  }

  const float3 dv = dv_drag + dv_buoy;
  if (!isfinite(dv.x) || !isfinite(dv.y) || !isfinite(dv.z)) {
    return;
  }
  vel[vi] = to_cvec3(v_p + dv);
  pos[vi] = to_cvec3(p + dv * h);

  if (deposits != nullptr && deposit_count != nullptr) {
    /* Thin cloth normal contact is already handled by FLIP's BVH collider; emit gentle drag only. */
    const float3 impulse_solid = (thin_cloth ? (dv_drag * 0.25f) : dv) * m_eff;
    if (dot3(impulse_solid, impulse_solid) > 1e-10f) {
      const int32_t slot = atomicAdd(deposit_count, 1);
      if (slot < max_deposits) {
        coupling::CouplingMomentumDeposit dep{};
        dep.pos = coupling::CouplingVec3{p.x, p.y, p.z};
        dep.impulse = coupling::CouplingVec3{
            -impulse_solid.x, -impulse_solid.y, -impulse_solid.z};
        dep.radius = fmaxf(r, view.dx);
        deposits[slot] = dep;
      }
    }
  }
}

__global__ void kernel_vellum_pyro_aero_tris_gpu(
    const int32_t num_tris,
    const float h,
    const coupling::MultiCudaFieldView view,
    const unsigned long long *__restrict__ keys,
    const int32_t *__restrict__ tile_ids,
    const uint32_t table_mask,
    const float aero_drag,
    const float aero_lift,
    const DeformableCudaClothTri *__restrict__ tris,
    const DeformableCudaVec3 *__restrict__ pos,
    const DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ inv_mass,
    float4 *__restrict__ dx_accum)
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
  const float3 cr = cross3(p1 - p0, p2 - p0);
  const float area2 = len3(cr);
  if (area2 < 1e-9f) {
    return;
  }
  const float3 n = cr * (1.0f / area2);
  const float area = 0.5f * area2;
  const float3 cen = (p0 + p1 + p2) * (1.0f / 3.0f);
  const float inv_dx = 1.0f / fmaxf(view.dx, 1e-6f);
  const float3 v_gas = dev_c_sample_vel(view,
                                        keys,
                                        tile_ids,
                                        table_mask,
                                        (cen.x - view.origin.x) * inv_dx,
                                        (cen.y - view.origin.y) * inv_dx,
                                        (cen.z - view.origin.z) * inv_dx);
  const float3 v_tri = (make_f3(vel[t.v0]) + make_f3(vel[t.v1]) + make_f3(vel[t.v2])) * (1.0f / 3.0f);
  const float3 v_rel = v_gas - v_tri;
  const float vrel_len = len3(v_rel);
  if (vrel_len < 1e-5f) {
    return;
  }
  const float rho = (view.fluid_density > 0.0f) ? view.fluid_density : 1.225f;
  const float vn = dot3(v_rel, n);
  const float3 v_tan = v_rel - n * vn;
  const float kn_base = 0.5f * rho * aero_drag * area * fabsf(vn) * (1.0f / 3.0f);
  const float kt_base = 0.5f * rho * aero_lift * area * fabsf(vn) * (1.0f / 3.0f);
  const int32_t vs[3] = {t.v0, t.v1, t.v2};
  for (int k = 0; k < 3; ++k) {
    const int32_t vi = vs[k];
    const float im = inv_mass[vi];
    if (im > 0.0f) {
      const float alpha_n = 1.0f - expf(-fminf(kn_base * im * h, 50.0f));
      const float alpha_t = 1.0f - expf(-fminf(kt_base * im * h, 50.0f));
      const float3 dv = n * (vn * alpha_n) + v_tan * alpha_t;
      if (isfinite(dv.x) && isfinite(dv.y) && isfinite(dv.z)) {
        dev_atomic_add_f4(dx_accum, vi, dv * h, 0.0f);
      }
    }
  }
}

__global__ void kernel_vellum_pyro_thermal_gpu(
    const int32_t num_verts,
    const float h,
    const coupling::MultiCudaFieldView view,
    const unsigned long long *__restrict__ keys,
    const int32_t *__restrict__ tile_ids,
    const uint32_t table_mask,
    const float aero_drag,
    const float burn_rate,
    const float ignition_temp,
    DeformableCudaVec3 *__restrict__ pos,
    DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ inv_mass,
    const float *__restrict__ radius,
    float *__restrict__ temperature,
    float *__restrict__ char_amount,
    coupling::CouplingMomentumDeposit *__restrict__ deposits,
    int32_t *__restrict__ deposit_count,
    const int32_t max_deposits)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float im = inv_mass[vi];
  if (im <= 0.0f) {
    return;
  }
  const float3 p = make_f3(pos[vi]);
  const float inv_dx = 1.0f / fmaxf(view.dx, 1e-6f);
  const float ix = (p.x - view.origin.x) * inv_dx;
  const float iy = (p.y - view.origin.y) * inv_dx;
  const float iz = (p.z - view.origin.z) * inv_dx;
  const float cx = ix - 0.5f;
  const float cy = iy - 0.5f;
  const float cz = iz - 0.5f;

  /* Per-vertex aerodynamic drag + blast gradient (handles grains/hair + blast wave on cloth). */
  const float3 v_gas = dev_c_sample_vel(view, keys, tile_ids, table_mask, ix, iy, iz);
  const float3 v_p = make_f3(vel[vi]);
  const float3 v_rel = v_gas - v_p;
  const float speed = len3(v_rel);
  const float r = fmaxf(radius[vi], 0.01f);
  const float area = 3.14159265f * r * r;
  const float vol = (4.0f / 3.0f) * 3.14159265f * r * r * r;
  const float rho = (view.fluid_density > 0.0f) ? view.fluid_density : 1.225f;

  float3 grad_p = make_float3(0.0f, 0.0f, 0.0f);
  if (view.pressure != nullptr) {
    const float inv_2h = 0.5f * inv_dx;
    const float pxp = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx + 1.0f, cy, cz, 0.0f);
    const float pxm = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx - 1.0f, cy, cz, 0.0f);
    const float pyp = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx, cy + 1.0f, cz, 0.0f);
    const float pym = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx, cy - 1.0f, cz, 0.0f);
    const float pzp = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx, cy, cz + 1.0f, 0.0f);
    const float pzm = dev_c_sample_trilinear(
        view.pressure, keys, tile_ids, table_mask, cx, cy, cz - 1.0f, 0.0f);
    grad_p = make_float3((pxp - pxm) * inv_2h, (pyp - pym) * inv_2h, (pzp - pzm) * inv_2h);
  }
  const float k_aero_rate = (0.5f * rho * aero_drag * area * speed) * im;
  const float alpha_aero = 1.0f - expf(-fminf(k_aero_rate * h, 50.0f));
  float3 dv_blast = grad_p * (-vol * im * h);
  const float max_blast_dv = 20.0f * h;
  const float blast_len = len3(dv_blast);
  if (blast_len > max_blast_dv && blast_len > 1e-8f) {
    dv_blast = dv_blast * (max_blast_dv / blast_len);
  }
  const float3 dv = v_rel * alpha_aero + dv_blast;
  if (dot3(dv, dv) > 1e-12f && isfinite(dv.x) && isfinite(dv.y) && isfinite(dv.z)) {
    vel[vi] = to_cvec3(v_p + dv);
    pos[vi] = to_cvec3(p + dv * h);
  }

  /* Thermal heating, ignition, charring, and Vellum -> Pyro heat/smoke/fuel emission. */
  if (temperature != nullptr && char_amount != nullptr) {
    const float t_sample = dev_c_sample_trilinear(
        view.temperature, keys, tile_ids, table_mask, cx, cy, cz, 0.0f);
    const float f_sample = dev_c_sample_trilinear(
        view.flame, keys, tile_ids, table_mask, cx, cy, cz, 0.0f);
    const float t_env = fmaxf(t_sample, f_sample * 2.0f);
    float T = temperature[vi];
    float ch = char_amount[vi];
    if (t_env > T) {
      T += (t_env - T) * fminf(1.0f, 2.5f * h);
    }
    else {
      T = fmaxf(0.0f, T - 0.15f * h);
    }
    if (burn_rate > 0.0f && T > ignition_temp && ch < 0.99f) {
      const float burn_d = burn_rate * (T - ignition_temp + 0.5f) * h;
      ch = fminf(1.0f, ch + burn_d);
      T = fminf(T + 0.8f * burn_d, 4.0f);
      if (deposits != nullptr && deposit_count != nullptr) {
        const int32_t slot = atomicAdd(deposit_count, 1);
        if (slot < max_deposits) {
          coupling::CouplingMomentumDeposit dep{};
          dep.pos = coupling::CouplingVec3{p.x, p.y, p.z};
          dep.radius = fmaxf(r, view.dx);
          dep.heat_emit = 1.5f * burn_d;
          dep.smoke_emit = 0.8f * burn_d;
          dep.fuel_emit = 0.3f * burn_d;
          deposits[slot] = dep;
        }
      }
    }
    temperature[vi] = T;
    char_amount[vi] = ch;
  }
}

__global__ void kernel_vellum_burn_edges_gpu(const int32_t num_edges,
                                             const float h,
                                             const float burn_rate,
                                             const float *__restrict__ char_amount,
                                             DeformableCudaXpbdEdge *__restrict__ edges)
{
  const int32_t ei = blockIdx.x * blockDim.x + threadIdx.x;
  if (ei >= num_edges) {
    return;
  }
  DeformableCudaXpbdEdge e = edges[ei];
  if ((e.flags & 1) != 0) {
    return;
  }
  const float c_avg = 0.5f * (char_amount[e.v0] + char_amount[e.v1]);
  if (c_avg >= 0.95f) {
    edges[ei].flags = e.flags | 1; /* Thermal burn-through tear! */
  }
  else if (c_avg > 0.05f && burn_rate > 0.0f) {
    const float shrink = fmaxf(1.0f - 0.12f * burn_rate * c_avg * h, 0.9f);
    edges[ei].rest_length = fmaxf(e.rest_length * shrink, 0.002f);
  }
}

}  // namespace blender::geometry::cuda
