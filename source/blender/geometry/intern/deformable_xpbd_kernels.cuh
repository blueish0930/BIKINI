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

#include <cooperative_groups.h>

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
    float4 dq;
    if (w < 0.05f) {
      /* Fast Padé small-angle quaternion update (error < 1e-6, zero sinf/cosf ALU stall!). */
      dq = make_float4(omega.x * 0.5f, omega.y * 0.5f, omega.z * 0.5f, 1.0f);
    }
    else {
      const float half_w = 0.5f * w;
      const float s = sinf(half_w) / w;
      dq = make_float4(omega.x * s, omega.y * s, omega.z * s, cosf(half_w));
    }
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
                                      float4 *pos_im,
                                      float4 *prev_r,
                                      DeformableCudaVec3 *plast_pos,
                                      DeformableCudaVec3 *vel,
                                      DeformableCudaVec3 *prev_vel,
                                      DeformableCudaVec3 *vlast_vel,
                                      const float *inv_mass,
                                      const float *damping,
                                      uint8_t *fallback,
                                      uint8_t *in_contact,
                                      const float substep_t = 1.0f,
                                      float *d_substep_t_out = nullptr,
                                      const DeformableCudaFrameParams *d_frame_params = nullptr,
                                      const int32_t sub_idx = 0)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_substep_t_out != nullptr) {
    *d_substep_t_out = substep_t;
  }
  if (i >= num_verts) {
    return;
  }

  const float eff_sub_sim_time =
      (d_frame_params != nullptr) ? (d_frame_params->sim_time + float(sub_idx) * h) : sub_sim_time;
  const int32_t eff_sub_counter =
      (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                    substep_counter;

  const float4 p_cur_im = pos_im[i];
  const float3 p_cur = make_f3(p_cur_im);
  const float4 p_prev_r = prev_r[i];
  const float3 p_prev_old = make_f3(p_prev_r);
  const float3 v_cur = make_f3(vel[i]);
  const float3 v_prev_old = make_f3(prev_vel[i]);

  /* Shift history buffers (matches Houdini DOP vellumsolver substep start). */
  plast_pos[i] = to_cvec3(p_prev_old);
  prev_r[i] = make_float4(p_cur.x, p_cur.y, p_cur.z, p_prev_r.w);
  vlast_vel[i] = to_cvec3(v_prev_old);
  prev_vel[i] = to_cvec3(v_cur);
  in_contact[i] = 0;

  const float im = inv_mass[i];
  if (im <= 0.0f) {
    pos_im[i] = make_float4(p_cur.x, p_cur.y, p_cur.z, 0.0f);
    fallback[i] = 1;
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
    const float px = p_cur.x * params.turbulence_scale + eff_sub_sim_time * params.turbulence_speed;
    const float py =
        p_cur.y * params.turbulence_scale - 0.7f * eff_sub_sim_time * params.turbulence_speed;
    const float pz =
        p_cur.z * params.turbulence_scale + 0.5f * eff_sub_sim_time * params.turbulence_speed;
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
      const float px = p_cur.x * f.scale + eff_sub_sim_time * f.speed;
      const float py = p_cur.y * f.scale - 0.7f * eff_sub_sim_time * f.speed;
      const float pz = p_cur.z * f.scale + 0.5f * eff_sub_sim_time * f.speed;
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
    else if (f.kind == 6) {
      /* Tag-filtered subset Wind (vec = wind_velocity, strength = air_drag). */
      const float3 wind = make_f3(f.vec);
      const float3 v_rel = v - wind;
      const float drag_k = fmaxf(f.strength * fall, 0.0f);
      if (drag_k > 0.0f) {
        const float scale = 1.0f / (1.0f + drag_k * len3(v_rel) * h);
        v = wind + v_rel * scale;
      }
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
  if (params.second_order_integration && eff_sub_counter > 0 && fallback[i] == 0) {
    const float3 dvdt = v - v_cur;
    const float3 newv = v_cur * (4.0f / 3.0f) - v_prev_old * (1.0f / 3.0f) + dvdt * (2.0f / 3.0f);
    p_next = p_cur * (4.0f / 3.0f) - p_prev_old * (1.0f / 3.0f) + newv * (2.0f * h / 3.0f);
  }
  else {
    p_next = p_cur + v * h;
  }

  vel[i] = to_cvec3(v);
  pos_im[i] = make_float4(p_next.x, p_next.y, p_next.z, im);
  /* NOTE: Do NOT clear fallback[i] here! kernel_xpbd_calc_v reads fallback[i] to avoid BDF2
   * differentiating across topology_dirty/state_dirty resets or pre-collision plast_pos kinks,
   * and updates fallback[i] AFTER computing v_out. */
}

__device__ __forceinline__ void dev_xpbd_aero_wind_tri(const int32_t v0,
                                                       const int32_t v1,
                                                       const int32_t v2,
                                                       const float weight,
                                                       const float h,
                                                       const DeformableCudaParams &params,
                                                       const float4 *__restrict__ pos_im,
                                                       const DeformableCudaVec3 *__restrict__ vel,
                                                       float4 *__restrict__ dx_accum)
{
  const float4 p0_im = pos_im[v0];
  const float4 p1_im = pos_im[v1];
  const float4 p2_im = pos_im[v2];
  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
  const float3 p2 = make_f3(p2_im);
  const float3 cr = cross3(p1 - p0, p2 - p0);
  const float area2 = len3(cr);
  if (area2 < 1e-9f) {
    return;
  }
  const float3 n = cr * (1.0f / area2);
  const float area = 0.5f * area2 * weight;
  const float3 v_tri = (make_f3(vel[v0]) + make_f3(vel[v1]) + make_f3(vel[v2])) * (1.0f / 3.0f);
  const float3 v_rel = make_f3(params.wind_velocity) - v_tri;
  const float vrel_len = len3(v_rel);
  if (vrel_len < 1e-6f) {
    return;
  }
  const float vn = dot3(v_rel, n);
  const float3 f_drag = n * (params.air_drag * area * vn * fabsf(vn));
  const float3 f_lift = (v_rel - n * vn) * (params.air_lift * area * fabsf(vn));
  const float3 f_v = (f_drag + f_lift) * (1.0f / 3.0f);
  /* Account for ~6 triangles sharing a vertex so total aero impulse never overshoots v_rel. */
  const float max_dv = 0.08f * weight * vrel_len;
  const int32_t vs[3] = {v0, v1, v2};
  const float ims[3] = {p0_im.w, p1_im.w, p2_im.w};
  for (int k = 0; k < 3; ++k) {
    const int32_t vi = vs[k];
    const float im = ims[k];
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

__global__ void kernel_xpbd_aero_wind(const int32_t num_tris,
                                      const float h,
                                      const DeformableCudaParams params,
                                      const DeformableCudaClothTri *__restrict__ tris,
                                      const float4 *__restrict__ pos_im,
                                      const DeformableCudaVec3 *__restrict__ vel,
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
  /* D4-symmetric quad dual-triangulation average (0.5x '/' tri + 0.5x '\' tri) eliminates
   * left-vs-right wind/drag asymmetry on quad cloth grids. */
  const int32_t qp = (t.flags >> 2) & 3;
  if (qp == 1 && (ti + 1) < num_tris) {
    const DeformableCudaClothTri tn = tris[ti + 1];
    if (((tn.flags & 3) == 0) && (((tn.flags >> 2) & 3) == 2) && tn.v0 == t.v0 && tn.v1 == t.v2) {
      dev_xpbd_aero_wind_tri(t.v0, t.v1, t.v2, 0.5f, h, params, pos_im, vel, dx_accum);
      dev_xpbd_aero_wind_tri(t.v1, t.v2, tn.v2, 0.5f, h, params, pos_im, vel, dx_accum);
      return;
    }
  }
  else if (qp == 2 && ti > 0) {
    const DeformableCudaClothTri tp = tris[ti - 1];
    if (((tp.flags & 3) == 0) && (((tp.flags >> 2) & 3) == 1) && t.v0 == tp.v0 && t.v1 == tp.v2) {
      dev_xpbd_aero_wind_tri(t.v0, t.v1, t.v2, 0.5f, h, params, pos_im, vel, dx_accum);
      dev_xpbd_aero_wind_tri(t.v2, t.v0, tp.v1, 0.5f, h, params, pos_im, vel, dx_accum);
      return;
    }
  }
  dev_xpbd_aero_wind_tri(t.v0, t.v1, t.v2, 1.0f, h, params, pos_im, vel, dx_accum);
}

__global__ void kernel_xpbd_aero_wind_rods(const int32_t num_rods,
                                           const float h,
                                           const DeformableCudaParams params,
                                           const DeformableCudaRod *__restrict__ rods,
                                           const float4 *__restrict__ pos_im,
                                           const DeformableCudaVec3 *__restrict__ vel,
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
  const float4 p0_im = pos_im[seg.v0];
  const float4 p1_im = pos_im[seg.v1];
  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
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
  /* Account for 2 rod segments sharing an interior vertex so impulse never overshoots v_rel. */
  const float max_dv = 0.25f * vrel_len;
  const int32_t vs[2] = {seg.v0, seg.v1};
  const float ims[2] = {p0_im.w, p1_im.w};
  for (int k = 0; k < 2; ++k) {
    const int32_t vi = vs[k];
    const float im = ims[k];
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

__global__ void kernel_xpbd_apply_raw_dx(
    const int32_t num_verts,
    float4 *__restrict__ pos_im,
    float4 *__restrict__ dx_accum,
    DeformableCudaVec3 *__restrict__ x_tilde_opt = nullptr,
    const uint8_t *__restrict__ fallback = nullptr,
    const uint8_t bdf2_enabled = 0,
    const DeformableCudaFrameParams *d_frame_params = nullptr,
    const int32_t sub_idx = 0,
    const int32_t substep_counter = 0)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 acc = dx_accum[vi];
  if (acc.x != 0.0f || acc.y != 0.0f || acc.z != 0.0f) {
    const int32_t eff_sub_counter =
        (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                      substep_counter;
    /* Under BDF2, calc_v differentiates position with factor 3/(2h), so a velocity impulse dv
     * corresponds to position shift (2/3)*dv*h rather than dv*h (avoids 1.5x wind overshoot). */
    const bool use_bdf2 =
        (bdf2_enabled != 0) && (eff_sub_counter > 0) && (fallback == nullptr || fallback[vi] == 0);
    const float pos_scale = use_bdf2 ? (2.0f / 3.0f) : 1.0f;
    const float3 d = make_float3(acc.x, acc.y, acc.z) * pos_scale;
    const float4 p = pos_im[vi];
    pos_im[vi] = make_float4(p.x + d.x, p.y + d.y, p.z + d.z, p.w);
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
    float *__restrict__ L_edge_stretch,
    float *__restrict__ L_edge_compress,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dP_accum)
{
  const DeformableCudaXpbdEdge e = edges[idx];
  if (e.flags & 1) {
    return;
  }
  if constexpr (JACOBI_MODE) {
    /* Skip tension-only cloth quad diagonals (flags 16 & 32, compress_stiffness == 0) in Section 5
     * Jacobi smoothing so valence averaging stays 100% left-right symmetric and never drags sharp
     * low-bend creases across adjacent triangles! */
    if ((e.flags & (16 | 32)) != 0 && e.compress_stiffness == 0.0f) {
      return;
    }
  }
  const float4 p0_im = pos_im[e.v0];
  const float4 p1_im = pos_im[e.v1];
  const float w0 = p0_im.w;
  const float w1 = p1_im.w;
  const float wsum = w0 + w1;
  if (wsum <= 0.0f) {
    return;
  }
  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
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

  /* Separate compression stiffness band (contiguous 4B-stride L_edge_stretch / L_edge_compress!). */
  const bool use_comp = (C < 0.0f && e.compress_stiffness >= 0.0f);
  const float kstiff = use_comp ? e.compress_stiffness : e.stiffness;
  if (kstiff <= 0.0f) {
    return;
  }

  float *L_arr = use_comp ? L_edge_compress : L_edge_stretch;
  const float l = L_arr[idx];
  const float alpha = 1.0f / (kstiff * h * h);
  n = n * inv_d;

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (e.damping_ratio > 0.0f) {
    const float g_raw = e.damping_ratio / h;
    const float3 prev0 = make_f3(prev_r[e.v0]);
    const float3 prev1 = make_f3(prev_r[e.v1]);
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
      const float3 np0 = p0 + dp * w0;
      pos_im[e.v0] = make_float4(np0.x, np0.y, np0.z, w0);
    }
    if (w1 > 0.0f) {
      const float3 np1 = p1 - dp * w1;
      pos_im[e.v1] = make_float4(np1.x, np1.y, np1.z, w1);
    }
    L_arr[idx] = l + dL;
  }
}

template<bool JACOBI_MODE>
__global__ __launch_bounds__(256) void kernel_xpbd_distance_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge_stretch,
    float *__restrict__ L_edge_compress,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dP_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_distance<JACOBI_MODE>(
      c_start + tid, h, edges, L_edge_stretch, L_edge_compress, pos_im, prev_r, dP_accum);
}

/** Single-CTA cooperative multi-color distance sweep for low-count meshes (max_batch <= 512). */
__global__ __launch_bounds__(512) void kernel_xpbd_distance_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdEdge *__restrict__ edges,
    float *__restrict__ L_edge_stretch,
    float *__restrict__ L_edge_compress,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const uint8_t reverse_order = 0)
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
      dev_xpbd_solve_single_distance<false>(
          idx, h, edges, L_edge_stretch, L_edge_compress, pos_im, prev_r, nullptr);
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
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r)
{
  const DeformableCudaXpbdBend b = bends[idx];
  if (!b.active || b.stiffness <= 0.0f) {
    return;
  }

  const float4 p0_im = pos_im[b.v0];
  const float4 p1_im = pos_im[b.v1];
  const float4 p2_im = pos_im[b.v2];
  const float4 p3_im = pos_im[b.v3];
  const float w0 = p0_im.w;
  const float w1 = p1_im.w;
  const float w2 = p2_im.w;
  const float w3 = p3_im.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
  const float3 p2 = make_f3(p2_im);
  const float3 p3 = make_f3(p3_im);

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

  /* Smoothly signed exact gradient of phi = atan2f(sin_phi, cos_phi) across phi = 0
   * (no discontinuous sign flip that corrupts L_bend compliance!). */
  const float3 grad0 = n1 * elen;
  const float3 grad1 = n2 * elen;
  const float3 grad2 = n1 * (dot3(p0 - p3, e) * invElen) + n2 * (dot3(p1 - p3, e) * invElen);
  const float3 grad3 = -(grad0 + grad1 + grad2);

  const float wsum = w0 * dot3(grad0, grad0) + w1 * dot3(grad1, grad1) + w2 * dot3(grad2, grad2) +
                     w3 * dot3(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / (b.stiffness * h * h);
  /* Full-precision atan2f + branchless wrap (skip wrap on flat cloth where rest_angle == 0). */
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = (b.rest_angle_rad == 0.0f) ? phi : dev_wrap_angle(phi - b.rest_angle_rad);

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / h;
    dsum = g_raw * (dot3(grad0, p0 - make_f3(prev_r[b.v0])) +
                    dot3(grad1, p1 - make_f3(prev_r[b.v1])) +
                    dot3(grad2, p2 - make_f3(prev_r[b.v2])) +
                    dot3(grad3, p3 - make_f3(prev_r[b.v3])));
    gamma = 1.0f + g_raw;
  }

  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);

  if (w0 > 0.0f) {
    const float3 np = p0 + grad0 * (dL * w0);
    pos_im[b.v0] = make_float4(np.x, np.y, np.z, w0);
  }
  if (w1 > 0.0f) {
    const float3 np = p1 + grad1 * (dL * w1);
    pos_im[b.v1] = make_float4(np.x, np.y, np.z, w1);
  }
  if (w2 > 0.0f) {
    const float3 np = p2 + grad2 * (dL * w2);
    pos_im[b.v2] = make_float4(np.x, np.y, np.z, w2);
  }
  if (w3 > 0.0f) {
    const float3 np = p3 + grad3 * (dL * w3);
    pos_im[b.v3] = make_float4(np.x, np.y, np.z, w3);
  }
  L_bend[idx] = l + dL;
}

__global__ __launch_bounds__(128, 8) void kernel_xpbd_bend_color(
    const int32_t c_start,
    const int32_t c_count,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_bend_gs(c_start + tid, h, bends, L_bend, pos_im, prev_r);
}

/** Single-CTA cooperative multi-color bend sweep for small/medium meshes (max_batch <= 512). */
__global__ __launch_bounds__(512) void kernel_xpbd_bend_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const uint8_t reverse_order = 0)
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
      dev_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, pos_im, prev_r);
    }
    __syncthreads();
  }
}

/** Single-launch FP32 Jacobi XPBD Bend fallback (for ultra-high-valence meshes with >32 bend colors). */
__global__ __launch_bounds__(128, 8) void kernel_xpbd_bend_jacobi(
    const int32_t num_bends,
    const float h,
    const DeformableCudaXpbdBend *__restrict__ bends,
    float *__restrict__ L_bend,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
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
  const float4 p0_im = pos_im[b.v0];
  const float4 p1_im = pos_im[b.v1];
  const float4 p2_im = pos_im[b.v2];
  const float4 p3_im = pos_im[b.v3];
  const float w0 = p0_im.w;
  const float w1 = p1_im.w;
  const float w2 = p2_im.w;
  const float w3 = p3_im.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }
  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
  const float3 p2 = make_f3(p2_im);
  const float3 p3 = make_f3(p3_im);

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

  const float3 grad0 = n1 * elen;
  const float3 grad1 = n2 * elen;
  const float3 grad2 = n1 * (dot3(p0 - p3, e) * invElen) + n2 * (dot3(p1 - p3, e) * invElen);
  const float3 grad3 = -(grad0 + grad1 + grad2);

  const float wsum = w0 * dot3(grad0, grad0) + w1 * dot3(grad1, grad1) + w2 * dot3(grad2, grad2) +
                     w3 * dot3(grad3, grad3);
  if (wsum <= 1e-14f) {
    return;
  }

  const float alpha = 1.0f / (b.stiffness * h * h);
  const float phi = atan2f(sin_phi, cos_phi);
  const float C = (b.rest_angle_rad == 0.0f) ? phi : dev_wrap_angle(phi - b.rest_angle_rad);

  float dsum = 0.0f;
  float gamma = 1.0f;
  if (b.damping_ratio > 0.0f) {
    const float g_raw = b.damping_ratio / h;
    dsum = g_raw * (dot3(grad0, p0 - make_f3(prev_r[b.v0])) +
                    dot3(grad1, p1 - make_f3(prev_r[b.v1])) +
                    dot3(grad2, p2 - make_f3(prev_r[b.v2])) +
                    dot3(grad3, p3 - make_f3(prev_r[b.v3])));
    gamma = 1.0f + g_raw;
  }
  const float l = L_bend[idx];
  const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
  /* Scale dual increment consistently with Jacobi vertex-valence averaging (~1/4). */
  L_bend[idx] = l + dL * 0.25f;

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
                                              float4 *__restrict__ pos_im,
                                              float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    const float4 p = pos_im[i];
    if (p.w > 0.0f) {
      /* Exact Jacobi convex average (1/valence) keeps spectral radius <= 1 on stiff bends. */
      const float inv_w = (acc.w > 1.0f) ? (1.0f / acc.w) : 1.0f;
      const float3 dp = make_float3(acc.x, acc.y, acc.z) * inv_w;
      const float dl = len3(dp);
      const float s = (dl > 0.02f) ? (0.02f / dl) : 1.0f;
      pos_im[i] = make_float4(p.x + dp.x * s, p.y + dp.y * s, p.z + dp.z * s, p.w);
    }
    dP_accum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

/* -------------------------------------------------------------------- */
/** 4. Exact Houdini TETARAPNORMVOL XPBD (pbd_constraints.cl:1773-1971) */

__global__ void kernel_xpbd_init_tet_rotations(const int32_t num_tets,
                                               const DeformableCudaXpbdTet *tets,
                                               const float4 *pos_im,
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
  const float3 p0 = make_f3(pos_im[t.v0]);
  const float3 p1 = make_f3(pos_im[t.v1]);
  const float3 p2 = make_f3(pos_im[t.v2]);
  const float3 p3 = make_f3(pos_im[t.v3]);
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
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dP_accum)
{
  const DeformableCudaXpbdTet t = tets[idx];
  if ((t.flags & 1) || t.rest_volume <= 1e-10f || t.stiffness <= 0.0f) {
    return;
  }

  const float4 p0_im = pos_im[t.v0];
  const float4 p1_im = pos_im[t.v1];
  const float4 p2_im = pos_im[t.v2];
  const float4 p3_im = pos_im[t.v3];
  const float w0 = p0_im.w;
  const float w1 = p1_im.w;
  const float w2 = p2_im.w;
  const float w3 = p3_im.w;
  if (w0 + w1 + w2 + w3 <= 0.0f) {
    return;
  }

  float3 p0 = make_f3(p0_im);
  float3 p1 = make_f3(p1_im);
  float3 p2 = make_f3(p2_im);
  float3 p3 = make_f3(p3_im);

  const DevMat3Row Ds = dev_mat3_from_cols(p0 - p3, p1 - p3, p2 - p3);
  const DevMat3Row Dminv = dev_mat3_load9(t.dm_inv);
  const DevMat3Row F = dev_mat3_mul(Ds, Dminv);

  /* 3 warm-started Mueller polar iterations track sudden impact rotations without lag! */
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

  const float salpha = 1.0f / (fmaxf(t.stiffness, 1e-4f) * t.rest_volume * h * h);
  const float valpha = coupled_vol ? ((t.vol_stiffness >= 1e30f) ? 0.0f :
                                      (1.0f / (t.vol_stiffness * h * h))) :
                                     0.0f;

  float sdsum = 0.0f, vdsum = 0.0f;
  float sgamma = 1.0f, vgamma = 1.0f;
  /* Use gentle volume damping (0.20x) on incompressible tets (valpha == 0) so crushed floor/bar
   * boundary tets NEVER ring or spike while still allowing rapid full-volume recovery! */
  if (t.damping_ratio > 0.0f) {
    const float g_raw = t.damping_ratio / h;
    const float3 dp0 = p0 - make_f3(prev_r[t.v0]);
    const float3 dp1 = p1 - make_f3(prev_r[t.v1]);
    const float3 dp2 = p2 - make_f3(prev_r[t.v2]);
    const float3 dp3 = p3 - make_f3(prev_r[t.v3]);
    if (have_shape) {
      sdsum = g_raw * (dot3(sgrad0, dp0) + dot3(sgrad1, dp1) + dot3(sgrad2, dp2) +
                       dot3(sgrad3, dp3));
      sgamma = 1.0f + g_raw;
    }
    if (coupled_vol) {
      const float vg_raw = (valpha > 1e-12f) ? g_raw : (g_raw * 0.20f);
      vdsum = vg_raw * (dot3(vgrad0, dp0) + dot3(vgrad1, dp1) + dot3(vgrad2, dp2) +
                        dot3(vgrad3, dp3));
      vgamma = 1.0f + vg_raw;
    }
  }

  const float sL = L_tet[idx * 2 + 0];
  const float vL = L_tet[idx * 2 + 1];
  float sdL = 0.0f;
  float vdL = 0.0f;

  const float v_reg = 1e-6f * fmaxf(vsum, 1e-12f);
  if (have_shape && ssum > 1e-20f && coupled_vol && vsum > 1e-24f) {
    const float svsum = w0 * dot3(sgrad0, vgrad0) + w1 * dot3(sgrad1, vgrad1) +
                        w2 * dot3(sgrad2, vgrad2) + w3 * dot3(sgrad3, vgrad3);
    const float Axx = sgamma * ssum + salpha;
    const float Ayy = vgamma * vsum + valpha + v_reg;
    /* Exact 2x2 damped Schur complement: shape row has sgamma, volume row has vgamma. */
    const float A12 = sgamma * svsum;
    const float A21 = vgamma * svsum;
    const float det = Axx * Ayy - A12 * A21;
    const float sb = -psi - salpha * sL - sdsum;
    const float vb = -vC - valpha * vL - vdsum;
    if (det > (Axx * Ayy) * 1e-6f && det > 1e-28f) {
      const float inv_det = 1.0f / det;
      sdL = inv_det * (Ayy * sb - A12 * vb);
      vdL = inv_det * (Axx * vb - A21 * sb);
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
      vdL = (-vC - valpha * vL - vdsum) / (vgamma * vsum + valpha + v_reg);
    }
  }

  /* Mild volume SOR on healthy non-crushed incompressible tets accelerates global 3D volume
   * preservation (Poisson pressure wave) from ~0.957 to >=0.985 without destabilizing impacts. */
  if constexpr (!JACOBI_MODE) {
    if (coupled_vol && valpha < 1e-12f && volume > 0.25f * t.rest_volume) {
      vdL *= 1.15f;
    }
  }

  auto clamp_tet_dx = [](const float3 &dx) -> float3 {
    const float l2 = dot3(dx, dx);
    constexpr float kMaxTetDx = 0.025f;
    if (l2 > kMaxTetDx * kMaxTetDx) {
      return dx * (kMaxTetDx * rsqrtf(l2));
    }
    return dx;
  };
  const float3 dx0 = clamp_tet_dx((sgrad0 * sdL + vgrad0 * vdL) * w0);
  const float3 dx1 = clamp_tet_dx((sgrad1 * sdL + vgrad1 * vdL) * w1);
  const float3 dx2 = clamp_tet_dx((sgrad2 * sdL + vgrad2 * vdL) * w2);
  const float3 dx3 = clamp_tet_dx((sgrad3 * sdL + vgrad3 * vdL) * w3);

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
      const float3 np = p0 + dx0;
      pos_im[t.v0] = make_float4(np.x, np.y, np.z, w0);
    }
    if (w1 > 0.0f) {
      const float3 np = p1 + dx1;
      pos_im[t.v1] = make_float4(np.x, np.y, np.z, w1);
    }
    if (w2 > 0.0f) {
      const float3 np = p2 + dx2;
      pos_im[t.v2] = make_float4(np.x, np.y, np.z, w2);
    }
    if (w3 > 0.0f) {
      const float3 np = p3 + dx3;
      pos_im[t.v3] = make_float4(np.x, np.y, np.z, w3);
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
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dP_accum)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= c_count) {
    return;
  }
  dev_xpbd_solve_single_tet_arap<JACOBI_MODE>(
      c_start + tid, h, tets, tet_quats, L_tet, pos_im, prev_r, dP_accum);
}

/** Single-CTA cooperative multi-color TetARAP sweep (collapses 45+ sequential launches into 1,
 *  and supports multi-iteration CTA batching so small/medium softbodies stay 100% L1-hot!). */
__global__ __launch_bounds__(512) void kernel_xpbd_tet_arap_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const int32_t num_iters,
    const float h,
    const DeformableCudaXpbdTet *__restrict__ tets,
    float4 *__restrict__ tet_quats,
    float *__restrict__ L_tet,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r)
{
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (num_colors <= 128) ? num_colors : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  for (int32_t it = 0; it < num_iters; ++it) {
    /* Alternate forward & reverse color sweeps for symmetric volume/shape convergence. */
    const bool rev = ((it & 1) != 0);
    for (int32_t ci = 0; ci < nc; ++ci) {
      const int32_t c = rev ? (nc - 1 - ci) : ci;
      const int32_t c_start = s_offsets[c];
      const int32_t c_end = s_offsets[c + 1];
      for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
        dev_xpbd_solve_single_tet_arap<false>(
            idx, h, tets, tet_quats, L_tet, pos_im, prev_r, nullptr);
      }
      __syncthreads();
    }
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

  /* Exact volume gradient: grad[v] = (1/6) * sum(cross(p_next, p_prev)) matching C = V - V_target. */
  constexpr float kInv6 = 1.0f / 6.0f;
  const float3 g0 = cross3(p1, p2) * kInv6;
  const float3 g1 = cross3(p2, p0) * kInv6;
  const float3 g2 = cross3(p0, p1) * kInv6;
  dev_atomic_add_f3(pressure_grad, t.v0, g0);
  dev_atomic_add_f3(pressure_grad, t.v1, g1);
  dev_atomic_add_f3(pressure_grad, t.v2, g2);

  const double tri_vol = double(dot3(p0, g0));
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

__device__ __forceinline__ double dev_warp_reduce_sum_f64(double val)
{
  val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
  val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
  val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
  return val;
}

/** Fused 1-launch-per-iter multi-balloon XPBD pressure solver (1 CTA of 512 threads per balloon,
 *  zero cudaMemsetAsync, zero global FP64 atomics, warp-shuffle FP64 reductions!). */
__global__ __launch_bounds__(512) void kernel_xpbd_pressure_fused_balloons(
    const int32_t num_balloons,
    const DeformableCudaBalloon *__restrict__ balloons,
    const float h,
    const DeformableCudaClothTri *__restrict__ tris,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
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
  __shared__ double s_vol_warp[16];
  __shared__ double s_warp0[16];
  __shared__ double s_warp1[16];
  __shared__ double s_total_vol;
  __shared__ float s_dL;

  const int32_t tid = int32_t(threadIdx.x);
  const int32_t bdim = int32_t(blockDim.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const int32_t num_warps = bdim >> 5;
  const float3 p_ref = make_f3(pos_im[bal.vert_offset]);

  double my_vol = 0.0;
  constexpr float kInv6 = 1.0f / 6.0f;
  for (int32_t ti = tid; ti < bal.tri_count; ti += bdim) {
    const DeformableCudaClothTri t = tris[bal.tri_offset + ti];
    if (t.flags & 1) {
      continue;
    }
    const float3 p0 = make_f3(pos_im[t.v0]) - p_ref;
    const float3 p1 = make_f3(pos_im[t.v1]) - p_ref;
    const float3 p2 = make_f3(pos_im[t.v2]) - p_ref;
    /* Exact volume gradient (1/6)*cross(p_next, p_prev) matching C = V - V_target (fixes 6x scaling bug!). */
    const float3 g0 = cross3(p1, p2) * kInv6;
    const float3 g1 = cross3(p2, p0) * kInv6;
    const float3 g2 = cross3(p0, p1) * kInv6;
    dev_atomic_add_f3(pressure_grad, t.v0, g0);
    dev_atomic_add_f3(pressure_grad, t.v1, g1);
    dev_atomic_add_f3(pressure_grad, t.v2, g2);
    my_vol += double(dot3(p0, g0));
  }
  my_vol = dev_warp_reduce_sum_f64(my_vol);
  if (lane == 0) {
    s_vol_warp[wid] = my_vol;
  }
  __syncthreads();
  if (wid == 0) {
    double v = (lane < num_warps) ? s_vol_warp[lane] : 0.0;
    v = dev_warp_reduce_sum_f64(v);
    if (lane == 0) {
      s_total_vol = v;
    }
  }
  /* Note: previous __syncthreads() already guaranteed all pressure_grad atomics are visible! */

  double my_wsum = 0.0;
  double my_dsum = 0.0;
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    const float4 p_im = pos_im[vi];
    const float3 grad = make_f3(pressure_grad[vi]);
    my_wsum += double(p_im.w) * double(dot3(grad, grad));
    my_dsum += double(dot3(grad, make_f3(p_im) - make_f3(prev_r[vi])));
  }
  my_wsum = dev_warp_reduce_sum_f64(my_wsum);
  my_dsum = dev_warp_reduce_sum_f64(my_dsum);
  if (lane == 0) {
    s_warp0[wid] = my_wsum;
    s_warp1[wid] = my_dsum;
  }
  __syncthreads();
  if (wid == 0) {
    double wsum = (lane < num_warps) ? s_warp0[lane] : 0.0;
    double dsum = (lane < num_warps) ? s_warp1[lane] : 0.0;
    wsum = dev_warp_reduce_sum_f64(wsum);
    dsum = dev_warp_reduce_sum_f64(dsum);
    if (lane == 0) {
      const double total_vol = s_total_vol;
      if (wsum <= 1e-14) {
        s_dL = 0.0f;
      }
      else {
        /* Handle inverted-normal balloon meshes safely without implosion. */
        const double vol_sign = (total_vol < -0.1 * double(bal.rest_volume)) ? -1.0 : 1.0;
        const double restlen = double(bal.rest_volume) * double(bal.overpressure);
        const double C = vol_sign * total_vol - restlen;
        const double alpha = 1.0 / (double(bal.stiffness) * double(h) * double(h));
        double gamma = 1.0;
        dsum *= vol_sign;
        if (bal.damping_ratio > 0.0f) {
          const double g_raw = double(bal.damping_ratio) / double(h);
          dsum *= g_raw;
          gamma = 1.0 + g_raw;
        }
        const double l = double(L_balloons[bi]);
        const double dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
        L_balloons[bi] = float(l + dL);
        s_dL = float(vol_sign * dL);
      }
    }
  }
  __syncthreads();

  const float dL = s_dL;
  for (int32_t vi_off = tid; vi_off < bal.vert_count; vi_off += bdim) {
    const int32_t vi = bal.vert_offset + vi_off;
    const float4 p_im = pos_im[vi];
    const float3 grad = make_f3(pressure_grad[vi]);
    if (p_im.w > 0.0f && fabsf(dL) > 1e-12f) {
      float3 dp = grad * (p_im.w * dL);
      /* Guard UV-sphere pole vertices with tiny area/high inv_mass against single-iter blowout. */
      const float dp_len = len3(dp);
      if (dp_len > 0.04f) {
        dp = dp * (0.04f / dp_len);
      }
      const float3 np = make_f3(p_im) + dp;
      pos_im[vi] = make_float4(np.x, np.y, np.z, p_im.w);
    }
    pressure_grad[vi] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
  }
}

/* -------------------------------------------------------------------- */
/** 5b. True Polar-Decomposition Shape Match Constraint (Müller et al.) */

__global__ void kernel_xpbd_shape_match_cm(const int32_t vert_offset,
                                           const int32_t vert_count,
                                           const float4 *pos_im,
                                           double *cm_accum)
{
  const int32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
  if (lid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + lid;
  const float4 p = pos_im[vi];
  const double m = (p.w > 0.0f) ? (1.0 / double(p.w)) : 1.0;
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
                                            const float4 *pos_im,
                                            const DeformableCudaVec3 *rest_pos,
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
  const float4 p = pos_im[vi];
  const double m = (p.w > 0.0f) ? (1.0 / double(p.w)) : 1.0;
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
                                              float4 *pos_im)
{
  const int32_t lid = blockIdx.x * blockDim.x + threadIdx.x;
  if (lid >= vert_count) {
    return;
  }
  const int32_t vi = vert_offset + lid;
  const float4 p_im = pos_im[vi];
  if (p_im.w <= 0.0f) {
    return;
  }
  const float3 cm = make_float3(cm_and_rot[0], cm_and_rot[1], cm_and_rot[2]);
  const float3 r = make_f3(rest_pos[vi]) - make_float3(rest_cm_x, rest_cm_y, rest_cm_z);
  const float3 goal = make_float3(
      cm.x + cm_and_rot[3] * r.x + cm_and_rot[4] * r.y + cm_and_rot[5] * r.z,
      cm.y + cm_and_rot[6] * r.x + cm_and_rot[7] * r.y + cm_and_rot[8] * r.z,
      cm.z + cm_and_rot[9] * r.x + cm_and_rot[10] * r.y + cm_and_rot[11] * r.z);
  const float3 p = make_f3(p_im);
  const float3 np = p + (goal - p) * alpha;
  pos_im[vi] = make_float4(np.x, np.y, np.z, p_im.w);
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
    float4 *pos_im,
    const float4 *prev_r,
    const float *inv_mass,
    float4 *dP_accum,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr,
    const float inv_substeps = 1.0f)
{
  const int32_t ci = cons_indices[sorted_idx];
  DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) || c.stiffness <= 0.0f || c.v0 < 0) {
    return;
  }

  (void)inv_mass;
  const float4 p0_im = pos_im[c.v0];
  /* Use live pos_im.w so hard kinematic pins locked to 0.0f by kernel_avbd_snap_hard_pins
   * are NEVER dragged off target by bilateral stitches/glues! */
  const float w0 = p0_im.w;
  float3 p0 = make_f3(p0_im);
  const float alpha = 1.0f / (c.stiffness * h * h);
  const float l = L_cons[ci];

  if (c.v1 < 0) {
    /* Single-vertex target constraint: Pin, Attach (Glue or Slide), or Target Tether. */
    const float3 tgt = make_f3(c.target_prev) * (1.0f - substep_t) +
                       make_f3(c.target_curr) * substep_t;
    const float3 tgt_step = (make_f3(c.target_curr) - make_f3(c.target_prev)) * inv_substeps;
    if (w0 <= 0.0f) {
      if (c.kind == 0 || (c.kind == 1 && !(c.flags & 4))) {
        /* Hard animated pin/attach snaps directly to interpolated target position. */
        pos_im[c.v0] = make_float4(tgt.x, tgt.y, tgt.z, 0.0f);
      }
      return;
    }
    if (c.kind == 1 && (c.flags & 4)) {
      /* Slide On Surface: exact Houdini DISTANCEPLANE XPBD with moving-target damping. */
      const float3 n = norm3_safe(make_f3(c.target_normal), make_float3(0.0f, 0.0f, 1.0f));
      const float C = dot3(p0 - tgt, n);
      float dsum = 0.0f, gamma = 1.0f;
      if (c.damping > 0.0f) {
        const float g_raw = c.damping / h;
        dsum = g_raw * dot3(n, (p0 - make_f3(prev_r[c.v0])) - tgt_step);
        gamma = 1.0f + g_raw;
      }
      const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
      const float3 dp = n * (dL * w0);
      if constexpr (JACOBI_MODE) {
        dev_atomic_add_f4(dP_accum, c.v0, dp, 1.0f);
      }
      else {
        const float3 np = p0 + dp;
        pos_im[c.v0] = make_float4(np.x, np.y, np.z, p0_im.w);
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

    /* Pin / Attach-Glue / Target-Tether: exact Houdini distancePosUpdateXPBD with moving target. */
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
      dsum = g_raw * dot3(n, (p0 - make_f3(prev_r[c.v0])) - tgt_step);
      gamma = 1.0f + g_raw;
    }
    const float dL = (-C - alpha * l - dsum) / (gamma * w0 + alpha);
    const float3 dp = n * (dL * w0);
    if constexpr (JACOBI_MODE) {
      dev_atomic_add_f4(dP_accum, c.v0, dp, 1.0f);
    }
    else {
      const float3 np = p0 + dp;
      pos_im[c.v0] = make_float4(np.x, np.y, np.z, p0_im.w);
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
    const float4 p1_im = pos_im[c.v1];
    const float w1 = (c.flags & 8) ? 0.0f : p1_im.w;
    const float wsum = w0 + w1;
    if (wsum <= 0.0f) {
      return;
    }
    float3 p1 = make_f3(p1_im);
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
      dsum = g_raw * (-dot3(n, p0 - make_f3(prev_r[c.v0])) +
                      dot3(n, p1 - make_f3(prev_r[c.v1])));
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
        const float3 np0 = p0 + dp * w0;
        pos_im[c.v0] = make_float4(np0.x, np0.y, np0.z, p0_im.w);
      }
      if (w1 > 0.0f) {
        const float3 np1 = p1 - dp * w1;
        pos_im[c.v1] = make_float4(np1.x, np1.y, np1.z, p1_im.w);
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

__global__ void kernel_set_dynamic_cons_counts(int32_t *d_num_constraints,
                                                 const int32_t num_constraints,
                                                 int32_t *d_num_cons_colors,
                                                 const int32_t num_cons_colors)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_num_constraints != nullptr) {
      *d_num_constraints = num_constraints;
    }
    if (d_num_cons_colors != nullptr) {
      *d_num_cons_colors = num_cons_colors;
    }
  }
}

/* -------------------------------------------------------------------- */
/** Active Stitch / Glue Seam Self-Collision Exclusion Helpers (Houdini Vellum Parity) */

__device__ __forceinline__ bool dev_is_stitch_bilateral_cons(
    const DeformableCudaConstraint &c, const float r_sum_pad)
{
  if ((c.flags & 1) != 0 || c.v0 < 0 || c.v1 < 0) {
    return false;
  }
  /* Stitch (2), Glue (5), & Weld (6) always join seam surfaces; short Distance (3) joins when
   * rest_length is within contact separation distance so self-collision never fights seams. */
  return (c.kind == 2 || c.kind == 5 || c.kind == 6 ||
          (c.kind == 3 && c.rest_length <= r_sum_pad));
}

__global__ void kernel_xpbd_fill_i32(const int32_t n, int32_t *__restrict__ dst, const int32_t val)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = val;
  }
}

/** Build O(1) per-vertex stitch partner table on GPU from active bilateral constraints.
 *  -1 = no active stitch, >=0 = unique active partner vertex, -2 = multi-partner hub (CSR fallback).
 *  Reads *d_num_constraints from device memory so dynamic zip/unzip/break NEVER invalidates Graphs! */
__global__ void kernel_xpbd_build_stitch_partner(const int32_t cap_constraints,
                                                 const int32_t num_verts,
                                                 const float margin,
                                                 const DeformableCudaConstraint *__restrict__ constraints,
                                                 const int32_t *__restrict__ d_num_constraints,
                                                 const float4 *__restrict__ prev_r,
                                                 int32_t *__restrict__ stitch_partner)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : cap_constraints;
  if (ci >= cap_constraints || ci >= active_n) {
    return;
  }
  const DeformableCudaConstraint c = constraints[ci];
  if ((c.flags & 1) != 0 || c.v0 < 0 || c.v1 < 0 || c.v0 >= num_verts || c.v1 >= num_verts) {
    return;
  }
  const float r_pad = (prev_r != nullptr) ?
                          (__ldg(&prev_r[c.v0].w) + __ldg(&prev_r[c.v1].w) + margin * 2.0f + 0.002f) :
                          (margin * 2.0f + 0.012f);
  if (!dev_is_stitch_bilateral_cons(c, r_pad)) {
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

__device__ __forceinline__ bool dev_verts_stitched(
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
  const int32_t sa = __ldg(&stitch_partner[a]);
  if (sa == -1) {
    return false;
  }
  if (sa >= 0) {
    return (sa == b);
  }
  const int32_t sb = __ldg(&stitch_partner[b]);
  if (sb == -1) {
    return false;
  }
  if (sb >= 0) {
    return (sb == a);
  }
  if (constraints == nullptr || vert_cons_offsets == nullptr || vert_cons_indices == nullptr) {
    return false;
  }
  const int32_t beg = __ldg(&vert_cons_offsets[a]);
  const int32_t end = __ldg(&vert_cons_offsets[a + 1]);
  for (int32_t k = beg; k < end; ++k) {
    const DeformableCudaConstraint c = constraints[__ldg(&vert_cons_indices[k])];
    if (dev_is_stitch_bilateral_cons(c, r_sum_pad) &&
        ((c.v0 == a && c.v1 == b) || (c.v0 == b && c.v1 == a)))
    {
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ int32_t dev_find_stitch_partner_on_island(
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
  const int32_t sp = __ldg(&stitch_partner[vi]);
  if (sp == -1) {
    return -1;
  }
  if (sp >= 0) {
    return (__ldg(&island_id[sp]) == target_island) ? sp : -1;
  }
  if (constraints == nullptr || vert_cons_offsets == nullptr || vert_cons_indices == nullptr) {
    return -1;
  }
  const int32_t beg = __ldg(&vert_cons_offsets[vi]);
  const int32_t end = __ldg(&vert_cons_offsets[vi + 1]);
  for (int32_t k = beg; k < end; ++k) {
    const DeformableCudaConstraint c = constraints[__ldg(&vert_cons_indices[k])];
    if (dev_is_stitch_bilateral_cons(c, r_sum_pad)) {
      const int32_t other = (c.v0 == vi) ? c.v1 : c.v0;
      if (__ldg(&island_id[other]) == target_island) {
        return other;
      }
    }
  }
  return -1;
}

template<bool JACOBI_MODE>
__global__ void kernel_xpbd_bilateral_color(const int32_t c_start,
                                            const int32_t c_count,
                                            const float h,
                                            const float *substep_t_ptr,
                                            const int32_t *cons_indices,
                                            DeformableCudaConstraint *constraints,
                                            float *L_cons,
                                            float4 *pos_im,
                                            const float4 *prev_r,
                                            const float *inv_mass,
                                            float4 *dP_accum,
                                            const int32_t num_rbd_bodies = 0,
                                            DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr,
                                            const int32_t *d_num_constraints = nullptr,
                                            const float inv_substeps = 1.0f)
{
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : (c_start + c_count);
  if (tid >= c_count || (c_start + tid) >= active_n) {
    return;
  }
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  dev_xpbd_solve_single_bilateral<JACOBI_MODE>(c_start + tid,
                                               h,
                                               substep_t,
                                               cons_indices,
                                               constraints,
                                               L_cons,
                                               pos_im,
                                               prev_r,
                                               inv_mass,
                                               dP_accum,
                                               num_rbd_bodies,
                                               rbd_wrenches,
                                               inv_substeps);
}

/** Single-CTA cooperative multi-color bilateral sweep reading dynamic color/constraint counts
 *  directly from device memory so dynamic constraint add/remove NEVER invalidates CUDA Graphs! */
__global__ __launch_bounds__(512) void kernel_xpbd_bilateral_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const float *substep_t_ptr,
    const int32_t *cons_indices,
    DeformableCudaConstraint *constraints,
    float *L_cons,
    float4 *pos_im,
    const float4 *prev_r,
    const float *inv_mass,
    const int32_t num_rbd_bodies = 0,
    DeformableCudaRbdWrenchAccum *rbd_wrenches = nullptr,
    const int32_t *d_num_colors = nullptr,
    const int32_t *d_num_constraints = nullptr,
    const float inv_substeps = 1.0f)
{
  const int32_t raw_nc = (d_num_colors != nullptr) ? (*d_num_colors) : num_colors;
  if (raw_nc <= 0) {
    return;
  }
  const int32_t active_cons =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : 0x7fffffff;
  if (active_cons <= 0) {
    return;
  }
  __shared__ int32_t s_offsets[129];
  const int32_t nc = (raw_nc <= 128) ? raw_nc : 128;
  for (int32_t i = int32_t(threadIdx.x); i <= nc; i += int32_t(blockDim.x)) {
    s_offsets[i] = color_offsets[i];
  }
  __syncthreads();
  const float substep_t = substep_t_ptr ? (*substep_t_ptr) : 1.0f;
  for (int32_t c = 0; c < nc; ++c) {
    const int32_t c_start = s_offsets[c];
    const int32_t c_end = s_offsets[c + 1];
    for (int32_t idx = c_start + int32_t(threadIdx.x); idx < c_end; idx += int32_t(blockDim.x)) {
      const int32_t ci = cons_indices[idx];
      if (ci >= 0 && ci < active_cons) {
        dev_xpbd_solve_single_bilateral<false>(idx,
                                               h,
                                               substep_t,
                                               cons_indices,
                                               constraints,
                                               L_cons,
                                               pos_im,
                                               prev_r,
                                               inv_mass,
                                               nullptr,
                                               num_rbd_bodies,
                                               rbd_wrenches,
                                               inv_substeps);
      }
    }
    __syncthreads();
  }
}

/* -------------------------------------------------------------------- */
/** 7. Jacobi Smoothing Averaging Apply (Houdini pbd_constraints.cl::applydP) */

__global__ void kernel_xpbd_apply_jacobi_dP(const int32_t num_verts,
                                            float4 *__restrict__ pos_im,
                                            float4 *__restrict__ dP_accum)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  const float4 acc = dP_accum[i];
  if (acc.w > 0.0f) {
    const float4 p = pos_im[i];
    if (p.w > 0.0f) {
      const float inv_w = 1.0f / acc.w;
      pos_im[i] = make_float4(p.x + acc.x * inv_w, p.y + acc.y * inv_w, p.z + acc.z * inv_w, p.w);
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

constexpr int32_t GRAIN_NBR_K = 32;

/** Build compact SoA per-grain neighbor list ONCE per substep (32 slots = 2.7x 3D kissing limit;
 *  eliminates 27-cell spatial-hash lookups across all 60-100 grain iterations!). */
__global__ __launch_bounds__(256) void kernel_xpbd_grain_build_nbrs(
    const int32_t num_grains,
    const float inv_cell,
    const uint32_t table_mask,
    const float max_grain_radius,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const DeformableCudaVec3 *__restrict__ pos_in,
    const float *__restrict__ im_in,
    const float *__restrict__ rad_in,
    const float *__restrict__ wa_in,
    const int32_t *__restrict__ group_in,
    int32_t *__restrict__ nbr_idx,
    int32_t *__restrict__ nbr_cnt)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_grains) {
    return;
  }
  if (__ldg(&im_in[i]) <= 0.0f) {
    nbr_cnt[i] = 0;
    return;
  }
  const float3 pi = make_f3(pos_in[i]);
  const float ri = __ldg(&rad_in[i]);
  const float wa_i = __ldg(&wa_in[i]);
  const int32_t gi = __ldg(&group_in[i]);
  const int32_t cx = int32_t(floorf(pi.x * inv_cell));
  const int32_t cy = int32_t(floorf(pi.y * inv_cell));
  const int32_t cz = int32_t(floorf(pi.z * inv_cell));
  const float skin_mult = (wa_i > 0.0f) ? 1.55f : 1.35f;
  const float skin_pad = fmaxf(0.014f, max_grain_radius * 0.65f);
  int32_t x0 = cx - 1, x1 = cx + 1;
  int32_t y0 = cy - 1, y1 = cy + 1;
  int32_t z0 = cz - 1, z1 = cz + 1;
  if (max_grain_radius > 0.0f) {
    const float q_r = (ri + max_grain_radius) * skin_mult + skin_pad;
    x0 = max(cx - 1, int32_t(floorf((pi.x - q_r) * inv_cell)));
    x1 = min(cx + 1, int32_t(floorf((pi.x + q_r) * inv_cell)));
    y0 = max(cy - 1, int32_t(floorf((pi.y - q_r) * inv_cell)));
    y1 = min(cy + 1, int32_t(floorf((pi.y + q_r) * inv_cell)));
    z0 = max(cz - 1, int32_t(floorf((pi.z - q_r) * inv_cell)));
    z1 = min(cz + 1, int32_t(floorf((pi.z + q_r) * inv_cell)));
  }

  int32_t cnt = 0;
  bool overflow = false;
  for (int32_t cz_i = z0; cz_i <= z1 && !overflow; ++cz_i) {
    for (int32_t cy_i = y0; cy_i <= y1 && !overflow; ++cy_i) {
      for (int32_t cx_i = x0; cx_i <= x1 && !overflow; ++cx_i) {
        const uint32_t slot = dev_hash_cell(cx_i, cy_i, cz_i, table_mask);
        const int32_t start = __ldg(&cell_start[slot]);
        const int32_t end = __ldg(&cell_end[slot]);
        for (int32_t j = start; j < end; ++j) {
          if (j == i) {
            continue;
          }
          const float3 pj = make_float3(
              __ldg(&pos_in[j].x), __ldg(&pos_in[j].y), __ldg(&pos_in[j].z));
          const float3 r = pi - pj;
          const float search = (ri + __ldg(&rad_in[j])) * skin_mult + skin_pad;
          if (dot3(r, r) >= search * search) {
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
          if (cnt < GRAIN_NBR_K) {
            nbr_idx[size_t(cnt) * size_t(num_grains) + size_t(i)] = j;
            ++cnt;
          }
          else {
            overflow = true;
            break;
          }
        }
      }
    }
  }
  nbr_cnt[i] = overflow ? -1 : cnt;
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
    int32_t *contact_counter,
    const float max_grain_radius = 0.0f,
    const int32_t *__restrict__ nbr_idx = nullptr,
    const int32_t *__restrict__ nbr_cnt = nullptr)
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
  const float stat_scale = fmaxf(global_static_thresh, 0.0f) * 2.0f;
  const float dyn_scale = (global_dynamic_scale >= 0.0f) ? (global_dynamic_scale * 10.0f) : 0.0f;
  const float mus = fmaxf(__ldg(&mu_s_in[i]), 0.0f) * stat_scale;
  const float muk_raw = fmaxf(__ldg(&mu_d_in[i]), 0.0f) * dyn_scale;
  const float muk = (mus > 0.0f) ? fminf(muk_raw, mus) : muk_raw;
  const int32_t gi = __ldg(&group_in[i]);

  const float inv_iter = 1.0f / float(max(niter, 1));
  const float kpr = 1.0f - expf(-kr_i * 72.0f * h * inv_iter);
  const float kpa = (wa_i > 0.0f && ka_i > 0.0f) ? (1.0f - expf(-ka_i * 72.0f * h * inv_iter)) : 0.0f;

  float3 dPa = make_float3(0.0f, 0.0f, 0.0f);
  float dPa_w = 0.0f;
  float3 dPr = make_float3(0.0f, 0.0f, 0.0f);
  float dPr_w = 0.0f;
  float3 dPf = make_float3(0.0f, 0.0f, 0.0f);
  float dPf_w = 0.0f;
  int32_t local_contacts = 0;

  auto process_grain_nbr = [&](const int32_t j, const bool check_group) {
    const float3 pj = make_float3(
        __ldg(&pos_in[j].x), __ldg(&pos_in[j].y), __ldg(&pos_in[j].z));
    const float3 r = pi - pj;
    /* Exact Houdini pbd_sand.cl: restdist = ri + rj. */
    const float restdist = ri + __ldg(&rad_in[j]);
    const float max_search = (wa_i > 0.0f) ? (restdist * 1.35f) : restdist;
    const float d2 = dot3(r, r);
    if (d2 >= max_search * max_search) {
      return;
    }
    if (check_group && gi != 0) {
      const int32_t gj = __ldg(&group_in[j]);
      if (gi > 0 && gj > 0 && gi != gj) {
        return;
      }
      if (gi < 0 && gj == gi) {
        return;
      }
    }

    const float inv_dist = (d2 > 1e-14f) ? rsqrtf(d2) : 0.0f;
    const float curdist = d2 * inv_dist;
    const float3 gradC = (inv_dist > 0.0f) ? (r * inv_dist) : make_float3(0.0f, 0.0f, 1.0f);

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

    /* Exact Houdini pbd_sand.cl Coulomb friction cone (respects muk even when mus == 0). */
    if (curdist < restdist && (mus > 0.0f || muk > 0.0f)) {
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
  };

  const int32_t cached_cnt = (nbr_cnt != nullptr && nbr_idx != nullptr) ? __ldg(&nbr_cnt[i]) : -1;
  if (cached_cnt >= 0) {
    for (int32_t k = 0; k < cached_cnt; ++k) {
      const int32_t j = __ldg(&nbr_idx[size_t(k) * size_t(num_grains) + size_t(i)]);
      process_grain_nbr(j, false);
    }
  }
  else {
    const int32_t cx = int32_t(floorf(pi.x * inv_cell));
    const int32_t cy = int32_t(floorf(pi.y * inv_cell));
    const int32_t cz = int32_t(floorf(pi.z * inv_cell));
    int32_t x0 = cx - 1, x1 = cx + 1;
    int32_t y0 = cy - 1, y1 = cy + 1;
    int32_t z0 = cz - 1, z1 = cz + 1;
    if (max_grain_radius > 0.0f) {
      const float q_r = (wa_i > 0.0f) ? ((ri + max_grain_radius) * 1.35f) : (ri + max_grain_radius);
      x0 = max(cx - 1, int32_t(floorf((pi.x - q_r) * inv_cell)));
      x1 = min(cx + 1, int32_t(floorf((pi.x + q_r) * inv_cell)));
      y0 = max(cy - 1, int32_t(floorf((pi.y - q_r) * inv_cell)));
      y1 = min(cy + 1, int32_t(floorf((pi.y + q_r) * inv_cell)));
      z0 = max(cz - 1, int32_t(floorf((pi.z - q_r) * inv_cell)));
      z1 = min(cz + 1, int32_t(floorf((pi.z + q_r) * inv_cell)));
    }
    for (int32_t cz_i = z0; cz_i <= z1; ++cz_i) {
      for (int32_t cy_i = y0; cy_i <= y1; ++cy_i) {
        for (int32_t cx_i = x0; cx_i <= x1; ++cx_i) {
          const uint32_t slot = dev_hash_cell(cx_i, cy_i, cz_i, table_mask);
          const int32_t start = __ldg(&cell_start[slot]);
          const int32_t end = __ldg(&cell_end[slot]);
          if (start >= end) {
            continue;
          }
          for (int32_t j = start; j < end; ++j) {
            if (j == i) {
              continue;
            }
            process_grain_nbr(j, true);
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
    /* SOR-accelerated convex repulsion resolves dense 3D overlaps without 2-grain ping-pong. */
    const float rep_w = fminf(1.25f / dPr_w, 0.90f);
    dP = dP + dPr * (rep_w * wr_i);
  }
  if (dPf_w > 0.0f) {
    dP = dP + dPf * (0.85f / dPf_w);
  }

  float3 p_new = pi + dP;
  uint8_t hit_flags = (local_contacts > 0) ? 1 : 0;
  /* Fused ground plane projection (eliminates 60 extra full-grid kernel launches per substep!). */
  if (ground_plane) {
    const float pen = (ground_height + ri) - p_new.z;
    if (pen > 0.0f) {
      const float g_mus =
          sqrtf(fmaxf(__ldg(&mu_s_in[i]), 0.0f) * fmaxf(ground_friction, 0.0f)) * stat_scale;
      const float g_mud_raw =
          sqrtf(fmaxf(__ldg(&mu_d_in[i]), 0.0f) * fmaxf(ground_friction * 0.5f, 0.0f)) * dyn_scale;
      const float g_mud = (g_mus > 0.0f) ? fminf(g_mud_raw, g_mus) : g_mud_raw;
      const float tx = p_new.x - prev_i.x;
      const float ty = p_new.y - prev_i.y;
      const float ldPtan = sqrtf(tx * tx + ty * ty);
      if (ldPtan > 1e-7f && (g_mus > 0.0f || g_mud > 0.0f) && global_dynamic_scale >= 0.0f) {
        float fkin = g_mud * pen;
        fkin = (fkin >= ldPtan) ? 1.0f : (fkin / ldPtan);
        const float fcoeff = (ldPtan >= g_mus * pen) ? fkin : 1.0f;
        p_new.x -= tx * fcoeff;
        p_new.y -= ty * fcoeff;
      }
      p_new.z += pen;
      hit_flags |= 3;
      ++local_contacts;
    }
  }

  pos_out[i] = to_cvec3(p_new);
  if (hit_flags != 0) {
    in_contact_out[i] |= hit_flags;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** 9. Exact Houdini calcV (BDF2 Velocity Update with Accel Fallback) */

__global__ void kernel_xpbd_calc_v(const int32_t num_verts,
                                   const float h,
                                   const int32_t substep_counter,
                                   const DeformableCudaParams params,
                                   const float4 *pos_im,
                                   const float4 *prev_r,
                                   const DeformableCudaVec3 *plast_pos,
                                   DeformableCudaVec3 *vel,
                                   const DeformableCudaVec3 *prev_vel,
                                   const float *inv_mass,
                                   const uint8_t *in_contact,
                                   const uint8_t *is_grain_flag,
                                   uint8_t *fallback,
                                   const uint8_t *is_balloon_flag = nullptr,
                                   const DeformableCudaFrameParams *d_frame_params = nullptr,
                                   const int32_t sub_idx = 0)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_verts) {
    return;
  }
  (void)is_balloon_flag;
  if (inv_mass[i] <= 0.0f) {
    vel[i] = DeformableCudaVec3{0.0f, 0.0f, 0.0f};
    fallback[i] = 1;
    return;
  }

  const int32_t eff_sub_counter =
      (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                    substep_counter;
  const float4 p_im = pos_im[i];
  const float3 p = make_f3(p_im);
  const float3 pprev = make_f3(prev_r[i]);
  const float inv_h = 1.0f / fmaxf(h, 1e-6f);
  const bool hit_now = (in_contact[i] != 0);
  const bool locked_pin = (p_im.w <= 0.0f);
  float3 v_out;

  if (params.second_order_integration && eff_sub_counter > 0) {
    const bool prev_fb = (fallback[i] != 0);
    if (prev_fb || hit_now || locked_pin) {
      v_out = (p - pprev) * inv_h;
      const float3 accel = (v_out - make_f3(prev_vel[i])) * inv_h;
      /* Clear fallback ONLY after a clean free-flight substep so the next substep after
       * topology_dirty/state_dirty/contact-exit takes BDF1 and never differentiates across
       * stale pre-collision plast_pos! */
      fallback[i] = (hit_now || locked_pin || len3(accel) > params.max_acceleration) ? 1 : 0;
    }
    else {
      const float3 plast = make_f3(plast_pos[i]);
      v_out = (p * 3.0f - pprev * 4.0f + plast) * (0.5f * inv_h);
      const float3 accel = (v_out - make_f3(prev_vel[i])) * inv_h;
      if (len3(accel) > params.max_acceleration) {
        v_out = (p - pprev) * inv_h;
        fallback[i] = 1;
      }
      else {
        fallback[i] = 0;
      }
    }
  }
  else {
    v_out = (p - pprev) * inv_h;
    fallback[i] = (hit_now || locked_pin) ? 1 : 0;
  }

  const float spd = len3(v_out);
  if (spd > params.max_velocity && spd > 1e-6f) {
    v_out = v_out * (params.max_velocity / spd);
  }
  /* Substep-invariant smooth sleep damping ONLY for near-stationary vertices in contact:
   * eliminates resting micro-chatter without hardcoded +Z chop or per-substep molasses! */
  if (is_grain_flag[i] && hit_now) {
    if (spd < 0.025f) {
      const float t = spd / 0.025f;
      const float rate = 40.0f * (1.0f - t) * (1.0f - t);
      v_out = v_out * expf(-rate * h);
    }
  }
  else if (!is_grain_flag[i] && hit_now && spd < 0.014f) {
    const float t = spd / 0.014f;
    const float rate = 18.0f * (1.0f - t) * (1.0f - t);
    v_out = v_out * expf(-rate * h);
  }
  vel[i] = to_cvec3(v_out);
}

/** Body-level mass-weighted viscoelastic rubber rolling resistance for grounded balloons:
 *  Pure point Coulomb friction exerts ~0 torque on pure rolling (v_bottom ~ 0 while v_top ~ 2*v_cm).
 *  ONLY activates when vertices are actually touching the ground plane (NEVER mid-air or on
 *  overhead bars!), uses exact mass-weighted COM/angular momentum, and NEVER damps vertical
 *  velocity or elastic squash/stretch! */
__global__ __launch_bounds__(256) void kernel_xpbd_balloon_rolling_resistance(
    const int32_t num_balloons,
    const DeformableCudaBalloon *__restrict__ balloons,
    const float h,
    const uint8_t ground_plane,
    const float ground_height,
    const float4 *__restrict__ pos_im,
    const float *__restrict__ inv_mass,
    const uint8_t *__restrict__ in_contact,
    DeformableCudaVec3 *__restrict__ vel,
    const float4 *__restrict__ prev_r = nullptr)
{
  const int32_t bi = int32_t(blockIdx.x);
  if (bi >= num_balloons || ground_plane == 0) {
    return;
  }
  const DeformableCudaBalloon bal = balloons[bi];
  if (bal.vert_count <= 0) {
    return;
  }
  __shared__ float s_buf0[256];
  __shared__ float s_buf1[256];
  __shared__ float s_buf2[256];
  __shared__ float s_buf3[256];
  __shared__ int32_t s_gcnt[256];

  const int32_t tid = int32_t(threadIdx.x);
  const int32_t bdim = int32_t(blockDim.x);

  /* Pass 1: Mass-weighted COM position & true ground-contact check. */
  float mx = 0.0f, my = 0.0f, mz = 0.0f, msum = 0.0f;
  int32_t g_cnt = 0;
  for (int32_t off = tid; off < bal.vert_count; off += bdim) {
    const int32_t vi = bal.vert_offset + off;
    const float im = __ldg(&inv_mass[vi]);
    if (im <= 0.0f) {
      continue;
    }
    const float m = 1.0f / im;
    const float3 p = make_f3(pos_im[vi]);
    mx += p.x * m;
    my += p.y * m;
    mz += p.z * m;
    msum += m;
    const float ri = (prev_r != nullptr) ? prev_r[vi].w : 0.005f;
    if (((in_contact[vi] & 2) != 0) && p.z <= ground_height + ri + 0.015f) {
      ++g_cnt;
    }
  }
  s_buf0[tid] = mx;
  s_buf1[tid] = my;
  s_buf2[tid] = mz;
  s_buf3[tid] = msum;
  s_gcnt[tid] = g_cnt;
  __syncthreads();
  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_buf0[tid] += s_buf0[tid + s];
      s_buf1[tid] += s_buf1[tid + s];
      s_buf2[tid] += s_buf2[tid + s];
      s_buf3[tid] += s_buf3[tid + s];
      s_gcnt[tid] += s_gcnt[tid + s];
    }
    __syncthreads();
  }
  if (s_gcnt[0] <= 0 || s_buf3[0] <= 1e-10f) {
    return;
  }
  const float inv_m = 1.0f / s_buf3[0];
  const float3 x_cm = make_float3(s_buf0[0] * inv_m, s_buf1[0] * inv_m, s_buf2[0] * inv_m);
  __syncthreads();

  /* Pass 2: Mass-weighted COM velocity. */
  float mvx = 0.0f, mvy = 0.0f, mvz = 0.0f;
  for (int32_t off = tid; off < bal.vert_count; off += bdim) {
    const int32_t vi = bal.vert_offset + off;
    const float im = __ldg(&inv_mass[vi]);
    if (im <= 0.0f) {
      continue;
    }
    const float m = 1.0f / im;
    const float3 v = make_f3(vel[vi]);
    mvx += v.x * m;
    mvy += v.y * m;
    mvz += v.z * m;
  }
  s_buf0[tid] = mvx;
  s_buf1[tid] = mvy;
  s_buf2[tid] = mvz;
  __syncthreads();
  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_buf0[tid] += s_buf0[tid + s];
      s_buf1[tid] += s_buf1[tid + s];
      s_buf2[tid] += s_buf2[tid + s];
    }
    __syncthreads();
  }
  const float3 v_cm = make_float3(s_buf0[0] * inv_m, s_buf1[0] * inv_m, s_buf2[0] * inv_m);
  __syncthreads();

  /* Pass 3: Mass-weighted rigid-body angular momentum L and isotropic inertia trace I_iso. */
  float lx = 0.0f, ly = 0.0f, lz = 0.0f, inert = 0.0f;
  for (int32_t off = tid; off < bal.vert_count; off += bdim) {
    const int32_t vi = bal.vert_offset + off;
    const float im = __ldg(&inv_mass[vi]);
    if (im <= 0.0f) {
      continue;
    }
    const float m = 1.0f / im;
    const float3 r = make_f3(pos_im[vi]) - x_cm;
    const float3 v_rel = make_f3(vel[vi]) - v_cm;
    const float3 r_x_v = cross3(r, v_rel);
    lx += r_x_v.x * m;
    ly += r_x_v.y * m;
    lz += r_x_v.z * m;
    inert += m * dot3(r, r);
  }
  s_buf0[tid] = lx;
  s_buf1[tid] = ly;
  s_buf2[tid] = lz;
  s_buf3[tid] = inert;
  __syncthreads();
  for (int32_t s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_buf0[tid] += s_buf0[tid + s];
      s_buf1[tid] += s_buf1[tid + s];
      s_buf2[tid] += s_buf2[tid + s];
      s_buf3[tid] += s_buf3[tid + s];
    }
    __syncthreads();
  }
  /* For a thin spherical shell, principal I = (2/3) * sum(m * r^2). */
  const float I_shell = fmaxf(s_buf3[0] * (2.0f / 3.0f), 1e-8f);
  const float3 omega = make_float3(s_buf0[0] / I_shell, s_buf1[0] / I_shell, s_buf2[0] / I_shell);

  /* Coulomb + viscoelastic rolling resistance on horizontal v_cm and rigid spin ONLY.
   * Preserves vertical velocity v_cm.z and all radial/vertical elastic squash-stretch modes! */
  const float v_xy_len = hypotf(v_cm.x, v_cm.y);
  const float dv_roll = 0.14f * 9.81f * h;
  float cm_scale = (v_xy_len > dv_roll && v_xy_len > 1e-6f) ? ((v_xy_len - dv_roll) / v_xy_len) :
                                                              0.0f;
  cm_scale *= expf(-3.5f * h);
  const float3 dv_cm = make_float3(v_cm.x * (cm_scale - 1.0f), v_cm.y * (cm_scale - 1.0f), 0.0f);

  const float w_len = len3(omega);
  const float dw_roll = 0.45f * 9.81f * h;
  float w_scale = (w_len > dw_roll && w_len > 1e-6f) ? ((w_len - dw_roll) / w_len) : 0.0f;
  w_scale *= expf(-4.5f * h);
  const float3 d_omega = omega * (w_scale - 1.0f);

  for (int32_t off = tid; off < bal.vert_count; off += bdim) {
    const int32_t vi = bal.vert_offset + off;
    if (__ldg(&inv_mass[vi]) <= 0.0f) {
      continue;
    }
    const float3 r = make_f3(pos_im[vi]) - x_cm;
    const float3 v = make_f3(vel[vi]);
    const float3 dv_spin = cross3(d_omega, r);
    const float3 v_new = make_float3(v.x + dv_cm.x + dv_spin.x,
                                     v.y + dv_cm.y + dv_spin.y,
                                     v.z + dv_spin.z);
    vel[vi] = to_cvec3(v_new);
  }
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
                                                         const float4 *pos_im,
                                                         const float4 *prev_r,
                                                         const DeformableCudaVec3 *rest_pos,
                                                         const int32_t *island_id,
                                                         const uint8_t *self_collide_flag,
                                                         float4 *dx_accum,
                                                         float *max_pen_accum,
                                                         uint8_t *in_contact,
                                                         float3 &vi_dx_sum,
                                                         float &vi_abs_pen,
                                                         float &vi_max_pen,
                                                         uint8_t &vi_hit,
                                                         int32_t &local_contacts,
                                                         const int32_t *stitch_partner = nullptr,
                                                         const DeformableCudaConstraint *constraints = nullptr,
                                                         const int32_t *vert_cons_offsets = nullptr,
                                                         const int32_t *vert_cons_indices = nullptr)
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
  if (stitch_partner != nullptr) {
    const float r_pad = r_i + t.thickness + margin * 2.0f + 0.002f;
    if (dev_verts_stitched(vi, t.v0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_verts_stitched(vi, t.v1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_verts_stitched(vi, t.v2, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
    {
      return;
    }
  }
  const float4 a_im = pos_im[t.v0];
  const float4 b_im = pos_im[t.v1];
  const float4 c_im = pos_im[t.v2];
  const float3 a = make_f3(a_im);
  const float3 b = make_f3(b_im);
  const float3 c = make_f3(c_im);
  const float4 ap_r = prev_r[t.v0];
  const float4 bp_r = prev_r[t.v1];
  const float4 cp_r = prev_r[t.v2];
  const float tri_r = (ap_r.w + bp_r.w + cp_r.w) * (1.0f / 3.0f);
  float min_d = r_i + fmaxf(tri_r, t.thickness) + margin;
  const float check_d = is_grain_i ? fmaxf(min_d * 4.0f, 0.10f) : (min_d * 3.5f);

  /* Swept AABB reject covers fast folds crossing between prev_pos and pos. */
  const float3 a_p = make_f3(ap_r);
  const float3 b_p = make_f3(bp_r);
  const float3 c_p = make_f3(cp_r);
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

  float3 bary;
  int32_t feat = 6;
  const float3 cp = dev_closest_point_tri_feat(xi, a, b, c, bary, feat);
  const float3 diff = xi - cp;
  const float dist2 = dot3(diff, diff);

  const float3 n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
  const float3 n_prev = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_curr);

  const float3 tri_disp = (a - a_p) * bary.x + (b - b_p) * bary.y + (c - c_p) * bary.z;
  const float3 rel_move = (xi - xi_prev) - tri_disp;
  const float3 cp_prev = a_p * bary.x + b_p * bary.y + c_p * bary.z;
  const float prev_sd = dot3(xi_prev - cp_prev, n_prev);
  const float curr_sd = dot3(diff, n_curr);
  const float n_dot_prev = dot3(n_curr, n_prev);

  /* Bit-exact early-out BEFORE touching rest_pos: rest_pos can only shrink min_d or suppress flip! */
  const bool might_collide = (dist2 < min_d * min_d);
  const bool might_flip =
      (n_dot_prev > 0.25f) &&
      ((curr_sd * prev_sd <= 0.0f) || (dot3(rel_move, rel_move) > (0.5f * min_d) * (0.5f * min_d)));
  if (!might_collide && !might_flip) {
    return;
  }

  /* Same-island (or across-stitch bridged) Houdini-faithful rest-space thickness clamp
   * (NEVER disables separate stacked sheets!). */
  bool is_rest_neighbor = false;
  bool bridged_same_island = false;
  if (!is_grain_i) {
    const int32_t tri_isl = island_id[t.v0];
    int32_t eff_rest_vi = (island_i == tri_isl) ? vi : -1;
    if (eff_rest_vi < 0 && stitch_partner != nullptr) {
      eff_rest_vi = dev_find_stitch_partner_on_island(vi,
                                                      tri_isl,
                                                      island_id,
                                                      stitch_partner,
                                                      constraints,
                                                      vert_cons_offsets,
                                                      vert_cons_indices,
                                                      min_d + margin + 0.002f);
      if (eff_rest_vi >= 0) {
        bridged_same_island = true;
      }
    }
    if (eff_rest_vi >= 0) {
      const float3 eff_rest_i = (eff_rest_vi == vi) ? rest_i : make_f3(rest_pos[eff_rest_vi]);
      float3 rbary;
      int32_t rfeat = 6;
      const float3 rcp = dev_closest_point_tri_feat(eff_rest_i,
                                                    make_f3(rest_pos[t.v0]),
                                                    make_f3(rest_pos[t.v1]),
                                                    make_f3(rest_pos[t.v2]),
                                                    rbary,
                                                    rfeat);
      const float3 rdiff = eff_rest_i - rcp;
      const float rest_d2 = dot3(rdiff, rdiff);
      const float rest_nbr_d = min_d * 2.5f;
      if (rest_d2 < rest_nbr_d * rest_nbr_d) {
        is_rest_neighbor = true;
        const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
        if (rest_d < 1e-5f) {
          return;
        }
        /* Houdini rest-distance cap: flat rest cloth (d == rest_d) has ZERO repulsion/inflation! */
        min_d = fminf(min_d, rest_d * 0.45f);
      }
    }
    else if (stitch_partner != nullptr) {
      const int32_t tvs[3] = {t.v0, t.v1, t.v2};
      float best_rd2 = (min_d * 2.5f) * (min_d * 2.5f);
      for (int k = 0; k < 3; ++k) {
        const int32_t sp_k = dev_find_stitch_partner_on_island(tvs[k],
                                                               island_i,
                                                               island_id,
                                                               stitch_partner,
                                                               constraints,
                                                               vert_cons_offsets,
                                                               vert_cons_indices,
                                                               min_d + margin + 0.002f);
        if (sp_k >= 0) {
          const float3 rd = rest_i - make_f3(rest_pos[sp_k]);
          const float rd2 = dot3(rd, rd);
          if (rd2 < best_rd2) {
            best_rd2 = rd2;
            is_rest_neighbor = true;
            bridged_same_island = true;
          }
        }
      }
      if (is_rest_neighbor) {
        const float rest_d = sqrtf(fmaxf(best_rd2, 0.0f));
        if (rest_d < 1e-5f) {
          return;
        }
        min_d = fminf(min_d, rest_d * 0.45f);
      }
    }
  }

  bool flipped = false;
  if (n_dot_prev > 0.25f) {
    if (dist2 < min_d * min_d && fabsf(prev_sd) > 1e-4f && curr_sd * prev_sd <= 0.0f) {
      if (bary.x > 0.02f && bary.y > 0.02f && bary.z > 0.02f) {
        flipped = true;
      }
      else if (fabsf(prev_sd) > 0.18f * min_d) {
        float3 pbary;
        int32_t pfeat = 6;
        const float3 cp_p_true = dev_closest_point_tri_feat(xi_prev, a_p, b_p, c_p, pbary, pfeat);
        const float prev_d = len3(xi_prev - cp_p_true);
        if (fabsf(prev_sd) >= 0.55f * prev_d) {
          flipped = true;
        }
      }
    }
    if (!flipped && dist2 < check_d * check_d && fabsf(prev_sd) > 1e-4f &&
        ((prev_sd > 0.0f && curr_sd < 0.0f) || (prev_sd < 0.0f && curr_sd > 0.0f)))
    {
      float t_hit = 2.0f;
      if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit) ||
          dev_segment_intersects_tri(xi - rel_move, rel_move, a, b, c, t_hit))
      {
        flipped = true;
      }
    }
    if (!flipped) {
      const float rel_len2 = dot3(rel_move, rel_move);
      if (rel_len2 > (0.5f * min_d) * (0.5f * min_d) && fabsf(prev_sd) > 1e-4f &&
          (!is_rest_neighbor || (curr_sd * prev_sd <= 0.0f)))
      {
        float t_hit = 2.0f;
        if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit) ||
            (is_rest_neighbor &&
             dev_segment_intersects_tri(xi - rel_move, rel_move, a, b, c, t_hit)))
        {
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

  const float im_a_raw = a_im.w;
  const float im_b_raw = b_im.w;
  const float im_c_raw = c_im.w;
  const float ground_tol = ground_height + fmaxf(tri_r, t.thickness) + 0.002f;
  const bool block_down = (ground_plane != 0 && n_push.z > 0.15f);
  const float im_a = (block_down && a.z <= ground_tol) ? 0.0f : im_a_raw;
  const float im_b = (block_down && b.z <= ground_tol) ? 0.0f : im_b_raw;
  const float im_c = (block_down && c.z <= ground_tol) ? 0.0f : im_c_raw;

  const bool pt_sup = (in_contact[vi] & 2) != 0 || (im_i <= 0.0f);
  const bool tri_sup = ((in_contact[t.v0] | in_contact[t.v1] | in_contact[t.v2]) & 2) != 0 ||
                       (im_a <= 0.0f && im_b <= 0.0f && im_c <= 0.0f);
  const bool same_island =
      (island_id == nullptr) || (island_i == __ldg(&island_id[t.v0])) || bridged_same_island;
  const float eff_layer_shock = same_island ? 0.0f : layer_shock;
  bool prop_pt = false;
  bool prop_tri = false;
  const float shock = dev_compute_supported_layer_shock(
      n_push, shock_axis, eff_layer_shock, pt_sup, tri_sup, prop_pt, prop_tri);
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
      dev_atomic_or_u8(in_contact, vs[k], tri_flag);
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
                                              const int2 *tri_entries,
                                              const int32_t max_entries,
                                              const int32_t *overflow_tris,
                                              const int32_t *overflow_count_ptr,
                                              const int32_t max_overflow,
                                              const DeformableCudaClothTri *tris,
                                              const float4 *pos_im,
                                              const float4 *prev_r,
                                              const DeformableCudaVec3 *rest_pos,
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
                                              uint8_t *in_contact,
                                              const int32_t *stitch_partner = nullptr,
                                              const DeformableCudaConstraint *constraints = nullptr,
                                              const int32_t *vert_cons_offsets = nullptr,
                                              const int32_t *vert_cons_indices = nullptr)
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

  const float4 xi_im = pos_im[vi];
  const float4 xi_pr = prev_r[vi];
  const float3 xi = make_f3(xi_im);
  const float3 xi_prev = make_f3(xi_pr);
  const float3 rest_i = make_f3(rest_pos[vi]);
  const float im_i = xi_im.w;
  const float r_i = xi_pr.w;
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
                               pos_im,
                               prev_r,
                               rest_pos,
                               island_id,
                               self_collide_flag,
                               dx_accum,
                               max_pen_accum,
                               in_contact,
                               vi_dx_sum,
                               vi_abs_pen,
                               vi_max_pen,
                               vi_hit,
                               local_contacts,
                               stitch_partner,
                               constraints,
                               vert_cons_offsets,
                               vert_cons_indices);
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
                                     pos_im,
                                     prev_r,
                                     rest_pos,
                                     island_id,
                                     self_collide_flag,
                                     dx_accum,
                                     max_pen_accum,
                                     in_contact,
                                     vi_dx_sum,
                                     vi_abs_pen,
                                     vi_max_pen,
                                     vi_hit,
                                     local_contacts,
                                     stitch_partner,
                                     constraints,
                                     vert_cons_offsets,
                                     vert_cons_indices);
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
                             pos_im,
                             prev_r,
                             rest_pos,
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
    dev_atomic_or_u8(in_contact, vi, vi_hit);
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* Edge-Edge Spatial Hash & Narrow-Phase Self-Collision (pre-compacted active edges + packed cell bounds). */

__global__ void kernel_xpbd_edge_hash_count(const int32_t num_active_edges,
                                            const float inv_cell,
                                            const uint32_t table_mask,
                                            const float extra_pad,
                                            const int32_t *__restrict__ active_ee_edges,
                                            const DeformableCudaXpbdEdge *__restrict__ edges,
                                            const float4 *__restrict__ pos_im,
                                            const float4 *__restrict__ prev_r,
                                            float4 *__restrict__ e_aabb_lo,
                                            float4 *__restrict__ e_aabb_hi,
                                            int4 *__restrict__ e_cell_bounds,
                                            int4 *__restrict__ e_info,
                                            int32_t *__restrict__ e_cell_count,
                                            int32_t *__restrict__ e_overflow_edges = nullptr,
                                            int32_t *__restrict__ e_overflow_count = nullptr,
                                            const int32_t max_e_overflow = 0)
{
  const int32_t ai = blockIdx.x * blockDim.x + threadIdx.x;
  if (ai >= num_active_edges) {
    return;
  }
  const int32_t ei = __ldg(&active_ee_edges[ai]);
  const DeformableCudaXpbdEdge e = edges[ei];
  if (e.flags & 1) {
    e_aabb_lo[ai] = make_float4(1e30f, 1e30f, 1e30f, -1.0f);
    e_aabb_hi[ai] = make_float4(-1e30f, -1e30f, -1e30f, 0.0f);
    e_cell_bounds[ai] = make_int4(0, 0, 0, -1);
    return;
  }
  const float3 a = make_f3(pos_im[e.v0]);
  const float3 b = make_f3(pos_im[e.v1]);
  if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) || !isfinite(b.x) || !isfinite(b.y) ||
      !isfinite(b.z))
  {
    e_aabb_lo[ai] = make_float4(1e30f, 1e30f, 1e30f, -1.0f);
    e_aabb_hi[ai] = make_float4(-1e30f, -1e30f, -1e30f, 0.0f);
    e_cell_bounds[ai] = make_int4(0, 0, 0, -1);
    return;
  }
  const float er = fmaxf(__ldg(&prev_r[e.v0].w), __ldg(&prev_r[e.v1].w));
  const float pad = er + extra_pad;
  const float lo_x = fminf(a.x, b.x);
  const float lo_y = fminf(a.y, b.y);
  const float lo_z = fminf(a.z, b.z);
  const float hi_x = fmaxf(a.x, b.x);
  const float hi_y = fmaxf(a.y, b.y);
  const float hi_z = fmaxf(a.z, b.z);

  const int32_t cx0 = int32_t(floorf((lo_x - pad) * inv_cell));
  const int32_t cy0 = int32_t(floorf((lo_y - pad) * inv_cell));
  const int32_t cz0 = int32_t(floorf((lo_z - pad) * inv_cell));
  const int32_t cx1 = int32_t(floorf((hi_x + pad) * inv_cell));
  const int32_t cy1 = int32_t(floorf((hi_y + pad) * inv_cell));
  const int32_t cz1 = int32_t(floorf((hi_z + pad) * inv_cell));
  const int32_t dx = cx1 - cx0;
  const int32_t dy = cy1 - cy0;
  const int32_t dz = cz1 - cz0;
  e_aabb_lo[ai] = make_float4(lo_x, lo_y, lo_z, 1.0f);
  e_aabb_hi[ai] = make_float4(hi_x, hi_y, hi_z, er);
  e_info[ai] = make_int4(e.v0, e.v1, ei, e.flags);
  if (dx < 0 || dy < 0 || dz < 0 || dx > 7 || dy > 7 || dz > 7 ||
      (dx + 1) * (dy + 1) * (dz + 1) > 64)
  {
    /* Long stretched edge -> route to overflow list instead of silently dropping! */
    e_cell_bounds[ai] = make_int4(cx0, cy0, cz0, -2);
    if (e_overflow_edges != nullptr && e_overflow_count != nullptr && max_e_overflow > 0) {
      const int32_t oidx = atomicAdd(e_overflow_count, 1);
      if (oidx < max_e_overflow) {
        e_overflow_edges[oidx] = ai;
      }
    }
    return;
  }
  e_cell_bounds[ai] = make_int4(cx0, cy0, cz0, dx | (dy << 4) | (dz << 8));

  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        atomicAdd(&e_cell_count[slot], 1);
      }
    }
  }
}

__global__ void kernel_xpbd_edge_hash_scatter(const int32_t num_active_edges,
                                              const uint32_t table_mask,
                                              const int32_t max_entries,
                                              const int4 *__restrict__ e_cell_bounds,
                                              int32_t *__restrict__ e_cell_cursor,
                                              int2 *__restrict__ e_entries)
{
  const int32_t ai = blockIdx.x * blockDim.x + threadIdx.x;
  if (ai >= num_active_edges) {
    return;
  }
  const int4 cb = __ldg(&e_cell_bounds[ai]);
  if (cb.w < 0) {
    return;
  }
  const int32_t cx0 = cb.x;
  const int32_t cy0 = cb.y;
  const int32_t cz0 = cb.z;
  const int32_t cx1 = cx0 + (cb.w & 15);
  const int32_t cy1 = cy0 + ((cb.w >> 4) & 15);
  const int32_t cz1 = cz0 + ((cb.w >> 8) & 15);
  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        const int32_t dst = atomicAdd(&e_cell_cursor[slot], 1);
        if (dst < max_entries) {
          e_entries[dst] = make_int2(ai, dev_pack_cell_tag(cx, cy, cz));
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
                                              const int2 *e_entries,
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

        const int32_t cell_tag = dev_pack_cell_tag(cx, cy, cz);
        for (int32_t k = begin; k < capped_end; ++k) {
          const int2 ent = e_entries[k];
          if (ent.y != cell_tag) {
            continue;
          }
          const int32_t ej = ent.x;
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
            dev_atomic_or_u8(in_contact, a0, fa);
          }
          if (wa1 > 0.0f) {
            dev_atomic_add_f4(dx_accum, a1, corr * (sa1 * wa1 * inv_denom), sa1);
            dev_atomic_or_u8(in_contact, a1, fa);
          }
          if (wb0 > 0.0f) {
            dev_atomic_add_f4(dx_accum, b0, corr * (-tb0 * wb0 * inv_denom), tb0);
            dev_atomic_or_u8(in_contact, b0, fb);
          }
          if (wb1 > 0.0f) {
            dev_atomic_add_f4(dx_accum, b1, corr * (-tb1 * wb1 * inv_denom), tb1);
            dev_atomic_or_u8(in_contact, b1, fb);
          }
          ++local_contacts;
        }
      }
    }
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

__global__ void kernel_xpbd_apply_contact_dx(const int32_t num_verts,
                                             float4 *__restrict__ pos_im,
                                             float4 *__restrict__ dx_accum,
                                             float *__restrict__ max_pen_accum,
                                             const int32_t *__restrict__ active_guard_ptr = nullptr)
{
  if (active_guard_ptr != nullptr && *active_guard_ptr <= 0) {
    return;
  }
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float max_p = max_pen_accum[vi];
  if (max_p > 0.0f) {
    const float4 p = pos_im[vi];
    if (p.w > 0.0f) {
      const float4 acc = dx_accum[vi];
      /* Penetration-weighted effective count: deep penetrations get FULL correction instead of
       * being diluted by shallow neighbor grazes! */
      const float eff_count = fmaxf(acc.w / fmaxf(max_p, 1e-12f), 1.0f);
      const float inv_w = fminf(0.85f, 0.90f / eff_count);
      const float3 dx = make_float3(acc.x, acc.y, acc.z) * inv_w;
      const float max_step = 0.12f;
      const float dl = len3(dx);
      const float s = (dl > max_step) ? (max_step / dl) : 1.0f;
      pos_im[vi] = make_float4(p.x + dx.x * s, p.y + dx.y * s, p.z + dx.z * s, p.w);
    }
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

constexpr int32_t PT_BUILD_BLOCK = 64;

/** Zero-LMEM SMEM-staged PT candidate builder (tag-filtered int2 entries -> 0 hash collisions,
 *  0 SMEM dedup on slot0, plane-reject before stitch/rest loads, 12KB SMEM -> 8 blk/SM!). */
__global__ __launch_bounds__(64, 8) void kernel_xpbd_build_pt_cands(
    const int32_t num_verts,
    const float inv_cell_size,
    const uint32_t table_mask,
    const float margin,
    const float sweep_pad,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const int2 *__restrict__ tri_entries,
    const int32_t max_entries,
    const int32_t *__restrict__ overflow_tris,
    const int32_t *__restrict__ overflow_count_ptr,
    const int32_t max_overflow,
    const float4 *__restrict__ t_aabb_lo,
    const float4 *__restrict__ t_aabb_hi,
    const int4 *__restrict__ t_tri_verts,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ body_id,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ collision_group,
    const uint8_t *__restrict__ self_collide_flag,
    const uint8_t *__restrict__ is_grain_flag,
    int32_t *__restrict__ cand_tris,
    int32_t *__restrict__ cand_counts,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  __shared__ int32_t s_local_tris[SURFACE_CAND_K][PT_BUILD_BLOCK];
  __shared__ float s_cand_d2[SURFACE_CAND_K][PT_BUILD_BLOCK];

  const int32_t tid = int32_t(threadIdx.x);
  const int32_t vi = blockIdx.x * blockDim.x + tid;
  if (vi >= num_verts) {
    return;
  }
  if (!self_collide_flag[vi] || is_grain_flag[vi]) {
    cand_counts[vi] = 0;
    return;
  }
  const float3 xi = make_f3(pos_im[vi]);
  const float4 pr_i = prev_r[vi];
  const float3 xi_prev = make_f3(pr_i);
  const float r_i = pr_i.w;
  const int32_t body_i = __ldg(&body_id[vi]);
  const int32_t grp_i = __ldg(&collision_group[vi]);

  /* Scalar register query slots + exact 32-bit cell tags (0B LMEM) along swept ray [xi_prev, xi]. */
  const int32_t cx0 = int32_t(floorf(xi.x * inv_cell_size));
  const int32_t cy0 = int32_t(floorf(xi.y * inv_cell_size));
  const int32_t cz0 = int32_t(floorf(xi.z * inv_cell_size));
  const uint32_t slot0 = dev_hash_cell(cx0, cy0, cz0, table_mask);
  const int32_t tag0 = dev_pack_cell_tag(cx0, cy0, cz0);

  const int32_t cxp = int32_t(floorf(xi_prev.x * inv_cell_size));
  const int32_t cyp = int32_t(floorf(xi_prev.y * inv_cell_size));
  const int32_t czp = int32_t(floorf(xi_prev.z * inv_cell_size));
  const uint32_t slot_p = dev_hash_cell(cxp, cyp, czp, table_mask);
  const int32_t tag_p = dev_pack_cell_tag(cxp, cyp, czp);

  uint32_t slot1 = slot0;
  int32_t tag1 = tag0;
  uint32_t slot2 = slot0;
  int32_t tag2 = tag0;
  int32_t num_q_slots = 1;
  if (cxp != cx0 || cyp != cy0 || czp != cz0) {
    const float3 xmid = (xi + xi_prev) * 0.5f;
    const int32_t cxm = int32_t(floorf(xmid.x * inv_cell_size));
    const int32_t cym = int32_t(floorf(xmid.y * inv_cell_size));
    const int32_t czm = int32_t(floorf(xmid.z * inv_cell_size));
    if ((cxm != cx0 || cym != cy0 || czm != cz0) &&
        (cxm != cxp || cym != cyp || czm != czp))
    {
      slot1 = dev_hash_cell(cxm, cym, czm, table_mask);
      tag1 = dev_pack_cell_tag(cxm, cym, czm);
      slot2 = slot_p;
      tag2 = tag_p;
      num_q_slots = 3;
    }
    else {
      slot1 = slot_p;
      tag1 = tag_p;
      num_q_slots = 2;
    }
  }

  int32_t cnt = 0;
  float worst_d2 = -1.0f;
  int32_t worst_idx = 0;

  const float3 xlo = make_float3(
      fminf(xi.x, xi_prev.x), fminf(xi.y, xi_prev.y), fminf(xi.z, xi_prev.z));
  const float3 xhi = make_float3(
      fmaxf(xi.x, xi_prev.x), fmaxf(xi.y, xi_prev.y), fmaxf(xi.z, xi_prev.z));
  const float3 rest_i = make_f3(rest_pos[vi]);
  const int32_t island_i = __ldg(&island_id[vi]);

  auto try_add_tri = [&](const int32_t ti, const bool check_dedup) {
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
    const float dx = fmaxf(lo.x - xi.x, fmaxf(0.0f, xi.x - hi.x));
    const float dy = fmaxf(lo.y - xi.y, fmaxf(0.0f, xi.y - hi.y));
    const float dz = fmaxf(lo.z - xi.z, fmaxf(0.0f, xi.z - hi.z));
    const float aabb_d2 = dx * dx + dy * dy + dz * dz;
    if (cnt == SURFACE_CAND_K && aabb_d2 * 0.25f > worst_d2) {
      return;
    }
    const int4 tv = __ldg(&t_tri_verts[ti]);
    if (vi == tv.x || vi == tv.y || vi == tv.z) {
      return;
    }
    if (body_i != t_body && !dev_groups_collide(grp_i, __ldg(&collision_group[tv.x]))) {
      return;
    }
    /* Plane distance reject BEFORE stitch/rest lookups & SMEM dedup (~70% early reject!). */
    const float3 a = make_f3(pos_im[tv.x]);
    const float3 b = make_f3(pos_im[tv.y]);
    const float3 c = make_f3(pos_im[tv.z]);
    const float3 fn = cross3(b - a, c - a);
    const float fn2 = dot3(fn, fn);
    float plane_d2 = 0.0f;
    bool swept_cross = false;
    if (fn2 > 1e-14f) {
      const float sd_num = dot3(xi - a, fn);
      plane_d2 = (sd_num * sd_num) / fn2;
      if (plane_d2 > pad * pad) {
        const float3 a_p = make_f3(prev_r[tv.x]);
        const float3 b_p = make_f3(prev_r[tv.y]);
        const float3 c_p = make_f3(prev_r[tv.z]);
        const float3 fn_p = cross3(b_p - a_p, c_p - a_p);
        const float sd_prev = dot3(xi_prev - a_p, (dot3(fn_p, fn_p) > 1e-14f) ? fn_p : fn);
        if (sd_num * sd_prev > 0.0f) {
          return;
        }
        swept_cross = true;
      }
    }
    const float d2 = fmaxf(aabb_d2, plane_d2);
    if (cnt == SURFACE_CAND_K && d2 * 0.25f > worst_d2) {
      return;
    }
    if (stitch_partner != nullptr) {
      const float r_pad = r_i + hi.w + margin * 2.0f + 0.002f;
      if (dev_verts_stitched(vi, tv.x, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(vi, tv.y, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(vi, tv.z, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
      {
        return;
      }
    }
    const int32_t tri_isl = __ldg(&island_id[tv.x]);
    int32_t eff_rest_vi = (island_i == tri_isl) ? vi : -1;
    if (eff_rest_vi < 0 && stitch_partner != nullptr) {
      eff_rest_vi = dev_find_stitch_partner_on_island(vi,
                                                      tri_isl,
                                                      island_id,
                                                      stitch_partner,
                                                      constraints,
                                                      vert_cons_offsets,
                                                      vert_cons_indices,
                                                      r_i + hi.w + margin * 2.0f + 0.002f);
    }
    const bool same_island = (eff_rest_vi >= 0);
    if (same_island && cnt == SURFACE_CAND_K && (d2 + 1e-6f) > worst_d2) {
      return;
    }
    if (check_dedup) {
      for (int32_t k = 0; k < cnt; ++k) {
        if (s_local_tris[k][tid] == ti) {
          return;
        }
      }
    }
    float key_d2;
    if (!same_island) {
      key_d2 = d2 * 0.25f;
      if (cnt == SURFACE_CAND_K && key_d2 > worst_d2) {
        return;
      }
    }
    else {
      const float3 ra = make_f3(rest_pos[tv.x]);
      const float3 rb = make_f3(rest_pos[tv.y]);
      const float3 rc = make_f3(rest_pos[tv.z]);
      const float3 r_mid = (ra + rb + rc) * (1.0f / 3.0f);
      const float3 eff_rest_i = (eff_rest_vi == vi) ? rest_i : make_f3(rest_pos[eff_rest_vi]);
      const float3 rd = eff_rest_i - r_mid;
      const float rd2 = dot3(rd, rd);
      const float min_d_est = r_i + hi.w + margin;
      const float nbr_r = min_d_est * 2.5f + 0.015f;
      const bool near_rest = (rd2 < nbr_r * nbr_r);
      bool active_near = false;
      if (near_rest) {
        const float3 c_mid = (a + b + c) * (1.0f / 3.0f);
        const float3 cd = xi - c_mid;
        const float cd2 = dot3(cd, cd);
        const float eff_min_d = fminf(min_d_est, sqrtf(fmaxf(rd2, 0.0f)) * 0.45f);
        if (swept_cross) {
          active_near = true;
        }
        else if (d2 < eff_min_d * eff_min_d && cd2 < rd2 * 0.55f) {
          active_near = true;
        }
        else if (cd2 < rd2 * 0.65f && fn2 > 1e-14f) {
          const float3 a_p = make_f3(prev_r[tv.x]);
          const float3 b_p = make_f3(prev_r[tv.y]);
          const float3 c_p = make_f3(prev_r[tv.z]);
          const float3 fn_p = cross3(b_p - a_p, c_p - a_p);
          const float sd_curr_n = dot3(xi - a, fn);
          const float sd_prev_n =
              dot3(xi_prev - a_p, (dot3(fn_p, fn_p) > 1e-14f) ? fn_p : fn);
          if (sd_curr_n * sd_prev_n <= 0.0f && dot3(fn, fn_p) > 0.0f) {
            active_near = true;
          }
        }
      }
      if (near_rest && !active_near && cnt >= (SURFACE_CAND_K - 8) &&
          d2 > min_d_est * min_d_est)
      {
        return;
      }
      key_d2 = (near_rest && !active_near) ? (d2 + 1.0f) : (d2 + 1e-6f);
    }

    if (cnt < SURFACE_CAND_K) {
      s_local_tris[cnt][tid] = ti;
      s_cand_d2[cnt][tid] = key_d2;
      if (key_d2 > worst_d2 || (key_d2 == worst_d2 && ti > s_local_tris[worst_idx][tid])) {
        worst_d2 = key_d2;
        worst_idx = cnt;
      }
      ++cnt;
    }
    else if (key_d2 < worst_d2 || (key_d2 == worst_d2 && ti < s_local_tris[worst_idx][tid])) {
      s_local_tris[worst_idx][tid] = ti;
      s_cand_d2[worst_idx][tid] = key_d2;
      worst_d2 = s_cand_d2[0][tid];
      worst_idx = 0;
      for (int32_t k = 1; k < SURFACE_CAND_K; ++k) {
        const float kd = s_cand_d2[k][tid];
        if (kd > worst_d2 || (kd == worst_d2 && s_local_tris[k][tid] > s_local_tris[worst_idx][tid]))
        {
          worst_d2 = kd;
          worst_idx = k;
        }
      }
    }
  };

  /* Slot 0 fast path: tag filter guarantees 100% unique tris in (cx0,cy0,cz0) -> ZERO SMEM dedup! */
  {
    const int32_t begin = __ldg(&cell_start[slot0]);
    const int32_t raw_end = __ldg(&cell_end[slot0]);
    const int32_t end = (raw_end < max_entries) ? raw_end : max_entries;
    for (int32_t ei = begin; ei < end; ++ei) {
      const int2 ent = __ldg(&tri_entries[ei]);
      if (ent.y == tag0) {
        try_add_tri(ent.x, false);
      }
    }
  }
  if (num_q_slots > 1) {
    const int32_t begin = __ldg(&cell_start[slot1]);
    const int32_t raw_end = __ldg(&cell_end[slot1]);
    const int32_t end = (raw_end < max_entries) ? raw_end : max_entries;
    for (int32_t ei = begin; ei < end; ++ei) {
      const int2 ent = __ldg(&tri_entries[ei]);
      if (ent.y == tag1) {
        try_add_tri(ent.x, true);
      }
    }
    if (num_q_slots > 2) {
      const int32_t begin2 = __ldg(&cell_start[slot2]);
      const int32_t raw_end2 = __ldg(&cell_end[slot2]);
      const int32_t end2 = (raw_end2 < max_entries) ? raw_end2 : max_entries;
      for (int32_t ei = begin2; ei < end2; ++ei) {
        const int2 ent = __ldg(&tri_entries[ei]);
        if (ent.y == tag2) {
          try_add_tri(ent.x, true);
        }
      }
    }
  }
  const int32_t raw_ov = overflow_count_ptr ? *overflow_count_ptr : 0;
  const int32_t ov_cnt = (raw_ov < max_overflow) ? raw_ov : max_overflow;
  for (int32_t oi = 0; oi < ov_cnt; ++oi) {
    try_add_tri(__ldg(&overflow_tris[oi]), true);
  }
  /* Direct coalesced SoA write (no pointless O(K^2) sort; PT narrowphase accumulates commutatively!). */
  for (int32_t k = 0; k < cnt; ++k) {
    cand_tris[size_t(k) * size_t(num_verts) + size_t(vi)] = s_local_tris[k][tid];
  }
  cand_counts[vi] = cnt;
}

/** Cold __noinline__ PT contact resolver (keeps rest_pos, swept CCD, friction & atomics out of
 *  the hot loop register set -> cuts kernel_xpbd_pt_self_collision_cands from 106r -> <=64r!). */
__device__ __noinline__ void dev_xpbd_resolve_pt_contact_cold(
    const int32_t vi,
    const int32_t ti,
    const int4 tv,
    const float3 xi,
    const float3 xi_prev,
    const float im_i,
    const int32_t island_i,
    float min_d,
    const float check_d,
    const float dist2,
    const float3 bary,
    const float3 diff,
    const float tri_r,
    const float tri_thick,
    const float layer_shock,
    const float3 shock_axis,
    const uint8_t ground_plane,
    const float ground_height,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const int32_t *__restrict__ island_id,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    uint8_t *__restrict__ in_contact,
    float3 &vi_dx_sum,
    float &vi_abs_pen,
    float &vi_max_pen,
    uint8_t &vi_hit,
    int32_t &local_contacts,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  if (stitch_partner != nullptr) {
    const float r_pad = min_d + 0.002f;
    if (dev_verts_stitched(vi, tv.x, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_verts_stitched(vi, tv.y, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
        dev_verts_stitched(vi, tv.z, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
    {
      return;
    }
  }
  const float4 a_im = pos_im[tv.x];
  const float4 b_im = pos_im[tv.y];
  const float4 c_im = pos_im[tv.z];
  const float3 a = make_f3(a_im);
  const float3 b = make_f3(b_im);
  const float3 c = make_f3(c_im);
  const float3 a_p = make_f3(prev_r[tv.x]);
  const float3 b_p = make_f3(prev_r[tv.y]);
  const float3 c_p = make_f3(prev_r[tv.z]);

  const float3 n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
  const float3 n_prev = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_curr);
  const float3 tri_disp = (a - a_p) * bary.x + (b - b_p) * bary.y + (c - c_p) * bary.z;
  const float3 rel_move = (xi - xi_prev) - tri_disp;
  const float3 cp_prev = a_p * bary.x + b_p * bary.y + c_p * bary.z;
  const float prev_sd = dot3(xi_prev - cp_prev, n_prev);
  const float curr_sd = dot3(diff, n_curr);
  const float n_dot_prev = dot3(n_curr, n_prev);

  /* Same-island (or across-stitch bridged) Houdini-faithful rest-space thickness clamp
   * (NEVER disables separate stacked sheets!). */
  bool is_rest_neighbor = false;
  bool bridged_same_island = false;
  {
    const int32_t tri_isl = __ldg(&island_id[tv.x]);
    int32_t eff_rest_vi = (island_i == tri_isl) ? vi : -1;
    if (eff_rest_vi < 0 && stitch_partner != nullptr) {
      eff_rest_vi = dev_find_stitch_partner_on_island(vi,
                                                      tri_isl,
                                                      island_id,
                                                      stitch_partner,
                                                      constraints,
                                                      vert_cons_offsets,
                                                      vert_cons_indices,
                                                      min_d + 0.002f);
      if (eff_rest_vi >= 0) {
        bridged_same_island = true;
      }
    }
    if (eff_rest_vi >= 0) {
      const float3 rest_i = make_f3(rest_pos[eff_rest_vi]);
      float3 rbary;
      int32_t rfeat = 6;
      const float3 rcp = dev_closest_point_tri_feat(rest_i,
                                                    make_f3(rest_pos[tv.x]),
                                                    make_f3(rest_pos[tv.y]),
                                                    make_f3(rest_pos[tv.z]),
                                                    rbary,
                                                    rfeat);
      const float3 rdiff = rest_i - rcp;
      const float rest_d2 = dot3(rdiff, rdiff);
      const float rest_nbr_d = min_d * 2.5f;
      if (rest_d2 < rest_nbr_d * rest_nbr_d) {
        is_rest_neighbor = true;
        const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
        if (rest_d < 1e-5f) {
          return;
        }
        /* Houdini rest-distance cap: flat rest cloth (d == rest_d) has ZERO repulsion/inflation! */
        min_d = fminf(min_d, rest_d * 0.45f);
      }
    }
    else if (stitch_partner != nullptr) {
      const float3 rest_i = make_f3(rest_pos[vi]);
      const int32_t tvs[3] = {tv.x, tv.y, tv.z};
      float best_rd2 = (min_d * 2.5f) * (min_d * 2.5f);
      for (int k = 0; k < 3; ++k) {
        const int32_t sp_k = dev_find_stitch_partner_on_island(tvs[k],
                                                               island_i,
                                                               island_id,
                                                               stitch_partner,
                                                               constraints,
                                                               vert_cons_offsets,
                                                               vert_cons_indices,
                                                               min_d + 0.002f);
        if (sp_k >= 0) {
          const float3 rd = rest_i - make_f3(rest_pos[sp_k]);
          const float rd2 = dot3(rd, rd);
          if (rd2 < best_rd2) {
            best_rd2 = rd2;
            is_rest_neighbor = true;
            bridged_same_island = true;
          }
        }
      }
      if (is_rest_neighbor) {
        const float rest_d = sqrtf(fmaxf(best_rd2, 0.0f));
        if (rest_d < 1e-5f) {
          return;
        }
        min_d = fminf(min_d, rest_d * 0.45f);
      }
    }
  }

  bool flipped = false;
  if (n_dot_prev > 0.25f) {
    if (dist2 < min_d * min_d && fabsf(prev_sd) > 1e-4f && curr_sd * prev_sd <= 0.0f) {
      if (bary.x > 0.02f && bary.y > 0.02f && bary.z > 0.02f) {
        flipped = true;
      }
      else if (fabsf(prev_sd) > 0.18f * min_d) {
        float3 pbary;
        int32_t pfeat = 6;
        const float3 cp_p_true = dev_closest_point_tri_feat(xi_prev, a_p, b_p, c_p, pbary, pfeat);
        const float prev_d = len3(xi_prev - cp_p_true);
        if (fabsf(prev_sd) >= 0.55f * prev_d) {
          flipped = true;
        }
      }
    }
    if (!flipped && dist2 < check_d * check_d && fabsf(prev_sd) > 1e-4f &&
        ((prev_sd > 0.0f && curr_sd < 0.0f) || (prev_sd < 0.0f && curr_sd > 0.0f)))
    {
      float t_hit = 2.0f;
      if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit) ||
          dev_segment_intersects_tri(xi - rel_move, rel_move, a, b, c, t_hit))
      {
        flipped = true;
      }
    }
    if (!flipped) {
      const float rel_len2 = dot3(rel_move, rel_move);
      if (rel_len2 > (0.5f * min_d) * (0.5f * min_d) && fabsf(prev_sd) > 1e-4f &&
          (!is_rest_neighbor || (curr_sd * prev_sd <= 0.0f)))
      {
        float t_hit = 2.0f;
        if (dev_segment_intersects_tri(xi_prev, rel_move, a_p, b_p, c_p, t_hit) ||
            (is_rest_neighbor &&
             dev_segment_intersects_tri(xi - rel_move, rel_move, a, b, c, t_hit)))
        {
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

  const float ground_tol = ground_height + fmaxf(tri_r, tri_thick) + 0.002f;
  const bool block_down = (ground_plane != 0 && n_push.z > 0.15f);
  const float im_a = (block_down && a.z <= ground_tol) ? 0.0f : a_im.w;
  const float im_b = (block_down && b.z <= ground_tol) ? 0.0f : b_im.w;
  const float im_c = (block_down && c.z <= ground_tol) ? 0.0f : c_im.w;

  const bool pt_sup = (in_contact[vi] & 2) != 0 || (im_i <= 0.0f);
  const bool tri_sup = ((in_contact[tv.x] | in_contact[tv.y] | in_contact[tv.z]) & 2) != 0 ||
                       (im_a <= 0.0f && im_b <= 0.0f && im_c <= 0.0f);
  const bool same_island =
      (island_id == nullptr) || (island_i == __ldg(&island_id[tv.x])) || bridged_same_island;
  const float eff_layer_shock = same_island ? 0.0f : layer_shock;
  bool prop_pt = false;
  bool prop_tri = false;
  const float shock = dev_compute_supported_layer_shock(
      n_push, shock_axis, eff_layer_shock, pt_sup, tri_sup, prop_pt, prop_tri);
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

  const float rel_n = dot3(rel_move, n_push);
  const float3 tan = rel_move - n_push * rel_n;
  const float tlen = len3(tan);
  float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
  if (tlen > 1e-7f) {
    const float mu_s = 0.5f * (__ldg(&friction_static[vi]) + __ldg(&tris[ti].friction_static));
    const float mu_d = 0.5f * (__ldg(&friction_dynamic[vi]) + __ldg(&tris[ti].friction_dynamic));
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
  const uint8_t tri_flag = prop_tri ? 3 : 1;
  if (w_a > 0.0f && bary.x > 1e-6f) {
    const float spen = pen * bary.x;
    dev_atomic_add_f4(dx_accum, tv.x, corr * (-bary.x * w_a * inv_denom), spen);
    dev_atomic_max_pos_float(&max_pen_accum[tv.x], spen);
    dev_atomic_or_u8(in_contact, tv.x, tri_flag);
  }
  if (w_b > 0.0f && bary.y > 1e-6f) {
    const float spen = pen * bary.y;
    dev_atomic_add_f4(dx_accum, tv.y, corr * (-bary.y * w_b * inv_denom), spen);
    dev_atomic_max_pos_float(&max_pen_accum[tv.y], spen);
    dev_atomic_or_u8(in_contact, tv.y, tri_flag);
  }
  if (w_c > 0.0f && bary.z > 1e-6f) {
    const float spen = pen * bary.z;
    dev_atomic_add_f4(dx_accum, tv.z, corr * (-bary.z * w_c * inv_denom), spen);
    dev_atomic_max_pos_float(&max_pen_accum[tv.z], spen);
    dev_atomic_or_u8(in_contact, tv.z, tri_flag);
  }
  ++local_contacts;
}

__global__ __launch_bounds__(128, 8) void kernel_xpbd_pt_self_collision_cands(
    const int32_t num_verts,
    const float margin,
    const float layer_shock,
    const float3 shock_axis,
    const uint8_t ground_plane,
    const float ground_height,
    const int32_t *__restrict__ cand_tris,
    const int32_t *__restrict__ cand_counts,
    const int4 *__restrict__ t_tri_verts,
    const float4 *__restrict__ t_aabb_hi,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    const int32_t *__restrict__ island_id,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    int32_t *contact_counter,
    uint8_t *__restrict__ in_contact,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const int32_t cnt = cand_counts[vi];
  if (cnt <= 0) {
    return;
  }
  const float4 xi_im = pos_im[vi];
  const float4 xi_pr = prev_r[vi];
  const float3 xi = make_f3(xi_im);
  const float3 xi_prev = make_f3(xi_pr);
  const float im_i = xi_im.w;
  const float r_i = xi_pr.w;
  const int32_t island_i = __ldg(&island_id[vi]);

  const float xlo_x = fminf(xi.x, xi_prev.x);
  const float xhi_x = fmaxf(xi.x, xi_prev.x);
  const float xlo_y = fminf(xi.y, xi_prev.y);
  const float xhi_y = fmaxf(xi.y, xi_prev.y);
  const float xlo_z = fminf(xi.z, xi_prev.z);
  const float xhi_z = fmaxf(xi.z, xi_prev.z);

  float3 vi_dx_sum = make_float3(0.0f, 0.0f, 0.0f);
  float vi_abs_pen = 0.0f;
  float vi_max_pen = 0.0f;
  uint8_t vi_hit = 0;
  int32_t local_contacts = 0;

  for (int32_t k = 0; k < cnt; ++k) {
    const int32_t ti = cand_tris[size_t(k) * size_t(num_verts) + size_t(vi)];
    const int4 tv = __ldg(&t_tri_verts[ti]);
    const float tri_thick = __ldg(&t_aabb_hi[ti].w);

    const float3 a = make_f3(pos_im[tv.x]);
    const float3 b = make_f3(pos_im[tv.y]);
    const float3 c = make_f3(pos_im[tv.z]);
    const float4 ap_r = prev_r[tv.x];
    const float4 bp_r = prev_r[tv.y];
    const float4 cp_r = prev_r[tv.z];
    const float tri_r = (ap_r.w + bp_r.w + cp_r.w) * (1.0f / 3.0f);
    const float min_d = r_i + fmaxf(tri_r, tri_thick) + margin;
    const float check_d = min_d * 3.5f;

    /* Exact swept AABB reject before closest-point evaluation. */
    if (xhi_x < fminf(fminf(a.x, fminf(b.x, c.x)), fminf(ap_r.x, fminf(bp_r.x, cp_r.x))) - check_d ||
        xlo_x > fmaxf(fmaxf(a.x, fmaxf(b.x, c.x)), fmaxf(ap_r.x, fmaxf(bp_r.x, cp_r.x))) + check_d ||
        xhi_y < fminf(fminf(a.y, fminf(b.y, c.y)), fminf(ap_r.y, fminf(bp_r.y, cp_r.y))) - check_d ||
        xlo_y > fmaxf(fmaxf(a.y, fmaxf(b.y, c.y)), fmaxf(ap_r.y, fmaxf(bp_r.y, cp_r.y))) + check_d ||
        xhi_z < fminf(fminf(a.z, fminf(b.z, c.z)), fminf(ap_r.z, fminf(bp_r.z, cp_r.z))) - check_d ||
        xlo_z > fmaxf(fmaxf(a.z, fmaxf(b.z, c.z)), fmaxf(ap_r.z, fmaxf(bp_r.z, cp_r.z))) + check_d)
    {
      continue;
    }

    float3 bary;
    int32_t feat = 6;
    const float3 cp = dev_closest_point_tri_feat(xi, a, b, c, bary, feat);
    const float3 diff = xi - cp;
    const float dist2 = dot3(diff, diff);

    bool need_cold = (dist2 < min_d * min_d);
    if (!need_cold) {
      const float3 a_p = make_f3(ap_r);
      const float3 b_p = make_f3(bp_r);
      const float3 c_p = make_f3(cp_r);
      const float3 n_curr = norm3_safe(cross3(b - a, c - a), make_float3(0.0f, 0.0f, 1.0f));
      const float3 n_prev = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_curr);
      if (dot3(n_curr, n_prev) > 0.25f) {
        const float3 cp_prev = a_p * bary.x + b_p * bary.y + c_p * bary.z;
        const float prev_sd = dot3(xi_prev - cp_prev, n_prev);
        const float curr_sd = dot3(diff, n_curr);
        if (curr_sd * prev_sd <= 0.0f) {
          need_cold = true;
        }
        else {
          const float3 tri_disp = (a - a_p) * bary.x + (b - b_p) * bary.y + (c - c_p) * bary.z;
          const float3 rel_move = (xi - xi_prev) - tri_disp;
          need_cold = (dot3(rel_move, rel_move) > (0.5f * min_d) * (0.5f * min_d));
        }
      }
    }
    if (!need_cold) {
      continue;
    }

    dev_xpbd_resolve_pt_contact_cold(vi,
                                     ti,
                                     tv,
                                     xi,
                                     xi_prev,
                                     im_i,
                                     island_i,
                                     min_d,
                                     check_d,
                                     dist2,
                                     bary,
                                     diff,
                                     tri_r,
                                     tri_thick,
                                     layer_shock,
                                     shock_axis,
                                     ground_plane,
                                     ground_height,
                                     tris,
                                     pos_im,
                                     prev_r,
                                     rest_pos,
                                     friction_static,
                                     friction_dynamic,
                                     island_id,
                                     dx_accum,
                                     max_pen_accum,
                                     in_contact,
                                     vi_dx_sum,
                                     vi_abs_pen,
                                     vi_max_pen,
                                     vi_hit,
                                     local_contacts,
                                     stitch_partner,
                                     constraints,
                                     vert_cons_offsets,
                                     vert_cons_indices);
  }
  if (vi_hit) {
    dev_atomic_add_f4(dx_accum, vi, vi_dx_sum, vi_abs_pen);
    dev_atomic_max_pos_float(&max_pen_accum[vi], vi_max_pen);
    dev_atomic_or_u8(in_contact, vi, vi_hit);
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/** Cold __noinline__ rest-space exclusion for same-island EE pairs (eliminates 2nd inlined
 *  dev_closest_pt_segments & rest state from kernel_xpbd_build_ee_pairs -> 77r -> <=48r!). */
__device__ __noinline__ bool dev_ee_is_rest_excluded(const int32_t a0,
                                                     const int32_t a1,
                                                     const int32_t b0,
                                                     const int32_t b1,
                                                     const float min_ab,
                                                     const float cur_d2,
                                                     const DeformableCudaVec3 *__restrict__ rest_pos)
{
  const float3 rA0 = make_f3(rest_pos[a0]);
  const float3 rA1 = make_f3(rest_pos[a1]);
  const float3 rA_mid = (rA0 + rA1) * 0.5f;
  const float rA_half = len3(rA1 - rA0) * 0.5f;
  const float3 rB0 = make_f3(rest_pos[b0]);
  const float3 rB1 = make_f3(rest_pos[b1]);
  const float3 rB_mid = (rB0 + rB1) * 0.5f;
  const float rB_half = len3(rB1 - rB0) * 0.5f;
  const float rest_excl = fminf(min_ab * 1.15f, (rA_half + rB_half) * 0.65f);
  const float close_r = min_ab * 2.25f;
  const float mid_excl = rA_half + rB_half + fmaxf(rest_excl, close_r);
  const float3 rmd = rA_mid - rB_mid;
  if (dot3(rmd, rmd) < mid_excl * mid_excl) {
    float rs, rt;
    dev_closest_pt_segments(rA0, rA1, rB0, rB1, rs, rt);
    const float3 rdiff = (rA0 * (1.0f - rs) + rA1 * rs) - (rB0 * (1.0f - rt) + rB1 * rt);
    const float rest_d2 = dot3(rdiff, rdiff);
    if (rest_d2 < rest_excl * rest_excl) {
      return true;
    }
    /* Filter out unfolded flat-cloth 1-hop quad-edge pairs (cur_d >= 0.85 * rest_d) so only
     * genuinely folding/approaching 1-hop pairs enter ee_pairs (faster + zero pair bloat)! */
    if (rest_d2 < close_r * close_r && cur_d2 >= rest_d2 * 0.7225f) {
      return true;
    }
  }
  return false;
}

/** Cold __noinline__ rest-space thickness clamp for close same-island EE pairs
 *  (keeps 2nd dev_closest_pt_segments & rest state out of kernel_xpbd_ee_self_collision_pairs!). */
__device__ __noinline__ float dev_ee_clamp_rest_min_d(
    const int32_t a0,
    const int32_t a1,
    const int32_t b0,
    const int32_t b1,
    const float min_d,
    const DeformableCudaVec3 *__restrict__ rest_pos)
{
  const float3 rA0 = make_f3(rest_pos[a0]);
  const float3 rA1 = make_f3(rest_pos[a1]);
  const float3 rB0 = make_f3(rest_pos[b0]);
  const float3 rB1 = make_f3(rest_pos[b1]);
  float rs, rt;
  dev_closest_pt_segments(rA0, rA1, rB0, rB1, rs, rt);
  const float3 rdiff = (rA0 * (1.0f - rs) + rA1 * rs) - (rB0 * (1.0f - rt) + rB1 * rt);
  const float rest_d2 = dot3(rdiff, rdiff);
  const float rest_clamp_d = min_d * 2.25f;
  if (rest_d2 < rest_clamp_d * rest_clamp_d) {
    const float rest_d = sqrtf(fmaxf(rest_d2, 0.0f));
    if (rest_d < 1e-5f) {
      return -1.0f;
    }
    return fminf(min_d, rest_d * 0.45f);
  }
  return min_d;
}

__global__ __launch_bounds__(128, 8) void kernel_xpbd_build_ee_pairs(
    const int32_t num_active_edges,
    const float inv_cell,
    const uint32_t table_mask,
    const float margin,
    const float sweep_pad,
    const int32_t *__restrict__ e_cell_start,
    const int32_t *__restrict__ e_cell_end,
    const int2 *__restrict__ e_entries,
    const int32_t max_entries,
    const float4 *__restrict__ e_aabb_lo,
    const float4 *__restrict__ e_aabb_hi,
    const int4 *__restrict__ e_cell_bounds,
    const int4 *__restrict__ e_info,
    const float4 *__restrict__ pos_im,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ body_id,
    const int32_t *__restrict__ island_id,
    const int32_t *__restrict__ collision_group,
    int2 *__restrict__ ee_pairs,
    int32_t *ee_pair_count,
    const int32_t max_ee_pairs,
    const int32_t *__restrict__ e_overflow_edges = nullptr,
    const int32_t *__restrict__ e_overflow_count = nullptr,
    const int32_t max_e_overflow = 0,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
{
  const int32_t ai = blockIdx.x * blockDim.x + threadIdx.x;
  if (ai >= num_active_edges) {
    return;
  }
  const float4 lo_i = __ldg(&e_aabb_lo[ai]);
  if (lo_i.w < 0.0f) {
    return;
  }
  const float4 hi_i = __ldg(&e_aabb_hi[ai]);
  const int4 cb_i = __ldg(&e_cell_bounds[ai]);
  if (cb_i.w == -1) {
    return;
  }
  const int4 info_a = __ldg(&e_info[ai]);
  const int32_t a0 = info_a.x;
  const int32_t a1 = info_a.y;
  const int32_t ei = info_a.z;
  const bool is_hair_a = (info_a.w & 8) != 0;
  const int32_t body_a = __ldg(&body_id[a0]);
  const int32_t island_a = __ldg(&island_id[a0]);
  const int32_t grp_a = __ldg(&collision_group[a0]);
  const float ra_max = hi_i.w;
  const float3 pa0 = make_f3(pos_im[a0]);
  const float3 pa1 = make_f3(pos_im[a1]);

  auto test_and_emit_aj = [&](const int32_t aj) {
    const float4 lo_j = __ldg(&e_aabb_lo[aj]);
    const float4 hi_j = __ldg(&e_aabb_hi[aj]);
    const float rb_max = hi_j.w;
    const float q_d = ra_max + rb_max + margin + sweep_pad;
    if (hi_i.x + q_d < lo_j.x || lo_i.x - q_d > hi_j.x || hi_i.y + q_d < lo_j.y ||
        lo_i.y - q_d > hi_j.y || hi_i.z + q_d < lo_j.z || lo_i.z - q_d > hi_j.z)
    {
      return;
    }
    const int4 info_b = __ldg(&e_info[aj]);
    const int32_t b0 = info_b.x;
    const int32_t b1 = info_b.y;
    if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) {
      return;
    }
    const int32_t body_b = __ldg(&body_id[b0]);
    if (body_a != body_b && !dev_groups_collide(grp_a, __ldg(&collision_group[b0]))) {
      return;
    }
    float s, t;
    const float3 pb0 = make_f3(pos_im[b0]);
    const float3 pb1 = make_f3(pos_im[b1]);
    dev_closest_pt_segments(pa0, pa1, pb0, pb1, s, t);
    if (!is_hair_a && !(info_b.w & 8) &&
        (s <= 0.02f || s >= 0.98f || t <= 0.02f || t >= 0.98f))
    {
      return;
    }
    const float3 cpA = pa0 * (1.0f - s) + pa1 * s;
    const float3 cpB = pb0 * (1.0f - t) + pb1 * t;
    const float3 d = cpA - cpB;
    const float cur_d2 = dot3(d, d);
    if (cur_d2 > q_d * q_d) {
      return;
    }
    if (stitch_partner != nullptr) {
      const float r_pad = ra_max + rb_max + margin * 2.0f + 0.002f;
      if (dev_verts_stitched(a0, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a0, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a1, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a1, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
      {
        return;
      }
    }
    if (island_a == __ldg(&island_id[b0])) {
      if (dev_ee_is_rest_excluded(a0, a1, b0, b1, ra_max + rb_max + margin, cur_d2, rest_pos)) {
        return;
      }
    }
    const int32_t dst = atomicAdd(ee_pair_count, 1);
    if (dst < max_ee_pairs) {
      ee_pairs[dst] = make_int2(ei, info_b.z);
    }
  };

  /* Query EVERY cell in e_cell_bounds[ai] (including pa1 & intermediate cells!) with exact O(1)
   * canonical overlap-corner dedup -> ZERO dropped crossings, ZERO duplicates, ZERO LMEM! */
  if (cb_i.w >= 0) {
    const int32_t cx0 = cb_i.x;
    const int32_t cy0 = cb_i.y;
    const int32_t cz0 = cb_i.z;
    const int32_t cx1 = cx0 + (cb_i.w & 15);
    const int32_t cy1 = cy0 + ((cb_i.w >> 4) & 15);
    const int32_t cz1 = cz0 + ((cb_i.w >> 8) & 15);
    for (int32_t cz = cz0; cz <= cz1; ++cz) {
      for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
          const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
          const int32_t cur_tag = dev_pack_cell_tag(cx, cy, cz);
          const int32_t begin = __ldg(&e_cell_start[slot]);
          const int32_t raw_end = __ldg(&e_cell_end[slot]);
          const int32_t end = (raw_end < max_entries) ? raw_end : max_entries;
          for (int32_t k = begin; k < end; ++k) {
            const int2 ent = __ldg(&e_entries[k]);
            if (ent.y != cur_tag || ent.x <= ai) {
              continue;
            }
            const int32_t aj = ent.x;
            const int4 cb_j = __ldg(&e_cell_bounds[aj]);
            if (cb_j.w < 0) {
              continue;
            }
            const int32_t ox = (cx0 > cb_j.x) ? cx0 : cb_j.x;
            const int32_t oy = (cy0 > cb_j.y) ? cy0 : cb_j.y;
            const int32_t oz = (cz0 > cb_j.z) ? cz0 : cb_j.z;
            if (cx != ox || cy != oy || cz != oz) {
              continue;
            }
            test_and_emit_aj(aj);
          }
        }
      }
    }
  }
  /* Also test against any long-edge overflow list (emits each (ai, aj) pair once with aj > ai,
   * OR if ai itself overflowed while aj did not, emits once here since ai isn't in e_entries!). */
  if (e_overflow_edges != nullptr && e_overflow_count != nullptr && max_e_overflow > 0) {
    const int32_t raw_ov = *e_overflow_count;
    const int32_t ov_cnt = (raw_ov < max_e_overflow) ? raw_ov : max_e_overflow;
    for (int32_t oi = 0; oi < ov_cnt; ++oi) {
      const int32_t aj = __ldg(&e_overflow_edges[oi]);
      if (aj == ai) {
        continue;
      }
      if (cb_i.w == -2 && aj < ai) {
        continue;
      }
      test_and_emit_aj(aj);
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
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ rest_pos,
    const int32_t *__restrict__ island_id,
    const float *__restrict__ friction_static,
    const float *__restrict__ friction_dynamic,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    int32_t *contact_counter,
    uint8_t *__restrict__ in_contact,
    const int32_t *__restrict__ stitch_partner = nullptr,
    const DeformableCudaConstraint *__restrict__ constraints = nullptr,
    const int32_t *__restrict__ vert_cons_offsets = nullptr,
    const int32_t *__restrict__ vert_cons_indices = nullptr)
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
    if (stitch_partner != nullptr) {
      const float r_pad = fmaxf(__ldg(&prev_r[a0].w), __ldg(&prev_r[a1].w)) +
                          fmaxf(__ldg(&prev_r[b0].w), __ldg(&prev_r[b1].w)) +
                          margin * 2.0f + 0.002f;
      if (dev_verts_stitched(a0, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a0, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a1, b0, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad) ||
          dev_verts_stitched(a1, b1, stitch_partner, constraints, vert_cons_offsets, vert_cons_indices, r_pad))
      {
        continue;
      }
    }

    const float4 pa0_im = pos_im[a0];
    const float4 pa1_im = pos_im[a1];
    const float4 pb0_im = pos_im[b0];
    const float4 pb1_im = pos_im[b1];
    const float3 pa0 = make_f3(pa0_im);
    const float3 pa1 = make_f3(pa1_im);
    const float3 pb0 = make_f3(pb0_im);
    const float3 pb1 = make_f3(pb1_im);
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

    const float rA = __ldg(&prev_r[a0].w) * (1.0f - s) + __ldg(&prev_r[a1].w) * s;
    const float rB = __ldg(&prev_r[b0].w) * (1.0f - t) + __ldg(&prev_r[b1].w) * t;
    float min_d = rA + rB + margin;
    float cross_d = min_d * 1.5f;
    if (dist2 >= cross_d * cross_d) {
      continue;
    }
    /* Clamp effective separation distance for close same-island rest pairs (rest_d < min_d * 2.25f)
     * so flat rest cloth NEVER inflates while 1-hop hairpin edge crossings are blocked cleanly! */
    bool is_close_rest = false;
    if (rest_pos != nullptr && island_id != nullptr &&
        __ldg(&island_id[a0]) == __ldg(&island_id[b0]))
    {
      const float clamped = dev_ee_clamp_rest_min_d(a0, a1, b0, b1, min_d, rest_pos);
      if (clamped <= 0.0f) {
        continue;
      }
      if (clamped < min_d) {
        is_close_rest = true;
        min_d = clamped;
        cross_d = min_d * 1.5f;
        if (dist2 >= cross_d * cross_d) {
          continue;
        }
      }
    }

    const float3 pa0_p = make_f3(prev_r[a0]);
    const float3 pa1_p = make_f3(prev_r[a1]);
    const float3 pb0_p = make_f3(prev_r[b0]);
    const float3 pb1_p = make_f3(prev_r[b1]);
    const float3 cpA_p = pa0_p * (1.0f - s) + pa1_p * s;
    const float3 cpB_p = pb0_p * (1.0f - t) + pb1_p * t;
    const float3 diff_p = cpA_p - cpB_p;
    const float dist_p = len3(diff_p);
    const float min_dp_flip = is_close_rest ? fmaxf(0.15f * min_d, 1e-4f) : 1e-4f;
    const bool crossed = (dist_p > min_dp_flip && dot3(diff, diff_p) < 0.0f);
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
        (ground_plane && n_push.z < -0.15f && pa0.z <= gtol_a) ? 0.0f : pa0_im.w;
    const float ima1 =
        (ground_plane && n_push.z < -0.15f && pa1.z <= gtol_a) ? 0.0f : pa1_im.w;
    const float imb0 =
        (ground_plane && n_push.z > 0.15f && pb0.z <= gtol_b) ? 0.0f : pb0_im.w;
    const float imb1 =
        (ground_plane && n_push.z > 0.15f && pb1.z <= gtol_b) ? 0.0f : pb1_im.w;

    const bool ea_sup =
        ((in_contact[a0] | in_contact[a1]) & 2) != 0 || (ima0 <= 0.0f && ima1 <= 0.0f);
    const bool eb_sup =
        ((in_contact[b0] | in_contact[b1]) & 2) != 0 || (imb0 <= 0.0f && imb1 <= 0.0f);
    const bool same_island =
        (island_id == nullptr) || (__ldg(&island_id[a0]) == __ldg(&island_id[b0]));
    const float eff_layer_shock = same_island ? 0.0f : layer_shock;
    bool prop_a = false;
    bool prop_b = false;
    const float shock = dev_compute_supported_layer_shock(
        n_push, shock_axis, eff_layer_shock, ea_sup, eb_sup, prop_a, prop_b);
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
      dev_atomic_or_u8(in_contact, a0, fa);
    }
    if (wa1 > 0.0f && sa1 > 1e-6f) {
      const float sp = pen * sa1;
      dev_atomic_add_f4(dx_accum, a1, corr * (sa1 * wa1 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[a1], sp);
      dev_atomic_or_u8(in_contact, a1, fa);
    }
    if (wb0 > 0.0f && tb0 > 1e-6f) {
      const float sp = pen * tb0;
      dev_atomic_add_f4(dx_accum, b0, corr * (-tb0 * wb0 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[b0], sp);
      dev_atomic_or_u8(in_contact, b0, fb);
    }
    if (wb1 > 0.0f && tb1 > 1e-6f) {
      const float sp = pen * tb1;
      dev_atomic_add_f4(dx_accum, b1, corr * (-tb1 * wb1 * inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[b1], sp);
      dev_atomic_or_u8(in_contact, b1, fb);
    }
    ++local_contacts;
  }
  dev_block_add_contacts(local_contacts, contact_counter);
}

/* -------------------------------------------------------------------- */
/** 12. Collider-Point vs Cloth-Triangle Push-Out (Parallelized 1 Block of 64 Threads per Pt!) */

__global__ __launch_bounds__(64, 8) void kernel_collider_pts_vs_cloth_tris(
    const int32_t num_col_pts,
    const float substep_t,
    const float inv_substeps,
    const float inv_cell_size,
    const uint32_t table_mask,
    const float margin,
    const float global_dynamic_scale,
    const DeformableCudaColliderPt *__restrict__ col_pts,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const int2 *__restrict__ tri_entries,
    const int32_t max_entries,
    const float4 *__restrict__ t_aabb_lo,
    const float4 *__restrict__ t_aabb_hi,
    const int4 *__restrict__ t_tri_verts,
    const DeformableCudaClothTri *__restrict__ tris,
    const float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    float4 *__restrict__ dx_accum,
    float *__restrict__ max_pen_accum,
    int32_t *contact_counter,
    uint8_t *__restrict__ in_contact,
    const DeformableCudaParams params = DeformableCudaParams{},
    const float tri_compact_pad = 0.0f,
    const int32_t *__restrict__ overflow_tris = nullptr,
    const int32_t *__restrict__ overflow_count_ptr = nullptr,
    const int32_t max_overflow = 0)
{
  const int32_t cpi = int32_t(blockIdx.x);
  if (cpi >= num_col_pts) {
    return;
  }
  (void)global_dynamic_scale;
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

  const float col_disp_pad = cp_info.is_static ? 0.004f : fmaxf(len3(col_disp) + 0.004f, 0.008f);
  const float query_r = cp_info.thickness + margin + col_disp_pad;
  const int32_t ccx = int32_t(floorf(pc.x * inv_cell_size));
  const int32_t ccy = int32_t(floorf(pc.y * inv_cell_size));
  const int32_t ccz = int32_t(floorf(pc.z * inv_cell_size));
  const int32_t cx0 = max(ccx - 1, int32_t(floorf((pc.x - query_r) * inv_cell_size)));
  const int32_t cy0 = max(ccy - 1, int32_t(floorf((pc.y - query_r) * inv_cell_size)));
  const int32_t cz0 = max(ccz - 1, int32_t(floorf((pc.z - query_r) * inv_cell_size)));
  const int32_t cx1 = min(ccx + 1, int32_t(floorf((pc.x + query_r) * inv_cell_size)));
  const int32_t cy1 = min(ccy + 1, int32_t(floorf((pc.y + query_r) * inv_cell_size)));
  const int32_t cz1 = min(ccz + 1, int32_t(floorf((pc.z + query_r) * inv_cell_size)));
  const bool multi_cell = (cx0 != cx1 || cy0 != cy1 || cz0 != cz1);

  int32_t local_contacts = 0;

  auto process_tri = [&](const int32_t ti, const int32_t cx, const int32_t cy, const int32_t cz, const bool check_dedup) {
    const float4 lo = __ldg(&t_aabb_lo[ti]);
    if (__float_as_int(lo.w) < 0) {
      return;
    }
    const float4 hi = __ldg(&t_aabb_hi[ti]);
    const float tri_thick = hi.w;
    if (check_dedup) {
      const float tpad = tri_thick + tri_compact_pad;
      const int32_t tx0 = int32_t(floorf((lo.x - tpad) * inv_cell_size));
      const int32_t ty0 = int32_t(floorf((lo.y - tpad) * inv_cell_size));
      const int32_t tz0 = int32_t(floorf((lo.z - tpad) * inv_cell_size));
      if (cx != max(cx0, tx0) || cy != max(cy0, ty0) || cz != max(cz0, tz0)) {
        return;
      }
    }
    const float qpad = cp_info.thickness + tri_thick + margin + col_disp_pad;
    if (pc.x < lo.x - qpad || pc.x > hi.x + qpad || pc.y < lo.y - qpad || pc.y > hi.y + qpad ||
        pc.z < lo.z - qpad || pc.z > hi.z + qpad)
    {
      return;
    }
    const int4 tv = __ldg(&t_tri_verts[ti]);
    const float4 a_im = pos_im[tv.x];
    const float4 b_im = pos_im[tv.y];
    const float4 c_im = pos_im[tv.z];
    const float3 a = make_f3(a_im);
    const float3 b = make_f3(b_im);
    const float3 c = make_f3(c_im);
    float3 bary;
    int32_t feat = 6;
    const float3 tri_cp = dev_closest_point_tri_feat(pc, a, b, c, bary, feat);
    const float3 diff = tri_cp - pc; /* vector from rigid collider pt -> cloth triangle */
    const float dist2 = dot3(diff, diff);

    const float4 ap_r = prev_r[tv.x];
    const float4 bp_r = prev_r[tv.y];
    const float4 cp_r = prev_r[tv.z];
    const float tri_r = (ap_r.w + bp_r.w + cp_r.w) * (1.0f / 3.0f);
    const float min_d = fmaxf(tri_r, tri_thick) + cp_info.thickness + margin;
    const float sd_curr = dot3(diff, nc);

    const bool in_min_d = (dist2 < min_d * min_d);
    const bool can_sweep =
        (!cp_info.is_closed || sd_curr < min_d) && (dist2 < (min_d * 4.5f) * (min_d * 4.5f));
    if (!in_min_d && !can_sweep) {
      return;
    }

    const float3 a_p = make_f3(ap_r);
    const float3 b_p = make_f3(bp_r);
    const float3 c_p = make_f3(cp_r);
    const float3 tri_cp_p = a_p * bary.x + b_p * bary.y + c_p * bary.z;
    const float3 pc_p = pc - col_disp;

    bool swept_crossed = false;
    float3 n_tri_c = nc;
    float sd_tri_p = 0.0f;
    float sd_tri_c = 0.0f;
    if (can_sweep) {
      n_tri_c = norm3_safe(cross3(b - a, c - a), nc);
      const float3 n_tri_p = norm3_safe(cross3(b_p - a_p, c_p - a_p), n_tri_c);
      sd_tri_p = dot3(tri_cp_p - pc_p, n_tri_p);
      sd_tri_c = dot3(diff, n_tri_c);
      /* Require real relative crossing motion so sub-mm resting jitter on a static bar corner
       * never triggers spurious swept_crossed snaps! */
      const float3 rel_ray = col_disp - (tri_cp - tri_cp_p);
      if (fabsf(sd_tri_p) > 0.15f * min_d &&
          dot3(rel_ray, rel_ray) > (0.25f * min_d) * (0.25f * min_d) &&
          ((sd_tri_p > 0.0f && sd_tri_c < 0.0f) || (sd_tri_p < 0.0f && sd_tri_c > 0.0f)))
      {
        if (!cp_info.is_closed || dot3(rel_ray, nc) > 0.0f) {
          float t_hit = 2.0f;
          if (dev_segment_intersects_tri(pc_p, rel_ray, a_p, b_p, c_p, t_hit)) {
            swept_crossed = true;
          }
        }
      }
    }
    if (!swept_crossed && !in_min_d) {
      return;
    }

    const float dist = sqrtf(fmaxf(dist2, 0.0f));
    float3 n_push;
    float pen;
    if (swept_crossed) {
      const float prev_sign = (sd_tri_p >= 0.0f) ? 1.0f : -1.0f;
      n_push = n_tri_c * prev_sign;
      if (cp_info.is_closed && dot3(n_push, nc) < 0.0f) {
        n_push = nc;
      }
      pen = min_d + fabsf(sd_tri_c);
    }
    else if (cp_info.is_closed && sd_curr < 0.0f) {
      n_push = nc;
      pen = min_d - sd_curr;
    }
    else {
      n_push = (dist > 1e-7f) ? (diff * (1.0f / dist)) : nc;
      pen = min_d - dist;
    }
    pen = fminf(pen, swept_crossed ? 0.06f : (min_d * 2.0f));
    if (pen <= 1e-7f) {
      return;
    }

    float wa, wb, wc;
    dev_clamp_tri_weights(a_im.w, b_im.w, c_im.w, wa, wb, wc);
    const float denom = bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
    if (denom <= 1e-12f) {
      return;
    }
    const float inv_denom = 1.0f / denom;

    const float3 rel = (tri_cp - tri_cp_p) - col_disp;
    const float rel_n = dot3(rel, n_push);
    const float3 tan = rel - n_push * rel_n;
    const float tlen = len3(tan);
    float3 fric_vec = make_float3(0.0f, 0.0f, 0.0f);
    if (tlen > 1e-7f) {
      float mus = 0.0f, mud = 0.0f;
      dev_eval_effective_coulomb_friction(__ldg(&tris[ti].friction_static),
                                          __ldg(&tris[ti].friction_dynamic),
                                          cp_info.friction_static,
                                          cp_info.friction_dynamic,
                                          params,
                                          mus,
                                          mud);
      if (mus > 0.0f || mud > 0.0f) {
        const float ldPnml = pen;
        const float ratio = (tlen <= mus * ldPnml) ? 1.0f : fminf(mud * ldPnml / tlen, 1.0f);
        fric_vec = tan * (-ratio);
      }
    }
    const float3 corr = n_push * pen + fric_vec;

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
    const float eff_denom = b0 * b0 * wa + b1 * b1 * wb + b2 * b2 * wc;
    const float eff_inv_denom = (eff_denom > 1e-12f) ? (1.0f / eff_denom) : inv_denom;
    if (wa > 0.0f && b0 > 1e-6f) {
      const float sp = pen * b0;
      dev_atomic_add_f4(dx_accum, tv.x, corr * (b0 * wa * eff_inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[tv.x], sp);
      dev_atomic_or_u8(in_contact, tv.x, 3);
    }
    if (wb > 0.0f && b1 > 1e-6f) {
      const float sp = pen * b1;
      dev_atomic_add_f4(dx_accum, tv.y, corr * (b1 * wb * eff_inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[tv.y], sp);
      dev_atomic_or_u8(in_contact, tv.y, 3);
    }
    if (wc > 0.0f && b2 > 1e-6f) {
      const float sp = pen * b2;
      dev_atomic_add_f4(dx_accum, tv.z, corr * (b2 * wc * eff_inv_denom), sp);
      dev_atomic_max_pos_float(&max_pen_accum[tv.z], sp);
      dev_atomic_or_u8(in_contact, tv.z, 3);
    }
    ++local_contacts;
  };

  for (int32_t cz = cz0; cz <= cz1; ++cz) {
    for (int32_t cy = cy0; cy <= cy1; ++cy) {
      for (int32_t cx = cx0; cx <= cx1; ++cx) {
        const uint32_t slot = dev_hash_cell(cx, cy, cz, table_mask);
        const int32_t begin = __ldg(&cell_start[slot]);
        const int32_t raw_end = __ldg(&cell_end[slot]);
        const int32_t end = (raw_end < max_entries) ? raw_end : max_entries;
        const int32_t capped_end = (end - begin > 192) ? (begin + 192) : end;
        const int32_t cur_tag = dev_pack_cell_tag(cx, cy, cz);
        for (int32_t ei = begin + int32_t(threadIdx.x); ei < capped_end;
             ei += int32_t(blockDim.x))
        {
          const int2 ent = __ldg(&tri_entries[ei]);
          if (ent.y == cur_tag) {
            process_tri(ent.x, cx, cy, cz, multi_cell);
          }
        }
      }
    }
  }
  if (overflow_tris != nullptr && overflow_count_ptr != nullptr && max_overflow > 0) {
    const int32_t raw_ov = *overflow_count_ptr;
    const int32_t ov_cnt = (raw_ov < max_overflow) ? raw_ov : max_overflow;
    for (int32_t oi = int32_t(threadIdx.x); oi < ov_cnt; oi += int32_t(blockDim.x)) {
      process_tri(__ldg(&overflow_tris[oi]), 0, 0, 0, false);
    }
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
                                      float4 *__restrict__ pos_im,
                                      float4 *__restrict__ prev_r,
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
                                      float *d_substep_t_out,
                                      const DeformableCudaFrameParams *d_frame_params = nullptr,
                                      const int32_t sub_idx = 0)
{
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 && d_substep_t_out != nullptr) {
    *d_substep_t_out = substep_t;
  }
  if (i >= num_verts) {
    return;
  }

  const float eff_sub_sim_time =
      (d_frame_params != nullptr) ? (d_frame_params->sim_time + float(sub_idx) * h) : sub_sim_time;
  const int32_t eff_sub_counter =
      (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                    substep_counter;

  const float4 p_cur_im = pos_im[i];
  const float3 p_cur = make_f3(p_cur_im);
  const float4 p_prev_r = prev_r[i];
  const float3 p_prev_old = make_f3(p_prev_r);
  const float3 v_cur = make_f3(vel[i]);
  const float3 v_prev_old = make_f3(prev_vel[i]);
  const uint8_t was_in_contact = in_contact[i];

  plast_pos[i] = to_cvec3(p_prev_old);
  prev_r[i] = make_float4(p_cur.x, p_cur.y, p_cur.z, p_prev_r.w);
  vlast_vel[i] = to_cvec3(v_prev_old);
  prev_vel[i] = to_cvec3(v_cur);
  in_contact[i] = 0;

  const float im = inv_mass[i];
  if (im <= 0.0f) {
    pos_im[i] = make_float4(p_cur.x, p_cur.y, p_cur.z, 0.0f);
    x_tilde[i] = to_cvec3(p_cur);
    avbd_m_inv_h2[i] = 0.0f;
    fallback[i] = 1;
    return;
  }

  float3 v = v_cur;
  const float vdamp = fminf(fmaxf(params.global_damping + damping[i], 0.0f), 0.99f);
  if (vdamp > 0.0f) {
    v = v * powf(1.0f - vdamp, 24.0f * h);
  }

  float3 acc = make_f3(params.gravity) + make_f3(params.custom_force);
  if (params.turbulence_strength > 0.0f) {
    const float px = p_cur.x * params.turbulence_scale + eff_sub_sim_time * params.turbulence_speed;
    const float py =
        p_cur.y * params.turbulence_scale - 0.7f * eff_sub_sim_time * params.turbulence_speed;
    const float pz =
        p_cur.z * params.turbulence_scale + 0.5f * eff_sub_sim_time * params.turbulence_speed;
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
      const float px = p_cur.x * f.scale + eff_sub_sim_time * f.speed;
      const float py = p_cur.y * f.scale - 0.7f * eff_sub_sim_time * f.speed;
      const float pz = p_cur.z * f.scale + 0.5f * eff_sub_sim_time * f.speed;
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
    else if (f.kind == 6) {
      const float3 wind = make_f3(f.vec);
      const float3 v_rel = v - wind;
      const float drag_k = fmaxf(f.strength * fall, 0.0f);
      if (drag_k > 0.0f) {
        const float scale = 1.0f / (1.0f + drag_k * len3(v_rel) * h);
        v = wind + v_rel * scale;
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
  float kappa = (params.warm_start_factor > 0.0f) ? 1.0f : 0.0f;
  (void)was_in_contact;
  if (use_resting_accel_proj != 0 && eff_sub_counter > 0 && kappa > 0.0f) {
    const float acc_l2 = dot3(acc, acc);
    if (acc_l2 > 1e-8f) {
      const float3 a_est = (v_cur - v_prev_old) * inv_h;
      kappa = fminf(fmaxf(dot3(a_est, acc) / acc_l2, 0.0f), 1.0f);
    }
  }
  const float3 v_full = v + acc * h;
  const float3 v_ws = v + acc * (kappa * h);

  float3 y_target;
  float3 p_init;
  if (params.second_order_integration && eff_sub_counter > 0 && fallback[i] == 0 &&
      use_resting_accel_proj == 0)
  {
    const float3 dvdt = v_full - v_cur;
    const float3 newv =
        v_cur * (4.0f / 3.0f) - v_prev_old * (1.0f / 3.0f) + dvdt * (2.0f / 3.0f);
    p_init = p_cur * (4.0f / 3.0f) - p_prev_old * (1.0f / 3.0f) + newv * (2.0f * h / 3.0f);
    y_target = p_init;
    avbd_m_inv_h2[i] = base_m_h2 * 2.25f;
  }
  else {
    y_target = p_cur + v_full * h;
    p_init = p_cur + v_ws * h;
    avbd_m_inv_h2[i] = base_m_h2;
  }

  vel[i] = to_cvec3(v_full);
  x_tilde[i] = to_cvec3(y_target);
  pos_im[i] = make_float4(p_init.x, p_init.y, p_init.z, im);
  /* NOTE: Do NOT clear fallback[i] here! kernel_xpbd_calc_v reads fallback[i] to ensure clean
   * BDF1 recovery after topology_dirty/state_dirty/contact-exit and updates fallback[i] after. */
  if (use_resting_accel_proj != 0) {
    fallback[i] = 1;
  }
}

/** Snap animated hard-pinned vertices (inv_mass == 0 or non-breakable high-stiffness Pin/Attach)
 *  per substep in BOTH XPBD and AVBD, locking pos_im.w = 0 so elastic/contact/smoothing sweeps
 *  achieve 0.0000m drift! */
__global__ void kernel_avbd_snap_hard_pins(const int32_t num_constraints,
                                           const float substep_t,
                                           const uint8_t lock_kinematic,
                                           const DeformableCudaConstraint *__restrict__ constraints,
                                           const float *__restrict__ inv_mass,
                                           float4 *__restrict__ pos_im,
                                           DeformableCudaVec3 *__restrict__ x_tilde,
                                           const int32_t *d_num_constraints = nullptr)
{
  const int32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active_n =
      (d_num_constraints != nullptr) ? (*d_num_constraints) : num_constraints;
  if (ci >= num_constraints || ci >= active_n) {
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
                           (!(c.flags & 2) && c.stiffness >= 1e5f && lock_kinematic != 0);
  if (is_hard_pin) {
    const float3 tgt = make_f3(c.target_prev) * (1.0f - substep_t) +
                       make_f3(c.target_curr) * substep_t;
    const float out_im = (lock_kinematic != 0) ? 0.0f : inv_mass[c.v0];
    pos_im[c.v0] = make_float4(tgt.x, tgt.y, tgt.z, out_im);
    if (x_tilde != nullptr) {
      x_tilde[c.v0] = to_cvec3(tgt);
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
    const float4 *__restrict__ prev_r,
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
  const float3 q0 = make_f3(prev_r[hg.v0]);
  const float3 q1 = make_f3(prev_r[hg.v1]);
  const float3 q2 = make_f3(prev_r[hg.v2]);
  const float3 q3 = make_f3(prev_r[hg.v3]);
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

/** Templated AVBD Vertex-Block Newton step (<HAS_HINGES, HAS_CONS>) eliminates dead paths
 *  and active 20B/24B register spills completely! */
template<bool HAS_HINGES, bool HAS_CONS>
__device__ __forceinline__ void dev_avbd_solve_single_vertex(
    const int32_t vi,
    const float h,
    const float substep_t,
    const DeformableCudaParams &params,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ L_edge_stretch,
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
  const float4 xi_im = pos_im[vi];
  const float im = xi_im.w;
  if (im <= 0.0f) {
    return;
  }
  bool has_h = false;
  if constexpr (HAS_HINGES) {
    has_h = (vert_hinge_offsets != nullptr && hinges != nullptr &&
             vert_hinge_offsets[vi + 1] > vert_hinge_offsets[vi]);
  }
  bool has_c = false;
  if constexpr (HAS_CONS) {
    has_c = (vert_cons_offsets != nullptr && constraints != nullptr &&
             vert_cons_offsets[vi + 1] > vert_cons_offsets[vi]);
  }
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
  const float3 xi = make_f3(xi_im);
  const float3 xi_prev = make_f3(prev_r[vi]);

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

  /* NOTE: Membrane edges were already solved by emit_edge_sweep() around the inertial anchor,
   * so do NOT add un-paired membrane Hessian (up to 192*m_eff_h2) without its matching gradient —
   * doing so over-damps in-plane hinge & bilateral stitch Newton steps by 100x-200x! */
  (void)xpbd_edges;
  (void)L_edge_stretch;
  (void)vert_xpbd_edge_offsets;
  (void)vert_xpbd_edge_indices;

  /* 3. Coupled Stiff Dihedral Hinges (compiled ONLY when HAS_HINGES == true!). */
  if constexpr (HAS_HINGES) {
    if (has_h) {
      const int32_t hb = vert_hinge_offsets[vi];
      const int32_t he = vert_hinge_offsets[vi + 1];
      for (int32_t e = hb; e < he; ++e) {
        const int32_t hi = vert_hinge_indices[e];
        const DeformableCudaHinge hg = hinges[hi];
        if (!hg.active || hg.stiffness <= 0.0f) {
          continue;
        }
        const float3 p0 = make_f3(pos_im[hg.v0]);
        const float3 p1 = make_f3(pos_im[hg.v1]);
        const float3 p2 = make_f3(pos_im[hg.v2]);
        const float3 p3 = make_f3(pos_im[hg.v3]);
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
        /* Exact Rayleigh hinge damping divides dtheta_vel (= theta_dot * h) by h! */
        const float damp_k = (hg.damping > 0.0f) ? (kb * hg.damping * inv_h) : 0.0f;
        const float f_b = kb * dtheta + damp_k * dtheta_vel;
        gx += f_b * dtheta_dx.x;
        gy += f_b * dtheta_dx.y;
        gz += f_b * dtheta_dx.z;
        add_outer_f(dtheta_dx, kb + damp_k);
      }
    }
  }

  /* 4. Coupled AVBD Bilateral Constraints (compiled ONLY when HAS_CONS == true!). */
  bool has_ext_pin = false;
  if constexpr (HAS_CONS) {
    if (has_c) {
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
        /* Exact Rayleigh bilateral damping divides rel_dx (= v_rel * h) by h! */
        const float damp_k =
            (c.damping > 0.0f) ? fminf(c.damping * beta * inv_h, m_eff_h2 * 8.0f) : 0.0f;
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
            other_p = make_f3(pos_im[other]);
            other_prev = make_f3(prev_r[other]);
          }
          else {
            other_p = make_f3(c.target_prev) * (1.0f - substep_t) +
                      make_f3(c.target_curr) * substep_t;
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
          const float3 other_p = make_f3(pos_im[other]);
          const float3 diff = xi - other_p;
          const float dist = len3(diff);
          if (c.rest_length <= 1e-6f) {
            gx += (c.lambda.x * sign + beta_raw * diff.x) * inv_dc;
            gy += (c.lambda.y * sign + beta_raw * diff.y) * inv_dc;
            gz += (c.lambda.z * sign + beta_raw * diff.z) * inv_dc;
            add_diag_f(beta);
            if (damp_k > 0.0f) {
              const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_r[other]));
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
              const float3 rel_dx = (xi - xi_prev) - (other_p - make_f3(prev_r[other]));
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
  const float3 p_new = xi + dx * scale;
  pos_im[vi] = make_float4(p_new.x, p_new.y, p_new.z, im);
  (void)cheb_prev;
  (void)cheb_curr;
}

template<bool HAS_HINGES, bool HAS_CONS>
__global__ __launch_bounds__(256, 4) void kernel_avbd_vertex_block_step(
    const int32_t batch_start,
    const int32_t batch_count,
    const float h,
    const float *substep_t_ptr,
    const DeformableCudaParams params,
    const int32_t *__restrict__ color_verts,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ L_edge_stretch,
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
  dev_avbd_solve_single_vertex<HAS_HINGES, HAS_CONS>(vi,
                                                     h,
                                                     substep_t,
                                                     params,
                                                     pos_im,
                                                     prev_r,
                                                     x_tilde,
                                                     avbd_m_inv_h2,
                                                     xpbd_edges,
                                                     L_edge_stretch,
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
template<bool HAS_HINGES, bool HAS_CONS>
__global__ __launch_bounds__(256, 4) void kernel_avbd_vertex_block_fused_colors(
    const int32_t num_colors,
    const int32_t *__restrict__ color_offsets,
    const float h,
    const float *substep_t_ptr,
    const DeformableCudaParams params,
    const int32_t *__restrict__ color_verts,
    float4 *__restrict__ pos_im,
    const float4 *__restrict__ prev_r,
    const DeformableCudaVec3 *__restrict__ x_tilde,
    const float *__restrict__ avbd_m_inv_h2,
    const DeformableCudaXpbdEdge *__restrict__ xpbd_edges,
    const float *__restrict__ L_edge_stretch,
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
      dev_avbd_solve_single_vertex<HAS_HINGES, HAS_CONS>(color_verts[idx],
                                                         h,
                                                         substep_t,
                                                         params,
                                                         pos_im,
                                                         prev_r,
                                                         x_tilde,
                                                         avbd_m_inv_h2,
                                                         xpbd_edges,
                                                         L_edge_stretch,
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
      L_edge_sync[ei] = 0.0f;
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
      L_edge_sync[ei] = 0.0f;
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
    L_edge_sync[loff * num_edges + ei] = -lam * (h * h);
  }

  if (C > 5e-4f * l0) {
    const float beta_cap = fminf(e.stiffness, max_beta_ref);
    edge_beta[ei] = fminf(beta_cap, beta_stored * 1.60f);
  }
}

/** Initialize Chebyshev Semi-Iterative history at substep start (also resets *d_cheb_base_iter = 0). */
__global__ void kernel_chebyshev_init(const int32_t num_verts,
                                      const float4 *__restrict__ pos_im,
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
  const float4 p4 = pos_im[i];
  const DeformableCudaVec3 p = DeformableCudaVec3{p4.x, p4.y, p4.z};
  cheb_prev[i] = p;
  cheb_curr[i] = p;
}

/** Closed-Form Wang (2015) / Chen (2024) Symmetric-GS Chebyshev Acceleration (CUDA Graph safe!). */
__global__ __launch_bounds__(256) void kernel_chebyshev_step(
    const int32_t num_verts,
    const int32_t local_k,
    const float rho,
    const int32_t *__restrict__ d_cheb_base_iter,
    const uint8_t *__restrict__ is_grain_flag,
    const uint8_t *__restrict__ in_contact,
    float4 *__restrict__ pos_im,
    DeformableCudaVec3 *__restrict__ cheb_prev,
    DeformableCudaVec3 *__restrict__ cheb_curr,
    const float omega_cap = 0.75f,
    const uint8_t skip_extrap = 0)
{
  __shared__ int32_t s_k;
  __shared__ float s_omega_m1;
  if (threadIdx.x == 0) {
    const int32_t k = (d_cheb_base_iter ? (*d_cheb_base_iter) : 0) + local_k;
    s_k = k;
    if (k >= 2 && skip_extrap == 0) {
      /* Exact Golub-Varga closed-form omega_k - 1 = q * (1 + q^(m-1)) / (1 + q^(m+1)). */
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
  if (i >= num_verts) {
    return;
  }
  const float4 x_im = pos_im[i];
  const float3 x_gs = make_f3(x_im);
  if (x_im.w <= 0.0f || (is_grain_flag != nullptr && is_grain_flag[i] != 0)) {
    const DeformableCudaVec3 xg = to_cvec3(x_gs);
    cheb_prev[i] = xg;
    cheb_curr[i] = xg;
    return;
  }

  const float3 x_k = make_f3(cheb_curr[i]);
  /* Warm up with 2 un-extrapolated SGS sweeps, skip extrapolation on final polish iterations,
   * and NEVER extrapolate vertices currently in rigid/ground/self-collision contact (keeps S01
   * glued to sphere, S02 4 stacked layers cleanly separated, and S10 seam contact rock-solid!). */
  const bool in_col = (in_contact != nullptr && in_contact[i] != 0);
  if (s_k < 2 || skip_extrap != 0 || in_col) {
    cheb_prev[i] = to_cvec3(x_k);
    cheb_curr[i] = to_cvec3(x_gs);
    return;
  }

  const float3 x_km1 = make_f3(cheb_prev[i]);
  const float3 d_prev = x_k - x_km1;
  const float3 d_gs = x_gs - x_k;
  const float prev_l2 = dot3(d_prev, d_prev);
  const float gs_l2 = dot3(d_gs, d_gs);

  /* Skip extrapolation when history was just reset (d_prev == 0), stationary, or when GS residual
   * grew sharply (|d_gs| > 1.5*|d_prev|: buckling, tear recoil, or sudden stitch snap). Storing
   * (cheb_prev = x_k, cheb_curr = x_gs) immediately re-arms Chebyshev on the next clean step! */
  if (prev_l2 < 1e-18f || gs_l2 < 1e-18f || gs_l2 > 2.25f * prev_l2) {
    cheb_prev[i] = to_cvec3(x_k);
    cheb_curr[i] = to_cvec3(x_gs);
    return;
  }

  float3 delta_ext = (x_gs - x_km1) * s_omega_m1;
  /* Physical safety cap prevents any extreme nonlinear fold blowup without clipping cloth waves. */
  const float ext_l2 = dot3(delta_ext, delta_ext);
  constexpr float kMaxExt = 0.025f;
  if (ext_l2 > kMaxExt * kMaxExt) {
    delta_ext = delta_ext * (kMaxExt * rsqrtf(ext_l2));
  }

  const float3 x_new = x_gs + delta_ext;
  pos_im[i] = make_float4(x_new.x, x_new.y, x_new.z, x_im.w);
  cheb_prev[i] = to_cvec3(x_k);
  cheb_curr[i] = to_cvec3(x_new);
}

__global__ void kernel_chebyshev_advance_base(int32_t *d_cheb_base_iter, const int32_t delta)
{
  if (threadIdx.x == 0 && blockIdx.x == 0 && d_cheb_base_iter != nullptr) {
    *d_cheb_base_iter += delta;
  }
}

/** Collision-Selective Chebyshev Continuation across chunks:
 *  - Advances `*d_cheb_base_iter += chunk_delta` so uncollided cloth vertices preserve full
 *    Golub-Varga Chebyshev wave acceleration across all 20-60 iterations!
 *  - Resets `cheb_prev = cheb_curr = pos` ONLY on vertices actually displaced by collision! */
__global__ void kernel_chebyshev_collision_sync(const int32_t num_verts,
                                                const int32_t chunk_delta,
                                                const float4 *__restrict__ pos_im,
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
  const float3 p = make_f3(pos_im[i]);
  const float3 c = make_f3(cheb_curr[i]);
  if (dot3(p - c, p - c) > 1e-12f) {
    const DeformableCudaVec3 pv = to_cvec3(p);
    cheb_prev[i] = pv;
    cheb_curr[i] = pv;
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
    float4 *__restrict__ pos_im,
    DeformableCudaVec3 *__restrict__ vel,
    const uint8_t *__restrict__ fallback = nullptr,
    const uint8_t bdf2_enabled = 0,
    const DeformableCudaFrameParams *d_frame_params = nullptr,
    const int32_t sub_idx = 0,
    const int32_t substep_counter = 0)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 p_im = pos_im[vi];
  const float im = p_im.w;
  if (im <= 0.0f) {
    return;
  }
  const float3 f = make_f3(host_force[vi]);
  if (dot3(f, f) <= 1e-12f) {
    return;
  }
  const int32_t eff_sub_counter =
      (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                    substep_counter;
  const bool use_bdf2 =
      (bdf2_enabled != 0) && (eff_sub_counter > 0) && (fallback == nullptr || fallback[vi] == 0);
  const float pos_h = use_bdf2 ? (h * (2.0f / 3.0f)) : h;
  const float3 dv = f * (im * h);
  vel[vi] = to_cvec3(make_f3(vel[vi]) + dv);
  pos_im[vi] = make_float4(p_im.x + dv.x * pos_h, p_im.y + dv.y * pos_h, p_im.z + dv.z * pos_h, im);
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
    float4 *__restrict__ pos_im,
    DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ radius,
    const float *__restrict__ rest_edge_len,
    float *__restrict__ wetness,
    coupling::CouplingMomentumDeposit *__restrict__ deposits,
    int32_t *__restrict__ deposit_count,
    const int32_t max_deposits,
    const uint8_t *__restrict__ fallback = nullptr,
    const uint8_t bdf2_enabled = 0,
    const DeformableCudaFrameParams *d_frame_params = nullptr,
    const int32_t sub_idx = 0,
    const int32_t substep_counter = 0)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 p_im = pos_im[vi];
  const float im = p_im.w;
  if (im <= 0.0f || h <= 1e-7f) {
    return;
  }
  const bool thin_cloth = (is_thin_cloth != 0) &&
                          (is_grain_flag == nullptr || is_grain_flag[vi] == 0);
  const float3 p = make_f3(p_im);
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
      const float rho_cloth = fmaxf(cloth_density, 1.0f);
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
  const int32_t eff_sub_counter =
      (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                    substep_counter;
  const bool use_bdf2 =
      (bdf2_enabled != 0) && (eff_sub_counter > 0) && (fallback == nullptr || fallback[vi] == 0);
  const float pos_h = use_bdf2 ? (h * (2.0f / 3.0f)) : h;
  vel[vi] = to_cvec3(v_p + dv);
  pos_im[vi] = make_float4(p.x + dv.x * pos_h, p.y + dv.y * pos_h, p.z + dv.z * pos_h, im);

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
    const float4 *__restrict__ pos_im,
    const DeformableCudaVec3 *__restrict__ vel,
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
  const float4 p0_im = pos_im[t.v0];
  const float4 p1_im = pos_im[t.v1];
  const float4 p2_im = pos_im[t.v2];
  const float3 p0 = make_f3(p0_im);
  const float3 p1 = make_f3(p1_im);
  const float3 p2 = make_f3(p2_im);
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
  const float ims[3] = {p0_im.w, p1_im.w, p2_im.w};
  for (int k = 0; k < 3; ++k) {
    const int32_t vi = vs[k];
    const float im = ims[k];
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
    float4 *__restrict__ pos_im,
    DeformableCudaVec3 *__restrict__ vel,
    const float *__restrict__ radius,
    float *__restrict__ temperature,
    float *__restrict__ char_amount,
    coupling::CouplingMomentumDeposit *__restrict__ deposits,
    int32_t *__restrict__ deposit_count,
    const int32_t max_deposits,
    const uint8_t *__restrict__ fallback = nullptr,
    const uint8_t bdf2_enabled = 0,
    const DeformableCudaFrameParams *d_frame_params = nullptr,
    const int32_t sub_idx = 0,
    const int32_t substep_counter = 0)
{
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  if (vi >= num_verts) {
    return;
  }
  const float4 p_im = pos_im[vi];
  const float im = p_im.w;
  if (im <= 0.0f) {
    return;
  }
  const float3 p = make_f3(p_im);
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
    const int32_t eff_sub_counter =
        (d_frame_params != nullptr) ? (d_frame_params->substep_counter_start + sub_idx) :
                                      substep_counter;
    const bool use_bdf2 =
        (bdf2_enabled != 0) && (eff_sub_counter > 0) && (fallback == nullptr || fallback[vi] == 0);
    const float pos_h = use_bdf2 ? (h * (2.0f / 3.0f)) : h;
    vel[vi] = to_cvec3(v_p + dv);
    pos_im[vi] = make_float4(p.x + dv.x * pos_h, p.y + dv.y * pos_h, p.z + dv.z * pos_h, im);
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

/* -------------------------------------------------------------------- */
/** Persistent Cooperative Multi-Iteration Elastic Chunk Mega-Kernel (100% Bit-Identical!)
 *  Replaces thousands of tiny per-color GigaThread launches (~3.5 us each) with hardware
 *  cg::this_grid().sync() (~0.5 us) while keeping pos_im & multipliers hot in L2 cache! */

struct XpbdCoopChunkParams {
  int32_t N;
  int32_t chunk_iters;
  int32_t it_done_base;
  int32_t eff_iters;
  int32_t num_edge_colors;
  int32_t num_bend_colors;
  int32_t fixed_num_cons_colors;
  int32_t num_rbd_bodies;
  float h;
  float inv_substeps;
  float cheb_rho;
  float cheb_omega_cap;
  const int32_t *edge_color_offsets;
  const int32_t *bend_color_offsets;
  const int32_t *cons_color_offsets;
  const int32_t *d_num_cons_colors;
  const int32_t *d_num_constraints;
  const float *d_substep_t;
  const DeformableCudaXpbdEdge *edges;
  float *L_edge_stretch;
  float *L_edge_compress;
  const DeformableCudaXpbdBend *bends;
  float *L_bend;
  const int32_t *cons_indices;
  DeformableCudaConstraint *constraints;
  float *L_cons;
  float4 *pos_im;
  const float4 *prev_r;
  const float *inv_mass;
  DeformableCudaRbdWrenchAccum *rbd_wrenches;
  const int32_t *d_cheb_base_iter;
  const uint8_t *is_grain_flag;
  const uint8_t *in_contact;
  DeformableCudaVec3 *cheb_prev;
  DeformableCudaVec3 *cheb_curr;
};

template<bool USE_CHEBYSHEV>
__global__ __launch_bounds__(128, 4) void kernel_xpbd_elastic_chunk_coop(
    const XpbdCoopChunkParams p)
{
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();

  __shared__ int32_t s_edge_off[129];
  __shared__ int32_t s_bend_off[129];
  __shared__ int32_t s_cons_off[129];
  __shared__ int32_t s_nc_cons;
  __shared__ int32_t s_active_cons;
  __shared__ float s_substep_t;
  __shared__ int32_t s_cheb_base;

  const int32_t ne = (p.num_edge_colors > 0 && p.edge_color_offsets != nullptr) ?
                         ((p.num_edge_colors <= 128) ? p.num_edge_colors : 128) :
                         0;
  const int32_t nb = (p.num_bend_colors > 0 && p.bend_color_offsets != nullptr) ?
                         ((p.num_bend_colors <= 128) ? p.num_bend_colors : 128) :
                         0;
  if (threadIdx.x == 0) {
    const int32_t raw_nc =
        (p.d_num_cons_colors != nullptr) ? (*p.d_num_cons_colors) : p.fixed_num_cons_colors;
    const int32_t active_c =
        (p.d_num_constraints != nullptr) ? (*p.d_num_constraints) : 0x7fffffff;
    s_active_cons = active_c;
    s_nc_cons = (active_c > 0 && raw_nc > 0 && p.cons_color_offsets != nullptr) ?
                    ((raw_nc <= 128) ? raw_nc : 128) :
                    0;
    s_substep_t = (p.d_substep_t != nullptr) ? (*p.d_substep_t) : 1.0f;
    s_cheb_base = (p.d_cheb_base_iter != nullptr) ? (*p.d_cheb_base_iter) : 0;
  }
  __syncthreads();

  const int32_t nc = s_nc_cons;
  const int32_t active_cons = s_active_cons;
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

  /* Local __restrict__ pointers restore LDG.E.CONSTANT read-only caching & register hoisting! */
  const DeformableCudaXpbdEdge *__restrict__ edges = p.edges;
  float *__restrict__ L_edge_stretch = p.L_edge_stretch;
  float *__restrict__ L_edge_compress = p.L_edge_compress;
  const DeformableCudaXpbdBend *__restrict__ bends = p.bends;
  float *__restrict__ L_bend = p.L_bend;
  const int32_t *__restrict__ cons_indices = p.cons_indices;
  DeformableCudaConstraint *__restrict__ constraints = p.constraints;
  float *__restrict__ L_cons = p.L_cons;
  float4 *__restrict__ pos_im = p.pos_im;
  const float4 *__restrict__ prev_r = p.prev_r;
  const float *__restrict__ inv_mass = p.inv_mass;
  DeformableCudaRbdWrenchAccum *__restrict__ rbd_wrenches = p.rbd_wrenches;
  const uint8_t *__restrict__ is_grain_flag = p.is_grain_flag;
  const uint8_t *__restrict__ in_contact = p.in_contact;
  DeformableCudaVec3 *__restrict__ cheb_prev = p.cheb_prev;
  DeformableCudaVec3 *__restrict__ cheb_curr = p.cheb_curr;
  const float h = p.h;
  const int32_t N = p.N;
  const int32_t chunk_iters = p.chunk_iters;
  const int32_t it_done_base = p.it_done_base;
  const int32_t eff_iters = p.eff_iters;
  const int32_t num_rbd_bodies = p.num_rbd_bodies;
  const float inv_substeps = p.inv_substeps;

  const int32_t gtid = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
  const int32_t gstride = int32_t(gridDim.x) * int32_t(blockDim.x);

  float cheb_q = 0.0f;
  if constexpr (USE_CHEBYSHEV) {
    const float cheb_s = sqrtf(fmaxf(1.0f - p.cheb_rho * p.cheb_rho, 1e-6f));
    cheb_q = (1.0f - cheb_s) / (1.0f + cheb_s);
  }

  for (int32_t lk = 0; lk < chunk_iters; ++lk) {
    const bool rev_sweep = ((lk & 1) != 0);

    if constexpr (USE_CHEBYSHEV) {
      /* 1. Forward edge sweep. */
      for (int32_t c = 0; c < ne; ++c) {
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_xpbd_solve_single_distance<false>(
                idx, h, edges, L_edge_stretch, L_edge_compress, pos_im, prev_r, nullptr);
          }
          grid.sync();
        }
      }
      /* 2. Bend sweep (alternating direction). */
      for (int32_t ci = 0; ci < nb; ++ci) {
        const int32_t c = rev_sweep ? (nb - 1 - ci) : ci;
        const int32_t cs = s_bend_off[c];
        const int32_t ce = s_bend_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, pos_im, prev_r);
          }
          grid.sync();
        }
      }
      /* 3. Reverse edge sweep (Strang-split Symmetric GS). */
      for (int32_t c = ne - 1; c >= 0; --c) {
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_xpbd_solve_single_distance<false>(
                idx, h, edges, L_edge_stretch, L_edge_compress, pos_im, prev_r, nullptr);
          }
          grid.sync();
        }
      }
      /* 4. Bilateral constraints (if any). */
      for (int32_t c = 0; c < nc; ++c) {
        const int32_t cs = s_cons_off[c];
        const int32_t ce = s_cons_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            const int32_t ci = cons_indices[idx];
            if (ci >= 0 && ci < active_cons) {
              dev_xpbd_solve_single_bilateral<false>(idx,
                                                     h,
                                                     substep_t,
                                                     cons_indices,
                                                     constraints,
                                                     L_cons,
                                                     pos_im,
                                                     prev_r,
                                                     inv_mass,
                                                     nullptr,
                                                     num_rbd_bodies,
                                                     rbd_wrenches,
                                                     inv_substeps);
            }
          }
          grid.sync();
        }
      }
      /* 5. Exact Safeguarded Chebyshev step. */
      const int32_t k = cheb_base + lk;
      const bool skip_extrap = ((it_done_base + lk) >= (eff_iters - 4));
      float omega_m1 = 0.0f;
      if (k >= 2 && !skip_extrap) {
        const int32_t m = k - 1;
        const float q_mm1 = powf(cheb_q, float(m - 1));
        omega_m1 = fminf(cheb_q * (1.0f + q_mm1) / (1.0f + q_mm1 * cheb_q * cheb_q),
                         p.cheb_omega_cap);
      }
      for (int32_t i = gtid; i < N; i += gstride) {
        const float4 x_im = pos_im[i];
        const float3 x_gs = make_f3(x_im);
        if (x_im.w <= 0.0f || (is_grain_flag != nullptr && is_grain_flag[i] != 0)) {
          const DeformableCudaVec3 xg = to_cvec3(x_gs);
          cheb_prev[i] = xg;
          cheb_curr[i] = xg;
          continue;
        }
        const float3 x_k = make_f3(cheb_curr[i]);
        const bool in_col = (in_contact != nullptr && in_contact[i] != 0);
        if (k < 2 || skip_extrap || in_col) {
          cheb_prev[i] = to_cvec3(x_k);
          cheb_curr[i] = to_cvec3(x_gs);
          continue;
        }
        const float3 x_km1 = make_f3(cheb_prev[i]);
        const float3 d_prev = x_k - x_km1;
        const float3 d_gs = x_gs - x_k;
        const float prev_l2 = dot3(d_prev, d_prev);
        const float gs_l2 = dot3(d_gs, d_gs);
        if (prev_l2 < 1e-18f || gs_l2 < 1e-18f || gs_l2 > 2.25f * prev_l2) {
          cheb_prev[i] = to_cvec3(x_k);
          cheb_curr[i] = to_cvec3(x_gs);
          continue;
        }
        float3 delta_ext = (x_gs - x_km1) * omega_m1;
        const float ext_l2 = dot3(delta_ext, delta_ext);
        constexpr float kMaxExt = 0.025f;
        if (ext_l2 > kMaxExt * kMaxExt) {
          delta_ext = delta_ext * (kMaxExt * rsqrtf(ext_l2));
        }
        const float3 x_new = x_gs + delta_ext;
        pos_im[i] = make_float4(x_new.x, x_new.y, x_new.z, x_im.w);
        cheb_prev[i] = to_cvec3(x_k);
        cheb_curr[i] = to_cvec3(x_new);
      }
      if (lk + 1 < chunk_iters) {
        grid.sync();
      }
    }
    else {
      /* Alternating-sweep GS without Chebyshev (S10 Zipper, S08 Hair, etc.). */
      for (int32_t ci = 0; ci < ne; ++ci) {
        const int32_t c = rev_sweep ? (ne - 1 - ci) : ci;
        const int32_t cs = s_edge_off[c];
        const int32_t ce = s_edge_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_xpbd_solve_single_distance<false>(
                idx, h, edges, L_edge_stretch, L_edge_compress, pos_im, prev_r, nullptr);
          }
          grid.sync();
        }
      }
      for (int32_t ci = 0; ci < nb; ++ci) {
        const int32_t c = rev_sweep ? (nb - 1 - ci) : ci;
        const int32_t cs = s_bend_off[c];
        const int32_t ce = s_bend_off[c + 1];
        if (cs < ce) {
          for (int32_t idx = cs + gtid; idx < ce; idx += gstride) {
            dev_xpbd_solve_single_bend_gs(idx, h, bends, L_bend, pos_im, prev_r);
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
            const int32_t ci = cons_indices[idx];
            if (ci >= 0 && ci < active_cons) {
              dev_xpbd_solve_single_bilateral<false>(idx,
                                                     h,
                                                     substep_t,
                                                     cons_indices,
                                                     constraints,
                                                     L_cons,
                                                     pos_im,
                                                     prev_r,
                                                     inv_mass,
                                                     nullptr,
                                                     num_rbd_bodies,
                                                     rbd_wrenches,
                                                     inv_substeps);
            }
          }
          if (c + 1 < nc || lk + 1 < chunk_iters) {
            grid.sync();
          }
        }
      }
    }
  }
}

}  // namespace blender::geometry::cuda
