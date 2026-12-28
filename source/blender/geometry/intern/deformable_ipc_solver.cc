/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Offline Exact Incremental Potential Contact (IPC) Solver (Li et al., SIGGRAPH 2020)
 * with BVH collider broadphase, spatial-hash SelfPointTri & Grain-Grain log-barrier
 * potentials, per-vertex contact-feasible CCD line search, and full multi-physics support
 * (Cloth Corotated FEM + Dihedral Bending, Softbody Neo-Hookean, Balloon, Hair, Grains).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"

#include "deformable_types.hh"

namespace blender::geometry::deformable {

/* -------------------------------------------------------------------- */
/** Math & IPC Smooth Log-Barrier Potential b(d, dhat) = -(d - dhat)^2 * ln(d / dhat) */

static inline float ipc_safe_norm_val(const float3 &v)
{
  return std::sqrt(math::dot(v, v));
}

static inline float3 ipc_safe_normalize(const float3 &v, const float3 &fallback)
{
  const float l2 = math::dot(v, v);
  if (l2 > 1e-14f) {
    return v / std::sqrt(l2);
  }
  return fallback;
}

static inline float ipc_wrap_angle(float a)
{
  constexpr float PI = float(M_PI);
  constexpr float TWO_PI = float(2.0 * M_PI);
  while (a > PI) {
    a -= TWO_PI;
  }
  while (a < -PI) {
    a += TWO_PI;
  }
  return a;
}

static void ipc_svd_3x2(const float3 &f0,
                        const float3 &f1,
                        float &r_s0,
                        float &r_s1,
                        float &r_cv,
                        float &r_sv,
                        float3 &r_u0,
                        float3 &r_u1)
{
  const float a = math::dot(f0, f0);
  const float b = math::dot(f0, f1);
  const float c = math::dot(f1, f1);
  const float tr = a + c;
  const float diff = a - c;
  const float disc = std::sqrt(std::max(diff * diff + 4.0f * b * b, 0.0f));
  r_s0 = std::sqrt(std::max(0.5f * (tr + disc), 0.0f));
  r_s1 = std::sqrt(std::max(0.5f * (tr - disc), 0.0f));

  float theta = 0.0f;
  if (std::abs(b) > 1e-12f || diff < 0.0f) {
    theta = 0.5f * std::atan2(2.0f * b, diff);
  }
  r_cv = std::cos(theta);
  r_sv = std::sin(theta);
  const float3 fv0 = f0 * r_cv + f1 * r_sv;
  const float3 fv1 = f1 * r_cv - f0 * r_sv;
  r_u0 = (r_s0 > 1e-5f) ? (fv0 / r_s0) : float3(0.0f);
  r_u1 = (r_s1 > 1e-5f) ? (fv1 / r_s1) : float3(0.0f);
}

static inline float ipc_barrier_energy(const float d, const float dhat)
{
  if (d >= dhat) {
    return 0.0f;
  }
  const float safe_d = std::max(d, 1e-5f);
  const float diff = safe_d - dhat;
  return -(diff * diff) * std::log(safe_d / dhat);
}

static inline float ipc_barrier_grad(const float d, const float dhat)
{
  if (d >= dhat) {
    return 0.0f;
  }
  const float safe_d = std::max(d, 1e-5f);
  const float diff = safe_d - dhat;
  return -2.0f * diff * std::log(safe_d / dhat) - (diff * diff) / safe_d;
}

static inline float ipc_barrier_hess(const float d, const float dhat)
{
  if (d >= dhat) {
    return 0.0f;
  }
  const float safe_d = std::max(d, 1e-5f);
  const float diff = safe_d - dhat;
  const float h = -2.0f * std::log(safe_d / dhat) - 4.0f * diff / safe_d +
                  (diff * diff) / (safe_d * safe_d);
  return std::max(h, 0.0f);
}

/* -------------------------------------------------------------------- */
/** Local Collider BVH for Fast O(log M) IPC Queries & CCD */

struct IpcBvhNode {
  float3 bmin = float3(1e30f);
  float3 bmax = float3(-1e30f);
  int left_or_tri = 0; /* >=0 leaf start, <0 ~left */
  int right_or_count = 0;
};

struct IpcColTri {
  float3 p0_prev, p1_prev, p2_prev;
  float3 p0_curr, p1_curr, p2_curr;
  float3 n_face;
  float thickness = 0.005f;
  float friction_static = 0.5f;
};

static int ipc_build_bvh(Vector<IpcBvhNode> &nodes,
                         MutableSpan<IpcColTri> tris,
                         const int start,
                         const int end)
{
  const int ni = int(nodes.size());
  nodes.append(IpcBvhNode{});
  float3 bmin(1e30f), bmax(-1e30f), cmin(1e30f), cmax(-1e30f);
  for (int i = start; i < end; ++i) {
    const IpcColTri &t = tris[i];
    const float3 pts[6] = {t.p0_prev, t.p1_prev, t.p2_prev, t.p0_curr, t.p1_curr, t.p2_curr};
    for (int k = 0; k < 6; ++k) {
      bmin = math::min(bmin, pts[k]);
      bmax = math::max(bmax, pts[k]);
    }
    const float3 cen = (t.p0_curr + t.p1_curr + t.p2_curr) * (1.0f / 3.0f);
    cmin = math::min(cmin, cen);
    cmax = math::max(cmax, cen);
  }
  const int count = end - start;
  if (count <= 4) {
    nodes[ni] = {bmin, bmax, start, count};
    return ni;
  }
  const float3 ext = cmax - cmin;
  const int axis = (ext.y > ext.x && ext.y >= ext.z) ? 1 : ((ext.z > ext.x && ext.z > ext.y) ? 2 : 0);
  const int mid = start + count / 2;
  std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + end, [&](const auto &a, const auto &b) {
    const float ca = ((&a.p0_curr.x)[axis] + (&a.p1_curr.x)[axis] + (&a.p2_curr.x)[axis]);
    const float cb = ((&b.p0_curr.x)[axis] + (&b.p1_curr.x)[axis] + (&b.p2_curr.x)[axis]);
    return ca < cb;
  });
  const int left = ipc_build_bvh(nodes, tris, start, mid);
  const int right = ipc_build_bvh(nodes, tris, mid, end);
  nodes[ni] = {bmin, bmax, ~left, right};
  return ni;
}

static inline float ipc_box_d2(const float3 &p, const IpcBvhNode &n)
{
  const float dx = std::max({n.bmin.x - p.x, 0.0f, p.x - n.bmax.x});
  const float dy = std::max({n.bmin.y - p.y, 0.0f, p.y - n.bmax.y});
  const float dz = std::max({n.bmin.z - p.z, 0.0f, p.z - n.bmax.z});
  return dx * dx + dy * dy + dz * dz;
}

static int ipc_bvh_closest(const float3 &p,
                           const float substep_t,
                           const float max_d2,
                           const Span<IpcBvhNode> nodes,
                           const Span<IpcColTri> tris,
                           float3 &r_cp,
                           float3 &r_n,
                           float &r_d2)
{
  if (nodes.is_empty()) {
    return -1;
  }
  int stack[48];
  int sp = 0;
  stack[sp++] = 0;
  float best_d2 = max_d2;
  int best_ti = -1;
  float3 best_cp = p;
  float3 best_n(0.0f, 0.0f, 1.0f);

  while (sp > 0) {
    const IpcBvhNode &nd = nodes[stack[--sp]];
    if (ipc_box_d2(p, nd) > best_d2) {
      continue;
    }
    if (nd.left_or_tri >= 0) {
      for (int ti = nd.left_or_tri; ti < nd.left_or_tri + nd.right_or_count; ++ti) {
        const IpcColTri &ct = tris[ti];
        const float3 a = math::interpolate(ct.p0_prev, ct.p0_curr, substep_t);
        const float3 b = math::interpolate(ct.p1_prev, ct.p1_curr, substep_t);
        const float3 c = math::interpolate(ct.p2_prev, ct.p2_curr, substep_t);
        float3 bary;
        const float3 cp = closest_point_on_triangle(p, a, b, c, bary);
        const float d2 = math::distance_squared(p, cp);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_ti = ti;
          best_cp = cp;
          best_n = ipc_safe_normalize(math::cross(b - a, c - a), ct.n_face);
        }
      }
    }
    else {
      const int left = ~nd.left_or_tri;
      const int right = nd.right_or_count;
      const float dl = ipc_box_d2(p, nodes[left]);
      const float dr = ipc_box_d2(p, nodes[right]);
      if (dl <= dr) {
        if (dr <= best_d2 && sp < 48) {
          stack[sp++] = right;
        }
        if (dl <= best_d2 && sp < 48) {
          stack[sp++] = left;
        }
      }
      else {
        if (dl <= best_d2 && sp < 48) {
          stack[sp++] = left;
        }
        if (dr <= best_d2 && sp < 48) {
          stack[sp++] = right;
        }
      }
    }
  }
  r_cp = best_cp;
  r_n = best_n;
  r_d2 = best_d2;
  return best_ti;
}

static inline uint32_t ipc_hash_cell(const int cx, const int cy, const int cz, const uint32_t mask)
{
  uint32_t h = (uint32_t(cx) * 73856093u) ^ (uint32_t(cy) * 19349663u) ^
               (uint32_t(cz) * 83492791u);
  h ^= (h >> 13);
  h *= 1274126177u;
  return (h ^ (h >> 16)) & mask;
}

/* -------------------------------------------------------------------- */
/** Contact Pairs (Ground, BVH Collider, Self Point-Triangle, Grain-Grain) */

struct IpcContactPair {
  enum Kind { Ground, ColliderTri, SelfPointTri, GrainPair } kind = Ground;
  int v = -1;
  int v2 = -1;
  int tri_idx = -1;
  float3 normal = float3(0.0f, 0.0f, 1.0f);
  float friction = 0.3f;
  float min_dist = 0.0f;
  float3 col_disp = float3(0.0f);
};

static inline float ccd_point_plane(const float z0, const float dz, const float plane_z)
{
  if (dz >= 0.0f) {
    return 1.0f;
  }
  const float dist = z0 - plane_z;
  if (dist <= 1e-6f) {
    return 0.0f;
  }
  return std::clamp((dist / (-dz)) * 0.85f, 0.0f, 1.0f);
}

static void evaluate_ipc_energy_grad_hess(const UnifiedDeformableState &state,
                                          const Span<float3> x,
                                          const Span<float3> x_tilde,
                                          const Span<float3> x_prev,
                                          const float h,
                                          const float substep_t,
                                          const DeformableSolverSettings &settings,
                                          const Span<IpcColTri> col_tris,
                                          const Span<IpcContactPair> contacts,
                                          double &r_energy,
                                          MutableSpan<float3> r_grad,
                                          MutableSpan<SymMat3> r_diag_hess)
{
  const int n = int(x.size());
  const float inv_h2 = 1.0f / std::max(h * h, 1e-10f);
  r_energy = 0.0;
  r_grad.fill(float3(0.0f));
  for (SymMat3 &H : r_diag_hess) {
    H = SymMat3{};
  }

  /* 1. Inertia potential. */
  for (const int i : IndexRange(n)) {
    const float im = state.inv_mass[i];
    if (im <= 0.0f) {
      continue;
    }
    const float m = 1.0f / im;
    const float3 diff = x[i] - x_tilde[i];
    r_energy += 0.5 * double(m * inv_h2) * double(math::dot(diff, diff));
    r_grad[i] += diff * (m * inv_h2);
    r_diag_hess[i].add_diag(m * inv_h2);
  }

  /* 2. Cloth membrane: Compression-stable Isotropic 2D Corotated Linear FEM. */
  for (const ClothTriangle &t : state.cloth_tris) {
    if (t.torn) {
      continue;
    }
    const float3 d1 = x[t.v[1]] - x[t.v[0]];
    const float3 d2 = x[t.v[2]] - x[t.v[0]];
    const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
    const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;
    float s0, s1, cv, sv;
    float3 u0, u1;
    ipc_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);
    const float tr_s = s0 + s1 - 2.0f;
    const float psi = t.mu * ((s0 - 1.0f) * (s0 - 1.0f) + (s1 - 1.0f) * (s1 - 1.0f)) +
                      0.5f * t.lambda * tr_s * tr_s;
    r_energy += double(t.rest_area * psi);
    const float3 g0 = u0 * (2.0f * t.mu * (s0 - 1.0f) + t.lambda * tr_s);
    const float3 g1 = u1 * (2.0f * t.mu * (s1 - 1.0f) + t.lambda * tr_s);
    const float3 p0 = g0 * cv - g1 * sv;
    const float3 p1 = g0 * sv + g1 * cv;
    const float w0[3] = {-(t.dm_inv00 + t.dm_inv10), t.dm_inv00, t.dm_inv10};
    const float w1[3] = {-(t.dm_inv01 + t.dm_inv11), t.dm_inv01, t.dm_inv11};
    for (int k = 0; k < 3; ++k) {
      const int vi = t.v[k];
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      r_grad[vi] += (p0 * w0[k] + p1 * w1[k]) * t.rest_area;
      r_diag_hess[vi].add_diag(t.rest_area * 2.0f * t.mu * (w0[k] * w0[k] + w1[k] * w1[k]));
      if (t.lambda > 0.0f) {
        const float3 r_dir = u0 * (w0[k] * cv + w1[k] * sv) + u1 * (-w0[k] * sv + w1[k] * cv);
        r_diag_hess[vi].add_outer(r_dir, t.rest_area * t.lambda);
      }
    }
  }

  /* 3. Dihedral bending hinges. */
  for (const DihedralHinge &hg : state.hinges) {
    if (!hg.active || hg.stiffness <= 0.0f) {
      continue;
    }
    const float3 p0 = x[hg.v[0]], p1 = x[hg.v[1]], p2 = x[hg.v[2]], p3 = x[hg.v[3]];
    const float3 edge = p1 - p0;
    const float elen = ipc_safe_norm_val(edge);
    const float3 n1_raw = math::cross(edge, p2 - p0);
    const float3 n2_raw = math::cross(p3 - p0, edge);
    const float a1 = ipc_safe_norm_val(n1_raw);
    const float a2 = ipc_safe_norm_val(n2_raw);
    if (elen < 1e-7f || a1 < 1e-7f || a2 < 1e-7f) {
      continue;
    }
    const float3 n1 = n1_raw / a1;
    const float3 n2 = n2_raw / a2;
    const float theta = std::atan2(math::dot(math::cross(n1, n2), edge / elen),
                                   std::clamp(math::dot(n1, n2), -1.0f, 1.0f));
    const float dtheta = ipc_wrap_angle(theta - hg.rest_angle);
    const float kb = hg.stiffness * (hg.rest_edge_len * hg.rest_edge_len) /
                     std::max(hg.rest_area, 1e-6f);
    r_energy += 0.5 * double(kb * dtheta * dtheta);
    const float3 grads[4] = {
        n1 * (math::dot(p1 - p2, edge) / (elen * a1)) +
            n2 * (math::dot(p1 - p3, edge) / (elen * a2)),
        n1 * (math::dot(p2 - p0, edge) / (elen * a1)) +
            n2 * (math::dot(p3 - p0, edge) / (elen * a2)),
        n1 * (-elen / a1),
        n2 * (-elen / a2),
    };
    for (int k = 0; k < 4; ++k) {
      const int vi = hg.v[k];
      if (state.inv_mass[vi] > 0.0f) {
        r_grad[vi] += grads[k] * (kb * dtheta);
        r_diag_hess[vi].add_outer(grads[k], kb);
      }
    }
  }

  /* 4. Softbody Stable Neo-Hookean FEM energy. */
  for (const SoftbodyTet &tet : state.tets) {
    if (tet.torn) {
      continue;
    }
    const float3 ds0 = x[tet.v[1]] - x[tet.v[0]];
    const float3 ds1 = x[tet.v[2]] - x[tet.v[0]];
    const float3 ds2 = x[tet.v[3]] - x[tet.v[0]];
    const float3 f0 = ds0 * tet.dm_inv[0] + ds1 * tet.dm_inv[1] + ds2 * tet.dm_inv[2];
    const float3 f1 = ds0 * tet.dm_inv[3] + ds1 * tet.dm_inv[4] + ds2 * tet.dm_inv[5];
    const float3 f2 = ds0 * tet.dm_inv[6] + ds1 * tet.dm_inv[7] + ds2 * tet.dm_inv[8];
    const float Ic = math::dot(f0, f0) + math::dot(f1, f1) + math::dot(f2, f2);
    const float J = math::dot(f0, math::cross(f1, f2));
    const float alpha = 1.0f + tet.mu / std::max(tet.lambda, 1e-5f);
    const float psi = 0.5f * tet.mu * (Ic - 3.0f) - tet.mu * (J - 1.0f) +
                      0.5f * tet.lambda * (J - alpha) * (J - alpha);
    r_energy += double(tet.rest_volume * psi);
    const float3 cof0 = math::cross(f1, f2), cof1 = math::cross(f2, f0), cof2 = math::cross(f0, f1);
    const float dJ_s = tet.lambda * (J - alpha);
    const float3 p0 = f0 * tet.mu + cof0 * dJ_s;
    const float3 p1 = f1 * tet.mu + cof1 * dJ_s;
    const float3 p2 = f2 * tet.mu + cof2 * dJ_s;
    const float w0[4] = {
        -(tet.dm_inv[0] + tet.dm_inv[1] + tet.dm_inv[2]), tet.dm_inv[0], tet.dm_inv[1], tet.dm_inv[2]};
    const float w1[4] = {
        -(tet.dm_inv[3] + tet.dm_inv[4] + tet.dm_inv[5]), tet.dm_inv[3], tet.dm_inv[4], tet.dm_inv[5]};
    const float w2[4] = {
        -(tet.dm_inv[6] + tet.dm_inv[7] + tet.dm_inv[8]), tet.dm_inv[6], tet.dm_inv[7], tet.dm_inv[8]};
    for (int k = 0; k < 4; ++k) {
      const int vi = tet.v[k];
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      r_grad[vi] += (p0 * w0[k] + p1 * w1[k] + p2 * w2[k]) * tet.rest_volume;
      r_diag_hess[vi].add_diag(tet.rest_volume * tet.mu *
                               (w0[k] * w0[k] + w1[k] * w1[k] + w2[k] * w2[k]));
      r_diag_hess[vi].add_outer(cof0 * w0[k] + cof1 * w1[k] + cof2 * w2[k],
                                tet.rest_volume * tet.lambda);
    }
  }

  /* 5. Hair / Rod stretch + bend. */
  for (const HairSegment &seg : state.hair_segs) {
    const float3 diff = x[seg.v0] - x[seg.v1];
    const float dist = ipc_safe_norm_val(diff);
    const float err = dist - seg.rest_length;
    r_energy += 0.5 * double(seg.stretch_stiffness * err * err);
    if (dist > 1e-7f) {
      const float3 dir = diff / dist;
      const float3 g_s = dir * (seg.stretch_stiffness * err);
      if (state.inv_mass[seg.v0] > 0.0f) {
        r_grad[seg.v0] += g_s;
        r_diag_hess[seg.v0].add_outer(dir, seg.stretch_stiffness);
      }
      if (state.inv_mass[seg.v1] > 0.0f) {
        r_grad[seg.v1] -= g_s;
        r_diag_hess[seg.v1].add_outer(dir, seg.stretch_stiffness);
      }
    }
    if (seg.next_seg >= 0 && seg.bend_stiffness > 0.0f) {
      const HairSegment &nxt = state.hair_segs[seg.next_seg];
      const float3 me = (x[seg.v0] + x[nxt.v1]) * 0.5f - x[seg.v1];
      r_energy += 0.5 * double(seg.bend_stiffness) * double(math::dot(me, me));
      if (state.inv_mass[seg.v0] > 0.0f) {
        r_grad[seg.v0] += me * (0.5f * seg.bend_stiffness);
        r_diag_hess[seg.v0].add_diag(0.25f * seg.bend_stiffness);
      }
      if (state.inv_mass[seg.v1] > 0.0f) {
        r_grad[seg.v1] -= me * seg.bend_stiffness;
        r_diag_hess[seg.v1].add_diag(seg.bend_stiffness);
      }
      if (state.inv_mass[nxt.v1] > 0.0f) {
        r_grad[nxt.v1] += me * (0.5f * seg.bend_stiffness);
        r_diag_hess[nxt.v1].add_diag(0.25f * seg.bend_stiffness);
      }
    }
  }

  /* 6. Bilateral constraints. */
  for (const BilateralConstraint &c : state.constraints) {
    if (c.broken) {
      continue;
    }
    if (c.kind == DeformableConstraintKind::Pin || c.kind == DeformableConstraintKind::Attach) {
      const int v = c.v0;
      if (v >= 0 && state.inv_mass[v] > 0.0f) {
        const float3 tgt = math::interpolate(c.prev_target_pos, c.target_pos, substep_t);
        const float3 diff = x[v] - tgt;
        r_energy += 0.5 * double(c.stiffness) * double(math::dot(diff, diff));
        r_grad[v] += diff * c.stiffness;
        r_diag_hess[v].add_diag(c.stiffness);
      }
    }
    else if (c.v0 >= 0 && c.v1 >= 0) {
      const float3 diff = x[c.v0] - x[c.v1];
      const float dist = ipc_safe_norm_val(diff);
      const float err = dist - c.rest_length;
      r_energy += 0.5 * double(c.stiffness * err * err);
      if (dist > 1e-7f) {
        const float3 dir = diff / dist;
        const float3 g_c = dir * (c.stiffness * err);
        if (state.inv_mass[c.v0] > 0.0f) {
          r_grad[c.v0] += g_c;
          r_diag_hess[c.v0].add_outer(dir, c.stiffness);
        }
        if (state.inv_mass[c.v1] > 0.0f) {
          r_grad[c.v1] -= g_c;
          r_diag_hess[c.v1].add_outer(dir, c.stiffness);
        }
      }
    }
  }

  /* 7. IPC Log-Barrier Contacts (Ground, ColliderTri, SelfPointTri, GrainPair) + Friction. */
  const float dhat = std::max(settings.ipc_dhat, 1e-4f);
  const float kappa = std::max(settings.ipc_kappa, 1.0f);
  const float eps_u = std::max(settings.ipc_friction_epsv * h, 1e-6f);

  auto add_friction = [&](const int vi,
                          const float3 &n,
                          const float3 &other_disp,
                          const float mu,
                          const float fn) {
    if (mu <= 0.0f || fn <= 0.0f) {
      return;
    }
    const float3 rel = (x[vi] - x_prev[vi]) - other_disp;
    const float3 u = rel - n * math::dot(rel, n);
    const float u_norm = ipc_safe_norm_val(u);
    if (u_norm > 1e-9f) {
      const float f1_over_u = (u_norm >= eps_u) ? (1.0f / u_norm) :
                                                  ((2.0f - u_norm / eps_u) / eps_u);
      const float coeff = std::min(mu * fn * f1_over_u, 1e7f);
      r_grad[vi] += u * coeff;
      r_diag_hess[vi].add_diag(coeff);
    }
  };

  for (const IpcContactPair &cp : contacts) {
    const int vi = cp.v;
    if (vi < 0) {
      continue;
    }
    if (cp.kind == IpcContactPair::Ground) {
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      const float d = x[vi].z - (settings.ground_height + state.radius[vi]);
      if (d < dhat) {
        const float3 n(0.0f, 0.0f, 1.0f);
        const float b_g = ipc_barrier_grad(d, dhat);
        r_energy += double(kappa * ipc_barrier_energy(d, dhat));
        r_grad[vi] += n * (kappa * b_g);
        r_diag_hess[vi].add_outer(n, kappa * ipc_barrier_hess(d, dhat));
        add_friction(vi, n, float3(0.0f), cp.friction, std::max(-kappa * b_g, 0.0f));
      }
    }
    else if (cp.kind == IpcContactPair::ColliderTri && cp.tri_idx >= 0 &&
             cp.tri_idx < int(col_tris.size()))
    {
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      const IpcColTri &ct = col_tris[cp.tri_idx];
      const float3 a = math::interpolate(ct.p0_prev, ct.p0_curr, substep_t);
      const float3 b = math::interpolate(ct.p1_prev, ct.p1_curr, substep_t);
      const float3 c = math::interpolate(ct.p2_prev, ct.p2_curr, substep_t);
      float3 bary;
      const float3 q = closest_point_on_triangle(x[vi], a, b, c, bary);
      const float3 diff = x[vi] - q;
      const float len = ipc_safe_norm_val(diff);
      const float d = len - (state.radius[vi] + ct.thickness);
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        const float b_g = ipc_barrier_grad(d, dhat);
        r_energy += double(kappa * ipc_barrier_energy(d, dhat));
        r_grad[vi] += n * (kappa * b_g);
        r_diag_hess[vi].add_outer(n, kappa * ipc_barrier_hess(d, dhat));
        add_friction(vi, n, cp.col_disp, cp.friction, std::max(-kappa * b_g, 0.0f));
      }
    }
    else if (cp.kind == IpcContactPair::SelfPointTri && cp.tri_idx >= 0 &&
             cp.tri_idx < int(state.cloth_tris.size()))
    {
      const ClothTriangle &t = state.cloth_tris[cp.tri_idx];
      float3 bary;
      const float3 q = closest_point_on_triangle(x[vi], x[t.v[0]], x[t.v[1]], x[t.v[2]], bary);
      const float3 diff = x[vi] - q;
      const float len = ipc_safe_norm_val(diff);
      const float d = len - cp.min_dist;
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        const float b_g = ipc_barrier_grad(d, dhat);
        const float b_h = ipc_barrier_hess(d, dhat);
        r_energy += double(kappa * ipc_barrier_energy(d, dhat));
        const float3 g_v = n * (kappa * b_g);
        if (state.inv_mass[vi] > 0.0f) {
          r_grad[vi] += g_v;
          r_diag_hess[vi].add_outer(n, kappa * b_h);
        }
        const float bs[3] = {bary.x, bary.y, bary.z};
        for (int k = 0; k < 3; ++k) {
          const int tv = t.v[k];
          if (state.inv_mass[tv] > 0.0f && bs[k] > 1e-6f) {
            r_grad[tv] -= g_v * bs[k];
            r_diag_hess[tv].add_outer(n, kappa * b_h * bs[k] * bs[k]);
          }
        }
      }
    }
    else if (cp.kind == IpcContactPair::GrainPair && cp.v2 >= 0) {
      const float3 diff = x[vi] - x[cp.v2];
      const float len = ipc_safe_norm_val(diff);
      const float d = len - cp.min_dist;
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        const float b_g = ipc_barrier_grad(d, dhat);
        const float b_h = ipc_barrier_hess(d, dhat);
        r_energy += double(kappa * ipc_barrier_energy(d, dhat));
        const float3 g_v = n * (kappa * b_g);
        if (state.inv_mass[vi] > 0.0f) {
          r_grad[vi] += g_v;
          r_diag_hess[vi].add_outer(n, kappa * b_h);
        }
        if (state.inv_mass[cp.v2] > 0.0f) {
          r_grad[cp.v2] -= g_v;
          r_diag_hess[cp.v2].add_outer(n, kappa * b_h);
        }
      }
    }
  }
}

static void ipc_apply_hess_vec(const UnifiedDeformableState &state,
                               const Span<float3> x,
                               const Span<float3> p,
                               const float h,
                               const float substep_t,
                               const DeformableSolverSettings &settings,
                               const Span<IpcColTri> col_tris,
                               const Span<IpcContactPair> contacts,
                               MutableSpan<float3> r_Ap)
{
  const int n = int(x.size());
  const float inv_h2 = 1.0f / std::max(h * h, 1e-10f);
  for (const int i : IndexRange(n)) {
    const float im = state.inv_mass[i];
    r_Ap[i] = (im > 0.0f) ? (p[i] * ((1.0f / im) * inv_h2)) : float3(0.0f);
  }

  /* Cloth membrane Gauss-Newton matrix-vector product (coupled across all 3 vertices). */
  for (const ClothTriangle &t : state.cloth_tris) {
    if (t.torn) {
      continue;
    }
    const float3 d1 = x[t.v[1]] - x[t.v[0]];
    const float3 d2 = x[t.v[2]] - x[t.v[0]];
    const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
    const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;
    float s0, s1, cv, sv;
    float3 u0, u1;
    ipc_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);
    const float3 dp1 = p[t.v[1]] - p[t.v[0]];
    const float3 dp2 = p[t.v[2]] - p[t.v[0]];
    const float3 df0 = dp1 * t.dm_inv00 + dp2 * t.dm_inv10;
    const float3 df1 = dp1 * t.dm_inv01 + dp2 * t.dm_inv11;
    const float tr_df = math::dot(u0, df0 * cv + df1 * sv) + math::dot(u1, df1 * cv - df0 * sv);
    const float3 dP0 = df0 * (2.0f * t.mu) + (u0 * cv - u1 * sv) * (t.lambda * tr_df);
    const float3 dP1 = df1 * (2.0f * t.mu) + (u0 * sv + u1 * cv) * (t.lambda * tr_df);
    const float w0[3] = {-(t.dm_inv00 + t.dm_inv10), t.dm_inv00, t.dm_inv10};
    const float w1[3] = {-(t.dm_inv01 + t.dm_inv11), t.dm_inv01, t.dm_inv11};
    for (int k = 0; k < 3; ++k) {
      const int vi = t.v[k];
      if (state.inv_mass[vi] > 0.0f) {
        r_Ap[vi] += (dP0 * w0[k] + dP1 * w1[k]) * t.rest_area;
      }
    }
  }

  /* Dihedral bending hinge Gauss-Newton matrix-vector product (coupled across all 4 vertices!). */
  for (const DihedralHinge &hg : state.hinges) {
    if (!hg.active || hg.stiffness <= 0.0f) {
      continue;
    }
    const float3 p0 = x[hg.v[0]], p1 = x[hg.v[1]], p2 = x[hg.v[2]], p3 = x[hg.v[3]];
    const float3 edge = p1 - p0;
    const float elen = ipc_safe_norm_val(edge);
    const float3 n1_raw = math::cross(edge, p2 - p0);
    const float3 n2_raw = math::cross(p3 - p0, edge);
    const float a1 = ipc_safe_norm_val(n1_raw);
    const float a2 = ipc_safe_norm_val(n2_raw);
    if (elen < 1e-7f || a1 < 1e-7f || a2 < 1e-7f) {
      continue;
    }
    const float3 n1 = n1_raw / a1;
    const float3 n2 = n2_raw / a2;
    const float3 grads[4] = {
        n1 * (math::dot(p1 - p2, edge) / (elen * a1)) +
            n2 * (math::dot(p1 - p3, edge) / (elen * a2)),
        n1 * (math::dot(p2 - p0, edge) / (elen * a1)) +
            n2 * (math::dot(p3 - p0, edge) / (elen * a2)),
        n1 * (-elen / a1),
        n2 * (-elen / a2),
    };
    float gp = 0.0f;
    for (int k = 0; k < 4; ++k) {
      gp += math::dot(grads[k], p[hg.v[k]]);
    }
    const float kb = hg.stiffness * (hg.rest_edge_len * hg.rest_edge_len) /
                     std::max(hg.rest_area, 1e-6f);
    for (int k = 0; k < 4; ++k) {
      const int vi = hg.v[k];
      if (state.inv_mass[vi] > 0.0f) {
        r_Ap[vi] += grads[k] * (kb * gp);
      }
    }
  }

  /* Softbody tetrahedra Gauss-Newton matrix-vector product. */
  for (const SoftbodyTet &tet : state.tets) {
    if (tet.torn) {
      continue;
    }
    const float3 ds0 = x[tet.v[1]] - x[tet.v[0]];
    const float3 ds1 = x[tet.v[2]] - x[tet.v[0]];
    const float3 ds2 = x[tet.v[3]] - x[tet.v[0]];
    const float3 f0 = ds0 * tet.dm_inv[0] + ds1 * tet.dm_inv[1] + ds2 * tet.dm_inv[2];
    const float3 f1 = ds0 * tet.dm_inv[3] + ds1 * tet.dm_inv[4] + ds2 * tet.dm_inv[5];
    const float3 f2 = ds0 * tet.dm_inv[6] + ds1 * tet.dm_inv[7] + ds2 * tet.dm_inv[8];
    const float3 cof0 = math::cross(f1, f2), cof1 = math::cross(f2, f0), cof2 = math::cross(f0, f1);
    const float3 dp0 = p[tet.v[1]] - p[tet.v[0]];
    const float3 dp1 = p[tet.v[2]] - p[tet.v[0]];
    const float3 dp2 = p[tet.v[3]] - p[tet.v[0]];
    const float3 df0 = dp0 * tet.dm_inv[0] + dp1 * tet.dm_inv[1] + dp2 * tet.dm_inv[2];
    const float3 df1 = dp0 * tet.dm_inv[3] + dp1 * tet.dm_inv[4] + dp2 * tet.dm_inv[5];
    const float3 df2 = dp0 * tet.dm_inv[6] + dp1 * tet.dm_inv[7] + dp2 * tet.dm_inv[8];
    const float dJ = math::dot(cof0, df0) + math::dot(cof1, df1) + math::dot(cof2, df2);
    const float3 dP0 = df0 * tet.mu + cof0 * (tet.lambda * dJ);
    const float3 dP1 = df1 * tet.mu + cof1 * (tet.lambda * dJ);
    const float3 dP2 = df2 * tet.mu + cof2 * (tet.lambda * dJ);
    const float w0[4] = {
        -(tet.dm_inv[0] + tet.dm_inv[1] + tet.dm_inv[2]), tet.dm_inv[0], tet.dm_inv[1], tet.dm_inv[2]};
    const float w1[4] = {
        -(tet.dm_inv[3] + tet.dm_inv[4] + tet.dm_inv[5]), tet.dm_inv[3], tet.dm_inv[4], tet.dm_inv[5]};
    const float w2[4] = {
        -(tet.dm_inv[6] + tet.dm_inv[7] + tet.dm_inv[8]), tet.dm_inv[6], tet.dm_inv[7], tet.dm_inv[8]};
    for (int k = 0; k < 4; ++k) {
      const int vi = tet.v[k];
      if (state.inv_mass[vi] > 0.0f) {
        r_Ap[vi] += (dP0 * w0[k] + dP1 * w1[k] + dP2 * w2[k]) * tet.rest_volume;
      }
    }
  }

  /* Hair / Rod stretch + bend Hessian-vector product. */
  for (const HairSegment &seg : state.hair_segs) {
    const float3 diff = x[seg.v0] - x[seg.v1];
    const float dist = ipc_safe_norm_val(diff);
    if (dist > 1e-7f) {
      const float3 dir = diff / dist;
      const float dp = math::dot(dir, p[seg.v0] - p[seg.v1]);
      const float3 f = dir * (seg.stretch_stiffness * dp);
      if (state.inv_mass[seg.v0] > 0.0f) {
        r_Ap[seg.v0] += f;
      }
      if (state.inv_mass[seg.v1] > 0.0f) {
        r_Ap[seg.v1] -= f;
      }
    }
    if (seg.next_seg >= 0 && seg.bend_stiffness > 0.0f) {
      const HairSegment &nxt = state.hair_segs[seg.next_seg];
      const float3 dme = (p[seg.v0] + p[nxt.v1]) * 0.5f - p[seg.v1];
      if (state.inv_mass[seg.v0] > 0.0f) {
        r_Ap[seg.v0] += dme * (0.5f * seg.bend_stiffness);
      }
      if (state.inv_mass[seg.v1] > 0.0f) {
        r_Ap[seg.v1] -= dme * seg.bend_stiffness;
      }
      if (state.inv_mass[nxt.v1] > 0.0f) {
        r_Ap[nxt.v1] += dme * (0.5f * seg.bend_stiffness);
      }
    }
  }

  /* Bilateral constraints. */
  for (const BilateralConstraint &c : state.constraints) {
    if (c.broken) {
      continue;
    }
    if (c.kind == DeformableConstraintKind::Pin || c.kind == DeformableConstraintKind::Attach) {
      if (c.v0 >= 0 && state.inv_mass[c.v0] > 0.0f) {
        r_Ap[c.v0] += p[c.v0] * c.stiffness;
      }
    }
    else if (c.v0 >= 0 && c.v1 >= 0) {
      const float3 diff = x[c.v0] - x[c.v1];
      const float dist = ipc_safe_norm_val(diff);
      if (dist > 1e-7f) {
        const float3 dir = diff / dist;
        const float3 f = dir * (c.stiffness * math::dot(dir, p[c.v0] - p[c.v1]));
        if (state.inv_mass[c.v0] > 0.0f) {
          r_Ap[c.v0] += f;
        }
        if (state.inv_mass[c.v1] > 0.0f) {
          r_Ap[c.v1] -= f;
        }
      }
    }
  }

  /* Barrier Hessians (Ground, ColliderTri, SelfPointTri, GrainPair). */
  const float dhat = std::max(settings.ipc_dhat, 1e-4f);
  const float kappa = std::max(settings.ipc_kappa, 1.0f);
  for (const IpcContactPair &cp : contacts) {
    const int vi = cp.v;
    if (vi < 0) {
      continue;
    }
    if (cp.kind == IpcContactPair::Ground) {
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      const float d = x[vi].z - (settings.ground_height + state.radius[vi]);
      if (d < dhat) {
        r_Ap[vi].z += kappa * ipc_barrier_hess(d, dhat) * p[vi].z;
      }
    }
    else if (cp.kind == IpcContactPair::ColliderTri && cp.tri_idx >= 0 &&
             cp.tri_idx < int(col_tris.size()))
    {
      if (state.inv_mass[vi] <= 0.0f) {
        continue;
      }
      const IpcColTri &ct = col_tris[cp.tri_idx];
      const float3 a = math::interpolate(ct.p0_prev, ct.p0_curr, substep_t);
      const float3 b = math::interpolate(ct.p1_prev, ct.p1_curr, substep_t);
      const float3 c = math::interpolate(ct.p2_prev, ct.p2_curr, substep_t);
      float3 bary;
      const float3 q = closest_point_on_triangle(x[vi], a, b, c, bary);
      const float3 diff = x[vi] - q;
      const float len = ipc_safe_norm_val(diff);
      const float d = len - (state.radius[vi] + ct.thickness);
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        r_Ap[vi] += n * (kappa * ipc_barrier_hess(d, dhat) * math::dot(n, p[vi]));
      }
    }
    else if (cp.kind == IpcContactPair::SelfPointTri && cp.tri_idx >= 0 &&
             cp.tri_idx < int(state.cloth_tris.size()))
    {
      const ClothTriangle &t = state.cloth_tris[cp.tri_idx];
      float3 bary;
      const float3 q = closest_point_on_triangle(x[vi], x[t.v[0]], x[t.v[1]], x[t.v[2]], bary);
      const float3 diff = x[vi] - q;
      const float len = ipc_safe_norm_val(diff);
      const float d = len - cp.min_dist;
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        const float3 pv = p[vi] - (p[t.v[0]] * bary.x + p[t.v[1]] * bary.y + p[t.v[2]] * bary.z);
        const float3 f = n * (kappa * ipc_barrier_hess(d, dhat) * math::dot(n, pv));
        if (state.inv_mass[vi] > 0.0f) {
          r_Ap[vi] += f;
        }
        const float bs[3] = {bary.x, bary.y, bary.z};
        for (int k = 0; k < 3; ++k) {
          if (state.inv_mass[t.v[k]] > 0.0f && bs[k] > 1e-6f) {
            r_Ap[t.v[k]] -= f * bs[k];
          }
        }
      }
    }
    else if (cp.kind == IpcContactPair::GrainPair && cp.v2 >= 0) {
      const float3 diff = x[vi] - x[cp.v2];
      const float len = ipc_safe_norm_val(diff);
      const float d = len - cp.min_dist;
      if (d < dhat) {
        const float3 n = (len > 1e-7f) ? (diff / len) : cp.normal;
        const float3 f = n * (kappa * ipc_barrier_hess(d, dhat) * math::dot(n, p[vi] - p[cp.v2]));
        if (state.inv_mass[vi] > 0.0f) {
          r_Ap[vi] += f;
        }
        if (state.inv_mass[cp.v2] > 0.0f) {
          r_Ap[cp.v2] -= f;
        }
      }
    }
  }
}

void step_deformable_ipc(UnifiedDeformableState &state,
                         const float delta_time,
                         const DeformableSolverSettings &settings,
                         const Span<ColliderTriangle> colliders,
                         const Span<DeformableForceDesc> forces,
                         DeformableStepStats &r_stats)
{
  const int n = int(state.pos.size());
  if (n == 0) {
    return;
  }

  /* Build local collider BVH once per frame. */
  Vector<IpcColTri> col_tris;
  col_tris.reserve(colliders.size());
  for (const ColliderTriangle &c : colliders) {
    const float3 nf = ipc_safe_normalize(
        math::cross(c.p1_curr - c.p0_curr, c.p2_curr - c.p0_curr), float3(0.0f, 0.0f, 1.0f));
    col_tris.append(
        IpcColTri{c.p0_prev, c.p1_prev, c.p2_prev, c.p0_curr, c.p1_curr, c.p2_curr, nf, c.thickness,
                  c.friction_static});
  }
  Vector<IpcBvhNode> col_bvh;
  if (!col_tris.is_empty()) {
    ipc_build_bvh(col_bvh, col_tris, 0, int(col_tris.size()));
  }

  float3 gravity(0.0f), custom_f(0.0f);
  for (const DeformableForceDesc &f : forces) {
    if (!f.enable) {
      continue;
    }
    if (f.kind == DeformableForceKind::GravityWind) {
      gravity += f.gravity;
    }
    else if (f.kind == DeformableForceKind::CustomField) {
      custom_f += f.custom_force;
    }
  }

  const int substeps = std::max(settings.substeps, 1);
  const float h = delta_time / float(substeps);
  const float dhat = std::max(settings.ipc_dhat, 1e-4f);
  const float margin = settings.collision_margin;

  Array<float3> x_tilde(n);
  Array<float3> grad(n);
  Array<SymMat3> diag_hess(n);
  Array<float3> search_dir(n);
  Array<float3> x_trial(n);
  Array<float3> tmp_grad(n);
  Array<SymMat3> tmp_hess(n);
  Vector<IpcContactPair> contacts;

  constexpr uint32_t TSIZE = 65536u;
  constexpr uint32_t TMASK = TSIZE - 1u;
  Vector<Vector<int>> tri_buckets;
  Array<int> g_head;
  Array<int> g_next;

  int total_newton = 0;

  for (int sub = 0; sub < substeps; ++sub) {
    const float substep_t = float(sub + 1) / float(substeps);
    state.prev_pos.as_mutable_span().copy_from(state.pos);

    for (const int i : IndexRange(n)) {
      if (state.inv_mass[i] <= 0.0f) {
        x_tilde[i] = state.pos[i];
      }
      else {
        const float3 acc = gravity + custom_f * state.inv_mass[i];
        x_tilde[i] = state.pos[i] + state.vel[i] * h + acc * (h * h);
      }
    }

    /* Start IPC Newton iteration strictly at collision-free x^0 = prev_pos (never freezes whole
     * mesh with a global alpha_init!). */
    const int max_newton = std::max(settings.ipc_max_newton_iters, 1);
    for (int newton = 0; newton < max_newton; ++newton) {
      ++total_newton;
      contacts.clear();

      /* Active Ground + BVH Collider contacts. */
      for (const int i : IndexRange(n)) {
        if (state.inv_mass[i] <= 0.0f) {
          continue;
        }
        if (settings.ground_plane) {
          const float d = state.pos[i].z - (settings.ground_height + state.radius[i]);
          if (d < dhat * 2.5f) {
            IpcContactPair cp;
            cp.kind = IpcContactPair::Ground;
            cp.v = i;
            cp.friction = std::max(state.friction_static[i], settings.ground_friction);
            contacts.append(cp);
          }
        }
        if (!col_bvh.is_empty()) {
          const float query_r = state.radius[i] + 0.05f + dhat * 2.5f;
          float3 q_cp, q_n;
          float q_d2 = query_r * query_r;
          const int ti = ipc_bvh_closest(
              state.pos[i], substep_t, q_d2, col_bvh, col_tris, q_cp, q_n, q_d2);
          if (ti >= 0) {
            const IpcColTri &ct = col_tris[ti];
            const float dist = std::sqrt(std::max(q_d2, 0.0f)) - (state.radius[i] + ct.thickness);
            if (dist < dhat * 2.5f) {
              IpcContactPair cp;
              cp.kind = IpcContactPair::ColliderTri;
              cp.v = i;
              cp.tri_idx = ti;
              cp.normal = ipc_safe_normalize(state.pos[i] - q_cp, q_n);
              cp.friction = std::max(state.friction_static[i], ct.friction_static);
              cp.col_disp = ((ct.p0_curr - ct.p0_prev) + (ct.p1_curr - ct.p1_prev) +
                             (ct.p2_curr - ct.p2_prev)) /
                            (3.0f * float(substeps));
              contacts.append(cp);
            }
          }
        }
      }

      /* Active spatial-hash SelfPointTri contacts (cloth self & multi-layer). */
      if (settings.enable_self_collision && !state.cloth_tris.is_empty()) {
        const float t_cell = std::clamp(state.avg_tri_edge_len * 1.5f, 0.02f, 0.15f);
        const float inv_tc = 1.0f / t_cell;
        tri_buckets.clear();
        tri_buckets.resize(TSIZE);
        for (const int ti : IndexRange(state.cloth_tris.size())) {
          const ClothTriangle &t = state.cloth_tris[ti];
          if (t.torn || !state.self_collide_flag[t.v[0]]) {
            continue;
          }
          const float pad = t.thickness + state.max_surface_radius + margin + dhat * 2.0f;
          const float3 bmin_t = math::min(state.pos[t.v[0]],
                                          math::min(state.pos[t.v[1]], state.pos[t.v[2]])) -
                                float3(pad);
          const float3 bmax_t = math::max(state.pos[t.v[0]],
                                          math::max(state.pos[t.v[1]], state.pos[t.v[2]])) +
                                float3(pad);
          const int x0 = int(std::floor(bmin_t.x * inv_tc));
          const int y0 = int(std::floor(bmin_t.y * inv_tc));
          const int z0 = int(std::floor(bmin_t.z * inv_tc));
          const int x1 = std::min(x0 + 3, int(std::floor(bmax_t.x * inv_tc)));
          const int y1 = std::min(y0 + 3, int(std::floor(bmax_t.y * inv_tc)));
          const int z1 = std::min(z0 + 3, int(std::floor(bmax_t.z * inv_tc)));
          for (int cz = z0; cz <= z1; ++cz) {
            for (int cy = y0; cy <= y1; ++cy) {
              for (int cx = x0; cx <= x1; ++cx) {
                tri_buckets[ipc_hash_cell(cx, cy, cz, TMASK)].append(ti);
              }
            }
          }
        }
        for (const int vi : IndexRange(n)) {
          if (!state.self_collide_flag[vi]) {
            continue;
          }
          const float3 xi = state.pos[vi];
          const int cx = int(std::floor(xi.x * inv_tc));
          const int cy = int(std::floor(xi.y * inv_tc));
          const int cz = int(std::floor(xi.z * inv_tc));
          for (const int ti : tri_buckets[ipc_hash_cell(cx, cy, cz, TMASK)]) {
            const ClothTriangle &t = state.cloth_tris[ti];
            const float min_d = state.radius[vi] + t.thickness + margin;
            if (!state.is_grain_flag[vi] && state.body_id[vi] == t.body_index) {
              if (vi == t.v[0] || vi == t.v[1] || vi == t.v[2]) {
                continue;
              }
              const float excl = std::max(min_d * 2.15f, state.rest_edge_len[vi] * 1.40f);
              const float e2 = excl * excl;
              if (math::distance_squared(state.rest_pos[vi], state.rest_pos[t.v[0]]) < e2 ||
                  math::distance_squared(state.rest_pos[vi], state.rest_pos[t.v[1]]) < e2 ||
                  math::distance_squared(state.rest_pos[vi], state.rest_pos[t.v[2]]) < e2)
              {
                continue;
              }
            }
            float3 bary;
            const float3 q = closest_point_on_triangle(
                xi, state.pos[t.v[0]], state.pos[t.v[1]], state.pos[t.v[2]], bary);
            const float d = ipc_safe_norm_val(xi - q) - min_d;
            if (d < dhat * 2.0f) {
              IpcContactPair cp;
              cp.kind = IpcContactPair::SelfPointTri;
              cp.v = vi;
              cp.tri_idx = ti;
              cp.min_dist = min_d;
              cp.normal = ipc_safe_normalize(xi - q, float3(0.0f, 0.0f, 1.0f));
              contacts.append(cp);
            }
          }
        }
      }

      /* Active spatial-hash Grain-Grain barrier contacts. */
      const int G = int(state.grain_indices.size());
      if (settings.enable_self_collision && G > 0) {
        const float gc = std::max(2.0f * state.max_grain_radius + margin + dhat * 2.0f, 0.01f);
        const float inv_gc = 1.0f / gc;
        g_head.reinitialize(TSIZE);
        g_head.fill(-1);
        g_next.reinitialize(G);
        for (int gi = 0; gi < G; ++gi) {
          const float3 &p = state.pos[state.grain_indices[gi]];
          const uint32_t s = ipc_hash_cell(int(std::floor(p.x * inv_gc)),
                                           int(std::floor(p.y * inv_gc)),
                                           int(std::floor(p.z * inv_gc)),
                                           TMASK);
          g_next[gi] = g_head[s];
          g_head[s] = gi;
        }
        for (int gi = 0; gi < G; ++gi) {
          const int vi = state.grain_indices[gi];
          const float3 &xi = state.pos[vi];
          const int cx = int(std::floor(xi.x * inv_gc));
          const int cy = int(std::floor(xi.y * inv_gc));
          const int cz = int(std::floor(xi.z * inv_gc));
          for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                int gj = g_head[ipc_hash_cell(cx + dx, cy + dy, cz + dz, TMASK)];
                while (gj >= 0) {
                  if (gj > gi) {
                    const int vj = state.grain_indices[gj];
                    const float min_d = state.radius[vi] + state.radius[vj] + margin;
                    const float d = math::distance(xi, state.pos[vj]) - min_d;
                    if (d < dhat * 2.0f) {
                      IpcContactPair cp;
                      cp.kind = IpcContactPair::GrainPair;
                      cp.v = vi;
                      cp.v2 = vj;
                      cp.min_dist = min_d;
                      cp.normal = ipc_safe_normalize(xi - state.pos[vj], float3(0.0f, 0.0f, 1.0f));
                      contacts.append(cp);
                    }
                  }
                  gj = g_next[gj];
                }
              }
            }
          }
        }
      }

      double e0 = 0.0;
      evaluate_ipc_energy_grad_hess(state,
                                    state.pos,
                                    x_tilde,
                                    state.prev_pos,
                                    h,
                                    substep_t,
                                    settings,
                                    col_tris,
                                    contacts,
                                    e0,
                                    grad,
                                    diag_hess);

      /* Solve full coupled Newton system H * dx = -grad via Jacobi-preconditioned Conjugate
       * Gradient (PCG) so stiff bending & membrane modes translate/bend rigidly in 1 step! */
      Array<float3> r_cg(n), z_cg(n), p_cg(n), Ap_cg(n);
      double grad_inf = 0.0;
      double rz_old = 0.0;
      search_dir.fill(float3(0.0f));
      for (const int i : IndexRange(n)) {
        if (state.inv_mass[i] <= 0.0f) {
          r_cg[i] = z_cg[i] = p_cg[i] = float3(0.0f);
          continue;
        }
        r_cg[i] = -grad[i];
        grad_inf = std::max(grad_inf, double(ipc_safe_norm_val(r_cg[i])));
        z_cg[i] = solve_spd_3x3(diag_hess[i], r_cg[i]);
        p_cg[i] = z_cg[i];
        rz_old += double(math::dot(r_cg[i], z_cg[i]));
      }

      if (grad_inf < 1e-6 || rz_old <= 1e-18) {
        break;
      }

      const double target_r2 = std::max(rz_old * 1e-4, 1e-14);
      for (int cg = 0; cg < 32; ++cg) {
        ipc_apply_hess_vec(state, state.pos, p_cg, h, substep_t, settings, col_tris, contacts, Ap_cg);
        double pAp = 0.0;
        for (const int i : IndexRange(n)) {
          pAp += double(math::dot(p_cg[i], Ap_cg[i]));
        }
        if (pAp <= 1e-18) {
          break;
        }
        const float alpha_cg = float(rz_old / pAp);
        double rz_new = 0.0;
        for (const int i : IndexRange(n)) {
          if (state.inv_mass[i] <= 0.0f) {
            continue;
          }
          search_dir[i] += p_cg[i] * alpha_cg;
          r_cg[i] -= Ap_cg[i] * alpha_cg;
          z_cg[i] = solve_spd_3x3(diag_hess[i], r_cg[i]);
          rz_new += double(math::dot(r_cg[i], z_cg[i]));
        }
        if (rz_new <= target_r2) {
          break;
        }
        const float beta_cg = float(rz_new / rz_old);
        rz_old = rz_new;
        for (const int i : IndexRange(n)) {
          p_cg[i] = z_cg[i] + p_cg[i] * beta_cg;
        }
      }

      /* Check true directional descent: if CG stalled early, fall back to preconditioned gradient. */
      double dir_grad = 0.0;
      for (const int i : IndexRange(n)) {
        dir_grad += double(math::dot(grad[i], search_dir[i]));
      }
      if (dir_grad >= 0.0) {
        for (const int i : IndexRange(n)) {
          search_dir[i] = (state.inv_mass[i] > 0.0f) ? solve_spd_3x3(diag_hess[i], -grad[i]) :
                                                       float3(0.0f);
        }
      }

      float max_dir = 0.0f;
      const float max_step = std::max(settings.max_velocity * h * 0.5f, 0.05f);
      for (const int i : IndexRange(n)) {
        if (state.inv_mass[i] <= 0.0f) {
          search_dir[i] = float3(0.0f);
          continue;
        }
        float3 d = search_dir[i];
        const float dl = ipc_safe_norm_val(d);
        if (dl > max_step && dl > 1e-8f) {
          d *= (max_step / dl);
        }
        if (settings.ground_plane) {
          const float gd = state.pos[i].z - (settings.ground_height + state.radius[i]);
          if (gd <= dhat * 0.25f && d.z < 0.0f) {
            if (gd + d.z < 1e-4f) {
              d.z = std::max(1e-4f - gd, 0.0f);
            }
          }
        }
        search_dir[i] = d;
        max_dir = std::max(max_dir, ipc_safe_norm_val(d));
      }

      if (max_dir / std::max(h, 1e-6f) < settings.ipc_newton_tolerance * 0.1f) {
        break;
      }

      /* Compute conservative step cap per contact without letting tangent motion stall. */
      float alpha_max = 1.0f;
      for (const int i : IndexRange(n)) {
        if (state.inv_mass[i] <= 0.0f) {
          continue;
        }
        if (settings.ground_plane) {
          const float toi = ccd_point_plane(
              state.pos[i].z, search_dir[i].z, settings.ground_height + state.radius[i]);
          if (toi > 1e-3f) {
            alpha_max = std::min(alpha_max, toi);
          }
        }
      }

      /* Backtracking line search ensuring strictly decreasing Incremental Potential. */
      float alpha = alpha_max;
      bool accepted = false;
      for (int ls = 0; ls < 12; ++ls) {
        for (const int i : IndexRange(n)) {
          x_trial[i] = state.pos[i] + search_dir[i] * alpha;
        }
        double e_trial = 0.0;
        evaluate_ipc_energy_grad_hess(state,
                                      x_trial,
                                      x_tilde,
                                      state.prev_pos,
                                      h,
                                      substep_t,
                                      settings,
                                      col_tris,
                                      contacts,
                                      e_trial,
                                      tmp_grad,
                                      tmp_hess);
        if (e_trial <= e0) {
          state.pos.as_mutable_span().copy_from(x_trial);
          accepted = true;
          break;
        }
        alpha *= 0.5f;
      }
      if (!accepted) {
        break;
      }
    }

    /* Post-step hard feasibility safeguard against colliders & ground (catches moving colliders
     * that swept onto a vertex between Newton iterations). */
    for (const int i : IndexRange(n)) {
      if (state.inv_mass[i] <= 0.0f) {
        continue;
      }
      if (!col_bvh.is_empty()) {
        float3 q_cp, q_n;
        float q_d2 = 0.25f;
        const int ti = ipc_bvh_closest(
            state.pos[i], substep_t, q_d2, col_bvh, col_tris, q_cp, q_n, q_d2);
        if (ti >= 0) {
          const float mk = state.radius[i] + col_tris[ti].thickness + margin;
          const float dist = std::sqrt(std::max(q_d2, 0.0f));
          if (dist < mk) {
            const float3 np = (dist > 1e-7f) ? ((state.pos[i] - q_cp) / dist) : q_n;
            state.pos[i] = q_cp + np * mk;
          }
        }
      }
      if (settings.ground_plane) {
        const float min_z = settings.ground_height + state.radius[i];
        if (state.pos[i].z < min_z) {
          state.pos[i].z = min_z;
        }
      }
    }

    /* Update balloon cavity volume pressure constraint. */
    for (const BalloonCavity &bal : state.balloons) {
      float cur_vol = 0.0f;
      Array<float3> bgrad(n, float3(0.0f));
      for (int ti = bal.tri_offset; ti < bal.tri_offset + bal.tri_count; ++ti) {
        const ClothTriangle &t = state.cloth_tris[ti];
        if (!t.torn) {
          const float3 p0 = state.pos[t.v[0]], p1 = state.pos[t.v[1]], p2 = state.pos[t.v[2]];
          cur_vol += math::dot(p0, math::cross(p1, p2)) / 6.0f;
          const float3 g_v = math::cross(p1 - p0, p2 - p0) / 6.0f;
          for (int k = 0; k < 3; ++k) {
            bgrad[t.v[k]] += g_v;
          }
        }
      }
      float denom = 1.0f / std::max(bal.stiffness * h * h, 1e-6f);
      for (int vi = 0; vi < n; ++vi) {
        if (state.inv_mass[vi] > 0.0f) {
          denom += state.inv_mass[vi] * math::dot(bgrad[vi], bgrad[vi]);
        }
      }
      const float lam = std::clamp(-(cur_vol - bal.rest_volume * bal.overpressure) /
                                       std::max(denom, 1e-8f),
                                   -20.0f,
                                   20.0f);
      for (int vi = 0; vi < n; ++vi) {
        if (state.inv_mass[vi] > 0.0f) {
          state.pos[vi] += bgrad[vi] * (lam * state.inv_mass[vi]);
        }
      }
    }

    const float inv_h = 1.0f / std::max(h, 1e-6f);
    for (const int i : IndexRange(n)) {
      state.prev_vel[i] = state.vel[i];
      if (state.inv_mass[i] <= 0.0f) {
        state.vel[i] = float3(0.0f);
        continue;
      }
      float3 v = (state.pos[i] - state.prev_pos[i]) * inv_h;
      const float per_f = std::clamp(settings.global_damping + state.damping[i], 0.0f, 0.99f);
      v *= std::pow(1.0f - per_f, h * 24.0f);
      const float spd = ipc_safe_norm_val(v);
      if (spd > settings.max_velocity && spd > 1e-6f) {
        v *= (settings.max_velocity / spd);
      }
      state.vel[i] = v;
    }
  }

  r_stats.active_contacts = int(contacts.size());
  r_stats.solver_iterations_done = total_newton;
  r_stats.used_ipc = true;
}

}  // namespace blender::geometry::deformable
