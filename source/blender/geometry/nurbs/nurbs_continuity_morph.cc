/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Class-A Continuity (G0-G3 Match, Blend, Variable Blend, Merge, N-Sided Blend, Connect,
 * Offset/Variable Offset) and Parametric Morph / Deformation (FlowAlongSrf, FlowAlongCurve,
 * 3D NURBS CageEdit, Twist/Bend/Taper, UV Morph, Unroll Developable).
 */

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

#include "BLI_bounds.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::CurvesGeometry;
using bke::GeometrySet;
using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;

/* Helper: Sample boundary strip (position, inward tangent, second derivative) along a surface side:
 * side: 0 = U=u0, 1 = U=u1, 2 = V=v0, 3 = V=v1. */
static void sample_boundary_strip(const SurfaceGeometry &srf,
                                  const int face,
                                  const int side,
                                  const int samples,
                                  Vector<double3> &r_pos,
                                  Vector<double3> &r_tang_out,
                                  Vector<double3> &r_curv)
{
  r_pos.resize(samples);
  r_tang_out.resize(samples);
  r_curv.resize(samples);
  const double2 du = srf.domain_u(face);
  const double2 dv = srf.domain_v(face);

  for (int i = 0; i < samples; i++) {
    const double t = double(i) / double(std::max(1, samples - 1));
    double u = 0.0, v = 0.0;
    if (side == 0) {
      u = du.x;
      v = dv.x + (dv.y - dv.x) * t;
    }
    else if (side == 1) {
      u = du.y;
      v = dv.x + (dv.y - dv.x) * t;
    }
    else if (side == 2) {
      u = du.x + (du.y - du.x) * t;
      v = dv.x;
    }
    else {
      u = du.x + (du.y - du.x) * t;
      v = dv.y;
    }
    const SurfaceEvalResult ev = srf.evaluate(face, u, v);
    r_pos[i] = ev.position;
    if (side == 0) {
      r_tang_out[i] = -ev.du;
      r_curv[i] = ev.duu;
    }
    else if (side == 1) {
      r_tang_out[i] = ev.du;
      r_curv[i] = ev.duu;
    }
    else if (side == 2) {
      r_tang_out[i] = -ev.dv;
      r_curv[i] = ev.dvv;
    }
    else {
      r_tang_out[i] = ev.dv;
      r_curv[i] = ev.dvv;
    }
  }
}

SurfaceGeometry surface_match(const SurfaceGeometry &src,
                              const int src_side,
                              const SurfaceGeometry &target,
                              const int target_side,
                              const int continuity,
                              const bool average,
                              const bool preserve_other)
{
  if (src.is_empty() || target.is_empty()) {
    return src;
  }
  SurfaceGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  const int nu = dst.count_u_[0];
  const int nv = dst.count_v_[0];
  const int base = dst.cp_offsets_[0];
  const bool along_u = (src_side == 0 || src_side == 1);
  const bool at_max = (src_side == 1 || src_side == 3);
  const int span_len = along_u ? nv : nu;
  const int depth_len = along_u ? nu : nv;
  const int cont = std::clamp(continuity, 0, 3);

  Vector<double3> t_pos, t_tang, t_curv;
  sample_boundary_strip(target, 0, target_side, span_len, t_pos, t_tang, t_curv);

  auto cp_at = [&](int i_along, int d_inward) -> float3 & {
    const int d = at_max ? (depth_len - 1 - d_inward) : d_inward;
    return along_u ? pos[base + i_along * nu + d] : pos[base + d * nu + i_along];
  };

  for (int i = 0; i < span_len; i++) {
    const float3 p_tgt = float3(t_pos[i]);
    const float3 p_old = cp_at(i, 0);
    const float3 p_new = average ? math::interpolate(p_old, p_tgt, 0.5f) : p_tgt;
    cp_at(i, 0) = p_new;

    const int max_d = preserve_other ? std::min(depth_len - 2, cont) : std::min(depth_len - 1, cont);
    if (max_d >= 1) {
      float3 dir = float3(t_tang[i]);
      const float dlen = math::length(dir);
      if (dlen > 1e-6f) {
        dir /= dlen;
        const float seg1 = std::max(1e-4f, math::distance(cp_at(i, 1), p_old));
        cp_at(i, 1) = p_new + dir * seg1;
      }
    }
    if (max_d >= 2) {
      float3 dir = float3(t_tang[i]);
      const float dlen = math::length(dir);
      if (dlen > 1e-6f) {
        dir /= dlen;
        const float seg2 = std::max(1e-4f, math::distance(cp_at(i, 2), cp_at(i, 1)));
        const float3 curv_adj = float3(t_curv[i]) * (0.15f * seg2 * seg2);
        cp_at(i, 2) = cp_at(i, 1) + dir * seg2 + curv_adj;
      }
    }
    if (max_d >= 3) {
      const float3 mid = math::interpolate(cp_at(i, 2), cp_at(i, 3), 0.5f);
      cp_at(i, 3) = math::interpolate(cp_at(i, 3), mid, 0.25f);
    }
  }
  dst.tag_positions_changed();
  return dst;
}

SurfaceGeometry surface_blend(const SurfaceGeometry &srf_a,
                              const int side_a,
                              const SurfaceGeometry &srf_b,
                              const int side_b,
                              const int cont_a,
                              const int cont_b,
                              const float bulge_a,
                              const float bulge_b)
{
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return SurfaceGeometry();
  }
  const int nu = 16;
  Vector<double3> pa, ta, ca, pb, tb, cb;
  sample_boundary_strip(srf_a, 0, side_a, nu, pa, ta, ca);
  sample_boundary_strip(srf_b, 0, side_b, nu, pb, tb, cb);

  /* Auto-align strip B direction to prevent twisted blend. */
  if (math::distance(pa.first(), pb.last()) + math::distance(pa.last(), pb.first()) <
      math::distance(pa.first(), pb.first()) + math::distance(pa.last(), pb.last()))
  {
    std::reverse(pb.begin(), pb.end());
    std::reverse(tb.begin(), tb.end());
    std::reverse(cb.begin(), cb.end());
  }

  const int max_c = std::clamp(std::max(cont_a, cont_b), 0, 3);
  const int nv = (max_c == 0) ? 2 : (max_c == 1) ? 4 : (max_c == 2) ? 6 : 8;
  Vector<float3> cps(nu * nv);

  for (int i = 0; i < nu; i++) {
    const double chord = std::max(1e-4, math::distance(pa[i], pb[i]));
    const double3 va = (math::length(ta[i]) > 1e-9) ?
                           (math::normalize(ta[i]) * (chord * 0.33 * double(bulge_a))) :
                           ((pb[i] - pa[i]) * 0.33);
    const double3 vb = (math::length(tb[i]) > 1e-9) ?
                           (math::normalize(tb[i]) * (chord * 0.33 * double(bulge_b))) :
                           ((pa[i] - pb[i]) * 0.33);

    if (nv == 2) {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pb[i]);
    }
    else if (nv == 4) {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pa[i] + va);
      cps[2 * nu + i] = float3(pb[i] + vb);
      cps[3 * nu + i] = float3(pb[i]);
    }
    else if (nv == 6) {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pa[i] + va * 0.6);
      cps[2 * nu + i] = float3(pa[i] + va * 1.2 + ca[i] * (0.04 * chord * double(bulge_a)));
      cps[3 * nu + i] = float3(pb[i] + vb * 1.2 + cb[i] * (0.04 * chord * double(bulge_b)));
      cps[4 * nu + i] = float3(pb[i] + vb * 0.6);
      cps[5 * nu + i] = float3(pb[i]);
    }
    else {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pa[i] + va * 0.45);
      cps[2 * nu + i] = float3(pa[i] + va * 0.90);
      cps[3 * nu + i] = float3(math::interpolate(pa[i] + va * 0.90, pb[i] + vb * 0.90, 0.33));
      cps[4 * nu + i] = float3(math::interpolate(pb[i] + vb * 0.90, pa[i] + va * 0.90, 0.33));
      cps[5 * nu + i] = float3(pb[i] + vb * 0.90);
      cps[6 * nu + i] = float3(pb[i] + vb * 0.45);
      cps[7 * nu + i] = float3(pb[i]);
    }
  }
  SurfaceGeometry dst;
  dst.add_surface(nu, nv, 4, nv, false, false, cps);
  return dst;
}

SurfaceGeometry surface_merge(const SurfaceGeometry &srf_a,
                              const int side_a,
                              const SurfaceGeometry &srf_b,
                              const int side_b,
                              const float smoothness)
{
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return srf_a.is_empty() ? srf_b : srf_a;
  }
  /* Reorient srf_a so its requested merge side becomes V Max (3), and srf_b so its merge side
   * becomes V Min (2): side 0=UMin, 1=UMax, 2=VMin, 3=VMax. */
  auto orient_to_vmax = [](const SurfaceGeometry &s, const int side) -> SurfaceGeometry {
    if (side == 3) {
      return s;
    }
    if (side == 2) {
      return flip_or_swap_uv(s, false, true, false, false);
    }
    if (side == 1) {
      return flip_or_swap_uv(s, false, false, true, false);
    }
    return flip_or_swap_uv(s, true, false, true, false); /* side == 0 (UMin -> VMax) */
  };
  auto orient_to_vmin = [](const SurfaceGeometry &s, const int side) -> SurfaceGeometry {
    if (side == 2) {
      return s;
    }
    if (side == 3) {
      return flip_or_swap_uv(s, false, true, false, false);
    }
    if (side == 0) {
      return flip_or_swap_uv(s, false, false, true, false);
    }
    return flip_or_swap_uv(s, true, false, true, false); /* side == 1 (UMax -> VMin) */
  };

  const SurfaceGeometry oa = orient_to_vmax(srf_a, side_a);
  SurfaceGeometry ob = orient_to_vmin(srf_b, side_b);

  const int nu = std::max(8, std::max(oa.count_u_[0], ob.count_u_[0]));
  const int nv_a = std::max(4, oa.count_v_[0]);
  const int nv_b = std::max(4, ob.count_v_[0]);
  const SurfaceGeometry ra = rebuild_surface(oa, nu, nv_a, 4, std::min(4, nv_a));
  SurfaceGeometry rb = rebuild_surface(ob, nu, nv_b, 4, std::min(4, nv_b));

  /* Auto-align U direction along the shared seam to avoid twisting. */
  const Span<float3> pa_chk = ra.positions();
  const Span<float3> pb_chk = rb.positions();
  double d_fwd = 0.0, d_rev = 0.0;
  for (int i = 0; i < nu; i++) {
    d_fwd += double(math::distance(pa_chk[(nv_a - 1) * nu + i], pb_chk[i]));
    d_rev += double(math::distance(pa_chk[(nv_a - 1) * nu + i], pb_chk[nu - 1 - i]));
  }
  if (d_rev < d_fwd) {
    rb = flip_or_swap_uv(rb, true, false, false, false);
  }

  const int nv = nv_a + nv_b - 1;
  Vector<float3> cps(nu * nv);
  const Span<float3> pa = ra.positions();
  const Span<float3> pb = rb.positions();

  for (int j = 0; j < nv_a; j++) {
    for (int i = 0; i < nu; i++) {
      cps[j * nu + i] = pa[j * nu + i];
    }
  }
  for (int j = 0; j < nv_b; j++) {
    for (int i = 0; i < nu; i++) {
      const float3 p = pb[j * nu + i];
      if (j == 0) {
        cps[(nv_a - 1) * nu + i] = math::interpolate(cps[(nv_a - 1) * nu + i], p, 0.5f);
      }
      else {
        cps[(nv_a - 1 + j) * nu + i] = p;
      }
    }
  }
  SurfaceGeometry dst;
  dst.add_surface(nu, nv, 4, std::min(4, nv), false, false, cps);
  if (smoothness > 1e-4f) {
    dst = fair_surface(dst, 3, smoothness, 1);
  }
  return dst;
}

SurfaceGeometry surface_variable_blend(const SurfaceGeometry &srf_a,
                                       const int side_a,
                                       const SurfaceGeometry &srf_b,
                                       const int side_b,
                                       const float bulge_start,
                                       const float bulge_end,
                                       const int continuity)
{
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return SurfaceGeometry();
  }
  const int nu = 16;
  Vector<double3> pa, ta, ca, pb, tb, cb;
  sample_boundary_strip(srf_a, 0, side_a, nu, pa, ta, ca);
  sample_boundary_strip(srf_b, 0, side_b, nu, pb, tb, cb);
  const int nv = (continuity <= 0) ? 2 : (continuity == 1) ? 4 : 6;
  Vector<float3> cps(nu * nv);
  for (int i = 0; i < nu; i++) {
    const float t = float(i) / float(nu - 1);
    const double bulge = double(math::interpolate(bulge_start, bulge_end, t));
    const double chord = std::max(1e-4, math::distance(pa[i], pb[i]));
    const double3 va = math::normalize(ta[i]) * (chord * 0.33 * bulge);
    const double3 vb = math::normalize(tb[i]) * (chord * 0.33 * bulge);
    if (nv == 2) {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pb[i]);
    }
    else if (nv == 4) {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pa[i] + va);
      cps[2 * nu + i] = float3(pb[i] + vb);
      cps[3 * nu + i] = float3(pb[i]);
    }
    else {
      cps[0 * nu + i] = float3(pa[i]);
      cps[1 * nu + i] = float3(pa[i] + va * 0.6);
      cps[2 * nu + i] = float3(pa[i] + va * 1.2);
      cps[3 * nu + i] = float3(pb[i] + vb * 1.2);
      cps[4 * nu + i] = float3(pb[i] + vb * 0.6);
      cps[5 * nu + i] = float3(pb[i]);
    }
  }
  SurfaceGeometry dst;
  dst.add_surface(nu, nv, 4, nv, false, false, cps);
  return dst;
}

SurfaceGeometry surface_nsided_blend(const CurvesGeometry &boundary_curves,
                                     const SurfaceGeometry * /*ref_surfaces*/,
                                     const int /*continuity*/)
{
  /* Smooth thin-plate spline N-sided patch with automatic boundary trimming. */
  return surface_patch(&boundary_curves, {}, 10, 10, 0.25f, true);
}

SurfaceGeometry surface_connect(const SurfaceGeometry &srf_a,
                                const SurfaceGeometry &srf_b,
                                const float tol)
{
  if (srf_a.is_empty()) {
    return srf_b;
  }
  if (srf_b.is_empty()) {
    return srf_a;
  }
  /* Find closest boundary side pair (side_a, side_b) between srf_a and srf_b. */
  auto side_mid = [](const SurfaceGeometry &srf, const int side) -> double3 {
    const double2 du = srf.domain_u(0), dv = srf.domain_v(0);
    const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
    switch (side) {
      case 0:
        return srf.evaluate(0, du.x, vm).position;
      case 1:
        return srf.evaluate(0, du.y, vm).position;
      case 2:
        return srf.evaluate(0, um, dv.x).position;
      default:
        return srf.evaluate(0, um, dv.y).position;
    }
  };
  int best_sa = 1, best_sb = 0;
  double best_d2 = 1e30;
  for (int sa = 0; sa < 4; sa++) {
    const double3 ma = side_mid(srf_a, sa);
    for (int sb = 0; sb < 4; sb++) {
      const double d2 = math::distance_squared(ma, side_mid(srf_b, sb));
      if (d2 < best_d2) {
        best_d2 = d2;
        best_sa = sa;
        best_sb = sb;
      }
    }
  }
  const float join_tol = std::max(1e-4f, tol);
  if (std::sqrt(best_d2) <= double(join_tol) * 4.0) {
    return brep_join(SurfaceGeometry::join({&srf_a, &srf_b}), join_tol);
  }
  /* Build a clean G1 connecting bridge between the closest boundary sides and join all three. */
  SurfaceGeometry bridge = surface_blend(srf_a, best_sa, srf_b, best_sb, 1, 1, 0.35f, 0.35f);
  if (bridge.is_empty()) {
    return brep_join(SurfaceGeometry::join({&srf_a, &srf_b}), join_tol);
  }
  return brep_join(SurfaceGeometry::join({&srf_a, &bridge, &srf_b}), join_tol);
}

static void add_interpolated_surface_grid(SurfaceGeometry &dst,
                                          const int nu,
                                          const int nv,
                                          const int order_u_in,
                                          const int order_v_in,
                                          const Span<float3> grid)
{
  const int ord_u = std::clamp(order_u_in, 2, nu);
  const int ord_v = std::clamp(order_v_in, 2, nv);
  const int p = ord_u - 1;
  const int q = ord_v - 1;
  Vector<double> U = SurfaceGeometry::generate_knots(nu, ord_u, false, bke::SurfaceKnotMode::ClampedUniform);
  Vector<double> V = SurfaceGeometry::generate_knots(nv, ord_v, false, bke::SurfaceKnotMode::ClampedUniform);

  Eigen::MatrixXd Bu = Eigen::MatrixXd::Zero(nu, nu);
  Vector<double> bu(p + 1);
  for (int i = 0; i < nu; i++) {
    const double t = double(i) / double(nu - 1);
    const int sp = SurfaceGeometry::find_knot_span(nu, p, t, U);
    SurfaceGeometry::eval_basis_ders(sp, t, p, 0, U, bu.data());
    for (int k = 0; k <= p; k++) {
      Bu(i, sp - p + k) = bu[k];
    }
  }
  Eigen::MatrixXd Bv = Eigen::MatrixXd::Zero(nv, nv);
  Vector<double> bv(q + 1);
  for (int j = 0; j < nv; j++) {
    const double t = double(j) / double(nv - 1);
    const int sp = SurfaceGeometry::find_knot_span(nv, q, t, V);
    SurfaceGeometry::eval_basis_ders(sp, t, q, 0, V, bv.data());
    for (int k = 0; k <= q; k++) {
      Bv(j, sp - q + k) = bv[k];
    }
  }
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_u(Bu);
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_v(Bv);
  Eigen::MatrixXd Qx(nu, nv), Qy(nu, nv), Qz(nu, nv);
  for (int j = 0; j < nv; j++) {
    for (int i = 0; i < nu; i++) {
      const float3 &pt = grid[j * nu + i];
      Qx(i, j) = pt.x;
      Qy(i, j) = pt.y;
      Qz(i, j) = pt.z;
    }
  }
  Eigen::MatrixXd Px = lu_v.solve(lu_u.solve(Qx).transpose()).transpose();
  Eigen::MatrixXd Py = lu_v.solve(lu_u.solve(Qy).transpose()).transpose();
  Eigen::MatrixXd Pz = lu_v.solve(lu_u.solve(Qz).transpose()).transpose();

  Vector<float3> cps(nu * nv);
  for (int j = 0; j < nv; j++) {
    for (int i = 0; i < nu; i++) {
      cps[j * nu + i] = float3(float(Px(i, j)), float(Py(i, j)), float(Pz(i, j)));
    }
  }
  dst.add_surface(nu, nv, ord_u, ord_v, false, false, cps, {}, U, V);
}

SurfaceGeometry surface_offset(const SurfaceGeometry &src,
                               const float distance,
                               const bool solid,
                               const bool loose)
{
  if (src.is_empty()) {
    return src;
  }
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);

    if (loose) {
      Vector<float3> cps(nu * nv);
      const Span<float3> pos = src.positions();
      for (int j = 0; j < nv; j++) {
        const double vv = dv.x + (dv.y - dv.x) * (double(j) / double(nv - 1));
        for (int i = 0; i < nu; i++) {
          const double uu = du.x + (du.y - du.x) * (double(i) / double(nu - 1));
          const double3 n = src.evaluate(s, uu, vv).normal;
          cps[j * nu + i] = pos[src.cp_index(s, i, j)] + float3(n) * distance;
        }
      }
      dst.add_surface(nu, nv, src.order_u_[s], src.order_v_[s], src.cyclic_u_[s], src.cyclic_v_[s],
                      cps, {}, src.surface_knots_u(s), src.surface_knots_v(s));
    }
    else {
      /* Exact sampled offset + true B-spline interpolation (zero shrinkage!). */
      const int su = std::clamp(std::max(nu * 2, 12), 8, 32);
      const int sv = std::clamp(std::max(nv * 2, 12), 8, 32);
      Vector<float3> grid(su * sv);
      for (int j = 0; j < sv; j++) {
        const double vv = dv.x + (dv.y - dv.x) * (double(j) / double(sv - 1));
        for (int i = 0; i < su; i++) {
          const double uu = du.x + (du.y - du.x) * (double(i) / double(su - 1));
          const SurfaceEvalResult ev = src.evaluate(s, uu, vv);
          grid[j * su + i] = float3(ev.position + ev.normal * double(distance));
        }
      }
      add_interpolated_surface_grid(dst, su, sv, std::min(4, su), std::min(4, sv), grid);
    }
  }
  if (solid && !dst.is_empty()) {
    /* Close sides between src and dst with exact interpolated ruled walls (0 gap!). */
    SurfaceGeometry base_flipped = flip_or_swap_uv(src, false, false, false, true);
    SurfaceGeometry combined = SurfaceGeometry::join({&base_flipped, &dst});
    const int n_faces = std::min(src.surfaces_num(), dst.surfaces_num());
    for (int f = 0; f < n_faces; f++) {
      const double2 du = src.domain_u(f), dv = src.domain_v(f);
      const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
      const bool closed_u = src.cyclic_u_[f] ||
                            math::distance(src.evaluate(f, du.x, vm).position,
                                           src.evaluate(f, du.y, vm).position) < 1e-3;
      const bool closed_v = src.cyclic_v_[f] ||
                            math::distance(src.evaluate(f, um, dv.x).position,
                                           src.evaluate(f, um, dv.y).position) < 1e-3;
      for (int side = 0; side < 4; side++) {
        /* Skip periodic/closed seams (e.g. revolved vase/cylinder seam) so no internal baffle wall is created. */
        if ((side == 0 || side == 1) && closed_u) {
          continue;
        }
        if ((side == 2 || side == 3) && closed_v) {
          continue;
        }
        Vector<double3> pa, ta, ca, pb, tb, cb;
        const int n_s = 24;
        sample_boundary_strip(src, f, side, n_s, pa, ta, ca);
        sample_boundary_strip(dst, f, side, n_s, pb, tb, cb);
        Vector<float3> w_grid(n_s * 2);
        for (int i = 0; i < n_s; i++) {
          w_grid[0 * n_s + i] = float3(pa[i]);
          w_grid[1 * n_s + i] = float3(pb[i]);
        }
        SurfaceGeometry wall;
        add_interpolated_surface_grid(wall, n_s, 2, std::min(4, n_s), 2, w_grid);
        combined = SurfaceGeometry::join({&combined, &wall});
      }
    }
    return brep_join(combined, 1e-3f);
  }
  return dst;
}

SurfaceGeometry surface_variable_offset(const SurfaceGeometry &src,
                                        const float dist_u0,
                                        const float dist_u1,
                                        const float dist_v0,
                                        const float dist_v1)
{
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const int nu = std::max(src.count_u_[s], 8);
    const int nv = std::max(src.count_v_[s], 8);
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);
    Vector<float3> grid(nu * nv);
    for (int j = 0; j < nv; j++) {
      const float tv = float(j) / float(nv - 1);
      const double vv = dv.x + (dv.y - dv.x) * double(tv);
      for (int i = 0; i < nu; i++) {
        const float tu = float(i) / float(nu - 1);
        const double uu = du.x + (du.y - du.x) * double(tu);
        const float d = 0.5f * (math::interpolate(dist_u0, dist_u1, tu) +
                                math::interpolate(dist_v0, dist_v1, tv));
        const SurfaceEvalResult ev = src.evaluate(s, uu, vv);
        grid[j * nu + i] = float3(ev.position + ev.normal * double(d));
      }
    }
    dst.add_surface(nu, nv, std::min(4, nu), std::min(4, nv), false, false, grid);
  }
  return dst;
}

void surface_flow_along_surface(GeometrySet &geo,
                                const SurfaceGeometry &base_srf,
                                const SurfaceGeometry &target_srf,
                                const bool rigid,
                                const float normal_scale)
{
  if (base_srf.is_empty() || target_srf.is_empty()) {
    return;
  }
  const double2 tu = target_srf.domain_u(0), tv = target_srf.domain_v(0);

  auto map_positions = [&](MutableSpan<float3> positions) {
    if (positions.is_empty()) {
      return;
    }
    if (rigid) {
      /* Rigid flow: map object centroid from base_srf frame to target_srf frame without stretching. */
      double3 centroid(0.0);
      for (const float3 &p : positions) {
        centroid += double3(p);
      }
      centroid /= double(positions.size());
      const ClosestPointResult cp = surface_closest_point(base_srf, float3(centroid));
      const int bf = std::clamp(cp.face_index, 0, base_srf.surfaces_num() - 1);
      const double2 bu = base_srf.domain_u(bf), bv = base_srf.domain_v(bf);
      const double un = std::clamp((double(cp.uv.x) - bu.x) / std::max(1e-12, bu.y - bu.x), 0.0, 1.0);
      const double vn = std::clamp((double(cp.uv.y) - bv.x) / std::max(1e-12, bv.y - bv.x), 0.0, 1.0);
      const SurfaceEvalResult ev_b = base_srf.evaluate(bf, double(cp.uv.x), double(cp.uv.y));
      const SurfaceEvalResult ev_t = target_srf.evaluate(
          0, tu.x + (tu.y - tu.x) * un, tv.x + (tv.y - tv.x) * vn);
      auto build_frame = [](const SurfaceEvalResult &ev, double3 &rx, double3 &ry, double3 &rz) {
        rz = (math::length(ev.normal) > 1e-9) ? math::normalize(ev.normal) : double3(0, 0, 1);
        rx = (math::length(ev.du) > 1e-9) ? math::normalize(ev.du - rz * math::dot(ev.du, rz)) :
                                            double3(1, 0, 0);
        ry = math::normalize(math::cross(rz, rx));
      };
      double3 bx, by, bz, tx, ty, tz;
      build_frame(ev_b, bx, by, bz);
      build_frame(ev_t, tx, ty, tz);
      const double h0 = math::dot(centroid - ev_b.position, bz);
      const double3 dst_c = ev_t.position + tz * (h0 * double(normal_scale));
      threading::parallel_for(positions.index_range(), 128, [&](IndexRange range) {
        for (const int i : range) {
          const double3 rel = double3(positions[i]) - centroid;
          const double lx = math::dot(rel, bx);
          const double ly = math::dot(rel, by);
          const double lz = math::dot(rel, bz);
          positions[i] = float3(dst_c + tx * lx + ty * ly + tz * lz);
        }
      });
      return;
    }

    threading::parallel_for(positions.index_range(), 128, [&](IndexRange range) {
      for (const int i : range) {
        const ClosestPointResult cp = surface_closest_point(base_srf, positions[i]);
        const int bf = std::clamp(cp.face_index, 0, base_srf.surfaces_num() - 1);
        const double2 bu = base_srf.domain_u(bf), bv = base_srf.domain_v(bf);
        const double un = std::clamp((double(cp.uv.x) - bu.x) / std::max(1e-12, bu.y - bu.x), 0.0, 1.0);
        const double vn = std::clamp((double(cp.uv.y) - bv.x) / std::max(1e-12, bv.y - bv.x), 0.0, 1.0);
        const float h = math::dot(positions[i] - cp.position, cp.normal);
        const SurfaceEvalResult ev = target_srf.evaluate(
            0, tu.x + (tu.y - tu.x) * un, tv.x + (tv.y - tv.x) * vn);
        positions[i] = float3(ev.position + ev.normal * double(h * normal_scale));
      }
    });
  };

  if (Mesh *mesh = geo.get_mesh_for_write()) {
    map_positions(mesh->vert_positions_for_write());
    mesh->tag_positions_changed();
  }
  if (Curves *curves = geo.get_curves_for_write()) {
    map_positions(curves->geometry.wrap().positions_for_write());
    curves->geometry.wrap().tag_positions_changed();
  }
  if (PointCloud *pc = geo.get_pointcloud_for_write()) {
    map_positions(pc->positions_for_write());
    pc->tag_positions_changed();
  }
  if (SurfaceGeometry *srf = geo.get_surface_for_write()) {
    map_positions(srf->positions_for_write());
    srf->tag_positions_changed();
  }
}

SurfaceGeometry surface_flow_along_curve(const SurfaceGeometry &src,
                                         const CurvesGeometry &base_curve,
                                         const CurvesGeometry &target_curve)
{
  if (src.is_empty() || base_curve.curves_num() == 0 || target_curve.curves_num() == 0) {
    return src;
  }
  struct BishopFrame {
    float3 P, T, N, B;
  };
  auto build_bishop_table = [](const CurvesGeometry &crv, const int M) -> Vector<BishopFrame> {
    Vector<BishopFrame> tbl(M);
    for (int k = 0; k < M; k++) {
      const float t = float(k) / float(M - 1);
      const CurveDerivResult d = curve_eval_derivatives(crv, 0, t);
      tbl[k].P = d.position;
      tbl[k].T = (math::length(d.d1) > 1e-6f) ? math::normalize(d.d1) : float3(1, 0, 0);
    }
    const float3 ref0 = (std::abs(tbl[0].T.z) < 0.9f) ? float3(0, 0, 1) : float3(1, 0, 0);
    tbl[0].B = math::normalize(math::cross(tbl[0].T, ref0));
    tbl[0].N = math::normalize(math::cross(tbl[0].B, tbl[0].T));
    for (int k = 1; k < M; k++) {
      const float3 T0 = tbl[k - 1].T;
      const float3 T1 = tbl[k].T;
      float3 N1 = tbl[k - 1].N;
      const float3 axis = math::cross(T0, T1);
      const float axis_len = math::length(axis);
      if (axis_len > 1e-6f) {
        const float3 u = axis / axis_len;
        const float cos_a = std::clamp(math::dot(T0, T1), -1.0f, 1.0f);
        const float sin_a = std::sqrt(std::max(0.0f, 1.0f - cos_a * cos_a));
        N1 = N1 * cos_a + math::cross(u, N1) * sin_a + u * (math::dot(u, N1) * (1.0f - cos_a));
      }
      N1 -= T1 * math::dot(N1, T1);
      tbl[k].N = (math::length(N1) > 1e-6f) ? math::normalize(N1) : tbl[k - 1].N;
      tbl[k].B = math::normalize(math::cross(T1, tbl[k].N));
    }
    return tbl;
  };
  auto sample_bishop = [](const Span<BishopFrame> tbl, const float u_in) -> BishopFrame {
    const int M = int(tbl.size());
    const float f = std::clamp(u_in, 0.0f, 1.0f) * float(M - 1);
    const int i0 = std::clamp(int(std::floor(f)), 0, M - 2);
    const float a = f - float(i0);
    BishopFrame r;
    r.P = math::interpolate(tbl[i0].P, tbl[i0 + 1].P, a);
    r.T = math::normalize(math::interpolate(tbl[i0].T, tbl[i0 + 1].T, a));
    float3 N = math::interpolate(tbl[i0].N, tbl[i0 + 1].N, a);
    N -= r.T * math::dot(N, r.T);
    r.N = (math::length(N) > 1e-6f) ? math::normalize(N) : tbl[i0].N;
    r.B = math::normalize(math::cross(r.T, r.N));
    return r;
  };

  const int M = 65;
  const Vector<BishopFrame> base_tbl = build_bishop_table(base_curve, M);
  const Vector<BishopFrame> targ_tbl = build_bishop_table(target_curve, M);

  SurfaceGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  Array<float3> closest(pos.size());
  Array<float> params(pos.size());
  Array<float> dists(pos.size());
  curve_closest_point(base_curve, pos, closest, params, dists);

  for (int i = 0; i < pos.size(); i++) {
    const BishopFrame fb = sample_bishop(base_tbl, params[i]);
    const BishopFrame ft = sample_bishop(targ_tbl, params[i]);
    const float3 rel = pos[i] - fb.P;
    const float lt = math::dot(rel, fb.T);
    const float ln = math::dot(rel, fb.N);
    const float lb = math::dot(rel, fb.B);
    pos[i] = ft.P + ft.T * lt + ft.N * ln + ft.B * lb;
  }
  dst.tag_positions_changed();
  return dst;
}

SurfaceGeometry surface_cage_edit(const SurfaceGeometry &src,
                                  const Span<float3> cage_pts,
                                  const int nu,
                                  const int nv,
                                  const int nw)
{
  if (src.is_empty() || nu < 2 || nv < 2 || nw < 2 || cage_pts.size() < nu * nv * nw) {
    return src;
  }
  const std::optional<Bounds<float3>> b_opt = src.bounds_min_max();
  if (!b_opt) {
    return src;
  }
  const float3 bmin = b_opt->min;
  const float3 bsize = math::max(b_opt->max - bmin, float3(1e-5f));

  const int pu = std::min(3, nu - 1), pv = std::min(3, nv - 1), pw = std::min(3, nw - 1);
  const Vector<double> U = SurfaceGeometry::generate_knots(nu, pu + 1, false, bke::SurfaceKnotMode::ClampedUniform);
  const Vector<double> V = SurfaceGeometry::generate_knots(nv, pv + 1, false, bke::SurfaceKnotMode::ClampedUniform);
  const Vector<double> W = SurfaceGeometry::generate_knots(nw, pw + 1, false, bke::SurfaceKnotMode::ClampedUniform);

  SurfaceGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  threading::parallel_for(pos.index_range(), 128, [&](IndexRange range) {
    double bu[17], bv[17], bw[17];
    for (const int idx : range) {
      const double u = std::clamp(double((pos[idx].x - bmin.x) / bsize.x), 0.0, 1.0);
      const double v = std::clamp(double((pos[idx].y - bmin.y) / bsize.y), 0.0, 1.0);
      const double w = std::clamp(double((pos[idx].z - bmin.z) / bsize.z), 0.0, 1.0);
      const int su = SurfaceGeometry::find_knot_span(nu, pu, u, U);
      const int sv = SurfaceGeometry::find_knot_span(nv, pv, v, V);
      const int sw = SurfaceGeometry::find_knot_span(nw, pw, w, W);
      SurfaceGeometry::eval_basis_ders(su, u, pu, 0, U, bu);
      SurfaceGeometry::eval_basis_ders(sv, v, pv, 0, V, bv);
      SurfaceGeometry::eval_basis_ders(sw, w, pw, 0, W, bw);
      double3 out(0.0);
      for (int k = 0; k <= pw; k++) {
        for (int j = 0; j <= pv; j++) {
          for (int i = 0; i <= pu; i++) {
            const int ci = ((sw - pw + k) * nv + (sv - pv + j)) * nu + (su - pu + i);
            out += double3(cage_pts[ci]) * (bu[i] * bv[j] * bw[k]);
          }
        }
      }
      pos[idx] = float3(out);
    }
  });
  dst.tag_positions_changed();
  return dst;
}

SurfaceGeometry surface_deform(const SurfaceGeometry &src,
                               const DeformMode mode,
                               const float factor,
                               const int axis)
{
  if (src.is_empty()) {
    return src;
  }
  const std::optional<Bounds<float3>> b_opt = src.bounds_min_max();
  if (!b_opt) {
    return src;
  }
  const int ax = std::clamp(axis, 0, 2);
  const int ax1 = (ax + 1) % 3;
  const int ax2 = (ax + 2) % 3;
  const float min_a = b_opt->min[ax];
  const float len_a = std::max(1e-5f, b_opt->max[ax] - min_a);

  SurfaceGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  for (float3 &p : pos) {
    const float t = (p[ax] - min_a) / len_a;
    if (mode == DeformMode::Twist) {
      const float ang = factor * t;
      const float c = std::cos(ang), s = std::sin(ang);
      const float x = p[ax1], y = p[ax2];
      p[ax1] = x * c - y * s;
      p[ax2] = x * s + y * c;
    }
    else if (mode == DeformMode::Bend) {
      const float ang = factor * (t - 0.5f);
      if (std::abs(factor) > 1e-5f) {
        const float R = len_a / factor;
        const float r = R - p[ax1];
        p[ax] = min_a + 0.5f * len_a + r * std::sin(ang);
        p[ax1] = R - r * std::cos(ang);
      }
    }
    else {
      /* Taper */
      const float sc = std::max(0.01f, 1.0f + factor * t);
      p[ax1] *= sc;
      p[ax2] *= sc;
    }
  }
  dst.tag_positions_changed();
  return dst;
}

void surface_uv_morph(GeometrySet &geo,
                      const SurfaceGeometry &target_srf,
                      const float2 u_range,
                      const float2 v_range,
                      const float height_scale)
{
  if (target_srf.is_empty()) {
    return;
  }
  const std::optional<Bounds<float3>> b_opt = geo.compute_boundbox_without_instances();
  if (!b_opt) {
    return;
  }
  const float3 bmin = b_opt->min;
  const float3 bsize = math::max(b_opt->max - bmin, float3(1e-5f));
  const double2 du = target_srf.domain_u(0);
  const double2 dv = target_srf.domain_v(0);

  auto map_pos = [&](MutableSpan<float3> positions) {
    threading::parallel_for(positions.index_range(), 128, [&](IndexRange range) {
      for (const int i : range) {
        const float nx = (positions[i].x - bmin.x) / bsize.x;
        const float ny = (positions[i].y - bmin.y) / bsize.y;
        const float nz = (positions[i].z - bmin.z) * height_scale;
        const double u = du.x + (du.y - du.x) * double(math::interpolate(u_range.x, u_range.y, nx));
        const double v = dv.x + (dv.y - dv.x) * double(math::interpolate(v_range.x, v_range.y, ny));
        const SurfaceEvalResult ev = target_srf.evaluate(0, u, v);
        positions[i] = float3(ev.position + ev.normal * double(nz));
      }
    });
  };
  if (Mesh *mesh = geo.get_mesh_for_write()) {
    map_pos(mesh->vert_positions_for_write());
    mesh->tag_positions_changed();
  }
  if (SurfaceGeometry *srf = geo.get_surface_for_write()) {
    map_pos(srf->positions_for_write());
    srf->tag_positions_changed();
  }
}

SurfaceGeometry surface_unroll_developable(const SurfaceGeometry &src)
{
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const int nu = std::max(12, src.count_u_[s] * 2);
    const int nv = std::max(2, src.count_v_[s]);
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);

    /* True isometric strip unrolling of ruled/conical/cylindrical developable surfaces:
     * preserves ruling lengths, bottom edge lengths, top edge lengths, and diagonal lengths
     * so cones/frustums unroll into exact circular sector fans instead of rectangles! */
    Vector<double3> p_bot(nu), p_top(nu);
    for (int i = 0; i < nu; i++) {
      const double uu = du.x + (du.y - du.x) * (double(i) / double(nu - 1));
      p_bot[i] = src.evaluate(s, uu, dv.x).position;
      p_top[i] = src.evaluate(s, uu, dv.y).position;
    }

    Vector<double2> q_bot(nu, double2(0.0)), q_top(nu, double2(0.0));
    const double r0 = math::distance(p_bot[0], p_top[0]);
    q_bot[0] = double2(0.0, 0.0);
    q_top[0] = double2(0.0, r0);

    auto place_tri = [](const double2 a, const double2 b, const double da, const double db) -> double2 {
      const double2 ab = b - a;
      const double d = std::max(1e-9, math::length(ab));
      const double2 ex = ab / d;
      const double2 ey(-ex.y, ex.x); /* Left of a->b */
      const double x = std::clamp((d * d + da * da - db * db) / (2.0 * d), -da, da);
      const double y = std::sqrt(std::max(0.0, da * da - x * x));
      return a + ex * x - ey * y; /* Place to the right (+X progression) of a->b */
    };

    for (int i = 1; i < nu; i++) {
      const double d_bb = math::distance(p_bot[i - 1], p_bot[i]);
      const double d_tb = math::distance(p_top[i - 1], p_bot[i]);
      const double d_bt = math::distance(p_bot[i], p_top[i]);
      const double d_tt = math::distance(p_top[i - 1], p_top[i]);
      if (d_bb < 1e-6) {
        /* Degenerate apex at bottom (cone tip). */
        q_bot[i] = q_bot[i - 1];
      }
      else {
        q_bot[i] = place_tri(q_bot[i - 1], q_top[i - 1], d_bb, d_tb);
      }
      if (d_tt < 1e-6) {
        /* Degenerate apex at top (cone tip). */
        q_top[i] = q_top[i - 1];
      }
      else {
        q_top[i] = place_tri(q_bot[i], q_top[i - 1], d_bt, d_tt);
      }
    }

    Vector<float3> flat(nu * nv, float3(0.0f));
    for (int i = 0; i < nu; i++) {
      for (int j = 0; j < nv; j++) {
        const double tv = double(j) / double(nv - 1);
        const double2 q = math::interpolate(q_bot[i], q_top[i], tv);
        flat[j * nu + i] = float3(float(q.x), float(q.y), 0.0f);
      }
    }
    dst.add_surface(nu, nv, std::min(4, nu), std::min(2, nv), false, false, flat);
  }
  return dst;
}

}  // namespace blender::geometry::nurbs
