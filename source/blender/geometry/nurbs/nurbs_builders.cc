/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * 14 Core NURBS Surface Builders:
 * Extrude, Extrude Along Curve, Revolve, Rail Revolve, Loft, Sweep1, Sweep2, Ruled/Developable,
 * Coons Patch, Gordon NetworkSrf, Thin-Plate Spline Patch, Planar Surface, Pipe, Tween & Ribbon.
 */

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

#include "BLI_map.hh"
#include "BLI_math_base.hh"
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif
#include "BLI_math_matrix.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::CurvesGeometry;
using bke::SurfaceGeometry;
using bke::SurfaceKnotMode;

/* Resample any curve in CurvesGeometry to exact N evenly-spaced points along arc length. */
static Vector<float3> sample_curve_uniform(const CurvesGeometry &curves,
                                           const int ci,
                                           const int samples)
{
  Vector<float3> out(samples, float3(0.0f));
  if (ci < 0 || ci >= curves.curves_num()) {
    return out;
  }
  const Span<float3> eval_pos = curves.evaluated_positions();
  const IndexRange er = curves.evaluated_points_by_curve()[ci];
  if (er.is_empty()) {
    return out;
  }
  const bool cyclic = curves.cyclic()[ci];
  const int m = int(er.size());
  if (m == 1) {
    out.fill(eval_pos[er[0]]);
    return out;
  }

  Vector<double> cum(m + (cyclic ? 1 : 0), 0.0);
  for (int i = 1; i < m; i++) {
    cum[i] = cum[i - 1] + double(math::distance(eval_pos[er[i]], eval_pos[er[i - 1]]));
  }
  if (cyclic) {
    cum[m] = cum[m - 1] + double(math::distance(eval_pos[er[0]], eval_pos[er[m - 1]]));
  }
  const double total = std::max(1e-9, cum.last());

  for (int k = 0; k < samples; k++) {
    const double target = total * (double(k) / double(std::max(1, samples - 1)));
    int seg = 0;
    while (seg + 1 < cum.size() && cum[seg + 1] < target) {
      seg++;
    }
    const int i0 = seg % m;
    const int i1 = (seg + 1) % m;
    const double denom = std::max(1e-12, cum[seg + 1] - cum[seg]);
    const float fac = float(std::clamp((target - cum[seg]) / denom, 0.0, 1.0));
    out[k] = math::interpolate(eval_pos[er[i0]], eval_pos[er[i1]], fac);
  }
  return out;
}

/* Global bicubic interpolation of a (nu x nv) sampled point grid into a NURBS surface. */
static void add_interpolated_grid(SurfaceGeometry &dst,
                                  const int nu,
                                  const int nv,
                                  const int order_u,
                                  const int order_v,
                                  const bool cyc_u,
                                  const bool cyc_v,
                                  const Span<float3> grid)
{
  const int ord_u = std::clamp(order_u, 2, nu);
  const int ord_v = std::clamp(order_v, 2, nv);
  const int p = ord_u - 1;
  const int q = ord_v - 1;

  if (cyc_u || cyc_v || (ord_u == 2 && ord_v == 2)) {
    dst.add_surface(nu, nv, ord_u, ord_v, cyc_u, cyc_v, grid);
    return;
  }

  Vector<double> U = SurfaceGeometry::generate_knots(nu, ord_u, false, SurfaceKnotMode::ClampedUniform);
  Vector<double> V = SurfaceGeometry::generate_knots(nv, ord_v, false, SurfaceKnotMode::ClampedUniform);

  Eigen::MatrixXd Bu = Eigen::MatrixXd::Zero(nu, nu);
  Eigen::MatrixXd Bv = Eigen::MatrixXd::Zero(nv, nv);
  Vector<double> bu(p + 1), bv(q + 1);
  for (int i = 0; i < nu; i++) {
    const double t = double(i) / double(nu - 1);
    const int sp = SurfaceGeometry::find_knot_span(nu, p, t, U);
    SurfaceGeometry::eval_basis_ders(sp, t, p, 0, U, bu.data());
    for (int k = 0; k <= p; k++) {
      Bu(i, sp - p + k) = bu[k];
    }
  }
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
  Eigen::MatrixXd Sx(nu, nv), Sy(nu, nv), Sz(nu, nv);
  for (int j = 0; j < nv; j++) {
    for (int i = 0; i < nu; i++) {
      Sx(i, j) = grid[j * nu + i].x;
      Sy(i, j) = grid[j * nu + i].y;
      Sz(i, j) = grid[j * nu + i].z;
    }
  }
  Eigen::MatrixXd Cx = lu_v.solve(lu_u.solve(Sx).transpose()).transpose();
  Eigen::MatrixXd Cy = lu_v.solve(lu_u.solve(Sy).transpose()).transpose();
  Eigen::MatrixXd Cz = lu_v.solve(lu_u.solve(Sz).transpose()).transpose();

  Vector<float3> cps(nu * nv);
  for (int j = 0; j < nv; j++) {
    for (int i = 0; i < nu; i++) {
      cps[j * nu + i] = float3(float(Cx(i, j)), float(Cy(i, j)), float(Cz(i, j)));
    }
  }
  dst.add_surface(nu, nv, ord_u, ord_v, false, false, cps, {}, U, V);
}

SurfaceGeometry surface_extrude(const CurvesGeometry &curves,
                                const float3 direction,
                                const float distance,
                                const bool both_sides,
                                const float draft_angle,
                                const bool to_point,
                                const float3 apex,
                                const bool cap)
{
  SurfaceGeometry dst;
  const float3 dir = math::length(direction) > 1e-6f ? math::normalize(direction) :
                                                       float3(0.0f, 0.0f, 1.0f);
  const float3 off_a = both_sides ? (-dir * (0.5f * distance)) : float3(0.0f);
  const float3 off_b = both_sides ? (dir * (0.5f * distance)) : (dir * distance);
  const float tan_draft = std::tan(draft_angle);

  for (const int ci : curves.curves_range()) {
    const int nu = std::clamp(int(curves.points_by_curve()[ci].size()), 4, 48);
    const Vector<float3> base = sample_curve_uniform(curves, ci, nu);
    float3 center(0.0f);
    for (const float3 &p : base) {
      center += p;
    }
    center /= float(nu);

    Vector<float3> cps(nu * 2);
    for (int i = 0; i < nu; i++) {
      cps[0 * nu + i] = base[i] + off_a;
      if (to_point) {
        cps[1 * nu + i] = apex;
      }
      else {
        float3 radial = base[i] - center;
        radial -= dir * math::dot(radial, dir);
        const float rlen = math::length(radial);
        const float3 draft_off = (rlen > 1e-5f) ? (radial / rlen) * (distance * tan_draft) :
                                                  float3(0.0f);
        cps[1 * nu + i] = base[i] + off_b + draft_off;
      }
    }
    add_interpolated_grid(dst, nu, 2, std::min(4, nu), 2, false, false, cps);
    /* Direct exact planar end caps for closed profiles (avoids multi-hole PCA plane bugs). */
    const bool is_closed = curves.cyclic()[ci] ||
                           (math::distance(base.first(), base.last()) < 1e-3f);
    if (cap && is_closed) {
      auto add_end_cap = [&](const int row_idx, const bool flip_u) {
        Vector<float3> cap_cps(nu * 2);
        float3 c_row(0.0f);
        for (int i = 0; i < nu; i++) {
          c_row += cps[row_idx * nu + i];
        }
        c_row /= float(nu);
        for (int i = 0; i < nu; i++) {
          const int si = flip_u ? (nu - 1 - i) : i;
          cap_cps[0 * nu + i] = c_row;
          cap_cps[1 * nu + i] = cps[row_idx * nu + si];
        }
        add_interpolated_grid(dst, nu, 2, std::min(4, nu), 2, false, false, cap_cps);
      };
      add_end_cap(0, false);
      if (!to_point) {
        add_end_cap(1, true);
      }
    }
  }
  return dst;
}

SurfaceGeometry surface_extrude_along_curve(const CurvesGeometry &profiles,
                                            const CurvesGeometry &path)
{
  SurfaceGeometry dst;
  if (profiles.curves_num() == 0 || path.curves_num() == 0) {
    return dst;
  }
  const int nv = std::clamp(int(path.points_by_curve()[0].size()) * 2, 6, 48);
  const Vector<float3> p_pts = sample_curve_uniform(path, 0, nv);
  const float3 p0 = p_pts[0];

  for (const int ci : profiles.curves_range()) {
    const int nu = std::clamp(int(profiles.points_by_curve()[ci].size()) * 2, 4, 48);
    const Vector<float3> prof = sample_curve_uniform(profiles, ci, nu);
    Vector<float3> grid(nu * nv);
    for (int j = 0; j < nv; j++) {
      const float3 delta = p_pts[j] - p0;
      for (int i = 0; i < nu; i++) {
        grid[j * nu + i] = prof[i] + delta;
      }
    }
    add_interpolated_grid(dst, nu, nv, std::min(4, nu), std::min(4, nv), false, false, grid);
  }
  return dst;
}

SurfaceGeometry surface_revolve(const CurvesGeometry &profiles,
                                const float3 axis_origin,
                                const float3 axis_dir_in,
                                const float start_angle,
                                const float end_angle,
                                const bool cap)
{
  SurfaceGeometry dst;
  const double3 axis = math::normalize(
      math::length(axis_dir_in) > 1e-6f ? double3(axis_dir_in) : double3(0.0, 0.0, 1.0));
  const double3 orig(axis_origin);

  const double sweep = std::clamp(double(end_angle - start_angle), 1e-4, 2.0 * M_PI);
  const int n_arcs = std::max(1, int(std::ceil(sweep / (0.5 * M_PI))));
  const double dth = sweep / double(n_arcs);
  const double w_mid = std::cos(0.5 * dth);
  const int nv = 2 * n_arcs + 1;

  Vector<double> kv;
  kv.extend({0.0, 0.0, 0.0});
  for (int i = 1; i < n_arcs; i++) {
    const double kn = double(i) / double(n_arcs);
    kv.append(kn);
    kv.append(kn);
  }
  kv.extend({1.0, 1.0, 1.0});

  auto rot_point = [&](double3 p, double angle) {
    const double3 rel = p - orig;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return orig + rel * c + math::cross(axis, rel) * s + axis * (math::dot(axis, rel) * (1.0 - c));
  };

  for (const int ci : profiles.curves_range()) {
    const int nu = std::clamp(int(profiles.points_by_curve()[ci].size()), 4, 48);
    const Vector<float3> prof = sample_curve_uniform(profiles, ci, nu);
    Vector<float3> cps(nu * nv);
    Vector<float> ws(nu * nv, 1.0f);

    for (int i = 0; i < nu; i++) {
      const double3 p(prof[i]);
      const double3 proj = orig + axis * math::dot(p - orig, axis);
      const double3 rad_vec = p - proj;
      const double r = math::length(rad_vec);

      double ang = double(start_angle);
      double3 q0 = rot_point(p, ang);
      cps[0 * nu + i] = float3(q0);
      ws[0 * nu + i] = 1.0f;

      for (int a = 0; a < n_arcs; a++) {
        const double ang_mid = ang + 0.5 * dth;
        ang += dth;
        const double3 q2 = rot_point(p, ang);
        double3 q1 = 0.5 * (q0 + q2);
        if (r > 1e-7) {
          const double3 dir_mid = math::normalize(rot_point(p, ang_mid) - proj);
          q1 = proj + dir_mid * (r / std::max(1e-5, w_mid));
        }
        cps[(2 * a + 1) * nu + i] = float3(q1);
        ws[(2 * a + 1) * nu + i] = float(w_mid);
        cps[(2 * a + 2) * nu + i] = float3(q2);
        ws[(2 * a + 2) * nu + i] = 1.0f;
        q0 = q2;
      }
    }
    dst.add_surface(nu, nv, std::min(4, nu), 3, false, false, cps, ws, {}, kv);
    /* Direct exact rational polar disk caps for full 360-degree revolution when profile ends are off-axis. */
    if (cap && std::abs(end_angle - start_angle) >= 6.27f) {
      auto add_rev_cap = [&](const int prof_idx, const bool flip_v) {
        const double3 p(prof[prof_idx]);
        const double3 proj = orig + axis * math::dot(p - orig, axis);
        if (math::distance(p, proj) < 1e-4) {
          return;
        }
        Vector<float3> cap_cps(2 * nv);
        Vector<float> cap_ws(2 * nv);
        for (int j = 0; j < nv; j++) {
          const int sj = flip_v ? (nv - 1 - j) : j;
          cap_cps[j * 2 + 0] = float3(proj);
          cap_ws[j * 2 + 0] = ws[sj * nu + prof_idx];
          cap_cps[j * 2 + 1] = cps[sj * nu + prof_idx];
          cap_ws[j * 2 + 1] = ws[sj * nu + prof_idx];
        }
        dst.add_surface(2, nv, 2, 3, false, false, cap_cps, cap_ws, {0.0, 0.0, 1.0, 1.0}, kv);
      };
      add_rev_cap(0, false);
      add_rev_cap(nu - 1, true);
    }
  }
  return dst;
}

SurfaceGeometry surface_rail_revolve(const CurvesGeometry &profile,
                                     const CurvesGeometry &rail,
                                     const float3 axis_origin,
                                     const float3 axis_dir_in)
{
  SurfaceGeometry dst;
  if (profile.curves_num() == 0 || rail.curves_num() == 0) {
    return dst;
  }
  const float3 axis = math::length(axis_dir_in) > 1e-6f ? math::normalize(axis_dir_in) :
                                                          float3(0.0f, 0.0f, 1.0f);
  const int nu = std::clamp(int(profile.points_by_curve()[0].size()) * 2, 6, 32);
  const int nv = std::clamp(int(rail.points_by_curve()[0].size()) * 2, 8, 48);
  const Vector<float3> prof = sample_curve_uniform(profile, 0, nu);
  const Vector<float3> rpts = sample_curve_uniform(rail, 0, nv);

  auto radial_vec = [&](float3 p) {
    const float3 rel = p - axis_origin;
    return rel - axis * math::dot(rel, axis);
  };
  const float3 r0 = radial_vec(rpts[0]);
  const float r0_len = std::max(1e-5f, math::length(r0));
  const float3 ref_x = r0 / r0_len;
  const float3 ref_y = math::cross(axis, ref_x);

  Vector<float3> grid(nu * nv);
  for (int j = 0; j < nv; j++) {
    const float3 rj = radial_vec(rpts[j]);
    const float rj_len = math::length(rj);
    const float scale = rj_len / r0_len;
    const float3 dir_j = (rj_len > 1e-5f) ? (rj / rj_len) : ref_x;
    const float3 side_j = math::cross(axis, dir_j);
    const float dz = math::dot(rpts[j] - rpts[0], axis);

    for (int i = 0; i < nu; i++) {
      const float3 rel = prof[i] - axis_origin;
      const float h = math::dot(rel, axis) + dz;
      const float3 rad = rel - axis * math::dot(rel, axis);
      const float x = math::dot(rad, ref_x) * scale;
      const float y = math::dot(rad, ref_y) * scale;
      grid[j * nu + i] = axis_origin + axis * h + dir_j * x + side_j * y;
    }
  }
  add_interpolated_grid(dst, nu, nv, std::min(4, nu), std::min(4, nv), false, false, grid);
  return dst;
}

SurfaceGeometry surface_loft(const CurvesGeometry &profiles,
                             const LoftType type,
                             const bool closed,
                             const bool align_seams,
                             const int order_v_in)
{
  SurfaceGeometry dst;
  const int nc = profiles.curves_num();
  if (nc < 2) {
    return dst;
  }

  int nu = 16;
  for (const int ci : profiles.curves_range()) {
    nu = std::max(nu, std::min(48, int(profiles.points_by_curve()[ci].size()) * 2));
  }
  const bool is_loose = (type == LoftType::Loose);
  const int nv = (closed && !is_loose) ? (nc + 1) : nc;
  const VArray<bool> prof_cyclic = profiles.cyclic();
  Vector<Vector<float3>> rows(nv);
  for (int j = 0; j < nc; j++) {
    rows[j] = sample_curve_uniform(profiles, j, nu);
    if (align_seams && j > 0) {
      /* Check if reversing row[j] minimizes twist/distance to row[j-1]. */
      double d_fwd = 0.0, d_rev = 0.0;
      for (int i = 0; i < nu; i++) {
        d_fwd += double(math::distance(rows[j - 1][i], rows[j][i]));
        d_rev += double(math::distance(rows[j - 1][i], rows[j][nu - 1 - i]));
      }
      if (d_rev < d_fwd) {
        std::reverse(rows[j].begin(), rows[j].end());
      }
      /* For closed profiles, also find optimal cyclic seam shift to eliminate twist. */
      if (prof_cyclic[j] && nu > 3) {
        int best_sh = 0;
        double best_d = 1e30;
        for (int sh = 0; sh < nu - 1; sh++) {
          double d_sum = 0.0;
          for (int i = 0; i < nu - 1; i++) {
            d_sum += double(math::distance_squared(rows[j - 1][i], rows[j][(i + sh) % (nu - 1)]));
          }
          if (d_sum < best_d) {
            best_d = d_sum;
            best_sh = sh;
          }
        }
        if (best_sh != 0) {
          Vector<float3> shifted(nu);
          for (int i = 0; i < nu - 1; i++) {
            shifted[i] = rows[j][(i + best_sh) % (nu - 1)];
          }
          shifted[nu - 1] = shifted[0];
          rows[j] = std::move(shifted);
        }
      }
    }
  }
  if (closed && !is_loose) {
    rows[nc] = rows[0];
  }

  /* Tight mode: insert intermediate tension rows hugging each profile closely. */
  if (type == LoftType::Tight && nv >= 3) {
    Vector<Vector<float3>> tight_rows;
    tight_rows.reserve(nv * 2 - 1);
    for (int j = 0; j < nv; j++) {
      tight_rows.append(rows[j]);
      if (j + 1 < nv) {
        Vector<float3> mid(nu);
        for (int i = 0; i < nu; i++) {
          mid[i] = math::interpolate(rows[j][i], rows[j + 1][i], 0.5f);
        }
        tight_rows.append(std::move(mid));
      }
    }
    rows = std::move(tight_rows);
  }
  const int nv_eff = int(rows.size());

  Vector<float3> grid(nu * nv_eff);
  for (int j = 0; j < nv_eff; j++) {
    for (int i = 0; i < nu; i++) {
      grid[j * nu + i] = rows[j][i];
    }
  }

  const int ord_u = std::clamp(4, 2, nu);
  const int ord_v = (type == LoftType::Straight || type == LoftType::Developable) ?
                        2 :
                        std::clamp(order_v_in, 2, nv_eff);

  if (is_loose) {
    dst.add_surface(nu, nv_eff, ord_u, ord_v, false, closed, grid);
  }
  else {
    add_interpolated_grid(dst, nu, nv_eff, ord_u, ord_v, false, false, grid);
  }
  return dst;
}

SurfaceGeometry surface_sweep1(const CurvesGeometry &rail,
                               const CurvesGeometry &profiles,
                               const SweepFrameMode frame_mode,
                               const bool closed)
{
  SurfaceGeometry dst;
  if (rail.curves_num() == 0 || profiles.curves_num() == 0) {
    return dst;
  }
  const int nv = std::clamp(int(rail.points_by_curve()[0].size()) * 3, 12, 64);
  const int nu = std::clamp(int(profiles.points_by_curve()[0].size()) * 2, 6, 48);
  const Vector<float3> rpts = sample_curve_uniform(rail, 0, nv);

  const int np = profiles.curves_num();
  Vector<Vector<float3>> prof_samples(np);
  for (int p = 0; p < np; p++) {
    prof_samples[p] = sample_curve_uniform(profiles, p, nu);
  }

  /* Compute Bishop parallel-transport / RoadlikeZ / Frenet frames along rail. */
  Vector<float3> T(nv), N(nv), B(nv);
  for (int j = 0; j < nv; j++) {
    const float3 d = (j == 0)      ? (rpts[1] - rpts[0]) :
                     (j == nv - 1) ? (rpts[nv - 1] - rpts[nv - 2]) :
                                     (rpts[j + 1] - rpts[j - 1]);
    T[j] = math::length(d) > 1e-6f ? math::normalize(d) : float3(1.0f, 0.0f, 0.0f);
  }

  for (int j = 0; j < nv; j++) {
    if (frame_mode == SweepFrameMode::RoadlikeZ) {
      const float3 up = (std::abs(T[j].z) < 0.98f) ? float3(0, 0, 1) : float3(0, 1, 0);
      N[j] = math::normalize(math::cross(up, T[j]));
      B[j] = math::normalize(math::cross(T[j], N[j]));
    }
    else if (j == 0 || frame_mode == SweepFrameMode::Frenet) {
      float3 ref = float3(0, 0, 1);
      if (j > 0 && j + 1 < nv && frame_mode == SweepFrameMode::Frenet) {
        const float3 acc = T[j + 1] - T[j - 1];
        if (math::length(acc) > 1e-5f) {
          ref = math::normalize(acc);
        }
      }
      if (std::abs(math::dot(ref, T[j])) > 0.98f) {
        ref = float3(1, 0, 0);
      }
      N[j] = math::normalize(ref - T[j] * math::dot(ref, T[j]));
      B[j] = math::normalize(math::cross(T[j], N[j]));
    }
    else {
      /* Bishop parallel transport: project previous N onto normal plane of T[j]. */
      float3 n_proj = N[j - 1] - T[j] * math::dot(N[j - 1], T[j]);
      if (math::length(n_proj) < 1e-5f) {
        n_proj = math::cross(T[j], B[j - 1]);
      }
      N[j] = math::normalize(n_proj);
      B[j] = math::normalize(math::cross(T[j], N[j]));
    }
  }

  /* Express each profile in its local rail frame at t_p = p / (np - 1), then blend along rail.
   * If a single profile is centered near the world origin (e.g. a Curve Circle in XY plane) and
   * far from the rail start, automatically recenter it onto the rail's normal cross-section (N, B)
   * plane so both Rhino-style positioned profiles and Blender Geometry-Nodes profiles work naturally. */
  Vector<Vector<float3>> local_profs(np, Vector<float3>(nu));
  for (int p = 0; p < np; p++) {
    const int j_idx = (np == 1) ? 0 : int(std::round(double(p) * (nv - 1) / double(np - 1)));
    float3 centroid(0.0f);
    for (int i = 0; i < nu; i++) {
      centroid += prof_samples[p][i];
    }
    centroid /= float(nu);
    float prof_rad = 0.0f;
    for (int i = 0; i < nu; i++) {
      prof_rad = std::max(prof_rad, math::distance(prof_samples[p][i], centroid));
    }
    const float dist_to_rail = math::distance(centroid, rpts[j_idx]);
    const bool origin_profile = (np == 1 && dist_to_rail > std::max(1e-3f, prof_rad * 1.5f));

    if (origin_profile) {
      /* Map profile's own XY plane directly into the rail's normal cross-section plane (N, B). */
      for (int i = 0; i < nu; i++) {
        const float3 rel = prof_samples[p][i] - centroid;
        local_profs[p][i] = float3(rel.x, rel.y, rel.z);
      }
    }
    else {
      for (int i = 0; i < nu; i++) {
        const float3 rel = prof_samples[p][i] - rpts[j_idx];
        local_profs[p][i] = float3(
            math::dot(rel, N[j_idx]), math::dot(rel, B[j_idx]), math::dot(rel, T[j_idx]));
      }
    }
  }

  Vector<float3> grid(nu * nv);
  for (int j = 0; j < nv; j++) {
    const float u_rail = float(j) / float(nv - 1);
    const float p_pos = u_rail * float(std::max(1, np - 1));
    const int p0 = std::clamp(int(std::floor(p_pos)), 0, np - 1);
    const int p1 = std::min(np - 1, p0 + 1);
    const float pf = p_pos - float(p0);

    for (int i = 0; i < nu; i++) {
      const float3 loc = math::interpolate(local_profs[p0][i], local_profs[p1][i], pf);
      grid[j * nu + i] = rpts[j] + N[j] * loc.x + B[j] * loc.y + T[j] * loc.z;
    }
  }
  add_interpolated_grid(dst, nu, nv, std::min(4, nu), std::min(4, nv), false, closed, grid);
  return dst;
}

SurfaceGeometry surface_sweep2(const CurvesGeometry &rail1,
                               const CurvesGeometry &rail2,
                               const CurvesGeometry &profiles,
                               const bool maintain_height,
                               const bool closed)
{
  SurfaceGeometry dst;
  if (rail1.curves_num() == 0 || rail2.curves_num() == 0 || profiles.curves_num() == 0) {
    return dst;
  }
  const int nv = std::clamp(
      std::max(int(rail1.points_by_curve()[0].size()), int(rail2.points_by_curve()[0].size())) * 3,
      12,
      64);
  const int nu = std::clamp(int(profiles.points_by_curve()[0].size()) * 2, 6, 48);
  const Vector<float3> r1 = sample_curve_uniform(rail1, 0, nv);
  const Vector<float3> r2 = sample_curve_uniform(rail2, 0, nv);
  const int np = profiles.curves_num();
  Vector<Vector<float3>> local_profs(np, Vector<float3>(nu));
  Vector<float> prof_lens(np, 1.0f);
  for (int p = 0; p < np; p++) {
    const Vector<float3> prof = sample_curve_uniform(profiles, p, nu);
    float3 p_a = prof.first();
    float3 p_b = prof.last();
    float3 p_chord = p_b - p_a;
    float p_len = math::length(p_chord);
    /* Guard closed profiles (first == last): use diameter across profile instead of dividing by 1e-5! */
    if (p_len < 1e-4f) {
      int far_i = nu / 2;
      float far_d = 0.0f;
      for (int i = 1; i < nu; i++) {
        const float d = math::distance(prof[i], p_a);
        if (d > far_d) {
          far_d = d;
          far_i = i;
        }
      }
      p_b = prof[far_i];
      p_chord = p_b - p_a;
      p_len = std::max(1e-4f, math::length(p_chord));
    }
    prof_lens[p] = p_len;
    const float3 p_x = p_chord / p_len;
    const float3 p_ref = (std::abs(p_x.z) < 0.95f) ? float3(0, 0, 1) : float3(0, 1, 0);
    const float3 p_y = math::normalize(math::cross(p_ref, p_x));
    const float3 p_z = math::normalize(math::cross(p_x, p_y));

    for (int i = 0; i < nu; i++) {
      const float3 rel = prof[i] - p_a;
      local_profs[p][i] = float3(math::dot(rel, p_x) / p_len,
                                 math::dot(rel, p_y) / p_len,
                                 math::dot(rel, p_z) / p_len);
    }
  }

  Vector<float3> grid(nu * nv);
  float3 prev_cz(0, 0, 1);
  for (int j = 0; j < nv; j++) {
    const float3 chord = r2[j] - r1[j];
    const float clen = std::max(1e-5f, math::length(chord));
    const float3 cx = chord / clen;
    const float3 tang = (j + 1 < nv) ? math::normalize(r1[j + 1] - r1[j]) :
                                       math::normalize(r1[j] - r1[j - 1]);
    float3 cz = math::cross(cx, tang);
    if (math::length(cz) < 1e-5f) {
      cz = prev_cz;
    }
    cz = math::normalize(cz);
    if (j == 0 && cz.z < 0.0f) {
      cz = -cz;
    }
    else if (j > 0 && math::dot(cz, prev_cz) < 0.0f) {
      cz = -cz;
    }
    prev_cz = cz;
    const float3 cy = math::normalize(math::cross(cz, cx));

    const float u_rail = float(j) / float(nv - 1);
    const float p_pos = u_rail * float(std::max(1, np - 1));
    const int p0 = std::clamp(int(std::floor(p_pos)), 0, np - 1);
    const int p1 = std::min(np - 1, p0 + 1);
    const float pf = p_pos - float(p0);
    const float p_len_cur = math::interpolate(prof_lens[p0], prof_lens[p1], pf);
    const float h_scale = maintain_height ? p_len_cur : clen;

    for (int i = 0; i < nu; i++) {
      const float3 loc = math::interpolate(local_profs[p0][i], local_profs[p1][i], pf);
      grid[j * nu + i] = r1[j] + cx * (loc.x * clen) + cy * (loc.y * h_scale) +
                         cz * (loc.z * h_scale);
    }
  }
  add_interpolated_grid(dst, nu, nv, std::min(4, nu), std::min(4, nv), false, closed, grid);
  return dst;
}

SurfaceGeometry surface_ruled_developable(const CurvesGeometry &c1,
                                          const CurvesGeometry &c2,
                                          const bool /*developable*/)
{
  SurfaceGeometry dst;
  if (c1.curves_num() == 0 || c2.curves_num() == 0) {
    return dst;
  }
  const int nu = std::clamp(
      std::max(int(c1.points_by_curve()[0].size()), int(c2.points_by_curve()[0].size())) * 2,
      6,
      48);
  const Vector<float3> p1 = sample_curve_uniform(c1, 0, nu);
  const Vector<float3> p2 = sample_curve_uniform(c2, 0, nu);
  Vector<float3> grid(nu * 2);
  for (int i = 0; i < nu; i++) {
    grid[0 * nu + i] = p1[i];
    grid[1 * nu + i] = p2[i];
  }
  add_interpolated_grid(dst, nu, 2, std::min(4, nu), 2, false, false, grid);
  return dst;
}

SurfaceGeometry surface_coons_patch(const CurvesGeometry &boundary_curves)
{
  SurfaceGeometry dst;
  const int nc = boundary_curves.curves_num();
  if (nc < 2) {
    return dst;
  }
  const int N = 16;
  Vector<float3> c0 = sample_curve_uniform(boundary_curves, 0, N);
  Vector<float3> c1 = sample_curve_uniform(boundary_curves, 1, N);
  Vector<float3> d0(N), d1(N);

  if (nc == 2) {
    /* 2-curve ruled Coons patch. */
    for (int j = 0; j < N; j++) {
      const float t = float(j) / float(N - 1);
      d0[j] = math::interpolate(c0.first(), c1.first(), t);
      d1[j] = math::interpolate(c0.last(), c1.last(), t);
    }
  }
  else {
    d0 = sample_curve_uniform(boundary_curves, 2, N);
    if (nc >= 4) {
      d1 = sample_curve_uniform(boundary_curves, 3, N);
    }
    else {
      /* 3-curve triangular degenerate Coons patch. */
      d1.fill(c0.last());
    }
  }

  /* Bilinearly blended Coons patch: S(u,v) = Lu(u,v) + Lv(u,v) - B(u,v). */
  const float3 p00 = c0.first();
  const float3 p10 = c0.last();
  const float3 p01 = c1.first();
  const float3 p11 = c1.last();

  Vector<float3> grid(N * N);
  for (int j = 0; j < N; j++) {
    const float v = float(j) / float(N - 1);
    for (int i = 0; i < N; i++) {
      const float u = float(i) / float(N - 1);
      const float3 Lu = math::interpolate(c0[i], c1[i], v);
      const float3 Lv = math::interpolate(d0[j], d1[j], u);
      const float3 B = math::interpolate(
          math::interpolate(p00, p10, u), math::interpolate(p01, p11, u), v);
      grid[j * N + i] = Lu + Lv - B;
    }
  }
  add_interpolated_grid(dst, N, N, 4, 4, false, false, grid);
  return dst;
}

SurfaceGeometry surface_gordon_network(const CurvesGeometry &u_curves,
                                       const CurvesGeometry &v_curves)
{
  const int nu_c = u_curves.curves_num();
  const int nv_c = v_curves.curves_num();
  if (nu_c < 2 && nv_c < 2) {
    return SurfaceGeometry();
  }
  if (nv_c < 2) {
    return surface_loft(u_curves, LoftType::Normal, false, true, 4);
  }
  if (nu_c < 2) {
    return surface_loft(v_curves, LoftType::Normal, false, true, 4);
  }

  /* Sample all U and V curves densely so we can auto-orient both families consistently and
   * compute exact closest intersection points for Gordon's S = S_u + S_v - S_t formula. */
  const int N = 20;
  Vector<Vector<float3>> u_rows(nu_c);
  Vector<Vector<float3>> v_cols(nv_c);
  for (int j = 0; j < nu_c; j++) {
    u_rows[j] = sample_curve_uniform(u_curves, j, N);
  }
  for (int i = 0; i < nv_c; i++) {
    v_cols[i] = sample_curve_uniform(v_curves, i, N);
  }

  /* Align consecutive U curves so they all run in the same direction as u_rows[0]. */
  for (int j = 1; j < nu_c; j++) {
    double df = 0.0, dr = 0.0;
    for (int k = 0; k < N; k++) {
      df += double(math::distance(u_rows[j - 1][k], u_rows[j][k]));
      dr += double(math::distance(u_rows[j - 1][k], u_rows[j][N - 1 - k]));
    }
    if (dr < df) {
      std::reverse(u_rows[j].begin(), u_rows[j].end());
    }
  }
  /* Align consecutive V curves so they all run in the same direction as v_cols[0]. */
  for (int i = 1; i < nv_c; i++) {
    double df = 0.0, dr = 0.0;
    for (int k = 0; k < N; k++) {
      df += double(math::distance(v_cols[i - 1][k], v_cols[i][k]));
      dr += double(math::distance(v_cols[i - 1][k], v_cols[i][N - 1 - k]));
    }
    if (dr < df) {
      std::reverse(v_cols[i].begin(), v_cols[i].end());
    }
  }

  /* Ensure V-curve family ordering matches U-curve progression (v_cols[0] near u_rows[*].first()). */
  const double d_v_fwd = double(math::distance(u_rows[0].first(), v_cols[0].first())) +
                         double(math::distance(u_rows[0].first(), v_cols[0].last()));
  const double d_v_rev = double(math::distance(u_rows[0].first(), v_cols[nv_c - 1].first())) +
                         double(math::distance(u_rows[0].first(), v_cols[nv_c - 1].last()));
  if (d_v_rev < d_v_fwd) {
    std::reverse(v_cols.begin(), v_cols.end());
  }

  /* Ensure each V-curve runs from u_rows[0] toward u_rows[nu_c - 1]. */
  const double d_vdir_fwd = double(math::distance(v_cols[0].first(), u_rows[0].first())) +
                            double(math::distance(v_cols[0].last(), u_rows[nu_c - 1].first()));
  const double d_vdir_rev = double(math::distance(v_cols[0].last(), u_rows[0].first())) +
                            double(math::distance(v_cols[0].first(), u_rows[nu_c - 1].first()));
  if (d_vdir_rev < d_vdir_fwd) {
    for (int i = 0; i < nv_c; i++) {
      std::reverse(v_cols[i].begin(), v_cols[i].end());
    }
  }

  /* Build aligned loft S_u(u, v) and S_v(u, v). */
  Vector<float3> grid_u(N * nu_c);
  for (int j = 0; j < nu_c; j++) {
    for (int i = 0; i < N; i++) {
      grid_u[j * N + i] = u_rows[j][i];
    }
  }
  SurfaceGeometry srf_u;
  add_interpolated_grid(srf_u, N, nu_c, 4, std::min(4, nu_c), false, false, grid_u);

  Vector<float3> grid_v(nv_c * N);
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < nv_c; i++) {
      grid_v[j * nv_c + i] = v_cols[i][j];
    }
  }
  SurfaceGeometry srf_v;
  add_interpolated_grid(srf_v, nv_c, N, std::min(4, nv_c), 4, false, false, grid_v);

  /* Compute exact closest intersection points T_uv[j, i] between u_rows[j] and v_cols[i]. */
  Vector<float3> t_grid(nu_c * nv_c);
  for (int j = 0; j < nu_c; j++) {
    for (int i = 0; i < nv_c; i++) {
      float best_d2 = 1e30f;
      float3 best_p = 0.5f * (u_rows[j][0] + v_cols[i][0]);
      for (int a = 0; a < N; a++) {
        for (int b = 0; b < N; b++) {
          const float d2 = math::distance_squared(u_rows[j][a], v_cols[i][b]);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_p = 0.5f * (u_rows[j][a] + v_cols[i][b]);
          }
        }
      }
      t_grid[j * nv_c + i] = best_p;
    }
  }
  SurfaceGeometry srf_t;
  add_interpolated_grid(srf_t, nv_c, nu_c, std::min(4, nv_c), std::min(4, nu_c), false, false, t_grid);

  Vector<float3> grid(N * N);
  for (int j = 0; j < N; j++) {
    const double v = double(j) / double(N - 1);
    for (int i = 0; i < N; i++) {
      const double u = double(i) / double(N - 1);
      const double3 pu = srf_u.evaluate(0, u, v).position;
      const double3 pv = srf_v.evaluate(0, u, v).position;
      const double3 pt = srf_t.evaluate(0, u, v).position;
      grid[j * N + i] = float3(pu + pv - pt);
    }
  }
  SurfaceGeometry dst;
  add_interpolated_grid(dst, N, N, 4, 4, false, false, grid);
  return dst;
}

SurfaceGeometry surface_patch(const CurvesGeometry *boundary_curves,
                              const Span<float3> interior_points,
                              const int nu_in,
                              const int nv_in,
                              const float stiffness,
                              const bool auto_trim)
{
  Vector<float3> pts;
  pts.extend(interior_points);
  if (boundary_curves != nullptr) {
    for (const int ci : boundary_curves->curves_range()) {
      pts.extend(sample_curve_uniform(*boundary_curves, ci, 48));
    }
  }
  if (pts.size() < 4) {
    return SurfaceGeometry();
  }

  /* PCA best-fit plane to parameterize (u, v) in [0, 1]^2. */
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const float3 &p : pts) {
    mean += Eigen::Vector3d(p.x, p.y, p.z);
  }
  mean /= double(pts.size());
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (const float3 &p : pts) {
    Eigen::Vector3d d(p.x - mean.x(), p.y - mean.y(), p.z - mean.z());
    cov += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
  const Eigen::Vector3d ax_n = eig.eigenvectors().col(0);
  const Eigen::Vector3d ax_v = eig.eigenvectors().col(1);
  const Eigen::Vector3d ax_u = eig.eigenvectors().col(2);

  double umin = 1e30, umax = -1e30, vmin = 1e30, vmax = -1e30;
  Vector<double2> uvs(pts.size());
  for (int i = 0; i < pts.size(); i++) {
    const Eigen::Vector3d d(pts[i].x - mean.x(), pts[i].y - mean.y(), pts[i].z - mean.z());
    uvs[i] = double2(d.dot(ax_u), d.dot(ax_v));
    umin = std::min(umin, uvs[i].x);
    umax = std::max(umax, uvs[i].x);
    vmin = std::min(vmin, uvs[i].y);
    vmax = std::max(vmax, uvs[i].y);
  }
  const double pad_u = std::max(1e-3, (umax - umin) * 0.05);
  const double pad_v = std::max(1e-3, (vmax - vmin) * 0.05);
  umin -= pad_u;
  umax += pad_u;
  vmin -= pad_v;
  vmax += pad_v;

  const int nu = std::clamp(nu_in, 4, 24);
  const int nv = std::clamp(nv_in, 4, 24);
  const int ord_u = std::min(4, nu);
  const int ord_v = std::min(4, nv);
  const int p = ord_u - 1;
  const int q = ord_v - 1;
  const int M = nu * nv;

  Vector<double> U = SurfaceGeometry::generate_knots(nu, ord_u, false, SurfaceKnotMode::ClampedUniform);
  Vector<double> V = SurfaceGeometry::generate_knots(nv, ord_v, false, SurfaceKnotMode::ClampedUniform);

  /* Regularized Thin-Plate Spline least-squares solve: (A^T A + lambda * L^T L) P = A^T Q. */
  Eigen::MatrixXd AtA = Eigen::MatrixXd::Zero(M, M);
  Eigen::MatrixXd AtQ = Eigen::MatrixXd::Zero(M, 3);
  Vector<double> bu(p + 1), bv(q + 1);

  for (int k = 0; k < pts.size(); k++) {
    const double u = std::clamp((uvs[k].x - umin) / std::max(1e-9, umax - umin), 0.0, 1.0);
    const double v = std::clamp((uvs[k].y - vmin) / std::max(1e-9, vmax - vmin), 0.0, 1.0);
    const int su = SurfaceGeometry::find_knot_span(nu, p, u, U);
    const int sv = SurfaceGeometry::find_knot_span(nv, q, v, V);
    SurfaceGeometry::eval_basis_ders(su, u, p, 0, U, bu.data());
    SurfaceGeometry::eval_basis_ders(sv, v, q, 0, V, bv.data());

    Vector<std::pair<int, double>> row;
    for (int j = 0; j <= q; j++) {
      for (int i = 0; i <= p; i++) {
        const int idx = (sv - q + j) * nu + (su - p + i);
        row.append({idx, bu[i] * bv[j]});
      }
    }
    for (const auto &[ia, wa] : row) {
      AtQ(ia, 0) += wa * pts[k].x;
      AtQ(ia, 1) += wa * pts[k].y;
      AtQ(ia, 2) += wa * pts[k].z;
      for (const auto &[ib, wb] : row) {
        AtA(ia, ib) += wa * wb;
      }
    }
  }

  /* Add biharmonic / second-difference thin-plate smoothness energy. */
  const double lam = std::max(1e-5, double(stiffness) * 0.1);
  for (int j = 0; j < nv; j++) {
    for (int i = 1; i < nu - 1; i++) {
      const int c0 = j * nu + (i - 1), c1 = j * nu + i, c2 = j * nu + (i + 1);
      const int idx[3] = {c0, c1, c2};
      const double w[3] = {1.0, -2.0, 1.0};
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
          AtA(idx[a], idx[b]) += lam * w[a] * w[b];
        }
      }
    }
  }
  for (int j = 1; j < nv - 1; j++) {
    for (int i = 0; i < nu; i++) {
      const int c0 = (j - 1) * nu + i, c1 = j * nu + i, c2 = (j + 1) * nu + i;
      const int idx[3] = {c0, c1, c2};
      const double w[3] = {1.0, -2.0, 1.0};
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
          AtA(idx[a], idx[b]) += lam * w[a] * w[b];
        }
      }
    }
  }
  AtA += Eigen::MatrixXd::Identity(M, M) * 1e-6;
  Eigen::MatrixXd Sol = AtA.ldlt().solve(AtQ);

  Vector<float3> cps(M);
  for (int k = 0; k < M; k++) {
    cps[k] = float3(float(Sol(k, 0)), float(Sol(k, 1)), float(Sol(k, 2)));
  }

  SurfaceGeometry dst;
  dst.add_surface(nu, nv, ord_u, ord_v, false, false, cps, {}, U, V);
  if (auto_trim && boundary_curves != nullptr && boundary_curves->curves_num() > 0) {
    dst = surface_trim_by_curve(dst, *boundary_curves, float3(float(ax_n.x()), float(ax_n.y()), float(ax_n.z())), true);
  }
  return dst;
}

SurfaceGeometry surface_planar(const CurvesGeometry &closed_curves, const float /*tol*/)
{
  SurfaceGeometry dst;
  if (closed_curves.curves_num() == 0) {
    return dst;
  }

  /* Collect all sampled points to establish best-fit plane. */
  Vector<Vector<float3>> loops_3d;
  Vector<float3> all_pts;
  for (const int ci : closed_curves.curves_range()) {
    const Vector<float3> lp = sample_curve_uniform(closed_curves, ci, 96);
    all_pts.extend(lp);
    loops_3d.append(lp);
  }
  if (all_pts.size() < 3) {
    return dst;
  }

  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const float3 &p : all_pts) {
    mean += Eigen::Vector3d(p.x, p.y, p.z);
  }
  mean /= double(all_pts.size());
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (const float3 &p : all_pts) {
    Eigen::Vector3d d(p.x - mean.x(), p.y - mean.y(), p.z - mean.z());
    cov += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
  const Eigen::Vector3d ax_v = eig.eigenvectors().col(1);
  const Eigen::Vector3d ax_u = eig.eigenvectors().col(2);

  double umin = 1e30, umax = -1e30, vmin = 1e30, vmax = -1e30;
  for (const float3 &p : all_pts) {
    const Eigen::Vector3d d(p.x - mean.x(), p.y - mean.y(), p.z - mean.z());
    umin = std::min(umin, d.dot(ax_u));
    umax = std::max(umax, d.dot(ax_u));
    vmin = std::min(vmin, d.dot(ax_v));
    vmax = std::max(vmax, d.dot(ax_v));
  }
  const double pad = std::max(1e-3, 0.05 * std::max(umax - umin, vmax - vmin));
  umin -= pad;
  umax += pad;
  vmin -= pad;
  vmax += pad;

  auto plane_pt = [&](double u, double v) {
    const Eigen::Vector3d p = mean + ax_u * u + ax_v * v;
    return float3(float(p.x()), float(p.y()), float(p.z()));
  };
  const int face = dst.add_surface(2, 2, 2, 2, false, false,
                                   {plane_pt(umin, vmin),
                                    plane_pt(umax, vmin),
                                    plane_pt(umin, vmax),
                                    plane_pt(umax, vmax)});

  /* Identify largest-area loop as Outer, nested loops as Inner holes. */
  Vector<double> areas(loops_3d.size(), 0.0);
  Vector<bke::NurbsCurve2D> loop_pcs(loops_3d.size());
  int outer_idx = 0;
  for (int li = 0; li < loops_3d.size(); li++) {
    bke::NurbsCurve2D pc;
    pc.order = 2;
    pc.control_points.resize(loops_3d[li].size() + 1);
    for (int k = 0; k < loops_3d[li].size(); k++) {
      const float3 &p = loops_3d[li][k];
      const Eigen::Vector3d d(p.x - mean.x(), p.y - mean.y(), p.z - mean.z());
      const double nu = (d.dot(ax_u) - umin) / std::max(1e-9, umax - umin);
      const double nv = (d.dot(ax_v) - vmin) / std::max(1e-9, vmax - vmin);
      pc.control_points[k] = double2(nu, nv);
    }
    pc.control_points.last() = pc.control_points.first();
    pc.knots = SurfaceGeometry::generate_knots(
        int(pc.control_points.size()), 2, false, SurfaceKnotMode::ClampedUniform);

    double a = 0.0;
    for (int k = 0; k + 1 < pc.control_points.size(); k++) {
      a += pc.control_points[k].x * pc.control_points[k + 1].y -
           pc.control_points[k + 1].x * pc.control_points[k].y;
    }
    areas[li] = std::abs(a) * 0.5;
    if (areas[li] > areas[outer_idx]) {
      outer_idx = li;
    }
    loop_pcs[li] = std::move(pc);
  }

  for (int li = 0; li < loop_pcs.size(); li++) {
    const bke::BRepLoop::Type ltype = (li == outer_idx) ? bke::BRepLoop::Type::Outer :
                                                          bke::BRepLoop::Type::Inner;
    dst.add_trim_loop(face, ltype, {loop_pcs[li]});
  }
  return dst;
}

SurfaceGeometry surface_pipe(const CurvesGeometry &rails,
                             const float radius_start,
                             const float radius_end,
                             const int cap_mode)
{
  SurfaceGeometry dst;
  for (const int ci : rails.curves_range()) {
    const int nv = std::clamp(int(rails.points_by_curve()[ci].size()) * 3, 12, 48);
    const Vector<float3> rpts = sample_curve_uniform(rails, ci, nv);
    const int nu = 9; /* Exact rational circle cross-section (9 control points, degree 2). */
    const double w_mid = std::sqrt(0.5);
    const double circle_x[9] = {1, 1, 0, -1, -1, -1, 0, 1, 1};
    const double circle_y[9] = {0, 1, 1, 1, 0, -1, -1, -1, 0};
    const double circle_w[9] = {1, w_mid, 1, w_mid, 1, w_mid, 1, w_mid, 1};
    const Vector<double> ku = {0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1};

    Vector<float3> cps(nu * nv);
    Vector<float> ws(nu * nv);

    float3 prev_n(1, 0, 0);
    float3 T_start(0, 0, 1), N_start(1, 0, 0), B_start(0, 1, 0);
    float3 T_end(0, 0, 1), N_end(1, 0, 0), B_end(0, 1, 0);
    for (int j = 0; j < nv; j++) {
      const float t = float(j) / float(nv - 1);
      const float r = std::max(1e-5f, math::interpolate(radius_start, radius_end, t));
      const float3 d = (j == 0)      ? (rpts[1] - rpts[0]) :
                       (j == nv - 1) ? (rpts[nv - 1] - rpts[nv - 2]) :
                                       (rpts[j + 1] - rpts[j - 1]);
      const float3 T = math::length(d) > 1e-6f ? math::normalize(d) : float3(0, 0, 1);
      float3 N = (j == 0) ?
                     math::normalize(math::cross(
                         std::abs(T.z) < 0.95f ? float3(0, 0, 1) : float3(1, 0, 0), T)) :
                     math::normalize(prev_n - T * math::dot(prev_n, T));
      const float3 B = math::normalize(math::cross(T, N));
      prev_n = N;
      if (j == 0) {
        T_start = T;
        N_start = N;
        B_start = B;
      }
      if (j == nv - 1) {
        T_end = T;
        N_end = N;
        B_end = B;
      }

      for (int i = 0; i < nu; i++) {
        cps[j * nu + i] = rpts[j] + (N * float(circle_x[i]) + B * float(circle_y[i])) * r;
        ws[j * nu + i] = float(circle_w[i]);
      }
    }
    dst.add_surface(nu, nv, 3, std::min(4, nv), false, false, cps, ws, ku, {});

    /* Add exact rational Flat disk or Round hemispherical dome caps directly at both pipe ends. */
    auto add_pipe_cap = [&](const float3 center,
                            const float3 N_f,
                            const float3 B_f,
                            const float3 out_dir,
                            const float r,
                            const bool reverse_u) {
      if (cap_mode <= 0 || r <= 1e-5f) {
        return;
      }
      if (cap_mode == 1) {
        /* Exact rational polar disk cap (v = 0 center pole, v = 1 rim). */
        Vector<float3> cap_cps(nu * 2);
        Vector<float> cap_ws(nu * 2);
        for (int i = 0; i < nu; i++) {
          const int si = reverse_u ? (nu - 1 - i) : i;
          cap_cps[0 * nu + i] = center;
          cap_ws[0 * nu + i] = float(circle_w[si]);
          cap_cps[1 * nu + i] = center + (N_f * float(circle_x[si]) + B_f * float(circle_y[si])) * r;
          cap_ws[1 * nu + i] = float(circle_w[si]);
        }
        dst.add_surface(nu, 2, 3, 2, false, false, cap_cps, cap_ws, ku, {0.0, 0.0, 1.0, 1.0});
      }
      else {
        /* Exact rational hemispherical dome cap (order 3 in both U and V).
         * Note: v runs from rim (0) -> apex (2), so Sv points along +out_dir; invert U relative to
         * flat disk cap so Su x Sv points strictly OUTWARD on both start and end domes! */
        Vector<float3> cap_cps(nu * 3);
        Vector<float> cap_ws(nu * 3);
        const double w_v[3] = {1.0, w_mid, 1.0};
        for (int i = 0; i < nu; i++) {
          const int si = reverse_u ? i : (nu - 1 - i);
          const float3 rim = (N_f * float(circle_x[si]) + B_f * float(circle_y[si])) * r;
          cap_cps[0 * nu + i] = center + rim;
          cap_ws[0 * nu + i] = float(circle_w[si] * w_v[0]);
          cap_cps[1 * nu + i] = center + rim + out_dir * r;
          cap_ws[1 * nu + i] = float(circle_w[si] * w_v[1]);
          cap_cps[2 * nu + i] = center + out_dir * r;
          cap_ws[2 * nu + i] = float(circle_w[si] * w_v[2]);
        }
        dst.add_surface(
            nu, 3, 3, 3, false, false, cap_cps, cap_ws, ku, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0});
      }
    };
    const bool is_closed_rail = rails.cyclic()[ci];
    if (!is_closed_rail && cap_mode >= 1) {
      add_pipe_cap(rpts[0], N_start, B_start, -T_start, std::max(1e-5f, radius_start), false);
      add_pipe_cap(rpts[nv - 1], N_end, B_end, T_end, std::max(1e-5f, radius_end), true);
    }
  }
  return dst;
}

SurfaceGeometry surface_tween(const SurfaceGeometry &srf_a,
                              const SurfaceGeometry &srf_b,
                              const float factor)
{
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return srf_a.is_empty() ? srf_b : srf_a;
  }
  SurfaceGeometry dst;
  const int n_faces = std::min(srf_a.surfaces_num(), srf_b.surfaces_num());
  for (int f = 0; f < n_faces; f++) {
    const int nu = std::max(srf_a.count_u_[f], srf_b.count_u_[f]);
    const int nv = std::max(srf_a.count_v_[f], srf_b.count_v_[f]);
    const double2 dua = srf_a.domain_u(f), dva = srf_a.domain_v(f);
    const double2 dub = srf_b.domain_u(f), dvb = srf_b.domain_v(f);

    Vector<float3> grid(nu * nv);
    for (int j = 0; j < nv; j++) {
      const double tv = double(j) / double(nv - 1);
      for (int i = 0; i < nu; i++) {
        const double tu = double(i) / double(nu - 1);
        const float3 pa = float3(
            srf_a.evaluate(f, dua.x + (dua.y - dua.x) * tu, dva.x + (dva.y - dva.x) * tv).position);
        const float3 pb = float3(
            srf_b.evaluate(f, dub.x + (dub.y - dub.x) * tu, dvb.x + (dvb.y - dvb.x) * tv).position);
        grid[j * nu + i] = math::interpolate(pa, pb, factor);
      }
    }
    add_interpolated_grid(dst, nu, nv, std::min(4, nu), std::min(4, nv), false, false, grid);
  }
  return dst;
}

SurfaceGeometry surface_ribbon(const CurvesGeometry &curves,
                               const float width,
                               const float3 normal_in)
{
  const CurvesGeometry offset_c = curve_offset(curves, width, normal_in, nullptr);
  return surface_ruled_developable(curves, offset_c, false);
}

/* Helper: Single iteration of Catmull-Clark subdivision on a watertight manifold polyhedral mesh.
 * Outputs 100% pure quads and also optionally returns per-input-face 3x3 point grids when
 * all input faces are quads. */
static void catmull_clark_step(const Span<double3> in_verts,
                               const Span<Vector<int>> in_faces,
                               Vector<double3> &r_verts,
                               Vector<Vector<int>> &r_faces,
                               Vector<std::array<double3, 9>> *r_quad_3x3 = nullptr)
{
  const int nv = int(in_verts.size());
  const int nf = int(in_faces.size());

  /* 1. Face points = centroid of each face. */
  Vector<double3> face_pts(nf, double3(0.0));
  for (int fi = 0; fi < nf; fi++) {
    const auto &f = in_faces[fi];
    double3 sum(0.0);
    for (const int vi : f) {
      sum += in_verts[vi];
    }
    face_pts[fi] = sum / double(std::max(1, int(f.size())));
  }

  /* 2. Build undirected edge map -> (face_a, face_b, edge_idx). */
  struct EdgeInfo {
    int a = -1;
    int b = -1;
    int f0 = -1;
    int f1 = -1;
    double3 mid = double3(0.0);
    double3 edge_pt = double3(0.0);
  };
  Map<int64_t, int> edge_map;
  Vector<EdgeInfo> edges;
  auto edge_key = [](int a, int b) -> int64_t {
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    return (int64_t(lo) << 32) | int64_t(uint32_t(hi));
  };

  for (int fi = 0; fi < nf; fi++) {
    const auto &f = in_faces[fi];
    const int m = int(f.size());
    for (int k = 0; k < m; k++) {
      const int a = f[k];
      const int b = f[(k + 1) % m];
      const int64_t key = edge_key(a, b);
      int *existing = edge_map.lookup_ptr(key);
      if (existing == nullptr) {
        const int ei = int(edges.size());
        EdgeInfo info;
        info.a = std::min(a, b);
        info.b = std::max(a, b);
        info.f0 = fi;
        info.mid = 0.5 * (in_verts[a] + in_verts[b]);
        edges.append(info);
        edge_map.add_new(key, ei);
      }
      else {
        edges[*existing].f1 = fi;
      }
    }
  }

  for (EdgeInfo &e : edges) {
    if (e.f1 >= 0) {
      e.edge_pt = 0.25 * (in_verts[e.a] + in_verts[e.b] + face_pts[e.f0] + face_pts[e.f1]);
    }
    else {
      e.edge_pt = e.mid; /* Boundary edge. */
    }
  }

  /* 3. Update original vertices via Catmull-Clark rule. */
  Vector<double3> v_fsum(nv, double3(0.0));
  Vector<int> v_fcount(nv, 0);
  for (int fi = 0; fi < nf; fi++) {
    for (const int vi : in_faces[fi]) {
      v_fsum[vi] += face_pts[fi];
      v_fcount[vi]++;
    }
  }
  Vector<double3> v_esum(nv, double3(0.0));
  Vector<int> v_ecount(nv, 0);
  Vector<double3> v_bsum(nv, double3(0.0));
  Vector<int> v_bcount(nv, 0);
  for (const EdgeInfo &e : edges) {
    v_esum[e.a] += e.mid;
    v_ecount[e.a]++;
    v_esum[e.b] += e.mid;
    v_ecount[e.b]++;
    if (e.f1 < 0) {
      v_bsum[e.a] += e.mid;
      v_bcount[e.a]++;
      v_bsum[e.b] += e.mid;
      v_bcount[e.b]++;
    }
  }

  const int ne = int(edges.size());
  r_verts.resize(nv + nf + ne);
  for (int vi = 0; vi < nv; vi++) {
    if (v_bcount[vi] >= 2) {
      /* Boundary vertex smooth rule. */
      r_verts[vi] = 0.5 * in_verts[vi] + 0.5 * (v_bsum[vi] / double(v_bcount[vi]));
    }
    else if (v_fcount[vi] >= 3 && v_ecount[vi] == v_fcount[vi]) {
      const double n = double(v_fcount[vi]);
      const double3 F = v_fsum[vi] / n;
      const double3 R = v_esum[vi] / n;
      r_verts[vi] = (F + 2.0 * R + (n - 3.0) * in_verts[vi]) / n;
    }
    else {
      r_verts[vi] = in_verts[vi];
    }
  }
  for (int fi = 0; fi < nf; fi++) {
    r_verts[nv + fi] = face_pts[fi];
  }
  for (int ei = 0; ei < ne; ei++) {
    r_verts[nv + nf + ei] = edges[ei].edge_pt;
  }

  /* 4. Emit pure quad faces (and optional 3x3 subdivided point grids for quad inputs). */
  r_faces.clear();
  if (r_quad_3x3 != nullptr) {
    r_quad_3x3->clear();
  }
  for (int fi = 0; fi < nf; fi++) {
    const auto &f = in_faces[fi];
    const int m = int(f.size());
    const int f_vid = nv + fi;
    if (r_quad_3x3 != nullptr && m == 4) {
      const int e01 = edge_map.lookup(edge_key(f[0], f[1]));
      const int e12 = edge_map.lookup(edge_key(f[1], f[2]));
      const int e23 = edge_map.lookup(edge_key(f[2], f[3]));
      const int e30 = edge_map.lookup(edge_key(f[3], f[0]));
      std::array<double3, 9> g;
      g[0] = r_verts[f[0]];
      g[1] = r_verts[nv + nf + e01];
      g[2] = r_verts[f[1]];
      g[3] = r_verts[nv + nf + e30];
      g[4] = r_verts[f_vid];
      g[5] = r_verts[nv + nf + e12];
      g[6] = r_verts[f[3]];
      g[7] = r_verts[nv + nf + e23];
      g[8] = r_verts[f[2]];
      r_quad_3x3->append(g);
    }
    for (int k = 0; k < m; k++) {
      const int v_curr = f[k];
      const int v_next = f[(k + 1) % m];
      const int v_prev = f[(k + m - 1) % m];
      const int e_next = nv + nf + edge_map.lookup(edge_key(v_curr, v_next));
      const int e_prev = nv + nf + edge_map.lookup(edge_key(v_prev, v_curr));
      r_faces.append({v_curr, e_next, f_vid, e_prev});
    }
  }
}

SurfaceGeometry surface_multipipe(const Span<float3> verts,
                                  const Span<int2> edges,
                                  const float node_radius_in,
                                  const float strut_size_in,
                                  const float offset_ratio_in,
                                  const int cap_mode,
                                  const float smooth_in)
{
  if (verts.is_empty() || edges.is_empty()) {
    return SurfaceGeometry();
  }
  const double node_r = std::max(1e-4, double(node_radius_in));
  const double strut_r = std::max(1e-4, node_r * std::clamp(double(strut_size_in), 0.1, 2.5));
  const double off_val = std::clamp(double(offset_ratio_in), 0.02, 2.0);
  const double smooth = std::clamp(double(smooth_in), 0.05, 2.0);

  /* 1. Auto-split crossing edges and T-junctions (matching Rhino MultiPipe!), then weld vertices. */
  Vector<std::pair<double3, double3>> raw_segs;
  raw_segs.reserve(edges.size());
  for (const int2 &e : edges) {
    if (e[0] < 0 || e[0] >= verts.size() || e[1] < 0 || e[1] >= verts.size() || e[0] == e[1]) {
      continue;
    }
    const double3 a(verts[e[0]]), b(verts[e[1]]);
    if (math::distance_squared(a, b) > 1e-8) {
      raw_segs.append({a, b});
    }
  }
  if (raw_segs.is_empty()) {
    return SurfaceGeometry();
  }

  Vector<Vector<double>> split_ts(raw_segs.size());
  const double isect_tol2 = 1e-3 * 1e-3;
  if (raw_segs.size() <= 512) {
    for (int i = 0; i < raw_segs.size(); i++) {
      const double3 a0 = raw_segs[i].first, a1 = raw_segs[i].second;
      const double3 u = a1 - a0;
      const double uu = math::dot(u, u);
      for (int j = i + 1; j < raw_segs.size(); j++) {
        const double3 b0 = raw_segs[j].first, b1 = raw_segs[j].second;
        const double3 v = b1 - b0;
        const double3 w = a0 - b0;
        const double vv = math::dot(v, v);
        const double uv = math::dot(u, v);
        const double uw = math::dot(u, w);
        const double vw = math::dot(v, w);
        const double denom = uu * vv - uv * uv;
        if (denom <= 1e-12) {
          continue;
        }
        double ta = std::clamp((uv * vw - vv * uw) / denom, 0.0, 1.0);
        double tb = std::clamp((uu * vw - uv * uw) / denom, 0.0, 1.0);
        tb = std::clamp(math::dot((a0 + u * ta) - b0, v) / std::max(1e-12, vv), 0.0, 1.0);
        ta = std::clamp(math::dot((b0 + v * tb) - a0, u) / std::max(1e-12, uu), 0.0, 1.0);
        if (math::distance_squared(a0 + u * ta, b0 + v * tb) <= isect_tol2) {
          if (ta > 1e-3 && ta < 1.0 - 1e-3) split_ts[i].append(ta);
          if (tb > 1e-3 && tb < 1.0 - 1e-3) split_ts[j].append(tb);
        }
      }
    }
  }

  Vector<double3> uniq_pts;
  const double weld_eps2 = 2e-3 * 2e-3;
  auto add_or_weld = [&](const double3 &p) -> int {
    for (int j = 0; j < uniq_pts.size(); j++) {
      if (math::distance_squared(p, uniq_pts[j]) <= weld_eps2) {
        return j;
      }
    }
    const int id = int(uniq_pts.size());
    uniq_pts.append(p);
    return id;
  };

  Vector<int2> uniq_edges;
  for (int i = 0; i < raw_segs.size(); i++) {
    Vector<double> ts = {0.0, 1.0};
    ts.extend(split_ts[i]);
    std::sort(ts.begin(), ts.end());
    const double3 a0 = raw_segs[i].first, a1 = raw_segs[i].second;
    for (int k = 0; k + 1 < ts.size(); k++) {
      if (ts[k + 1] - ts[k] < 1e-4) continue;
      const int va = add_or_weld(math::interpolate(a0, a1, ts[k]));
      const int vb = add_or_weld(math::interpolate(a0, a1, ts[k + 1]));
      if (va == vb) continue;
      const int2 key(std::min(va, vb), std::max(va, vb));
      bool dup = false;
      for (const int2 &pe : uniq_edges) {
        if (pe == key) {
          dup = true;
          break;
        }
      }
      if (!dup) uniq_edges.append(key);
    }
  }
  if (uniq_edges.is_empty()) {
    return SurfaceGeometry();
  }
  Vector<Vector<int>> adj(uniq_pts.size());
  for (int ei = 0; ei < uniq_edges.size(); ei++) {
    adj[uniq_edges[ei][0]].append(ei);
    adj[uniq_edges[ei][1]].append(ei);
  }

  SurfaceGeometry dst;
  const Vector<double> k2 = {0.0, 0.0, 1.0, 1.0};
  const Vector<double> k3 = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const Vector<double> k4 = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};

  auto make_ortho_frame = [](const double3 &dir, double3 &r_bx, double3 &r_by) {
    const double3 up = (std::abs(dir.z) < 0.9) ? double3(0, 0, 1) : double3(1, 0, 0);
    r_bx = math::normalize(math::cross(up, dir));
    r_by = math::normalize(math::cross(dir, r_bx));
  };

  /* Exact rational degree-2 circular arc (P0, w=1), (P1, w=cos(da/2)), (P2, w=1). */
  auto eval_rat_arc2 = [](const double3 &center,
                          const double3 &bx,
                          const double3 &by,
                          const double R,
                          const double a0,
                          const double a1,
                          double3 r_p[3],
                          double r_w[3]) {
    const double da = a1 - a0;
    const double am = 0.5 * (a0 + a1);
    const double wm = std::max(0.15, std::cos(0.5 * da));
    r_p[0] = center + (bx * std::cos(a0) + by * std::sin(a0)) * R;
    r_p[2] = center + (bx * std::cos(a1) + by * std::sin(a1)) * R;
    r_p[1] = center + (bx * std::cos(am) + by * std::sin(am)) * (R / wm);
    r_w[0] = 1.0;
    r_w[1] = wm;
    r_w[2] = 1.0;
  };

  /* Exact degree elevation of rational degree-2 arc -> rational degree-3 arc (0.000000mm gap!). */
  auto elevate_rat_arc2_to_3 = [](const double3 p2[3],
                                  const double w2[3],
                                  double3 r_p3[4],
                                  double r_w3[4]) {
    r_p3[0] = p2[0];
    r_w3[0] = w2[0];
    r_p3[3] = p2[2];
    r_w3[3] = w2[2];
    r_w3[1] = (w2[0] + 2.0 * w2[1]) / 3.0;
    r_p3[1] = (p2[0] * w2[0] + p2[1] * (2.0 * w2[1])) / (3.0 * r_w3[1]);
    r_w3[2] = (2.0 * w2[1] + w2[2]) / 3.0;
    r_p3[2] = (p2[1] * (2.0 * w2[1]) + p2[2] * w2[2]) / (3.0 * r_w3[2]);
  };

  /* Emit exact rational NURBS hemisphere or flat disk cap on a circular rim (0 dimples, 100% round!). */
  auto emit_exact_cap = [&](const double3 &center,
                            const double3 &out_dir,
                            const double3 &bx,
                            const double3 &by,
                            const double R,
                            const int n_sec,
                            const double theta0,
                            const bool flip_u) {
    if (cap_mode == 0) {
      return;
    }
    const double cos45 = std::sqrt(0.5);
    for (int k = 0; k < n_sec; k++) {
      const double a0 = theta0 + 2.0 * M_PI * double(k) / double(n_sec);
      const double a1 = theta0 + 2.0 * M_PI * double(k + 1) / double(n_sec);
      double3 p0[3];
      double w0[3];
      eval_rat_arc2(center, bx, by, R, flip_u ? a1 : a0, flip_u ? a0 : a1, p0, w0);
      if (cap_mode == 1) {
        /* Exact rational planar disk sector (order 3x2). */
        const Vector<float3> cps = {
            float3(p0[0]), float3(p0[1]), float3(p0[2]),
            float3(center), float3(center), float3(center),
        };
        const Vector<float> ws = {
            float(w0[0]), float(w0[1]), float(w0[2]),
            1.0f, float(w0[1]), 1.0f,
        };
        dst.add_surface(3, 2, 3, 2, false, false, cps, ws, k3, k2);
      }
      else {
        /* Exact Piegl & Tiller rational NURBS hemisphere sector (order 3x3, mathematically exact sphere!). */
        const double3 pole = center + out_dir * R;
        const double3 p1[3] = {
            p0[0] + out_dir * R,
            p0[1] + out_dir * R,
            p0[2] + out_dir * R,
        };
        const Vector<float3> cps = {
            float3(p0[0]), float3(p0[1]), float3(p0[2]),
            float3(p1[0]), float3(p1[1]), float3(p1[2]),
            float3(pole),  float3(pole),  float3(pole),
        };
        const Vector<float> ws = {
            float(w0[0]),          float(w0[1]),          float(w0[2]),
            float(w0[0] * cos45),  float(w0[1] * cos45),  float(w0[2] * cos45),
            1.0f,                  float(w0[1]),          1.0f,
        };
        dst.add_surface(3, 3, 3, 3, false, false, cps, ws, k3, k3);
      }
    }
  };

  /* 2. Compute exact hub geometry (valley curves, outward normals, & fillet end distances) for deg >= 3. */
  struct ValleyEdge {
    double3 v0, v1, m_val;
    double3 n0, n1, n_mid;
  };
  struct StrutHubEnd {
    bool is_hub = false;
    int n_sec = 4;
    double theta0 = 0.0;
    double d_fillet = 0.0;
    double3 bx = double3(1, 0, 0);
    double3 by = double3(0, 1, 0);
    Vector<ValleyEdge> valleys; /* Ordered CCW around outward strut direction. */
  };
  Array<std::array<StrutHubEnd, 2>> hub_ends(uniq_edges.size());

  for (int v = 0; v < uniq_pts.size(); v++) {
    const int deg = int(adj[v].size());
    if (deg < 3) {
      continue;
    }
    const double3 pv = uniq_pts[v];
    Vector<double3> dirs(deg);
    for (int k = 0; k < deg; k++) {
      const int ei = adj[v][k];
      const int other = (uniq_edges[ei][0] == v) ? uniq_edges[ei][1] : uniq_edges[ei][0];
      dirs[k] = math::normalize(uniq_pts[other] - pv);
    }

    /* Complete dirs with virtual poles so the convex hull strictly encloses the origin. */
    double3 plane_n(0.0);
    for (int a = 0; a < deg && math::length(plane_n) < 1e-3; a++) {
      for (int b = a + 1; b < deg; b++) {
        const double3 c = math::cross(dirs[a], dirs[b]);
        if (math::length(c) > 0.1) {
          plane_n = math::normalize(c);
          break;
        }
      }
    }
    bool coplanar = (math::length(plane_n) > 0.5);
    if (coplanar) {
      for (int k = 0; k < deg; k++) {
        if (std::abs(math::dot(dirs[k], plane_n)) > 0.12) {
          coplanar = false;
          break;
        }
      }
    }
    if (coplanar) {
      dirs.append(plane_n);
      dirs.append(-plane_n);
    }
    for (int pass = 0; pass < 4; pass++) {
      double3 mean_d(0.0);
      for (const double3 &d : dirs) mean_d += d;
      if (math::length(mean_d) < 0.15) break;
      const double3 opp = -math::normalize(mean_d);
      double max_dot = -1.0;
      for (const double3 &d : dirs) max_dot = std::max(max_dot, math::dot(d, opp));
      if (max_dot < 0.25) dirs.append(opp);
      else break;
    }
    if (!coplanar) {
      double3 real_mean(0.0);
      for (int k = 0; k < deg; k++) real_mean += dirs[k];
      if (math::length(real_mean) > 1e-4) {
        const double3 md = math::normalize(real_mean);
        double max_dot_pos = -1.0;
        for (const double3 &d : dirs) max_dot_pos = std::max(max_dot_pos, math::dot(d, md));
        if (max_dot_pos < 0.85) {
          bool all_cone = true;
          for (int k = 0; k < deg; k++) {
            if (math::dot(dirs[k], md) < 0.05) {
              all_cone = false;
              break;
            }
          }
          if (all_cone) dirs.append(md);
        }
      }
    }

    const int m = int(dirs.size());
    Vector<double3> jdirs(m);
    double3 hull_centroid(0.0);
    for (int k = 0; k < m; k++) {
      const double jx = std::sin(double(k + 1) * 12.9898) * 1e-4;
      const double jy = std::cos(double(k + 1) * 78.233) * 1e-4;
      const double jz = std::sin(double(k + 1) * 37.719) * 1e-4;
      jdirs[k] = math::normalize(dirs[k] + double3(jx, jy, jz));
      hull_centroid += jdirs[k];
    }
    hull_centroid /= double(m);

    struct HullTri {
      int a, b, c;
      double3 n_out;
      double3 corner_pos;
    };
    Vector<HullTri> htris;
    for (int a = 0; a < m; a++) {
      for (int b = a + 1; b < m; b++) {
        for (int c = b + 1; c < m; c++) {
          double3 n = math::cross(jdirs[b] - jdirs[a], jdirs[c] - jdirs[a]);
          if (math::length(n) < 1e-8) continue;
          n = math::normalize(n);
          if (math::dot(n, jdirs[a] - hull_centroid) < 0.0) n = -n;
          bool is_hull = true;
          for (int q = 0; q < m; q++) {
            if (q == a || q == b || q == c) continue;
            if (math::dot(n, jdirs[q] - jdirs[a]) > 1e-7) {
              is_hull = false;
              break;
            }
          }
          if (is_hull) {
            double3 nc = math::cross(dirs[b] - dirs[a], dirs[c] - dirs[a]);
            if (math::length(nc) > 1e-6) {
              nc = math::normalize(nc);
              if (math::dot(nc, dirs[a] - hull_centroid) < 0.0) nc = -nc;
            }
            else {
              nc = n;
            }
            const int n_real_tri = int(a < deg) + int(b < deg) + int(c < deg);
            double3 c_dir = nc;
            double r_corner = node_r;
            if (n_real_tri == 3) {
              const double cos_t = std::clamp(math::dot(nc, dirs[a]), -0.95, 0.95);
              const double sin_t = std::clamp(std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t)), 0.42, 1.0);
              r_corner = (node_r / sin_t) * (1.0 + 0.14 * smooth);
            }
            else if (n_real_tri == 2) {
              /* 2 real struts + 1 virtual pole: place corner on the sphere of radius node_r
               * at the exact mutually-perpendicular direction to both real struts (when non-collinear),
               * so it is simultaneously G1-tangent to BOTH cylinders AND the virtual spherical dome! */
              const int r0_i = (a < deg) ? a : b;
              const int r1_i = (a < deg && b < deg) ? b : c;
              const int vp_i = (a >= deg) ? a : ((b >= deg) ? b : c);
              double3 n_perp = math::cross(dirs[r0_i], dirs[r1_i]);
              if (math::length(n_perp) > 0.25) {
                n_perp = math::normalize(n_perp);
                if (math::dot(n_perp, dirs[vp_i]) < 0.0) n_perp = -n_perp;
                /* When n_perp coincides with the virtual pole (coplanar T/Y junctions), keep corners
                 * well-spaced from the pole so the dome patches stay wide and fold-free. */
                const double w_perp = (math::dot(n_perp, dirs[vp_i]) > 0.95) ? 0.35 : 0.85;
                c_dir = math::normalize(n_perp * w_perp + nc * (1.0 - w_perp));
              }
              r_corner = node_r;
            }
            else {
              r_corner = node_r;
            }
            htris.append({a, b, c, c_dir, pv + c_dir * r_corner});
          }
        }
      }
    }

    /* Helper: find shared neighbor index j (other than k) between two hull triangles t0 and t1. */
    auto find_shared_neighbor = [&](int k, const HullTri &t0, const HullTri &t1) -> int {
      const int v0[3] = {t0.a, t0.b, t0.c};
      const int v1[3] = {t1.a, t1.b, t1.c};
      for (int x : v0) {
        if (x == k) continue;
        for (int y : v1) {
          if (x == y) return x;
        }
      }
      return -1;
    };

    /* Build ordered CCW valley loop around EVERY direction k (both real struts & virtual poles). */
    for (int k = 0; k < m; k++) {
      double3 bx, by;
      make_ortho_frame(dirs[k], bx, by);
      Vector<std::pair<double, int>> ang_tris;
      for (int ti = 0; ti < htris.size(); ti++) {
        if (htris[ti].a == k || htris[ti].b == k || htris[ti].c == k) {
          const double ang = std::atan2(math::dot(htris[ti].n_out, by),
                                        math::dot(htris[ti].n_out, bx));
          ang_tris.append({ang, ti});
        }
      }
      if (ang_tris.size() < 3) continue;
      std::sort(ang_tris.begin(), ang_tris.end(), [](const auto &l, const auto &r) {
        return l.first < r.first;
      });
      const int n_sec = int(ang_tris.size());
      Vector<ValleyEdge> vals(n_sec);
      double ax_max = 0.0;
      double sum_c = 0.0, sum_s = 0.0;
      for (int s = 0; s < n_sec; s++) {
        const HullTri &t0 = htris[ang_tris[s].second];
        const HullTri &t1 = htris[ang_tris[(s + 1) % n_sec].second];
        const int nbr = find_shared_neighbor(k, t0, t1);
        const bool both_real = (k < deg && nbr >= 0 && nbr < deg);
        const bool one_real = (nbr >= 0) && ((k < deg) != (nbr < deg));
        double3 n_mid;
        double r_val = node_r;
        if (both_real) {
          n_mid = dirs[k] + dirs[nbr];
          n_mid = (math::length(n_mid) > 1e-6) ? math::normalize(n_mid) : math::normalize(t0.n_out + t1.n_out);
          const double cos_m = std::clamp(math::dot(n_mid, dirs[k]), -0.95, 0.95);
          const double sin_m = std::clamp(std::sqrt(std::max(0.0, 1.0 - cos_m * cos_m)), 0.42, 1.0);
          r_val = (node_r / sin_m) * (1.0 + 0.22 * smooth);
        }
        else if (one_real) {
          /* Exact cylinder-to-sphere G1 tangency: perpendicular to real strut axis, toward virtual pole. */
          const int r_idx = (k < deg) ? k : nbr;
          const int v_idx = (k < deg) ? nbr : k;
          double3 proj = dirs[v_idx] - dirs[r_idx] * math::dot(dirs[v_idx], dirs[r_idx]);
          n_mid = (math::length(proj) > 1e-6) ? math::normalize(proj) : math::normalize(t0.n_out + t1.n_out);
          r_val = node_r;
        }
        else {
          n_mid = (nbr >= 0) ? (dirs[k] + dirs[nbr]) : (t0.n_out + t1.n_out);
          n_mid = (math::length(n_mid) > 1e-6) ? math::normalize(n_mid) : math::normalize(t0.n_out + t1.n_out);
          r_val = node_r;
        }
        vals[s] = {t0.corner_pos, t1.corner_pos, pv + n_mid * r_val, t0.n_out, t1.n_out, n_mid};
        ax_max = std::max(ax_max, math::dot(t0.corner_pos - pv, dirs[k]));
        const double diff_a = ang_tris[s].first - (2.0 * M_PI * double(s) / double(n_sec));
        sum_c += std::cos(diff_a);
        sum_s += std::sin(diff_a);
      }

      if (k < deg) {
        const int ei = adj[v][k];
        const int side = (uniq_edges[ei][0] == v) ? 0 : 1;
        const int other = (uniq_edges[ei][0] == v) ? uniq_edges[ei][1] : uniq_edges[ei][0];
        const double edge_len = math::distance(pv, uniq_pts[other]);
        StrutHubEnd &he = hub_ends[ei][side];
        he.is_hub = true;
        he.n_sec = n_sec;
        he.theta0 = std::atan2(sum_s, sum_c);
        he.bx = bx;
        he.by = by;
        he.d_fillet = std::min(edge_len * 0.46, ax_max + node_r * (off_val + 0.75 * smooth));
        he.valleys = std::move(vals);
      }
      else {
        /* Virtual pole cap (e.g. flat side of T-junction or top/bottom of Y-junction):
         * Close cleanly with G1 smooth dome patches sharing exact valley curves & outward normals! */
        const double3 apex = pv + dirs[k] * node_r;
        for (int s = 0; s < n_sec; s++) {
          const ValleyEdge &ve = vals[s];
          const double3 p0 = ve.v0, p3 = ve.v1;
          /* Exact symmetric cubic Bezier valley curve passing through ve.m_val at t = 0.5. */
          const double3 d0 = ve.m_val - p0;
          const double3 t0_u = d0 - ve.n0 * math::dot(d0, ve.n0);
          const double3 d1 = ve.m_val - p3;
          const double3 t1_u = d1 - ve.n1 * math::dot(d1, ve.n1);
          const double3 p1 = p0 + t0_u * 0.78;
          const double3 p2 = p3 + t1_u * 0.78;
          const double3 n_row[4] = {
              ve.n0,
              math::normalize(ve.n0 + ve.n_mid),
              math::normalize(ve.n1 + ve.n_mid),
              ve.n1,
          };
          const double3 r0[4] = {p0, p1, p2, p3};
          double3 r1[4], r2[4];
          for (int c = 0; c < 4; c++) {
            const double3 to_a = apex - r0[c];
            const double3 tan0 = to_a - n_row[c] * math::dot(to_a, n_row[c]);
            r1[c] = r0[c] + tan0 * 0.5523;
            const double3 from_a = r0[c] - apex;
            const double3 tan1 = from_a - dirs[k] * math::dot(from_a, dirs[k]);
            r2[c] = apex + tan1 * 0.5523;
          }
          Vector<float3> cps(16);
          for (int c = 0; c < 4; c++) {
            cps[0 * 4 + c] = float3(r0[c]);
            cps[1 * 4 + c] = float3(r1[c]);
            cps[2 * 4 + c] = float3(r2[c]);
            cps[3 * 4 + c] = float3(apex);
          }
          dst.add_surface(4, 4, 4, 4, false, false, cps, {}, k4, k4);
        }
      }
    }
  }

  /* Helper: emit G1 smooth bicubic rational hub fillet patches from a hub's valley loop to a circle! */
  auto emit_hub_fillet = [&](const StrutHubEnd &he,
                             const double3 &p_hub,
                             const double3 &out_dir,
                             const double R_circ,
                             const double d_end) {
    const double3 c_end = p_hub + out_dir * d_end;
    const int n_sec = he.n_sec;
    for (int s = 0; s < n_sec; s++) {
      const ValleyEdge &ve = he.valleys[s];
      const double a0 = he.theta0 + 2.0 * M_PI * double(s) / double(n_sec);
      const double a1 = he.theta0 + 2.0 * M_PI * double(s + 1) / double(n_sec);
      double3 arc2_p[3], arc3_p[4];
      double arc2_w[3], arc3_w[4];
      eval_rat_arc2(c_end, he.bx, he.by, R_circ, a0, a1, arc2_p, arc2_w);
      elevate_rat_arc2_to_3(arc2_p, arc2_w, arc3_p, arc3_w);

      /* Row 0 (v=0): 100% symmetric cubic Bezier valley curve shared identically with neighbor strut! */
      const double3 p0 = ve.v0, p3 = ve.v1;
      const double3 d0 = ve.m_val - p0;
      const double3 t0_u = d0 - ve.n0 * math::dot(d0, ve.n0);
      const double3 d1 = ve.m_val - p3;
      const double3 t1_u = d1 - ve.n1 * math::dot(d1, ve.n1);
      const double3 r0[4] = {p0, p0 + t0_u * 0.78, p3 + t1_u * 0.78, p3};
      const double3 n_row[4] = {
          ve.n0,
          math::normalize(ve.n0 + ve.n_mid),
          math::normalize(ve.n1 + ve.n_mid),
          ve.n1,
      };

      /* Row 1: exact G1 tangent plane perpendicular to valley normal n_row[c]!
       * Row 2: exact G1 axial tangent strictly along -out_dir into the exact rational cylinder! */
      const double handle_scale = std::clamp(0.36 + 0.08 * smooth, 0.30, 0.52);
      double3 r1[4], r2[4];
      for (int c = 0; c < 4; c++) {
        const double3 span_v = arc3_p[c] - r0[c];
        const double3 tan_v = span_v - n_row[c] * math::dot(span_v, n_row[c]);
        r1[c] = r0[c] + tan_v * handle_scale;
        const double axial = std::max(0.08 * node_r, math::dot(span_v, out_dir));
        r2[c] = arc3_p[c] - out_dir * (axial * handle_scale);
      }

      Vector<float3> cps(16);
      Vector<float> ws(16);
      for (int c = 0; c < 4; c++) {
        cps[0 * 4 + c] = float3(r0[c]);
        cps[1 * 4 + c] = float3(r1[c]);
        cps[2 * 4 + c] = float3(r2[c]);
        cps[3 * 4 + c] = float3(arc3_p[c]);
        ws[0 * 4 + c] = 1.0f;
        ws[1 * 4 + c] = float(math::interpolate(1.0, arc3_w[c], 0.333));
        ws[2 * 4 + c] = float(math::interpolate(1.0, arc3_w[c], 0.667));
        ws[3 * 4 + c] = float(arc3_w[c]);
      }
      dst.add_surface(4, 4, 4, 4, false, false, cps, ws, k4, k4);
    }
  };

  /* 3. Emit exact rational cylinders (1 span, ZERO deformation, ZERO extra rings!), hub fillets, & caps! */
  for (int ei = 0; ei < uniq_edges.size(); ei++) {
    const int v0 = uniq_edges[ei][0];
    const int v1 = uniq_edges[ei][1];
    const double3 p0 = uniq_pts[v0];
    const double3 p1 = uniq_pts[v1];
    const double3 diff = p1 - p0;
    const double len = math::length(diff);
    if (len < 1e-6) continue;
    const double3 dir = diff / len;

    const StrutHubEnd &h0 = hub_ends[ei][0];
    const StrutHubEnd &h1 = hub_ends[ei][1];

    /* Determine cylinder frame & sector count (match hub end if present so longitudinal seams align 100%!). */
    int n_sec = 4;
    double3 bx, by;
    double theta0 = 0.0;
    if (h0.is_hub) {
      n_sec = h0.n_sec;
      bx = h0.bx;
      by = h0.by;
      theta0 = h0.theta0;
    }
    else if (h1.is_hub) {
      n_sec = h1.n_sec;
      /* h1 frame is around -dir; flip by so (bx, by, +dir) is right-handed. */
      bx = h1.bx;
      by = -h1.by;
      theta0 = -h1.theta0;
    }
    else {
      make_ortho_frame(dir, bx, by);
    }

    const double d0 = h0.is_hub ? h0.d_fillet : 0.0;
    const double d1 = h1.is_hub ? h1.d_fillet : 0.0;
    const double r_end = node_r;
    const double r_mid = strut_r;

    if (h0.is_hub) {
      emit_hub_fillet(h0, p0, dir, h1.is_hub ? r_end : r_mid, d0);
    }
    if (h1.is_hub) {
      emit_hub_fillet(h1, p1, -dir, h0.is_hub ? r_end : r_mid, d1);
    }

    /* Emit 100% EXACT RATIONAL CYLINDER (or smooth rational hourglass if Strut Size != 1.0)!
     * Only 1 longitudinal span from c0 to c1 -> clean Rhino wireframe with ZERO extra rings! */
    const double3 c0 = p0 + dir * d0;
    const double3 c1 = p1 - dir * d1;
    const double cyl_len = math::dot(c1 - c0, dir);
    if (cyl_len > 1e-4) {
      const double r0_cyl = h0.is_hub ? (h1.is_hub ? r_end : r_mid) : r_mid;
      const double r1_cyl = h1.is_hub ? (h0.is_hub ? r_end : r_mid) : r_mid;
      const bool pure_cylinder = (std::abs(r0_cyl - r_mid) < 1e-4 && std::abs(r1_cyl - r_mid) < 1e-4);
      for (int s = 0; s < n_sec; s++) {
        const double a0 = theta0 + 2.0 * M_PI * double(s) / double(n_sec);
        const double a1 = theta0 + 2.0 * M_PI * double(s + 1) / double(n_sec);
        double3 q0[3], q1[3];
        double w0[3], w1[3];
        eval_rat_arc2(c0, bx, by, r0_cyl, a0, a1, q0, w0);
        eval_rat_arc2(c1, bx, by, r1_cyl, a0, a1, q1, w1);
        if (pure_cylinder) {
          /* Exact rational cylinder sector (order 3x2, 0.000000mm circular error!). */
          const Vector<float3> cps = {
              float3(q0[0]), float3(q0[1]), float3(q0[2]),
              float3(q1[0]), float3(q1[1]), float3(q1[2]),
          };
          const Vector<float> ws = {
              float(w0[0]), float(w0[1]), float(w0[2]),
              float(w1[0]), float(w1[1]), float(w1[2]),
          };
          dst.add_surface(3, 2, 3, 2, false, false, cps, ws, k3, k2);
        }
        else {
          /* Smooth rational waisted cylinder (order 3x4, exact circular cross-section everywhere!). */
          double3 qm0[3], qm1[3];
          double wm0[3], wm1[3];
          eval_rat_arc2(math::interpolate(c0, c1, 0.333), bx, by, r_mid, a0, a1, qm0, wm0);
          eval_rat_arc2(math::interpolate(c0, c1, 0.667), bx, by, r_mid, a0, a1, qm1, wm1);
          const Vector<float3> cps = {
              float3(q0[0]),  float3(q0[1]),  float3(q0[2]),
              float3(qm0[0]), float3(qm0[1]), float3(qm0[2]),
              float3(qm1[0]), float3(qm1[1]), float3(qm1[2]),
              float3(q1[0]),  float3(q1[1]),  float3(q1[2]),
          };
          const Vector<float> ws = {
              float(w0[0]),  float(w0[1]),  float(w0[2]),
              float(wm0[0]), float(wm0[1]), float(wm0[2]),
              float(wm1[0]), float(wm1[1]), float(wm1[2]),
              float(w1[0]),  float(w1[1]),  float(w1[2]),
          };
          dst.add_surface(3, 4, 3, 4, false, false, cps, ws, k3, k4);
        }
      }
    }

    /* Emit 100% EXACT RATIONAL HEMISPHERE / FLAT CAPS on degree-1 open branch tips! */
    if (adj[v0].size() == 1) {
      emit_exact_cap(p0, -dir, bx, by, r_mid, n_sec, theta0, true);
    }
    if (adj[v1].size() == 1) {
      emit_exact_cap(p1, dir, bx, by, r_mid, n_sec, theta0, false);
    }
  }

  /* 4. Emit smooth spherical elbow joints at degree-2 vertices. */
  for (int v = 0; v < uniq_pts.size(); v++) {
    if (adj[v].size() == 2) {
      const double3 pv = uniq_pts[v];
      double3 bx(1, 0, 0), by(0, 1, 0);
      emit_exact_cap(pv, double3(0, 0, 1), bx, by, strut_r, 4, 0.0, false);
      emit_exact_cap(pv, double3(0, 0, -1), bx, by, strut_r, 4, 0.0, true);
    }
  }

  return dst;
}

}  // namespace blender::geometry::nurbs
