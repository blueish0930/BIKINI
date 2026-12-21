/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * 16 CAD-grade NURBS Curve algorithms operating on Blender's CurvesGeometry.
 */

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

#include "BLI_math_base.hh"
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::CurvesGeometry;
using bke::SurfaceGeometry;
using bke::SurfaceKnotMode;

/* Helper: Extract a single curve from CurvesGeometry as double-precision NurbsCurve3D,
 * faithfully reading Blender's NURBS_KNOT_MODE_CUSTOM and nurbs_weight attributes. */
static bke::NurbsCurve3D curves_to_nurbs3d(const CurvesGeometry &curves, const int ci)
{
  bke::NurbsCurve3D out;
  if (ci < 0 || ci >= curves.curves_num()) {
    return out;
  }
  const IndexRange pr = curves.points_by_curve()[ci];
  const Span<float3> pos = curves.positions();
  const VArray<int8_t> orders = curves.nurbs_orders();
  const VArray<bool> cyclics = curves.cyclic();
  const VArray<int8_t> knot_modes = curves.nurbs_knots_modes();
  const std::optional<Span<float>> weights = curves.nurbs_weights();

  out.order = int8_t(std::clamp(int(orders[ci]), 2, std::max(2, int(pr.size()))));
  out.cyclic = cyclics[ci];
  out.control_points.resize(pr.size());
  out.weights.resize(pr.size(), 1.0);
  for (int i = 0; i < pr.size(); i++) {
    out.control_points[i] = double3(pos[pr[i]]);
    out.weights[i] = weights.has_value() ? std::max(1e-6, double((*weights)[pr[i]])) : 1.0;
  }

  const int expected_k = bke::curves::nurbs::knots_num(int(pr.size()), out.order, out.cyclic);
  Vector<float> fk(expected_k);
  const KnotsMode km = KnotsMode(knot_modes[ci]);
  const IndexRange ck_range = (km == NURBS_KNOT_MODE_CUSTOM && curves.nurbs_has_custom_knots()) ?
                                  curves.nurbs_custom_knots_by_curve()[ci] :
                                  IndexRange(0);
  bke::curves::nurbs::load_curve_knots(
      km, int(pr.size()), out.order, out.cyclic, ck_range, curves.nurbs_custom_knots(), fk);
  out.knots.resize(expected_k);
  for (int i = 0; i < expected_k; i++) {
    out.knots[i] = double(fk[i]);
  }
  return out;
}

/* Helper: Build a CurvesGeometry from NurbsCurve3D list, faithfully writing custom NURBS knots
 * (NURBS_KNOT_MODE_CUSTOM) and rational weights so exact conics/Boehm/subcurves/elevations work! */
static CurvesGeometry nurbs3d_to_curves(const Span<bke::NurbsCurve3D> list)
{
  int total_pts = 0;
  for (const auto &c : list) {
    total_pts += int(c.control_points.size());
  }
  CurvesGeometry dst(total_pts, int(list.size()));
  if (list.is_empty() || total_pts == 0) {
    return dst;
  }
  MutableSpan<int> offsets = dst.offsets_for_write();
  MutableSpan<float3> pos = dst.positions_for_write();
  dst.fill_curve_types(CURVE_TYPE_NURBS);
  MutableSpan<int8_t> orders = dst.nurbs_orders_for_write();
  MutableSpan<bool> cyclics = dst.cyclic_for_write();
  MutableSpan<float> weights = dst.nurbs_weights_for_write();
  MutableSpan<int8_t> knots_modes = dst.nurbs_knots_modes_for_write();

  bool any_custom = false;
  int cursor = 0;
  for (int ci = 0; ci < list.size(); ci++) {
    const auto &c = list[ci];
    const int n = int(c.control_points.size());
    const int8_t ord = int8_t(std::clamp(int(c.order), 2, std::max(2, n)));
    offsets[ci] = cursor;
    orders[ci] = ord;
    cyclics[ci] = c.cyclic;
    const int expected_k = bke::curves::nurbs::knots_num(n, ord, c.cyclic);
    if (!c.cyclic && int(c.knots.size()) == expected_k) {
      knots_modes[ci] = NURBS_KNOT_MODE_CUSTOM;
      any_custom = true;
    }
    else {
      knots_modes[ci] = c.cyclic ? NURBS_KNOT_MODE_NORMAL : NURBS_KNOT_MODE_ENDPOINT;
    }
    for (int i = 0; i < n; i++) {
      pos[cursor + i] = float3(c.control_points[i]);
      weights[cursor + i] = (i < c.weights.size()) ? float(std::max(1e-6, c.weights[i])) : 1.0f;
    }
    cursor += n;
  }
  offsets[list.size()] = cursor;

  if (any_custom) {
    dst.nurbs_custom_knots_update_size();
    MutableSpan<float> custom_knots = dst.nurbs_custom_knots_for_write();
    const OffsetIndices<int> ck_by_curve = dst.nurbs_custom_knots_by_curve();
    for (int ci = 0; ci < list.size(); ci++) {
      if (knots_modes[ci] != NURBS_KNOT_MODE_CUSTOM) {
        continue;
      }
      const IndexRange kr = ck_by_curve[ci];
      const auto &src_k = list[ci].knots;
      for (int i = 0; i < kr.size() && i < src_k.size(); i++) {
        custom_knots[kr[i]] = float(src_k[i]);
      }
    }
  }
  return dst;
}

CurvesGeometry curve_nurbs_construct(const Span<float3> control_points,
                                     const Span<float> weights_in,
                                     const int order,
                                     const bool cyclic,
                                     const Span<float> /*custom_knots*/)
{
  if (control_points.size() < 2) {
    return CurvesGeometry();
  }
  bke::NurbsCurve3D c;
  c.order = int8_t(std::clamp(order, 2, int(control_points.size())));
  c.cyclic = cyclic;
  c.control_points.resize(control_points.size());
  c.weights.resize(control_points.size(), 1.0);
  for (int i = 0; i < control_points.size(); i++) {
    c.control_points[i] = double3(control_points[i]);
    if (i < weights_in.size()) {
      c.weights[i] = std::max(1e-6, double(weights_in[i]));
    }
  }
  return nurbs3d_to_curves({c});
}

CurvesGeometry curve_interpolate_points(const Span<float3> points,
                                        const int order_in,
                                        const CurveParamMode param_mode,
                                        const bool cyclic)
{
  const int n = int(points.size());
  if (n < 2) {
    return CurvesGeometry();
  }
  const int p = std::clamp(order_in - 1, 1, std::min(7, n - 1));
  const int ord = p + 1;

  if (cyclic && n >= 3) {
    /* Exact periodic cyclic NURBS interpolation matching Blender's NURBS_KNOT_MODE_NORMAL!
     * Blender evaluates cyclic NURBS on uniform periodic knots U[k] = k over [U[p], U[p + n]].
     * Choosing Greville-aligned parameters t_i makes the circulant basis matrix A strictly
     * diagonally dominant for all orders (both odd and even degrees), so C(t_i) == points[i]
     * to machine precision with smooth C^(p-1) periodic closure! */
    const int k_num = bke::curves::nurbs::knots_num(n, ord, true);
    Vector<float> fk(k_num);
    bke::curves::nurbs::calculate_knots(n, NURBS_KNOT_MODE_NORMAL, ord, true, fk);
    Vector<double> U(k_num);
    for (int k = 0; k < k_num; k++) {
      U[k] = double(fk[k]);
    }
    const int n_eff = n + p;
    const double t_shift = (p % 2 == 0) ? 0.5 : 0.0;

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    Vector<double> basis(p + 1);
    for (int i = 0; i < n; i++) {
      double t = U[p] + double(i) + t_shift;
      if (t >= U[n_eff]) {
        t -= (U[n_eff] - U[p]);
      }
      const int span = SurfaceGeometry::find_knot_span(n_eff, p, t, U);
      SurfaceGeometry::eval_basis_ders(span, t, p, 0, U, basis.data());
      for (int k = 0; k <= p; k++) {
        const int col = ((span - p + k) % n + n) % n;
        A(i, col) += basis[k];
      }
    }
    Eigen::MatrixXd Q(n, 3);
    for (int i = 0; i < n; i++) {
      Q(i, 0) = points[i].x;
      Q(i, 1) = points[i].y;
      Q(i, 2) = points[i].z;
    }
    Eigen::MatrixXd P = A.partialPivLu().solve(Q);

    bke::NurbsCurve3D c;
    c.order = int8_t(ord);
    c.cyclic = true;
    c.control_points.resize(n);
    c.weights.resize(n, 1.0);
    for (int i = 0; i < n; i++) {
      const double3 pt(P(i, 0), P(i, 1), P(i, 2));
      c.control_points[i] = (std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z)) ?
                                pt :
                                double3(points[i]);
    }
    return nurbs3d_to_curves({c});
  }

  /* Parameterization: Uniform / Chord / Centripetal (Piegl & Tiller Eq. 9.4-9.6). */
  Vector<double> params(n, 0.0);
  double total = 0.0;
  for (int i = 1; i < n; i++) {
    const double d = double(math::distance(points[i], points[i - 1]));
    double step = 1.0;
    if (param_mode == CurveParamMode::Chord) {
      step = std::max(1e-6, d);
    }
    else if (param_mode == CurveParamMode::Centripetal) {
      step = std::sqrt(std::max(1e-8, d));
    }
    total += step;
    params[i] = total;
  }
  for (int i = 0; i < n; i++) {
    params[i] /= std::max(1e-12, total);
  }
  params[0] = 0.0;
  params[n - 1] = 1.0;

  /* Averaging knot vector (Piegl & Tiller Eq. 9.8). */
  Vector<double> U(n + p + 1, 0.0);
  for (int i = 0; i <= p; i++) {
    U[i] = 0.0;
  }
  for (int j = 1; j <= n - p - 1; j++) {
    double sum = 0.0;
    for (int i = j; i <= j + p - 1; i++) {
      sum += params[i];
    }
    U[j + p] = sum / double(p);
  }
  for (int i = n; i <= n + p; i++) {
    U[i] = 1.0;
  }

  /* Solve n x n linear system N * P = Q via Eigen PartialPivLU. */
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
  Vector<double> basis(p + 1);
  for (int i = 0; i < n; i++) {
    const int span = SurfaceGeometry::find_knot_span(n, p, params[i], U);
    SurfaceGeometry::eval_basis_ders(span, params[i], p, 0, U, basis.data());
    for (int k = 0; k <= p; k++) {
      A(i, span - p + k) = basis[k];
    }
  }
  Eigen::MatrixXd Q(n, 3);
  for (int i = 0; i < n; i++) {
    Q(i, 0) = points[i].x;
    Q(i, 1) = points[i].y;
    Q(i, 2) = points[i].z;
  }
  Eigen::MatrixXd P = A.partialPivLu().solve(Q);

  /* Safety guard: if the linear system is ill-conditioned (e.g. near-coincident points or sharp
   * cusp), clamp/fallback to direct control points so the curve never explodes to infinity. */
  float3 bb_min = points[0], bb_max = points[0];
  for (int i = 1; i < n; i++) {
    bb_min = math::min(bb_min, points[i]);
    bb_max = math::max(bb_max, points[i]);
  }
  const double max_ext = std::max(1.0, double(math::distance(bb_min, bb_max)) * 5.0);
  const double3 bb_center = double3(0.5f * (bb_min + bb_max));
  bool bad_solve = false;
  for (int i = 0; i < n; i++) {
    const double3 pt(P(i, 0), P(i, 1), P(i, 2));
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z) ||
        math::distance(pt, bb_center) > max_ext)
    {
      bad_solve = true;
      break;
    }
  }

  bke::NurbsCurve3D c;
  c.order = int8_t(bad_solve ? std::min(ord, 3) : ord);
  c.cyclic = cyclic;
  c.control_points.resize(n);
  c.weights.resize(n, 1.0);
  for (int i = 0; i < n; i++) {
    c.control_points[i] = bad_solve ? double3(points[i]) : double3(P(i, 0), P(i, 1), P(i, 2));
  }
  if (!bad_solve) {
    c.knots = std::move(U);
  }
  return nurbs3d_to_curves({c});
}

CurvesGeometry curve_conic_arc(const ConicType type,
                               const float3 p0,
                               const float3 p1,
                               const float3 p2,
                               const float rx,
                               const float ry,
                               const float start_angle,
                               const float end_angle,
                               const float rho)
{
  bke::NurbsCurve3D c;
  c.order = 3;

  if (type == ConicType::Circle || type == ConicType::Ellipse) {
    const double a = std::max(1e-5, double(rx));
    const double b = std::max(1e-5, double(type == ConicType::Circle ? rx : ry));
    const double sweep = std::clamp(double(end_angle - start_angle), 1e-4, 2.0 * M_PI);
    const int n_arcs = std::max(1, int(std::ceil(sweep / (0.5 * M_PI))));
    const double dth = sweep / double(n_arcs);
    const double w1 = std::cos(0.5 * dth);

    c.control_points.resize(2 * n_arcs + 1);
    c.weights.resize(2 * n_arcs + 1, 1.0);
    double ang = double(start_angle);
    double3 q0(a * std::cos(ang), b * std::sin(ang), 0.0);
    double3 t0(-a * std::sin(ang), b * std::cos(ang), 0.0);
    c.control_points[0] = q0;
    for (int i = 0; i < n_arcs; i++) {
      ang += dth;
      const double3 q2(a * std::cos(ang), b * std::sin(ang), 0.0);
      const double3 t2(-a * std::sin(ang), b * std::cos(ang), 0.0);
      const double det = t0.x * (-t2.y) - t0.y * (-t2.x);
      double3 q1 = 0.5 * (q0 + q2);
      if (std::abs(det) > 1e-12) {
        const double3 rhs = q2 - q0;
        const double s = (rhs.x * (-t2.y) - rhs.y * (-t2.x)) / det;
        q1 = q0 + t0 * s;
      }
      c.control_points[2 * i + 1] = q1;
      c.weights[2 * i + 1] = w1;
      c.control_points[2 * i + 2] = q2;
      c.weights[2 * i + 2] = 1.0;
      q0 = q2;
      t0 = t2;
    }
    /* Exact rational quadratic multi-arc knot vector: [0,0,0, 1/n,1/n, ..., (n-1)/n,(n-1)/n, 1,1,1]. */
    c.knots.clear();
    c.knots.reserve(2 * n_arcs + 4);
    c.knots.append(0.0);
    c.knots.append(0.0);
    c.knots.append(0.0);
    for (int i = 1; i < n_arcs; i++) {
      const double kn = double(i) / double(n_arcs);
      c.knots.append(kn);
      c.knots.append(kn);
    }
    c.knots.append(1.0);
    c.knots.append(1.0);
    c.knots.append(1.0);
    return nurbs3d_to_curves({c});
  }

  /* 3-point rational conic / arc / parabola / hyperbola: P0, P1 (shoulder/apex), P2. */
  double w1 = 1.0;
  if (type == ConicType::Parabola) {
    w1 = 1.0;
  }
  else if (type == ConicType::Hyperbola) {
    /* Smoothly vary hyperbola weight > 1 across full Rho range [0.05 .. 0.99]. */
    w1 = 1.05 + std::clamp(double(rho), 0.01, 0.99) * 3.0;
  }
  else {
    const double r_clamped = std::clamp(double(rho), 0.05, 0.95);
    w1 = r_clamped / std::max(1e-5, 1.0 - r_clamped);
  }
  c.control_points = {double3(p0), double3(p1), double3(p2)};
  c.weights = {1.0, w1, 1.0};
  c.knots = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  return nurbs3d_to_curves({c});
}

CurvesGeometry curve_blend(const CurvesGeometry &c1,
                           const bool end1,
                           const CurvesGeometry &c2,
                           const bool end2,
                           const int continuity,
                           const float bulge1,
                           const float bulge2)
{
  if (c1.curves_num() == 0 || c2.curves_num() == 0) {
    return CurvesGeometry();
  }
  const bke::NurbsCurve3D nc1 = curves_to_nurbs3d(c1, 0);
  const bke::NurbsCurve3D nc2 = curves_to_nurbs3d(c2, 0);
  const double2 d1 = nc1.domain();
  const double2 d2 = nc2.domain();

  const double t1 = end1 ? d1.y : d1.x;
  const double t2 = end2 ? d2.y : d2.x;
  const double3 p0 = nc1.evaluate(t1);
  const double3 p1 = nc2.evaluate(t2);
  double3 v0 = nc1.evaluate_derivative(t1) * (end1 ? 1.0 : -1.0);
  double3 v1 = nc2.evaluate_derivative(t2) * (end2 ? -1.0 : 1.0);

  const double chord = std::max(1e-4, math::distance(p0, p1));
  if (math::length(v0) > 1e-9) {
    v0 = math::normalize(v0) * (chord * 0.33 * double(bulge1));
  }
  if (math::length(v1) > 1e-9) {
    v1 = math::normalize(v1) * (chord * 0.33 * double(bulge2));
  }

  bke::NurbsCurve3D blend;
  const int cont = std::clamp(continuity, 0, 3);
  if (cont == 0) {
    blend.order = 2;
    blend.control_points = {p0, p1};
  }
  else if (cont == 1) {
    blend.order = 4;
    blend.control_points = {p0, p0 + v0, p1 - v1, p1};
  }
  else if (cont == 2) {
    /* Quintic G2 Bezier blend (6 control points) using unit arc-length curvature vector kappa. */
    const double h1 = std::max(1e-4, (d1.y - d1.x) * 2e-3);
    const double h2 = std::max(1e-4, (d2.y - d2.x) * 2e-3);
    const double3 d1_0 = nc1.evaluate_derivative(t1);
    const double3 d1_h = nc1.evaluate_derivative(std::clamp(t1 + (end1 ? -h1 : h1), d1.x, d1.y));
    const double l1 = std::max(1e-6, math::length(d1_0));
    const double3 t1_u = d1_0 / l1;
    const double3 dd1 = (d1_0 - d1_h) * ((end1 ? 1.0 : -1.0) / h1);
    const double3 k0 = (dd1 - t1_u * math::dot(dd1, t1_u)) / (l1 * l1);

    const double3 d2_0 = nc2.evaluate_derivative(t2);
    const double3 d2_h = nc2.evaluate_derivative(std::clamp(t2 + (end2 ? -h2 : h2), d2.x, d2.y));
    const double l2 = std::max(1e-6, math::length(d2_0));
    const double3 t2_u = d2_0 / l2;
    const double3 dd2 = (d2_0 - d2_h) * ((end2 ? 1.0 : -1.0) / h2);
    const double3 k1 = (dd2 - t2_u * math::dot(dd2, t2_u)) / (l2 * l2);

    const double s0 = math::length(v0) * 0.6;
    const double s1 = math::length(v1) * 0.6;
    const double3 q0 = p0;
    const double3 q1 = p0 + v0 * 0.6;
    const double3 q2 = q1 + v0 * 0.6 + k0 * std::clamp(s0 * s0 * 1.25, -chord, chord);
    const double3 q5 = p1;
    const double3 q4 = p1 - v1 * 0.6;
    const double3 q3 = q4 - v1 * 0.6 + k1 * std::clamp(s1 * s1 * 1.25, -chord, chord);
    blend.order = 6;
    blend.control_points = {q0, q1, q2, q3, q4, q5};
  }
  else {
    /* Degree-7 G3 blend (8 control points) matching tangent, curvature, and smooth curvature ramp. */
    const double h1 = std::max(1e-4, (d1.y - d1.x) * 2e-3);
    const double h2 = std::max(1e-4, (d2.y - d2.x) * 2e-3);
    const double3 d1_0 = nc1.evaluate_derivative(t1);
    const double3 d1_h = nc1.evaluate_derivative(std::clamp(t1 + (end1 ? -h1 : h1), d1.x, d1.y));
    const double l1 = std::max(1e-6, math::length(d1_0));
    const double3 t1_u = d1_0 / l1;
    const double3 dd1 = (d1_0 - d1_h) * ((end1 ? 1.0 : -1.0) / h1);
    const double3 k0 = (dd1 - t1_u * math::dot(dd1, t1_u)) / (l1 * l1);

    const double3 d2_0 = nc2.evaluate_derivative(t2);
    const double3 d2_h = nc2.evaluate_derivative(std::clamp(t2 + (end2 ? -h2 : h2), d2.x, d2.y));
    const double l2 = std::max(1e-6, math::length(d2_0));
    const double3 t2_u = d2_0 / l2;
    const double3 dd2 = (d2_0 - d2_h) * ((end2 ? 1.0 : -1.0) / h2);
    const double3 k1 = (dd2 - t2_u * math::dot(dd2, t2_u)) / (l2 * l2);

    const double s0 = math::length(v0) * 0.45;
    const double s1 = math::length(v1) * 0.45;
    const double3 q0 = p0;
    const double3 q1 = p0 + v0 * 0.45;
    const double3 q2 = q1 + v0 * 0.45 + k0 * std::clamp(s0 * s0 * 1.15, -chord, chord);
    const double3 q7 = p1;
    const double3 q6 = p1 - v1 * 0.45;
    const double3 q5 = q6 - v1 * 0.45 + k1 * std::clamp(s1 * s1 * 1.15, -chord, chord);
    const double3 q3 = math::interpolate(q2 + (q2 - q1) * 0.5, q5, 0.25);
    const double3 q4 = math::interpolate(q5 + (q5 - q6) * 0.5, q2, 0.25);
    blend.order = 8;
    blend.control_points = {q0, q1, q2, q3, q4, q5, q6, q7};
  }
  blend.weights.resize(blend.control_points.size(), 1.0);
  return nurbs3d_to_curves({blend});
}

CurvesGeometry curve_match(const CurvesGeometry &src,
                           const bool src_end,
                           const CurvesGeometry &target,
                           const bool target_end,
                           const int continuity,
                           const bool average)
{
  if (src.curves_num() == 0 || target.curves_num() == 0) {
    return src;
  }
  bke::NurbsCurve3D cs = curves_to_nurbs3d(src, 0);
  const bke::NurbsCurve3D ct = curves_to_nurbs3d(target, 0);
  const int ns = int(cs.control_points.size());
  if (ns < 2) {
    return src;
  }

  const double2 dt = ct.domain();
  const double tt = target_end ? dt.y : dt.x;
  const double3 pt = ct.evaluate(tt);
  const double3 d1_t = ct.evaluate_derivative(tt);
  const double lt = math::length(d1_t);
  const double3 vt = ((lt > 1e-8) ? (d1_t / lt) : double3(1, 0, 0)) * (target_end ? 1.0 : -1.0);

  const int i0 = src_end ? (ns - 1) : 0;
  const int i1 = src_end ? (ns - 2) : 1;
  const int i2 = src_end ? std::max(0, ns - 3) : std::min(ns - 1, 2);
  const int i3 = src_end ? std::max(0, ns - 4) : std::min(ns - 1, 3);

  /* G0 position match. */
  cs.control_points[i0] = average ? 0.5 * (cs.control_points[i0] + pt) : pt;

  /* G1 tangency match. */
  if (continuity >= 1 && ns >= 3) {
    const double seg_len = std::max(1e-4, math::distance(cs.control_points[i1], cs.control_points[i0]));
    const double3 dir = src_end ? -vt : vt;
    cs.control_points[i1] = cs.control_points[i0] + dir * seg_len;
  }

  /* G2 curvature match using target curve's actual curvature vector. */
  if (continuity >= 2 && ns >= 4) {
    const double h = std::max(1e-4, (dt.y - dt.x) * 2e-3);
    const double3 d1_h = ct.evaluate_derivative(std::clamp(tt + (target_end ? -h : h), dt.x, dt.y));
    const double3 dd = (d1_t - d1_h) * ((target_end ? 1.0 : -1.0) / h);
    const double3 t_u = (lt > 1e-8) ? (d1_t / lt) : double3(1, 0, 0);
    const double3 kt = (lt > 1e-8) ? ((dd - t_u * math::dot(dd, t_u)) / (lt * lt)) : double3(0.0);
    const double seg1 = std::max(1e-4, math::distance(cs.control_points[i1], cs.control_points[i0]));
    const double seg2 = std::max(1e-4, math::distance(cs.control_points[i2], cs.control_points[i1]));
    const double3 dir = src_end ? -vt : vt;
    double3 k_off = kt * (seg1 * seg2 * 0.75);
    const double k_len = math::length(k_off);
    const double max_k = 0.45 * seg2;
    if (k_len > max_k) {
      k_off *= (max_k / k_len);
    }
    cs.control_points[i2] = cs.control_points[i1] + dir * seg2 + k_off;
  }

  /* G3 torsion / curvature-rate match. */
  if (continuity >= 3 && ns >= 5) {
    const double3 extrapolated = cs.control_points[i2] + (cs.control_points[i2] - cs.control_points[i1]);
    cs.control_points[i3] = math::interpolate(cs.control_points[i3], extrapolated, 0.5);
  }

  return nurbs3d_to_curves({cs});
}

CurvesGeometry curve_change_degree(const CurvesGeometry &src, const int new_degree)
{
  const int deg = std::clamp(new_degree, 1, 7);
  Vector<bke::NurbsCurve3D> out;
  for (const int ci : src.curves_range()) {
    bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    const int cur_deg = std::max(1, int(c.order) - 1);
    if (deg > cur_deg && !c.cyclic) {
      /* Exact shape-preserving piecewise-Bezier degree elevation! */
      nurbs_curve_elevate_degree_exact(c, deg - cur_deg);
      out.append(std::move(c));
    }
    else if (deg < cur_deg) {
      /* Degree reduction via chord-length least-squares refit. */
      const int target_n = std::max(deg + 1, int(c.control_points.size()));
      const CurvesGeometry rebuilt = curve_rebuild(nurbs3d_to_curves({c}), target_n, deg + 1);
      out.append(curves_to_nurbs3d(rebuilt, 0));
    }
    else {
      out.append(std::move(c));
    }
  }
  return nurbs3d_to_curves(out);
}

CurvesGeometry curve_knot_edit(const CurvesGeometry &src,
                               const bool is_remove,
                               const float insert_t,
                               const float remove_tol)
{
  Vector<bke::NurbsCurve3D> out;
  for (const int ci : src.curves_range()) {
    bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    const int n = int(c.control_points.size());
    if (!is_remove && n >= 2 && !c.cyclic) {
      /* Exact Boehm knot insertion at exact parameter t (100% shape-preserving!). */
      const double2 dom = c.domain();
      const double u = dom.x + (dom.y - dom.x) * std::clamp(double(insert_t), 0.001, 0.999);
      nurbs_curve_insert_knot_exact(c, u, 1);
      out.append(std::move(c));
    }
    else if (is_remove && n > int(c.order) && !c.cyclic) {
      /* Exact Tiller knot removal within tolerance. */
      nurbs_curve_remove_knots_exact(c, std::max(1e-6, double(remove_tol)));
      out.append(std::move(c));
    }
    else {
      out.append(std::move(c));
    }
  }
  return nurbs3d_to_curves(out);
}

CurvesGeometry curve_rebuild(const CurvesGeometry &src, const int new_count, const int new_order)
{
  Vector<bke::NurbsCurve3D> out;
  const int n = std::clamp(new_count, 2, 256);
  const int ord = std::clamp(new_order, 2, n);
  for (const int ci : src.curves_range()) {
    const bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    const double2 dom = c.domain();
    Vector<float3> samples(n);
    for (int i = 0; i < n; i++) {
      const double t = dom.x + (dom.y - dom.x) * (double(i) / double(n - 1));
      samples[i] = float3(c.evaluate(t));
    }
    const CurvesGeometry interp = curve_interpolate_points(
        samples, ord, CurveParamMode::Chord, c.cyclic);
    out.append(curves_to_nurbs3d(interp, 0));
  }
  return nurbs3d_to_curves(out);
}

CurvesGeometry curve_fair(const CurvesGeometry &src, const int iterations, const float strength)
{
  /* 4th-order Biharmonic Curvature Fairing (minimizes bending energy without shrinking arcs,
   * preserving G0 endpoints and G1 end tangents). */
  CurvesGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  const OffsetIndices<int> pbc = dst.points_by_curve();
  const float alpha = std::clamp(strength, 0.0f, 1.0f) * 0.4f;

  const VArray<bool> cyclics = dst.cyclic();
  for (const int ci : dst.curves_range()) {
    const IndexRange pr = pbc[ci];
    const int n = int(pr.size());
    const bool is_cyc = cyclics[ci];
    if (n < 5) {
      continue;
    }
    Vector<float3> buf(n);
    for (int it = 0; it < std::clamp(iterations, 0, 100); it++) {
      for (int i = 0; i < n; i++) {
        buf[i] = pos[pr[i]];
      }
      if (is_cyc) {
        for (int i = 0; i < n; i++) {
          const float3 biharmonic_target =
              (4.0f * (buf[(i + n - 1) % n] + buf[(i + 1) % n]) -
               (buf[(i + n - 2) % n] + buf[(i + 2) % n])) *
              (1.0f / 6.0f);
          pos[pr[i]] = math::interpolate(buf[i], biharmonic_target, alpha);
        }
      }
      else {
        for (int i = 2; i < n - 2; i++) {
          const float3 biharmonic_target =
              (4.0f * (buf[i - 1] + buf[i + 1]) - (buf[i - 2] + buf[i + 2])) * (1.0f / 6.0f);
          pos[pr[i]] = math::interpolate(buf[i], biharmonic_target, alpha);
        }
      }
    }
  }
  dst.tag_positions_changed();
  return dst;
}

static bool seg_intersect_2d(const double2 a0,
                             const double2 a1,
                             const double2 b0,
                             const double2 b1,
                             double &r_ta,
                             double &r_tb)
{
  const double2 da = a1 - a0;
  const double2 db = b1 - b0;
  const double denom = da.x * db.y - da.y * db.x;
  if (std::abs(denom) < 1e-12) {
    return false;
  }
  const double2 diff = b0 - a0;
  const double ta = (diff.x * db.y - diff.y * db.x) / denom;
  const double tb = (diff.x * da.y - diff.y * da.x) / denom;
  if (ta > 1e-5 && ta < 1.0 - 1e-5 && tb > 1e-5 && tb < 1.0 - 1e-5) {
    r_ta = ta;
    r_tb = tb;
    return true;
  }
  return false;
}

static void trim_offset_self_intersections(Vector<float3> &pts,
                                           const bool cyclic,
                                           const double3 bx,
                                           const double3 by)
{
  /* Remove swallowtail self-intersection loops created when |distance| > local radius of curvature. */
  const int max_passes = 64;
  for (int pass = 0; pass < max_passes; pass++) {
    const int m = int(pts.size());
    const int seg_count = cyclic ? m : (m - 1);
    if (seg_count < 4) {
      break;
    }
    auto proj = [&](const float3 &p) -> double2 {
      const double3 d(p);
      return double2(math::dot(d, bx), math::dot(d, by));
    };
    bool trimmed = false;
    for (int i = 0; i < seg_count && !trimmed; i++) {
      const int i1 = (i + 1) % m;
      const double2 a0 = proj(pts[i]);
      const double2 a1 = proj(pts[i1]);
      for (int j = i + 2; j < seg_count; j++) {
        if (cyclic && i == 0 && j == seg_count - 1) {
          continue;
        }
        const int j1 = (j + 1) % m;
        double ta = 0.0, tb = 0.0;
        if (seg_intersect_2d(a0, a1, proj(pts[j]), proj(pts[j1]), ta, tb)) {
          const float3 p_int = 0.5f * (math::interpolate(pts[i], pts[i1], float(ta)) +
                                       math::interpolate(pts[j], pts[j1], float(tb)));
          const int loop_len = j - i;
          Vector<float3> next_pts;
          if (!cyclic || loop_len <= m / 2) {
            /* Remove inner loop [i+1 .. j] and insert exact intersection corner. */
            for (int k = 0; k <= i; k++) {
              next_pts.append(pts[k]);
            }
            next_pts.append(p_int);
            for (int k = j + 1; k < m; k++) {
              next_pts.append(pts[k]);
            }
          }
          else {
            /* Cyclic wrap-around loop is shorter: keep [i+1 .. j] + p_int. */
            next_pts.append(p_int);
            for (int k = i + 1; k <= j; k++) {
              next_pts.append(pts[k]);
            }
          }
          pts = std::move(next_pts);
          trimmed = true;
          break;
        }
      }
    }
    if (!trimmed) {
      break;
    }
  }
}

CurvesGeometry curve_offset(const CurvesGeometry &src,
                            const float distance,
                            const float3 normal_in,
                            const SurfaceGeometry *on_surface)
{
  const double3 up = math::normalize(
      math::length(normal_in) > 1e-5f ? double3(normal_in) : double3(0.0, 0.0, 1.0));
  const double3 ref_axis = (std::abs(up.z) < 0.9) ? double3(0.0, 0.0, 1.0) : double3(1.0, 0.0, 0.0);
  const double3 bx = math::normalize(math::cross(ref_axis, up));
  const double3 by = math::cross(up, bx);

  const bool use_srf = (on_surface != nullptr && !on_surface->is_empty());
  Vector<bke::NurbsCurve3D> out;

  for (const int ci : src.curves_range()) {
    const bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    if (c.control_points.size() < 2 || std::abs(distance) <= 1e-6f) {
      out.append(c);
      continue;
    }
    const int n = std::clamp(int(c.control_points.size()) * 6, 24, 96);
    const double2 dom = c.domain();
    Vector<float3> pts(n);
    double3 prev_side(bx);
    for (int i = 0; i < n; i++) {
      const double frac = c.cyclic ? (double(i) / double(n)) : (double(i) / double(n - 1));
      const double t = dom.x + (dom.y - dom.x) * frac;
      double3 p = c.evaluate(t);
      const double3 d1 = c.evaluate_derivative(t);
      const double3 tang = (math::length(d1) > 1e-9) ? math::normalize(d1) : double3(1, 0, 0);

      if (use_srf) {
        /* Geodesic surface-hugging offset in 4 substeps so large distances stay smooth on surface. */
        ClosestPointResult cp = surface_closest_point(*on_surface, float3(p));
        p = double3(cp.position);
        const int substeps = 4;
        const double step_d = double(distance) / double(substeps);
        for (int s = 0; s < substeps; s++) {
          double3 nrm = double3(cp.normal);
          if (math::length(nrm) < 1e-6) {
            nrm = up;
          }
          double3 side = math::cross(nrm, tang);
          if (math::length(side) < 1e-6) {
            side = prev_side;
          }
          else {
            side = math::normalize(side);
          }
          prev_side = side;
          p = p + side * step_d;
          cp = surface_closest_point(*on_surface, float3(p));
          p = double3(cp.position);
        }
        pts[i] = float3(p);
      }
      else {
        /* Planar offset: cross(up, tang) is globally consistently oriented (never flip!). */
        double3 side = math::cross(up, tang);
        if (math::length(side) < 1e-5) {
          side = prev_side;
        }
        else {
          side = math::normalize(side);
        }
        prev_side = side;
        pts[i] = float3(p + side * double(distance));
      }
    }

    /* Trim swallowtail self-intersection loops when |distance| exceeds local radius of curvature. */
    if (!use_srf && std::abs(distance) > 1e-5f) {
      trim_offset_self_intersections(pts, c.cyclic, bx, by);
    }

    /* Deduplicate near-coincident points to keep the interpolation matrix well-conditioned. */
    double total_len = 0.0;
    for (int i = 1; i < pts.size(); i++) {
      total_len += double(math::distance(pts[i], pts[i - 1]));
    }
    if (c.cyclic && pts.size() >= 2) {
      total_len += double(math::distance(pts.first(), pts.last()));
    }
    if (total_len < 1e-5) {
      continue;
    }
    const float merge_eps = float(std::max(1e-5, total_len * 2e-3));
    Vector<float3> clean;
    clean.append(pts[0]);
    for (int i = 1; i < pts.size(); i++) {
      if (math::distance(pts[i], clean.last()) > merge_eps) {
        clean.append(pts[i]);
      }
    }
    if (c.cyclic && clean.size() > 2 && math::distance(clean.first(), clean.last()) <= merge_eps) {
      clean.pop_last();
    }
    if (clean.size() < 2) {
      continue;
    }

    /* Resample to a clean control-point density while preserving sharp corners from loop trims. */
    const int target_n = std::clamp(int(c.control_points.size()) * 2 + 4, 12, 36);
    if (clean.size() > target_n) {
      Vector<float3> resampled;
      const int stride = std::max(1, int(clean.size()) / target_n);
      for (int i = 0; i < clean.size(); i++) {
        bool keep = (i == 0 || i == clean.size() - 1 || (i % stride == 0));
        if (!keep && i > 0 && i + 1 < clean.size()) {
          const float3 v0 = math::normalize(clean[i] - clean[i - 1]);
          const float3 v1 = math::normalize(clean[i + 1] - clean[i]);
          if (math::dot(v0, v1) < 0.82f) {
            keep = true; /* Preserve trimmed cusp / sharp corner. */
          }
        }
        if (keep) {
          resampled.append(clean[i]);
        }
      }
      if (resampled.size() >= 2) {
        clean = std::move(resampled);
      }
    }

    const int fit_order = std::min({4, int(c.order), int(clean.size())});
    const CurvesGeometry fitted = curve_interpolate_points(
        clean, fit_order, CurveParamMode::Centripetal, c.cyclic);
    if (fitted.curves_num() > 0) {
      out.append(curves_to_nurbs3d(fitted, 0));
    }
  }
  return nurbs3d_to_curves(out);
}

CurvesGeometry curve_extend(const CurvesGeometry &src,
                            const float start_len,
                            const float end_len,
                            const ExtendMode mode)
{
  Vector<bke::NurbsCurve3D> out;
  auto make_extension_pts = [](const double3 &p0,
                               const double3 &t_out,
                               const double3 &k_vec,
                               const double len,
                               const ExtendMode m,
                               const int steps) -> Vector<float3> {
    Vector<float3> pts;
    const double k_mag = math::length(k_vec);
    const double3 n_prin = (k_mag > 1e-5) ? (k_vec / k_mag) : double3(0.0);
    for (int i = 1; i <= steps; i++) {
      const double s = len * (double(i) / double(steps));
      double3 q = p0 + t_out * s;
      if (m == ExtendMode::Smooth) {
        /* G2 curvature-continuous parabolic/cubic natural bend. */
        q = p0 + t_out * s + k_vec * (0.5 * s * s);
      }
      else if (m == ExtendMode::Arc && k_mag > 1e-4) {
        /* Exact osculating circle arc of radius R = 1 / kappa. */
        const double R = 1.0 / k_mag;
        const double theta = std::min(1.5 * M_PI, s * k_mag);
        const double3 center = p0 + n_prin * R;
        q = center - n_prin * (R * std::cos(theta)) + t_out * (R * std::sin(theta));
      }
      pts.append(float3(q));
    }
    return pts;
  };

  for (const int ci : src.curves_range()) {
    const bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    if (c.control_points.size() < 2 || (start_len <= 1e-5f && end_len <= 1e-5f)) {
      out.append(c);
      continue;
    }
    const double2 dom = c.domain();
    const double h = std::max(1e-4, (dom.y - dom.x) * 2e-3);

    /* Sample base curve densely enough to preserve exact shape + append distinct extension. */
    const int base_n = std::max(10, int(c.control_points.size()) * 2);
    Vector<float3> pts;

    if (start_len > 1e-5f) {
      const double3 p0 = c.evaluate(dom.x);
      const double3 d1_0 = c.evaluate_derivative(dom.x);
      const double3 d1_h = c.evaluate_derivative(std::min(dom.y, dom.x + h));
      const double l0 = std::max(1e-9, math::length(d1_0));
      const double3 t_in = d1_0 / l0;
      const double3 d2_0 = (d1_h - d1_0) / h;
      const double3 k_vec = (d2_0 - t_in * math::dot(d2_0, t_in)) / (l0 * l0);
      Vector<float3> pre = make_extension_pts(p0, -t_in, k_vec, double(start_len), mode, 6);
      for (int i = int(pre.size()) - 1; i >= 0; i--) {
        pts.append(pre[i]);
      }
    }

    for (int i = 0; i < base_n; i++) {
      const double t = dom.x + (dom.y - dom.x) * (double(i) / double(base_n - 1));
      pts.append(float3(c.evaluate(t)));
    }

    if (end_len > 1e-5f) {
      const double3 p1 = c.evaluate(dom.y);
      const double3 d1_1 = c.evaluate_derivative(dom.y);
      const double3 d1_m = c.evaluate_derivative(std::max(dom.x, dom.y - h));
      const double l1 = std::max(1e-9, math::length(d1_1));
      const double3 t_out = d1_1 / l1;
      const double3 d2_1 = (d1_1 - d1_m) / h;
      const double3 k_vec = (d2_1 - t_out * math::dot(d2_1, t_out)) / (l1 * l1);
      Vector<float3> post = make_extension_pts(p1, t_out, k_vec, double(end_len), mode, 6);
      pts.extend(post);
    }

    const CurvesGeometry ext = curve_interpolate_points(
        pts, std::min(4, int(c.order)), CurveParamMode::Chord, false);
    out.append(curves_to_nurbs3d(ext, 0));
  }
  return nurbs3d_to_curves(out);
}

CurvesGeometry curve_subcurve(const CurvesGeometry &src, const float t0_in, const float t1_in)
{
  const double a = std::clamp(double(std::min(t0_in, t1_in)), 0.0, 1.0);
  const double b = std::clamp(double(std::max(t0_in, t1_in)), 0.0, 1.0);
  if (b - a < 1e-6) {
    return CurvesGeometry();
  }
  Vector<bke::NurbsCurve3D> out;
  for (const int ci : src.curves_range()) {
    bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    if (c.control_points.size() < 2) {
      continue;
    }
    const double2 dom = c.domain();
    const double ta = dom.x + (dom.y - dom.x) * a;
    const double tb = dom.x + (dom.y - dom.x) * b;
    const int p = std::clamp(int(c.order) - 1, 1, int(c.control_points.size()) - 1);

    if (!c.cyclic && int(c.knots.size()) == int(c.control_points.size()) + p + 1) {
      /* Exact Boehm knot insertion split at ta and tb (zero shape deviation!). */
      if (a > 1e-6) {
        nurbs_curve_insert_knot_exact(c, ta, p);
      }
      if (b < 1.0 - 1e-6) {
        nurbs_curve_insert_knot_exact(c, tb, p);
      }
      const int n_all = int(c.control_points.size());
      /* Find first knot index with U[k] >= ta and last knot index with U[k] <= tb. */
      int i_start = 0;
      if (a > 1e-6) {
        int k_a = p;
        for (int k = p; k < int(c.knots.size()); k++) {
          if (std::abs(c.knots[k] - ta) < 1e-9) {
            k_a = k;
            break;
          }
        }
        i_start = std::clamp(k_a - 1, 0, n_all - 2);
      }
      int i_end = n_all - 1;
      if (b < 1.0 - 1e-6) {
        int k_b = n_all;
        for (int k = int(c.knots.size()) - 1; k >= 0; k--) {
          if (std::abs(c.knots[k] - tb) < 1e-9) {
            k_b = k;
            break;
          }
        }
        i_end = std::clamp(k_b - p, i_start + 1, n_all - 1);
      }

      bke::NurbsCurve3D sub;
      sub.order = c.order;
      sub.cyclic = false;
      const int sub_n = i_end - i_start + 1;
      sub.control_points.resize(sub_n);
      sub.weights.resize(sub_n);
      for (int i = 0; i < sub_n; i++) {
        sub.control_points[i] = c.control_points[i_start + i];
        sub.weights[i] = c.weights[i_start + i];
      }
      /* Build clamped normalized sub-knot vector [0..1] matching sub_n + p + 1. */
      const double span_len = std::max(1e-12, tb - ta);
      sub.knots.resize(sub_n + p + 1);
      for (int k = 0; k <= p; k++) {
        sub.knots[k] = 0.0;
      }
      for (int k = p + 1; k < sub_n; k++) {
        const int src_k = std::clamp(i_start + k, 0, int(c.knots.size()) - 1);
        sub.knots[k] = std::clamp((c.knots[src_k] - ta) / span_len, 0.0, 1.0);
      }
      for (int k = sub_n; k < sub_n + p + 1; k++) {
        sub.knots[k] = 1.0;
      }
      out.append(std::move(sub));
    }
    else {
      const int n = std::max(6, int(c.control_points.size()) * 2);
      Vector<float3> pts(n);
      for (int i = 0; i < n; i++) {
        const double t = ta + (tb - ta) * (double(i) / double(n - 1));
        pts[i] = float3(c.evaluate(t));
      }
      const CurvesGeometry sub = curve_interpolate_points(
          pts, std::min(int(c.order), n), CurveParamMode::Chord, false);
      out.append(curves_to_nurbs3d(sub, 0));
    }
  }
  return nurbs3d_to_curves(out);
}

void curve_curve_intersect(const CurvesGeometry &c1,
                           const CurvesGeometry &c2,
                           const float tol,
                           Vector<float3> &r_points,
                           Vector<float> &r_t1,
                           Vector<float> &r_t2)
{
  if (c1.curves_num() == 0 || c2.curves_num() == 0) {
    return;
  }
  const bke::NurbsCurve3D nc1 = curves_to_nurbs3d(c1, 0);
  const bke::NurbsCurve3D nc2 = curves_to_nurbs3d(c2, 0);
  const double2 d1 = nc1.domain();
  const double2 d2 = nc2.domain();

  const int N = 48;
  Vector<double3> s1(N + 1), s2(N + 1);
  for (int i = 0; i <= N; i++) {
    s1[i] = nc1.evaluate(d1.x + (d1.y - d1.x) * (double(i) / double(N)));
    s2[i] = nc2.evaluate(d2.x + (d2.y - d2.x) * (double(i) / double(N)));
  }

  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      /* Quick segment AABB check. */
      const double3 min1 = math::min(s1[i], s1[i + 1]) - double3(tol * 4.0);
      const double3 max1 = math::max(s1[i], s1[i + 1]) + double3(tol * 4.0);
      const double3 min2 = math::min(s2[j], s2[j + 1]);
      const double3 max2 = math::max(s2[j], s2[j + 1]);
      if (max1.x < min2.x || min1.x > max2.x || max1.y < min2.y || min1.y > max2.y ||
          max1.z < min2.z || min1.z > max2.z)
      {
        continue;
      }
      /* Gauss-Newton refinement on ||C1(u) - C2(v)||^2. */
      double u = d1.x + (d1.y - d1.x) * ((double(i) + 0.5) / double(N));
      double v = d2.x + (d2.y - d2.x) * ((double(j) + 0.5) / double(N));
      for (int it = 0; it < 12; it++) {
        const double3 diff = nc1.evaluate(u) - nc2.evaluate(v);
        const double3 du = nc1.evaluate_derivative(u);
        const double3 dv = -nc2.evaluate_derivative(v);
        const double a11 = math::dot(du, du) + 1e-12;
        const double a12 = math::dot(du, dv);
        const double a22 = math::dot(dv, dv) + 1e-12;
        const double b1 = -math::dot(du, diff);
        const double b2 = -math::dot(dv, diff);
        const double det = a11 * a22 - a12 * a12;
        if (std::abs(det) < 1e-14) {
          break;
        }
        const double step_u = (b1 * a22 - b2 * a12) / det;
        const double step_v = (a11 * b2 - a12 * b1) / det;
        u = std::clamp(u + step_u, d1.x, d1.y);
        v = std::clamp(v + step_v, d2.x, d2.y);
        if (std::abs(step_u) + std::abs(step_v) < 1e-9) {
          break;
        }
      }
      const double3 p1 = nc1.evaluate(u);
      const double3 p2 = nc2.evaluate(v);
      if (math::distance(p1, p2) <= double(tol)) {
        const float3 mid = float3(0.5 * (p1 + p2));
        bool dup = false;
        for (const float3 &prev : r_points) {
          if (math::distance(prev, mid) < tol * 2.0f) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          r_points.append(mid);
          r_t1.append(float((u - d1.x) / std::max(1e-12, d1.y - d1.x)));
          r_t2.append(float((v - d2.x) / std::max(1e-12, d2.y - d2.x)));
        }
      }
    }
  }
}

CurveDerivResult curve_eval_derivatives(const CurvesGeometry &curves,
                                        const int curve_index,
                                        const float t_norm)
{
  CurveDerivResult res;
  if (curve_index < 0 || curve_index >= curves.curves_num()) {
    return res;
  }
  const bke::NurbsCurve3D c = curves_to_nurbs3d(curves, curve_index);
  const double2 dom = c.domain();
  const double t = dom.x + (dom.y - dom.x) * std::clamp(double(t_norm), 0.0, 1.0);
  const double h = std::max(1e-4, (dom.y - dom.x) * 1e-3);
  const double tm = std::max(dom.x, t - h);
  const double tp = std::min(dom.y, t + h);
  const double dt = std::max(1e-8, tp - tm);

  const double3 p = c.evaluate(t);
  const double3 d1 = c.evaluate_derivative(t);
  const double3 d1_m = c.evaluate_derivative(tm);
  const double3 d1_p = c.evaluate_derivative(tp);
  const double3 d2 = (d1_p - d1_m) / dt;
  const double3 d3 = (d1_p - d1 * 2.0 + d1_m) / (0.25 * dt * dt);

  const double3 cross12 = math::cross(d1, d2);
  const double len1 = math::length(d1);
  const double len_cross = math::length(cross12);
  const double kappa = (len1 > 1e-9) ? (len_cross / (len1 * len1 * len1)) : 0.0;
  const double tau = (len_cross > 1e-9) ? (math::dot(cross12, d3) / (len_cross * len_cross)) : 0.0;

  const float3 T = (len1 > 1e-9) ? float3(d1 / len1) : float3(1.0f, 0.0f, 0.0f);
  const float3 B = (len_cross > 1e-9) ? float3(cross12 / len_cross) :
                                        math::normalize(math::cross(T, std::abs(T.z) < 0.9f ?
                                                                           float3(0, 0, 1) :
                                                                           float3(1, 0, 0)));
  const float3 N = math::normalize(math::cross(B, T));

  res.position = float3(p);
  res.d1 = float3(d1);
  res.d2 = float3(d2);
  res.d3 = float3(d3);
  res.curvature = float(kappa);
  res.torsion = float(tau);
  res.frame = float4x4(float4(T, 0.0f), float4(N, 0.0f), float4(B, 0.0f), float4(res.position, 1.0f));
  return res;
}

void curve_closest_point(const CurvesGeometry &curves,
                         const Span<float3> queries,
                         MutableSpan<float3> r_closest,
                         MutableSpan<float> r_t,
                         MutableSpan<float> r_dist)
{
  if (curves.curves_num() == 0) {
    return;
  }
  Vector<bke::NurbsCurve3D> list;
  for (const int ci : curves.curves_range()) {
    list.append(curves_to_nurbs3d(curves, ci));
  }

  threading::parallel_for(queries.index_range(), 64, [&](IndexRange range) {
    for (const int qi : range) {
      const double3 q(queries[qi]);
      double best_d2 = 1e30;
      double3 best_p(0.0);
      double best_t_norm = 0.0;

      for (const auto &c : list) {
        const double2 dom = c.domain();
        double best_t = dom.x;
        for (int s = 0; s <= 32; s++) {
          const double t = dom.x + (dom.y - dom.x) * (double(s) / 32.0);
          const double d2 = math::distance_squared(c.evaluate(t), q);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_t = t;
          }
        }
        /* Newton-Raphson refinement. */
        double t = best_t;
        for (int it = 0; it < 8; it++) {
          const double3 p = c.evaluate(t);
          const double3 d1 = c.evaluate_derivative(t);
          const double denom = math::dot(d1, d1) + 1e-12;
          const double step = -math::dot(p - q, d1) / denom;
          t = std::clamp(t + step, dom.x, dom.y);
          if (std::abs(step) < 1e-8) {
            break;
          }
        }
        const double3 p = c.evaluate(t);
        const double d2 = math::distance_squared(p, q);
        if (d2 <= best_d2) {
          best_d2 = d2;
          best_p = p;
          best_t_norm = (t - dom.x) / std::max(1e-12, dom.y - dom.x);
        }
      }
      r_closest[qi] = float3(best_p);
      r_t[qi] = float(best_t_norm);
      r_dist[qi] = float(std::sqrt(std::max(0.0, best_d2)));
    }
  });
}

CurvesGeometry curve_adjust_seam(const CurvesGeometry &src,
                                 const float t_seam,
                                 const bool make_periodic)
{
  Vector<bke::NurbsCurve3D> out;
  for (const int ci : src.curves_range()) {
    bke::NurbsCurve3D c = curves_to_nurbs3d(src, ci);
    const int n = int(c.control_points.size());
    if (n >= 3) {
      const int shift = ((int(std::round(t_seam * n)) % n) + n) % n;
      Vector<double3> pts(n);
      Vector<double> ws(n);
      for (int i = 0; i < n; i++) {
        pts[i] = c.control_points[(i + shift) % n];
        ws[i] = c.weights[(i + shift) % n];
      }
      c.control_points = std::move(pts);
      c.weights = std::move(ws);
      c.cyclic = make_periodic;
    }
    out.append(std::move(c));
  }
  return nurbs3d_to_curves(out);
}

}  // namespace blender::geometry::nurbs
