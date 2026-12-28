/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include <algorithm>
#include <atomic>
#include <cmath>

#include "BLI_bounds.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_memory_counter.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_surface_geometry.hh"

#include "attribute_storage_access.hh"

namespace blender::bke {

static std::atomic<SurfaceTessellatorFn> g_render_tessellator{nullptr};

void SurfaceGeometry::set_render_tessellator(SurfaceTessellatorFn fn)
{
  g_render_tessellator.store(fn, std::memory_order_release);
}

/* -------------------------------------------------------------------- */
/** \name Piegl & Tiller NURBS Basis & Knot Utilities (Double Precision)
 * \{ */

Vector<double> SurfaceGeometry::generate_knots(const int count,
                                               const int order,
                                               const bool cyclic,
                                               const SurfaceKnotMode mode)
{
  const int p = std::max(1, std::min(order - 1, std::max(1, count - 1)));
  if (cyclic) {
    /* Periodic uniform knot vector of length (count + p) + p + 1 = count + 2*p + 1,
     * with active domain [knots[p], knots[p + count]]. */
    const int n_eff = count + p;
    const int m = n_eff + p + 1;
    Vector<double> knots(m);
    const double inv = 1.0 / double(std::max(1, count));
    for (int i = 0; i < m; i++) {
      knots[i] = double(i - p) * inv;
    }
    return knots;
  }

  const int m = count + p + 1;
  Vector<double> knots(m, 0.0);
  if (count <= p) {
    for (int i = 0; i < m; i++) {
      knots[i] = (i <= p) ? 0.0 : 1.0;
    }
    return knots;
  }

  if (mode == SurfaceKnotMode::Bezier && count > p) {
    /* Piecewise Bezier knots: multiplicity p at every interior segment boundary. */
    for (int i = 0; i <= p; i++) {
      knots[i] = 0.0;
    }
    const int num_interior = count - p - 1;
    const int num_segs = std::max(1, (num_interior + p) / p);
    for (int i = 1; i <= num_interior; i++) {
      const int seg = ((i - 1) / p) + 1;
      knots[p + i] = std::min(1.0, double(seg) / double(num_segs));
    }
    for (int i = count; i < m; i++) {
      knots[i] = 1.0;
    }
    return knots;
  }

  /* Default: ClampedUniform on [0, 1]. */
  for (int i = 0; i <= p; i++) {
    knots[i] = 0.0;
  }
  const int interior = count - p - 1;
  const double denom = double(interior + 1);
  for (int i = 1; i <= interior; i++) {
    knots[p + i] = double(i) / denom;
  }
  for (int i = count; i < m; i++) {
    knots[i] = 1.0;
  }
  return knots;
}

int SurfaceGeometry::find_knot_span(const int n_ctrl,
                                    const int degree,
                                    const double u,
                                    const Span<double> knots)
{
  const int n = n_ctrl - 1;
  if (n < degree || knots.size() < n_ctrl + degree + 1) {
    return degree;
  }
  if (u >= knots[n + 1]) {
    return n;
  }
  if (u <= knots[degree]) {
    return degree;
  }
  int low = degree;
  int high = n + 1;
  int mid = (low + high) >> 1;
  while (u < knots[mid] || u >= knots[mid + 1]) {
    if (u < knots[mid]) {
      high = mid;
    }
    else {
      low = mid;
    }
    mid = (low + high) >> 1;
    if (high - low <= 1) {
      break;
    }
  }
  return mid;
}

void SurfaceGeometry::eval_basis_ders(const int span,
                                      const double u,
                                      const int p,
                                      const int max_der,
                                      const Span<double> U,
                                      double *ders_out)
{
  /* Piegl & Tiller Algorithm A2.3 (DersBasisFuns), stack-allocated for p <= 16. */
  const int kmax = std::min(max_der, p);
  const int stride = p + 1;

  /* Zero entire output matrix (max_der + 1) x (p + 1). */
  for (int k = 0; k <= max_der; k++) {
    for (int j = 0; j <= p; j++) {
      ders_out[k * stride + j] = 0.0;
    }
  }

  double ndu_buf[17 * 17];
  double a_buf[2 * 17];
  double left_buf[17];
  double right_buf[17];

  Vector<double> ndu_dyn;
  Vector<double> a_dyn;
  Vector<double> left_dyn;
  Vector<double> right_dyn;

  double *ndu = ndu_buf;
  double *a = a_buf;
  double *left = left_buf;
  double *right = right_buf;

  if (p > 16) {
    ndu_dyn.resize(stride * stride, 0.0);
    a_dyn.resize(2 * stride, 0.0);
    left_dyn.resize(stride, 0.0);
    right_dyn.resize(stride, 0.0);
    ndu = ndu_dyn.data();
    a = a_dyn.data();
    left = left_dyn.data();
    right = right_dyn.data();
  }

  ndu[0] = 1.0;
  for (int j = 1; j <= p; j++) {
    left[j] = u - U[span + 1 - j];
    right[j] = U[span + j] - u;
    double saved = 0.0;
    for (int r = 0; r < j; r++) {
      ndu[j * stride + r] = right[r + 1] + left[j - r];
      const double denom = ndu[j * stride + r];
      const double temp = (std::abs(denom) > 1e-15) ? (ndu[r * stride + (j - 1)] / denom) : 0.0;
      ndu[r * stride + j] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    ndu[j * stride + j] = saved;
  }

  for (int j = 0; j <= p; j++) {
    ders_out[0 * stride + j] = ndu[j * stride + p];
  }

  for (int r = 0; r <= p; r++) {
    int s1 = 0;
    int s2 = 1;
    a[0] = 1.0;
    for (int k = 1; k <= kmax; k++) {
      double d = 0.0;
      const int rk = r - k;
      const int pk = p - k;
      if (r >= k) {
        const double denom = ndu[(pk + 1) * stride + rk];
        a[s2 * stride + 0] = (std::abs(denom) > 1e-15) ? (a[s1 * stride + 0] / denom) : 0.0;
        d = a[s2 * stride + 0] * ndu[rk * stride + pk];
      }
      const int j1 = (rk >= -1) ? 1 : -rk;
      const int j2 = (r - 1 <= pk) ? (k - 1) : (p - r);
      for (int j = j1; j <= j2; j++) {
        const double denom = ndu[(pk + 1) * stride + (rk + j)];
        a[s2 * stride + j] = (std::abs(denom) > 1e-15) ?
                                 ((a[s1 * stride + j] - a[s1 * stride + (j - 1)]) / denom) :
                                 0.0;
        d += a[s2 * stride + j] * ndu[(rk + j) * stride + pk];
      }
      if (r <= pk) {
        const double denom = ndu[(pk + 1) * stride + r];
        a[s2 * stride + k] = (std::abs(denom) > 1e-15) ? (-a[s1 * stride + (k - 1)] / denom) : 0.0;
        d += a[s2 * stride + k] * ndu[r * stride + pk];
      }
      ders_out[k * stride + r] = d;
      std::swap(s1, s2);
    }
  }

  int r_fac = p;
  for (int k = 1; k <= kmax; k++) {
    for (int j = 0; j <= p; j++) {
      ders_out[k * stride + j] *= double(r_fac);
    }
    r_fac *= (p - k);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name NurbsCurve2D & NurbsCurve3D Evaluation
 * \{ */

double2 NurbsCurve2D::domain() const
{
  const int n = int(control_points.size());
  if (n < 2) {
    return double2(0.0, 1.0);
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  if (knots.size() >= n + p + 1) {
    return double2(knots[p], knots[cyclic ? (p + n) : n]);
  }
  return double2(0.0, 1.0);
}

double2 NurbsCurve2D::evaluate(const double t) const
{
  const int n = int(control_points.size());
  if (n == 0) {
    return double2(0.0);
  }
  if (n == 1) {
    return control_points[0];
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  const int n_eff = cyclic ? (n + p) : n;
  Vector<double> local_knots;
  Span<double> U = knots.as_span();
  if (U.size() < n_eff + p + 1) {
    local_knots = SurfaceGeometry::generate_knots(n, p + 1, cyclic, SurfaceKnotMode::ClampedUniform);
    U = local_knots.as_span();
  }
  const double tc = std::clamp(t, U[p], U[n_eff]);
  const int span = SurfaceGeometry::find_knot_span(n_eff, p, tc, U);
  double basis[17];
  Vector<double> basis_dyn;
  double *N = basis;
  if (p > 16) {
    basis_dyn.resize(p + 1);
    N = basis_dyn.data();
  }
  SurfaceGeometry::eval_basis_ders(span, tc, p, 0, U, N);

  double2 num(0.0);
  double den = 0.0;
  const bool has_w = (weights.size() == n);
  for (int i = 0; i <= p; i++) {
    const int idx = (span - p + i) % n;
    const double w = has_w ? weights[idx] : 1.0;
    const double nw = N[i] * w;
    num += control_points[idx] * nw;
    den += nw;
  }
  return (std::abs(den) > 1e-15) ? (num / den) : num;
}

double2 NurbsCurve2D::evaluate_derivative(const double t) const
{
  const int n = int(control_points.size());
  if (n < 2) {
    return double2(0.0);
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  const int n_eff = cyclic ? (n + p) : n;
  Vector<double> local_knots;
  Span<double> U = knots.as_span();
  if (U.size() < n_eff + p + 1) {
    local_knots = SurfaceGeometry::generate_knots(n, p + 1, cyclic, SurfaceKnotMode::ClampedUniform);
    U = local_knots.as_span();
  }
  const double tc = std::clamp(t, U[p], U[n_eff]);
  const int span = SurfaceGeometry::find_knot_span(n_eff, p, tc, U);
  double ders_buf[2 * 17];
  Vector<double> ders_dyn;
  double *ders = ders_buf;
  if (p > 16) {
    ders_dyn.resize(2 * (p + 1));
    ders = ders_dyn.data();
  }
  SurfaceGeometry::eval_basis_ders(span, tc, p, 1, U, ders);

  double2 A(0.0), Ad(0.0);
  double w0 = 0.0, w1 = 0.0;
  const bool has_w = (weights.size() == n);
  const int stride = p + 1;
  for (int i = 0; i <= p; i++) {
    const int idx = (span - p + i) % n;
    const double w = has_w ? weights[idx] : 1.0;
    const double n0 = ders[0 * stride + i] * w;
    const double n1 = ders[1 * stride + i] * w;
    A += control_points[idx] * n0;
    Ad += control_points[idx] * n1;
    w0 += n0;
    w1 += n1;
  }
  if (std::abs(w0) < 1e-15) {
    return double2(0.0);
  }
  const double2 C = A / w0;
  return (Ad - C * w1) / w0;
}

double2 NurbsCurve3D::domain() const
{
  const int n = int(control_points.size());
  if (n < 2) {
    return double2(0.0, 1.0);
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  if (knots.size() >= n + p + 1) {
    return double2(knots[p], knots[cyclic ? (p + n) : n]);
  }
  return double2(0.0, 1.0);
}

double3 NurbsCurve3D::evaluate(const double t) const
{
  const int n = int(control_points.size());
  if (n == 0) {
    return double3(0.0);
  }
  if (n == 1) {
    return control_points[0];
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  const int n_eff = cyclic ? (n + p) : n;
  Vector<double> local_knots;
  Span<double> U = knots.as_span();
  if (U.size() < n_eff + p + 1) {
    local_knots = SurfaceGeometry::generate_knots(n, p + 1, cyclic, SurfaceKnotMode::ClampedUniform);
    U = local_knots.as_span();
  }
  const double tc = std::clamp(t, U[p], U[n_eff]);
  const int span = SurfaceGeometry::find_knot_span(n_eff, p, tc, U);
  double basis[17];
  Vector<double> basis_dyn;
  double *N = basis;
  if (p > 16) {
    basis_dyn.resize(p + 1);
    N = basis_dyn.data();
  }
  SurfaceGeometry::eval_basis_ders(span, tc, p, 0, U, N);

  double3 num(0.0);
  double den = 0.0;
  const bool has_w = (weights.size() == n);
  for (int i = 0; i <= p; i++) {
    const int idx = (span - p + i) % n;
    const double w = has_w ? weights[idx] : 1.0;
    const double nw = N[i] * w;
    num += control_points[idx] * nw;
    den += nw;
  }
  return (std::abs(den) > 1e-15) ? (num / den) : num;
}

double3 NurbsCurve3D::evaluate_derivative(const double t) const
{
  const int n = int(control_points.size());
  if (n < 2) {
    return double3(0.0);
  }
  const int p = std::max(1, std::min(int(order) - 1, n - 1));
  const int n_eff = cyclic ? (n + p) : n;
  Vector<double> local_knots;
  Span<double> U = knots.as_span();
  if (U.size() < n_eff + p + 1) {
    local_knots = SurfaceGeometry::generate_knots(n, p + 1, cyclic, SurfaceKnotMode::ClampedUniform);
    U = local_knots.as_span();
  }
  const double tc = std::clamp(t, U[p], U[n_eff]);
  const int span = SurfaceGeometry::find_knot_span(n_eff, p, tc, U);
  double ders_buf[2 * 17];
  Vector<double> ders_dyn;
  double *ders = ders_buf;
  if (p > 16) {
    ders_dyn.resize(2 * (p + 1));
    ders = ders_dyn.data();
  }
  SurfaceGeometry::eval_basis_ders(span, tc, p, 1, U, ders);

  double3 A(0.0), Ad(0.0);
  double w0 = 0.0, w1 = 0.0;
  const bool has_w = (weights.size() == n);
  const int stride = p + 1;
  for (int i = 0; i <= p; i++) {
    const int idx = (span - p + i) % n;
    const double w = has_w ? weights[idx] : 1.0;
    const double n0 = ders[0 * stride + i] * w;
    const double n1 = ders[1 * stride + i] * w;
    A += control_points[idx] * n0;
    Ad += control_points[idx] * n1;
    w0 += n0;
    w1 += n1;
  }
  if (std::abs(w0) < 1e-15) {
    return double3(0.0);
  }
  const double3 C = A / w0;
  return (Ad - C * w1) / w0;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name SurfaceGeometry Lifecycle & Accessors
 * \{ */

SurfaceGeometry::SurfaceGeometry()
{
  cp_offsets_.append(0);
  knot_u_offsets_.append(0);
  knot_v_offsets_.append(0);
  face_loop_offsets_.append(0);
}

SurfaceGeometry::SurfaceGeometry(const SurfaceGeometry &other) = default;
SurfaceGeometry::SurfaceGeometry(SurfaceGeometry &&other) noexcept = default;
SurfaceGeometry::~SurfaceGeometry() = default;
SurfaceGeometry &SurfaceGeometry::operator=(const SurfaceGeometry &other) = default;
SurfaceGeometry &SurfaceGeometry::operator=(SurfaceGeometry &&other) noexcept = default;

bool SurfaceGeometry::is_trimmed(const int surface_index) const
{
  return loops_num_for_surface(surface_index) > 0;
}

int SurfaceGeometry::loops_num_for_surface(const int surface_index) const
{
  if (surface_index < 0 || surface_index >= surfaces_num_) {
    return 0;
  }
  return face_loop_offsets_[surface_index + 1] - face_loop_offsets_[surface_index];
}

Span<float3> SurfaceGeometry::positions() const
{
  return get_span_attribute<float3>(attributes_, AttrDomain::Point, "position", control_points_num_)
      .value_or(Span<float3>());
}

MutableSpan<float3> SurfaceGeometry::positions_for_write()
{
  this->tag_positions_changed();
  return get_mutable_attribute<float3>(
      attributes_, AttrDomain::Point, "position", control_points_num_, float3(0.0f));
}

Span<float> SurfaceGeometry::weights() const
{
  return get_span_attribute<float>(
             attributes_, AttrDomain::Point, "nurbs_weight", control_points_num_)
      .value_or(Span<float>());
}

MutableSpan<float> SurfaceGeometry::weights_for_write()
{
  this->tag_positions_changed();
  return get_mutable_attribute<float>(
      attributes_, AttrDomain::Point, "nurbs_weight", control_points_num_, 1.0f);
}

float SurfaceGeometry::control_point_weight(const int cp_index) const
{
  const Span<float> w = this->weights();
  if (w.is_empty() || cp_index < 0 || cp_index >= w.size()) {
    return 1.0f;
  }
  return std::max(1e-6f, w[cp_index]);
}

Span<double> SurfaceGeometry::surface_knots_u(const int surface_index) const
{
  return knots_u_.as_span().slice(knots_u_by_surface()[surface_index]);
}

Span<double> SurfaceGeometry::surface_knots_v(const int surface_index) const
{
  return knots_v_.as_span().slice(knots_v_by_surface()[surface_index]);
}

double2 SurfaceGeometry::domain_u(const int surface_index) const
{
  const Span<double> U = this->surface_knots_u(surface_index);
  const int p = std::max(1, std::min(int(order_u_[surface_index]) - 1, count_u_[surface_index] - 1));
  const int n_eff = cyclic_u_[surface_index] ? (count_u_[surface_index] + p) : count_u_[surface_index];
  if (U.size() >= n_eff + p + 1) {
    return double2(U[p], U[n_eff]);
  }
  return double2(0.0, 1.0);
}

double2 SurfaceGeometry::domain_v(const int surface_index) const
{
  const Span<double> V = this->surface_knots_v(surface_index);
  const int q = std::max(1, std::min(int(order_v_[surface_index]) - 1, count_v_[surface_index] - 1));
  const int m_eff = cyclic_v_[surface_index] ? (count_v_[surface_index] + q) : count_v_[surface_index];
  if (V.size() >= m_eff + q + 1) {
    return double2(V[q], V[m_eff]);
  }
  return double2(0.0, 1.0);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Construction & Trimming API
 * \{ */

int SurfaceGeometry::add_surface(const int nu,
                                 const int nv,
                                 const int order_u,
                                 const int order_v,
                                 const bool cyclic_u,
                                 const bool cyclic_v,
                                 const Span<float3> cps,
                                 const Span<float> weights_in,
                                 const Span<double> knots_u_in,
                                 const Span<double> knots_v_in,
                                 const SurfaceKnotMode mode_u,
                                 const SurfaceKnotMode mode_v)
{
  BLI_assert(nu >= 2 && nv >= 2);
  BLI_assert(cps.size() == nu * nv);

  const int new_srf_idx = surfaces_num_;
  const int old_cp_num = control_points_num_;
  const int add_cp_num = nu * nv;
  const int new_cp_num = old_cp_num + add_cp_num;

  const int8_t ord_u = int8_t(std::clamp(order_u, 2, nu));
  const int8_t ord_v = int8_t(std::clamp(order_v, 2, nv));

  surfaces_num_ += 1;
  control_points_num_ = new_cp_num;

  cp_offsets_.append(new_cp_num);
  count_u_.append(nu);
  count_v_.append(nv);
  order_u_.append(ord_u);
  order_v_.append(ord_v);
  cyclic_u_.append(cyclic_u);
  cyclic_v_.append(cyclic_v);
  knot_mode_u_.append(knots_u_in.is_empty() ? mode_u : SurfaceKnotMode::Custom);
  knot_mode_v_.append(knots_v_in.is_empty() ? mode_v : SurfaceKnotMode::Custom);

  const int expected_ku = (cyclic_u ? (nu + ord_u - 1) : nu) + ord_u;
  if (knots_u_in.size() == expected_ku) {
    knots_u_.extend(knots_u_in);
  }
  else {
    Vector<double> ku = generate_knots(nu, ord_u, cyclic_u, mode_u);
    knots_u_.extend(ku);
  }
  knot_u_offsets_.append(int(knots_u_.size()));

  const int expected_kv = (cyclic_v ? (nv + ord_v - 1) : nv) + ord_v;
  if (knots_v_in.size() == expected_kv) {
    knots_v_.extend(knots_v_in);
  }
  else {
    Vector<double> kv = generate_knots(nv, ord_v, cyclic_v, mode_v);
    knots_v_.extend(kv);
  }
  knot_v_offsets_.append(int(knots_v_.size()));
  face_loop_offsets_.append(int(loops_.size()));

  /* Resize all Point-domain and Face-domain attributes in AttributeStorage. */
  attributes_.resize(AttrDomain::Point, new_cp_num);
  attributes_.resize(AttrDomain::Face, surfaces_num_);

  MutableSpan<float3> pos = this->positions_for_write();
  pos.slice(old_cp_num, add_cp_num).copy_from(cps);

  /* Always materialize nurbs_weight on Control Point domain and order/count/cyclic on Surface
   * domain so they are immediately visible and inspectable in the Spreadsheet & Geometry Nodes. */
  {
    MutableSpan<float> w = this->weights_for_write();
    if (weights_in.size() == add_cp_num) {
      w.slice(old_cp_num, add_cp_num).copy_from(weights_in);
    }
    else {
      w.slice(old_cp_num, add_cp_num).fill(1.0f);
    }
  }
  {
    MutableAttributeAccessor attrs = this->attributes_for_write();
    if (auto a = attrs.lookup_or_add_for_write_span<int>("order_u", AttrDomain::Face)) {
      a.span[new_srf_idx] = int(ord_u);
      a.finish();
    }
    if (auto a = attrs.lookup_or_add_for_write_span<int>("order_v", AttrDomain::Face)) {
      a.span[new_srf_idx] = int(ord_v);
      a.finish();
    }
    if (auto a = attrs.lookup_or_add_for_write_span<int>("count_u", AttrDomain::Face)) {
      a.span[new_srf_idx] = nu;
      a.finish();
    }
    if (auto a = attrs.lookup_or_add_for_write_span<int>("count_v", AttrDomain::Face)) {
      a.span[new_srf_idx] = nv;
      a.finish();
    }
    if (auto a = attrs.lookup_or_add_for_write_span<bool>("cyclic_u", AttrDomain::Face)) {
      a.span[new_srf_idx] = cyclic_u;
      a.finish();
    }
    if (auto a = attrs.lookup_or_add_for_write_span<bool>("cyclic_v", AttrDomain::Face)) {
      a.span[new_srf_idx] = cyclic_v;
      a.finish();
    }
  }

  this->tag_topology_changed();
  return new_srf_idx;
}

int SurfaceGeometry::add_trim_loop(const int face_index,
                                   const BRepLoop::Type type,
                                   const Span<NurbsCurve2D> pcurves,
                                   const Span<NurbsCurve3D> curves_3d_in)
{
  if (face_index < 0 || face_index >= surfaces_num_ || pcurves.is_empty()) {
    return -1;
  }

  const int insert_loop_pos = face_loop_offsets_[face_index + 1];
  const int trim_start = int(trims_.size());
  const int n_seg = int(pcurves.size());

  for (int i = 0; i < n_seg; i++) {
    const int pc_idx = int(pcurves_2d_.size());
    pcurves_2d_.append(pcurves[i]);

    int edge_idx = -1;
    if (i < curves_3d_in.size() && !curves_3d_in[i].control_points.is_empty()) {
      const int c3_idx = int(curves_3d_.size());
      curves_3d_.append(curves_3d_in[i]);

      BRepEdge edge;
      edge.curve3d_index = c3_idx;
      const double2 d3 = curves_3d_in[i].domain();
      BRepVertex v0{curves_3d_in[i].evaluate(d3.x), 1e-4};
      BRepVertex v1{curves_3d_in[i].evaluate(d3.y), 1e-4};
      edge.vertex_start = int(vertices_.size());
      vertices_.append(v0);
      edge.vertex_end = int(vertices_.size());
      vertices_.append(v1);
      edge_idx = int(edges_.size());
      edge.trim_indices.append(int(trims_.size()));
      edges_.append(std::move(edge));
    }

    BRepTrim trim;
    trim.pcurve_index = pc_idx;
    trim.edge_index = edge_idx;
    trim.loop_index = insert_loop_pos;
    trim.reversed_wrt_edge = false;
    trims_.append(trim);
  }

  BRepLoop loop;
  loop.type = type;
  loop.face_index = face_index;
  loop.trim_start = trim_start;
  loop.trim_count = n_seg;

  loops_.insert(insert_loop_pos, loop);
  for (int f = face_index + 1; f <= surfaces_num_; f++) {
    face_loop_offsets_[f] += 1;
  }
  /* Update loop_index references for shifted loops. */
  for (int l = insert_loop_pos + 1; l < loops_.size(); l++) {
    for (int t = loops_[l].trim_start; t < loops_[l].trim_start + loops_[l].trim_count; t++) {
      trims_[t].loop_index = l;
    }
  }

  attributes_.resize(AttrDomain::Edge, int(edges_.size()));
  this->tag_topology_changed();
  return insert_loop_pos;
}

void SurfaceGeometry::untrim_face(const int face_index, const bool keep_outer_loop)
{
  if (face_index < 0 || face_index >= surfaces_num_) {
    return;
  }
  const int l_start = face_loop_offsets_[face_index];
  const int l_end = face_loop_offsets_[face_index + 1];
  if (l_start >= l_end) {
    return;
  }
  int removed = 0;
  for (int l = l_end - 1; l >= l_start; l--) {
    if (keep_outer_loop && loops_[l].type == BRepLoop::Type::Outer) {
      continue;
    }
    loops_.remove(l);
    removed++;
  }
  if (removed > 0) {
    for (int f = face_index + 1; f <= surfaces_num_; f++) {
      face_loop_offsets_[f] -= removed;
    }
    for (int l = 0; l < loops_.size(); l++) {
      for (int t = loops_[l].trim_start; t < loops_[l].trim_start + loops_[l].trim_count; t++) {
        trims_[t].loop_index = l;
      }
    }
    this->tag_topology_changed();
  }
}

void SurfaceGeometry::ensure_boundary_loops(const int face_index)
{
  if (face_index < 0 || face_index >= surfaces_num_ || this->is_trimmed(face_index)) {
    return;
  }
  const double2 du = this->domain_u(face_index);
  const double2 dv = this->domain_v(face_index);

  auto make_line_2d = [](double2 a, double2 b) {
    NurbsCurve2D c;
    c.order = 2;
    c.control_points = {a, b};
    c.knots = {0.0, 0.0, 1.0, 1.0};
    return c;
  };
  auto sample_edge_3d = [&](const NurbsCurve2D &pc) {
    NurbsCurve3D c3;
    const int samples = 16;
    c3.order = 4;
    c3.control_points.resize(samples);
    for (int i = 0; i < samples; i++) {
      const double t = double(i) / double(samples - 1);
      const double2 uv = pc.evaluate(t);
      c3.control_points[i] = this->evaluate(face_index, uv.x, uv.y).position;
    }
    c3.knots = generate_knots(samples, 4, false, SurfaceKnotMode::ClampedUniform);
    return c3;
  };

  Vector<NurbsCurve2D> pcs = {
      make_line_2d({du.x, dv.x}, {du.y, dv.x}),
      make_line_2d({du.y, dv.x}, {du.y, dv.y}),
      make_line_2d({du.y, dv.y}, {du.x, dv.y}),
      make_line_2d({du.x, dv.y}, {du.x, dv.x}),
  };
  Vector<NurbsCurve3D> c3s;
  c3s.reserve(4);
  for (const NurbsCurve2D &pc : pcs) {
    c3s.append(sample_edge_3d(pc));
  }
  this->add_trim_loop(face_index, BRepLoop::Type::Outer, pcs, c3s);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Analytical Surface Evaluation & Curvature (Piegl & Tiller A4.4)
 * \{ */

SurfaceEvalResult SurfaceGeometry::evaluate(const int surface_index,
                                            const double u,
                                            const double v) const
{
  SurfaceEvalResult res;
  if (surface_index < 0 || surface_index >= surfaces_num_) {
    return res;
  }

  const int nu = count_u_[surface_index];
  const int nv = count_v_[surface_index];
  const int p = std::max(1, std::min(int(order_u_[surface_index]) - 1, nu - 1));
  const int q = std::max(1, std::min(int(order_v_[surface_index]) - 1, nv - 1));
  const bool cyc_u = cyclic_u_[surface_index];
  const bool cyc_v = cyclic_v_[surface_index];
  const int nu_eff = cyc_u ? (nu + p) : nu;
  const int nv_eff = cyc_v ? (nv + q) : nv;

  const Span<double> U = this->surface_knots_u(surface_index);
  const Span<double> V = this->surface_knots_v(surface_index);
  const double uc = std::clamp(u, U[p], U[nu_eff]);
  const double vc = std::clamp(v, V[q], V[nv_eff]);

  const int span_u = find_knot_span(nu_eff, p, uc, U);
  const int span_v = find_knot_span(nv_eff, q, vc, V);

  double Nu_buf[3 * 17];
  double Nv_buf[3 * 17];
  Vector<double> Nu_dyn, Nv_dyn;
  double *Nu = Nu_buf;
  double *Nv = Nv_buf;
  if (p > 16) {
    Nu_dyn.resize(3 * (p + 1));
    Nu = Nu_dyn.data();
  }
  if (q > 16) {
    Nv_dyn.resize(3 * (q + 1));
    Nv = Nv_dyn.data();
  }

  eval_basis_ders(span_u, uc, p, 2, U, Nu);
  eval_basis_ders(span_v, vc, q, 2, V, Nv);

  const Span<float3> pos = this->positions();
  const Span<float> weights = this->weights();
  const bool has_w = !weights.is_empty();
  const int base_cp = cp_offsets_[surface_index];

  /* Homogeneous derivatives A[ku][kv] and weight derivatives W[ku][kv]. */
  double3 A[3][3] = {};
  double W[3][3] = {};

  const int su = p + 1;
  const int sv = q + 1;

  for (int j = 0; j <= q; j++) {
    const int vj = (span_v - q + j) % nv;
    double3 tmpA[3] = {double3(0.0), double3(0.0), double3(0.0)};
    double tmpW[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i <= p; i++) {
      const int ui = (span_u - p + i) % nu;
      const int idx = base_cp + vj * nu + ui;
      const double w = has_w ? std::max(1e-6, double(weights[idx])) : 1.0;
      const double3 pw = double3(pos[idx]) * w;
      for (int ku = 0; ku <= 2; ku++) {
        const double b = Nu[ku * su + i];
        tmpA[ku] += pw * b;
        tmpW[ku] += w * b;
      }
    }
    for (int kv = 0; kv <= 2; kv++) {
      const double bv = Nv[kv * sv + j];
      for (int ku = 0; ku <= 2; ku++) {
        A[ku][kv] += tmpA[ku] * bv;
        W[ku][kv] += tmpW[ku] * bv;
      }
    }
  }

  const double w00 = W[0][0];
  if (std::abs(w00) < 1e-15) {
    return res;
  }

  /* Rational quotient rule (Piegl & Tiller Eq. 4.20): */
  const double inv_w = 1.0 / w00;
  const double3 S = A[0][0] * inv_w;
  const double3 Su = (A[1][0] - S * W[1][0]) * inv_w;
  const double3 Sv = (A[0][1] - S * W[0][1]) * inv_w;
  const double3 Suu = (A[2][0] - Su * (2.0 * W[1][0]) - S * W[2][0]) * inv_w;
  const double3 Svv = (A[0][2] - Sv * (2.0 * W[0][1]) - S * W[0][2]) * inv_w;
  const double3 Suv = (A[1][1] - Su * W[0][1] - Sv * W[1][0] - S * W[1][1]) * inv_w;

  double3 n = math::cross(Su, Sv);
  double nlen = math::length(n);
  if (nlen < 1e-12) {
    /* Degenerate pole fallback: use second derivatives (L'Hopital's rule). */
    const double3 n1 = math::cross(Suu, Sv);
    const double3 n2 = math::cross(Su, Svv);
    const double3 n3 = math::cross(Suv, Sv);
    const double3 n4 = math::cross(Su, Suv);
    if (math::length(n1) > nlen) {
      n = n1;
      nlen = math::length(n);
    }
    if (math::length(n2) > nlen) {
      n = n2;
      nlen = math::length(n);
    }
    if (math::length(n3) > nlen) {
      n = n3;
      nlen = math::length(n);
    }
    if (math::length(n4) > nlen) {
      n = n4;
      nlen = math::length(n);
    }
  }
  double3 normal = (nlen > 1e-12) ? (n / nlen) : double3(0.0, 0.0, 1.0);

  /* Apply optional face flip flag. */
  const VArray<bool> flipped = *this->attributes().lookup_or_default<bool>(
      "surface_flipped", AttrDomain::Face, false);
  if (flipped[surface_index]) {
    normal = -normal;
  }

  res.position = S;
  res.du = Su;
  res.dv = Sv;
  res.duu = Suu;
  res.duv = Suv;
  res.dvv = Svv;
  res.normal = normal;
  res.valid = true;
  return res;
}

SurfaceCurvatureResult SurfaceGeometry::evaluate_curvature(const int surface_index,
                                                           const double u,
                                                           const double v) const
{
  SurfaceCurvatureResult out;
  const SurfaceEvalResult ev = this->evaluate(surface_index, u, v);
  if (!ev.valid) {
    return out;
  }

  const double E = math::dot(ev.du, ev.du);
  const double F = math::dot(ev.du, ev.dv);
  const double G = math::dot(ev.dv, ev.dv);
  const double denom = E * G - F * F;
  if (denom < 1e-16) {
    out.normal = ev.normal;
    out.valid = true;
    return out;
  }

  const double L = math::dot(ev.duu, ev.normal);
  const double M = math::dot(ev.duv, ev.normal);
  const double N = math::dot(ev.dvv, ev.normal);

  const double K = (L * N - M * M) / denom;
  const double H = (E * N - 2.0 * F * M + G * L) / (2.0 * denom);
  const double disc = std::sqrt(std::max(0.0, H * H - K));

  out.gaussian = K;
  out.mean = H;
  out.k1 = H + disc;
  out.k2 = H - disc;
  out.normal = ev.normal;

  /* Principal directions from shape operator (Weingarten map). */
  const double a = (L * G - M * F) / denom;
  const double b = (M * G - N * F) / denom;
  const double c = (M * E - L * F) / denom;
  const double d = (N * E - M * F) / denom;

  auto eigen_dir = [&](double lambda) {
    double du_c = b;
    double dv_c = lambda - a;
    if (std::abs(du_c) + std::abs(dv_c) < 1e-12) {
      du_c = lambda - d;
      dv_c = c;
    }
    if (std::abs(du_c) + std::abs(dv_c) < 1e-12) {
      return math::normalize(ev.du);
    }
    return math::normalize(ev.du * du_c + ev.dv * dv_c);
  };

  out.dir1 = eigen_dir(out.k1);
  out.dir2 = math::normalize(math::cross(out.normal, out.dir1));
  out.valid = true;
  return out;
}

static bool point_in_polygon_2d(const double2 p, const Span<double2> poly)
{
  bool inside = false;
  const int n = int(poly.size());
  for (int i = 0, j = n - 1; i < n; j = i++) {
    const double2 a = poly[i];
    const double2 b = poly[j];
    if (((a.y > p.y) != (b.y > p.y)) &&
        (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-30) + a.x))
    {
      inside = !inside;
    }
  }
  return inside;
}

bool SurfaceGeometry::is_point_inside_trim(const int surface_index,
                                           const double u,
                                           const double v) const
{
  if (!this->is_trimmed(surface_index)) {
    const double2 du = this->domain_u(surface_index);
    const double2 dv = this->domain_v(surface_index);
    return (u >= du.x - 1e-9 && u <= du.y + 1e-9 && v >= dv.x - 1e-9 && v <= dv.y + 1e-9);
  }

  const IndexRange loop_range = this->loops_by_surface()[surface_index];
  bool inside_outer = false;
  bool has_outer = false;

  Vector<double2> poly;
  for (const int l : loop_range) {
    const BRepLoop &loop = loops_[l];
    poly.clear();
    for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
      const BRepTrim &trim = trims_[t];
      if (trim.pcurve_index < 0 || trim.pcurve_index >= pcurves_2d_.size()) {
        continue;
      }
      const NurbsCurve2D &pc = pcurves_2d_[trim.pcurve_index];
      if (pc.order <= 2) {
        /* Piecewise-linear trim loop: use exact control points directly (zero downsampling & 10x faster!). */
        const int n_cp = int(pc.control_points.size());
        const int count = (n_cp >= 2 && math::distance_squared(pc.control_points.first(),
                                                               pc.control_points.last()) < 1e-12) ?
                              (n_cp - 1) :
                              n_cp;
        for (int s = 0; s < count; s++) {
          poly.append(pc.control_points[s]);
        }
      }
      else {
        const double2 dom = pc.domain();
        const int seg_samples = std::max(96, int(pc.control_points.size()) * 8);
        for (int s = 0; s < seg_samples; s++) {
          const double tt = dom.x + (dom.y - dom.x) * (double(s) / double(seg_samples));
          poly.append(pc.evaluate(tt));
        }
      }
    }
    if (poly.size() < 3) {
      continue;
    }
    const bool in_loop = point_in_polygon_2d(double2(u, v), poly);
    if (loop.type == BRepLoop::Type::Outer) {
      has_outer = true;
      if (in_loop) {
        inside_outer = true;
      }
    }
    else {
      /* Inner hole loop: if inside hole, point is trimmed away. */
      if (in_loop) {
        return false;
      }
    }
  }
  return has_outer ? inside_outer : true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Transform, Remove, Join, Bounds
 * \{ */

void SurfaceGeometry::transform(const float4x4 &matrix)
{
  MutableSpan<float3> pos = this->positions_for_write();
  threading::parallel_for(pos.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      pos[i] = math::transform_point(matrix, pos[i]);
    }
  });
  for (NurbsCurve3D &c3 : curves_3d_) {
    for (double3 &p : c3.control_points) {
      p = double3(math::transform_point(matrix, float3(p)));
    }
  }
  for (BRepVertex &v : vertices_) {
    v.position = double3(math::transform_point(matrix, float3(v.position)));
  }
  this->tag_positions_changed();
}

void SurfaceGeometry::translate(const float3 &translation)
{
  MutableSpan<float3> pos = this->positions_for_write();
  threading::parallel_for(pos.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      pos[i] += translation;
    }
  });
  const double3 t(translation);
  for (NurbsCurve3D &c3 : curves_3d_) {
    for (double3 &p : c3.control_points) {
      p += t;
    }
  }
  for (BRepVertex &v : vertices_) {
    v.position += t;
  }
  this->tag_positions_changed();
}

void SurfaceGeometry::remove_surfaces(const IndexMask &mask,
                                      const AttributeFilter & /*attribute_filter*/)
{
  if (mask.size() == surfaces_num_) {
    return;
  }
  SurfaceGeometry dst;
  const Span<float3> src_pos = this->positions();
  const Span<float> src_w = this->weights();
  const OffsetIndices<int> cp_by_srf = this->cp_by_surface();

  mask.foreach_index([&](const int s) {
    const IndexRange cp_range = cp_by_srf[s];
    const Span<float> w_slice = src_w.is_empty() ? Span<float>() : src_w.slice(cp_range);
    const int new_s = dst.add_surface(count_u_[s],
                                      count_v_[s],
                                      order_u_[s],
                                      order_v_[s],
                                      cyclic_u_[s],
                                      cyclic_v_[s],
                                      src_pos.slice(cp_range),
                                      w_slice,
                                      this->surface_knots_u(s),
                                      this->surface_knots_v(s),
                                      knot_mode_u_[s],
                                      knot_mode_v_[s]);
    /* Copy trimming loops belonging to face s. */
    const IndexRange loop_range = this->loops_by_surface()[s];
    for (const int l : loop_range) {
      const BRepLoop &loop = loops_[l];
      Vector<NurbsCurve2D> pcs;
      Vector<NurbsCurve3D> c3s;
      for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
        const BRepTrim &trim = trims_[t];
        if (trim.pcurve_index >= 0) {
          pcs.append(pcurves_2d_[trim.pcurve_index]);
        }
        if (trim.edge_index >= 0 && edges_[trim.edge_index].curve3d_index >= 0) {
          c3s.append(curves_3d_[edges_[trim.edge_index].curve3d_index]);
        }
      }
      dst.add_trim_loop(new_s, loop.type, pcs, c3s);
    }
  });

  *this = std::move(dst);
}

SurfaceGeometry SurfaceGeometry::join(const Span<const SurfaceGeometry *> sources)
{
  SurfaceGeometry result;
  for (const SurfaceGeometry *src : sources) {
    if (!src || src->is_empty()) {
      continue;
    }
    const Span<float3> src_pos = src->positions();
    const Span<float> src_w = src->weights();
    const OffsetIndices<int> cp_by_srf = src->cp_by_surface();
    const int face_offset = result.surfaces_num();

    const VArray<bool> src_flip = *src->attributes().lookup_or_default<bool>(
        "surface_flipped", AttrDomain::Face, false);
    const VArray<int> src_mat = *src->attributes().lookup_or_default<int>(
        "material_index", AttrDomain::Face, 0);
    const VArray<int8_t> src_dmode = *src->attributes().lookup_or_default<int8_t>(
        "display_mode", AttrDomain::Face, 0);
    const VArray<float4> src_dparam = *src->attributes().lookup_or_default<float4>(
        "display_param", AttrDomain::Face, float4(0.0f, 0.0f, 1.0f, 12.0f));

    for (const int s : src->surfaces_range()) {
      const IndexRange cp_range = cp_by_srf[s];
      const Span<float> w_slice = src_w.is_empty() ? Span<float>() : src_w.slice(cp_range);
      const int new_s = result.add_surface(src->count_u_[s],
                                           src->count_v_[s],
                                           src->order_u_[s],
                                           src->order_v_[s],
                                           src->cyclic_u_[s],
                                           src->cyclic_v_[s],
                                           src_pos.slice(cp_range),
                                           w_slice,
                                           src->surface_knots_u(s),
                                           src->surface_knots_v(s),
                                           src->knot_mode_u_[s],
                                           src->knot_mode_v_[s]);
      MutableAttributeAccessor dst_attrs = result.attributes_for_write();
      if (src_flip[s]) {
        if (auto w = dst_attrs.lookup_or_add_for_write_span<bool>("surface_flipped",
                                                                  AttrDomain::Face))
        {
          w.span[new_s] = true;
          w.finish();
        }
      }
      if (src_mat[s] != 0) {
        if (auto w = dst_attrs.lookup_or_add_for_write_span<int>("material_index",
                                                                 AttrDomain::Face))
        {
          w.span[new_s] = src_mat[s];
          w.finish();
        }
      }
      if (src_dmode[s] != 0) {
        if (auto w = dst_attrs.lookup_or_add_for_write_span<int8_t>("display_mode",
                                                                    AttrDomain::Face))
        {
          w.span[new_s] = src_dmode[s];
          w.finish();
        }
        if (auto wp = dst_attrs.lookup_or_add_for_write_span<float4>("display_param",
                                                                     AttrDomain::Face))
        {
          wp.span[new_s] = src_dparam[s];
          wp.finish();
        }
      }
      const IndexRange loop_range = src->loops_by_surface()[s];
      for (const int l : loop_range) {
        const BRepLoop &loop = src->loops_[l];
        Vector<NurbsCurve2D> pcs;
        Vector<NurbsCurve3D> c3s;
        for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
          const BRepTrim &trim = src->trims_[t];
          if (trim.pcurve_index >= 0) {
            pcs.append(src->pcurves_2d_[trim.pcurve_index]);
          }
          if (trim.edge_index >= 0 && src->edges_[trim.edge_index].curve3d_index >= 0) {
            c3s.append(src->curves_3d_[src->edges_[trim.edge_index].curve3d_index]);
          }
        }
        result.add_trim_loop(new_s, loop.type, pcs, c3s);
      }
    }

    for (const BRepShell &shell : src->shells_) {
      BRepShell shifted;
      shifted.is_closed_solid = shell.is_closed_solid;
      for (const int fi : shell.face_indices) {
        shifted.face_indices.append(fi + face_offset);
      }
      result.shells_.append(std::move(shifted));
    }
  }
  return result;
}

std::optional<Bounds<float3>> SurfaceGeometry::bounds_min_max() const
{
  if (this->is_empty()) {
    return std::nullopt;
  }
  bounds_cache_.ensure([&](std::optional<Bounds<float3>> &r_bounds) {
    r_bounds = bounds::min_max(this->positions());
  });
  return bounds_cache_.data();
}

void SurfaceGeometry::tag_positions_changed()
{
  bounds_cache_.tag_dirty();
}

void SurfaceGeometry::tag_topology_changed()
{
  bounds_cache_.tag_dirty();
}

bool SurfaceGeometry::owns_direct_data() const
{
  return true;
}

void SurfaceGeometry::ensure_owns_direct_data() {}

void SurfaceGeometry::count_memory(MemoryCounter &memory) const
{
  memory.add(cp_offsets_.size() * sizeof(int));
  memory.add(knots_u_.size() * sizeof(double));
  memory.add(knots_v_.size() * sizeof(double));
  attributes_.count_memory(memory);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Built-in Render Tessellator (Overridable by bf_geometry CDT)
 * \{ */

Mesh *SurfaceGeometry::tessellate_for_render() const
{
  if (this->is_empty()) {
    return nullptr;
  }
  if (SurfaceTessellatorFn custom_fn = g_render_tessellator.load(std::memory_order_acquire)) {
    return custom_fn(*this);
  }

  /* Built-in fallback uniform grid tessellator with trim filtering. */
  Vector<float3> verts;
  Vector<int> face_offsets;
  Vector<int> corner_verts;
  Vector<float2> uvs;
  Vector<int> mat_indices;

  const VArray<int> src_mats = *this->attributes().lookup_or_default<int>(
      "material_index", AttrDomain::Face, 0);

  for (const int s : this->surfaces_range()) {
    const double2 du = this->domain_u(s);
    const double2 dv = this->domain_v(s);
    const int res_u = std::clamp(count_u_[s] * 6, 12, 64);
    const int res_v = std::clamp(count_v_[s] * 6, 12, 64);
    const bool trimmed = this->is_trimmed(s);

    const int v_base = int(verts.size());
    Array<bool> inside((res_u + 1) * (res_v + 1), true);
    Array<float2> grid_uv((res_u + 1) * (res_v + 1));

    for (int iv = 0; iv <= res_v; iv++) {
      const double tv = double(iv) / double(res_v);
      const double v = dv.x + (dv.y - dv.x) * tv;
      for (int iu = 0; iu <= res_u; iu++) {
        const double tu = double(iu) / double(res_u);
        const double u = du.x + (du.y - du.x) * tu;
        const SurfaceEvalResult ev = this->evaluate(s, u, v);
        verts.append(float3(ev.position));
        grid_uv[iv * (res_u + 1) + iu] = float2(float(tu), float(tv));
        if (trimmed) {
          inside[iv * (res_u + 1) + iu] = this->is_point_inside_trim(s, u, v);
        }
      }
    }

    const int mat = src_mats[s];
    for (int iv = 0; iv < res_v; iv++) {
      for (int iu = 0; iu < res_u; iu++) {
        const int i00 = iv * (res_u + 1) + iu;
        const int i10 = i00 + 1;
        const int i11 = i00 + (res_u + 1) + 1;
        const int i01 = i00 + (res_u + 1);
        if (trimmed && !(inside[i00] || inside[i10] || inside[i11] || inside[i01])) {
          continue;
        }
        face_offsets.append(int(corner_verts.size()));
        corner_verts.append(v_base + i00);
        corner_verts.append(v_base + i10);
        corner_verts.append(v_base + i11);
        corner_verts.append(v_base + i01);
        uvs.append(grid_uv[i00]);
        uvs.append(grid_uv[i10]);
        uvs.append(grid_uv[i11]);
        uvs.append(grid_uv[i01]);
        mat_indices.append(mat);
      }
    }
  }

  if (face_offsets.is_empty()) {
    return nullptr;
  }

  Mesh *mesh = BKE_mesh_new_nomain(
      int(verts.size()), 0, int(face_offsets.size()), int(corner_verts.size()));
  mesh->vert_positions_for_write().copy_from(verts);
  MutableSpan<int> offsets = mesh->face_offsets_for_write();
  offsets.slice(0, face_offsets.size()).copy_from(face_offsets);
  offsets.last() = int(corner_verts.size());
  mesh->corner_verts_for_write().copy_from(corner_verts);

  MutableAttributeAccessor attrs = mesh->attributes_for_write();
  if (SpanAttributeWriter<float2> uv_attr = attrs.lookup_or_add_for_write_only_span<float2>(
          "UVMap", AttrDomain::Corner))
  {
    uv_attr.span.copy_from(uvs);
    uv_attr.finish();
  }
  if (SpanAttributeWriter<int> mat_attr = attrs.lookup_or_add_for_write_only_span<int>(
          "material_index", AttrDomain::Face))
  {
    mat_attr.span.copy_from(mat_indices);
    mat_attr.finish();
  }

  mesh_calc_edges(*mesh, false, false);
  mesh_smooth_set(*mesh, true);
  return mesh;
}

/** \} */

}  // namespace blender::bke
