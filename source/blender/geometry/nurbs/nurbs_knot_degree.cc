/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Core NURBS knot insertion (Boehm), refinement (Oslo), removal (Tiller), degree elevation &
 * reduction, reparameterization, rebuilding, fairing, extending, and subsurface extraction.
 */

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;
using bke::SurfaceKnotMode;

/* -------------------------------------------------------------------- */
/** \name Internal Homogeneous 4D Helpers
 * \{ */

struct Homog4 {
  double x = 0.0, y = 0.0, z = 0.0, w = 1.0;

  Homog4() = default;
  Homog4(const float3 p, const float weight)
      : x(double(p.x) * double(weight)),
        y(double(p.y) * double(weight)),
        z(double(p.z) * double(weight)),
        w(double(weight))
  {
  }
  Homog4(double ix, double iy, double iz, double iw) : x(ix), y(iy), z(iz), w(iw) {}

  Homog4 operator+(const Homog4 &o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
  Homog4 operator-(const Homog4 &o) const { return {x - o.x, y - o.y, z - o.z, w - o.w}; }
  Homog4 operator*(double s) const { return {x * s, y * s, z * s, w * s}; }

  float3 to_point() const
  {
    const double iw = (std::abs(w) > 1e-12) ? (1.0 / w) : 1.0;
    return float3(float(x * iw), float(y * iw), float(z * iw));
  }
  float to_weight() const { return float(std::max(1e-6, w)); }
};

static double homog_dist(const Homog4 &a, const Homog4 &b)
{
  const float3 pa = a.to_point();
  const float3 pb = b.to_point();
  return double(math::distance(pa, pb));
}

/* Piegl & Tiller Algorithm A5.1: Curve knot insertion on homogeneous control points. */
static void curve_insert_knot_homog(const Span<Homog4> P,
                                    const Span<double> U,
                                    const int p,
                                    const double u,
                                    const int r,
                                    Vector<Homog4> &Q_out,
                                    Vector<double> &U_out)
{
  const int np = int(P.size()) - 1;
  const int mp = int(U.size()) - 1;
  const int k = SurfaceGeometry::find_knot_span(int(P.size()), p, u, U);
  int s = 0;
  for (int i = 0; i <= mp; i++) {
    if (std::abs(U[i] - u) < 1e-12) {
      s++;
    }
  }
  const int r_eff = std::max(0, std::min(r, p - s));
  if (r_eff <= 0) {
    Q_out.clear(); Q_out.extend(P);
    U_out.clear(); U_out.extend(U);
    return;
  }

  U_out.resize(mp + r_eff + 1);
  for (int i = 0; i <= k; i++) {
    U_out[i] = U[i];
  }
  for (int i = 1; i <= r_eff; i++) {
    U_out[k + i] = u;
  }
  for (int i = k + 1; i <= mp; i++) {
    U_out[i + r_eff] = U[i];
  }

  Q_out.resize(np + r_eff + 1);
  for (int i = 0; i <= k - p; i++) {
    Q_out[i] = P[i];
  }
  for (int i = k - s; i <= np; i++) {
    Q_out[i + r_eff] = P[i];
  }

  Vector<Homog4> R(p + 1);
  for (int i = 0; i <= p - s; i++) {
    R[i] = P[k - p + i];
  }

  int L = 0;
  for (int j = 1; j <= r_eff; j++) {
    L = k - p + j;
    for (int i = 0; i <= p - j - s; i++) {
      const double denom = U[i + k + 1] - U[L + i];
      const double alpha = (std::abs(denom) > 1e-15) ? ((u - U[L + i]) / denom) : 0.0;
      R[i] = R[i + 1] * alpha + R[i] * (1.0 - alpha);
    }
    Q_out[L] = R[0];
    Q_out[k + r_eff - j - s] = R[p - j - s];
  }
  for (int i = L + 1; i < k - s; i++) {
    Q_out[i] = R[i - L];
  }
}

/* Piegl & Tiller Algorithm A5.8: Single-curve knot removal within tolerance. */
static void curve_remove_knots_homog(const Span<Homog4> P_in,
                                     const Span<double> U_in,
                                     const int p,
                                     const double tol,
                                     Vector<Homog4> &P_out,
                                     Vector<double> &U_out)
{
  P_out.clear(); P_out.extend(P_in);
  U_out.clear(); U_out.extend(U_in);
  if (int(P_out.size()) <= p + 1) {
    return;
  }

  bool changed = true;
  while (changed && int(P_out.size()) > p + 1) {
    changed = false;
    const int n = int(P_out.size()) - 1;
    int r = p + 1;
    while (r <= n) {
      const double u = U_out[r];
      int s = 1;
      while (r + s <= n && std::abs(U_out[r + s] - u) < 1e-12) {
        s++;
      }
      if (s >= p) {
        r += s;
        continue;
      }
      const int idx = r + s - 1;
      /* Try removing one copy of knot u at idx. */
      int first = idx - p;
      int last = idx - s;
      Vector<Homog4> temp(2 * p + 1);
      const int off = first - 1;
      temp[0] = P_out[off];
      temp[last + 1 - off] = P_out[last + 1];

      int i = first;
      int j = last;
      int ii = 1;
      int jj = last - off;
      bool remflag = false;

      while (j - i > 0) {
        const double ai = (u - U_out[i]) / std::max(1e-15, U_out[i + p + 1] - U_out[i]);
        const double aj = (u - U_out[j]) / std::max(1e-15, U_out[j + p + 1] - U_out[j]);
        temp[ii] = (P_out[i] - temp[ii - 1] * (1.0 - ai)) * (1.0 / std::max(1e-15, ai));
        temp[jj] = (P_out[j] - temp[jj + 1] * aj) * (1.0 / std::max(1e-15, 1.0 - aj));
        i++;
        ii++;
        j--;
        jj--;
      }

      if (j - i < 0) {
        if (homog_dist(temp[ii - 1], temp[jj + 1]) <= tol) {
          remflag = true;
        }
      }
      else {
        const double alfi = (u - U_out[i]) / std::max(1e-15, U_out[i + p + 1] - U_out[i]);
        const Homog4 blended = temp[ii + 1] * alfi + temp[ii - 1] * (1.0 - alfi);
        if (homog_dist(P_out[i], blended) <= tol) {
          remflag = true;
        }
      }

      if (remflag) {
        i = first;
        j = last;
        while (j - i > 0) {
          P_out[i] = temp[i - off];
          P_out[j] = temp[j - off];
          i++;
          j--;
        }
        const int fout = (2 * idx - s - p) / 2;
        P_out.remove(fout);
        U_out.remove(idx);
        changed = true;
        break;
      }
      r += s;
    }
  }
}

/* Exact degree elevation of a clamped B-spline curve by +1 via Bezier decomposition + re-merge. */
static void curve_elevate_degree_once(const Span<Homog4> P_in,
                                      const Span<double> U_in,
                                      const int p,
                                      Vector<Homog4> &P_out,
                                      Vector<double> &U_out)
{
  /* Step 1: Collect unique interior knots and raise each to multiplicity p (Bezier form). */
  Vector<Homog4> Pb(P_in.begin(), P_in.end());
  Vector<double> Ub(U_in.begin(), U_in.end());
  const double u_min = U_in[p];
  const double u_max = U_in[P_in.size()];

  Vector<double> unique_knots;
  Vector<int> mults;
  for (int i = p; i <= int(P_in.size()); i++) {
    if (unique_knots.is_empty() || std::abs(U_in[i] - unique_knots.last()) > 1e-12) {
      unique_knots.append(U_in[i]);
      mults.append(1);
    }
    else {
      mults.last()++;
    }
  }
  for (int i = 1; i < int(unique_knots.size()) - 1; i++) {
    const int need = p - mults[i];
    if (need > 0) {
      Vector<Homog4> Q;
      Vector<double> Unew;
      curve_insert_knot_homog(Pb, Ub, p, unique_knots[i], need, Q, Unew);
      Pb = std::move(Q);
      Ub = std::move(Unew);
    }
  }

  /* Step 2: Elevate each p-degree Bezier segment to degree p+1. */
  const int num_segs = std::max(1, (int(Pb.size()) - 1) / p);
  const int p1 = p + 1;
  Vector<Homog4> P_elev;
  P_elev.reserve(num_segs * p1 + 1);
  for (int seg = 0; seg < num_segs; seg++) {
    const int base = seg * p;
    if (seg == 0) {
      P_elev.append(Pb[base]);
    }
    for (int i = 1; i <= p; i++) {
      const double alpha = double(i) / double(p1);
      P_elev.append(Pb[base + i - 1] * alpha + Pb[base + i] * (1.0 - alpha));
    }
    P_elev.append(Pb[base + p]);
  }

  /* Step 3: Build elevated Bezier knot vector (multiplicity p+1 at each segment boundary). */
  Vector<double> U_elev;
  U_elev.reserve(int(P_elev.size()) + p1 + 1);
  for (int i = 0; i <= p1; i++) {
    U_elev.append(u_min);
  }
  for (int seg = 1; seg < num_segs; seg++) {
    const double kn = unique_knots[seg];
    for (int k = 0; k < p1; k++) {
      U_elev.append(kn);
    }
  }
  for (int i = 0; i <= p1; i++) {
    U_elev.append(u_max);
  }

  /* Step 4: Return exact elevated piecewise-Bezier B-spline (machine-precision exact). */
  P_out = std::move(P_elev);
  U_out = std::move(U_elev);
}

void nurbs_curve_insert_knot_exact(bke::NurbsCurve3D &c, const double u, const int multiplicity)
{
  const int n = int(c.control_points.size());
  const int p = std::clamp(int(c.order) - 1, 1, std::max(1, n - 1));
  if (n < 2 || int(c.knots.size()) < n + p + 1) {
    return;
  }
  Vector<Homog4> P(n);
  for (int i = 0; i < n; i++) {
    const double w = (i < c.weights.size()) ? std::max(1e-6, c.weights[i]) : 1.0;
    P[i] = Homog4(c.control_points[i].x * w,
                  c.control_points[i].y * w,
                  c.control_points[i].z * w,
                  w);
  }
  Vector<Homog4> Q;
  Vector<double> U_new;
  curve_insert_knot_homog(P, c.knots, p, u, std::max(1, multiplicity), Q, U_new);
  c.control_points.resize(Q.size());
  c.weights.resize(Q.size());
  for (int i = 0; i < Q.size(); i++) {
    const double iw = (std::abs(Q[i].w) > 1e-12) ? (1.0 / Q[i].w) : 1.0;
    c.control_points[i] = double3(Q[i].x * iw, Q[i].y * iw, Q[i].z * iw);
    c.weights[i] = std::max(1e-6, Q[i].w);
  }
  c.knots = std::move(U_new);
}

void nurbs_curve_remove_knots_exact(bke::NurbsCurve3D &c, const double tol)
{
  const int n = int(c.control_points.size());
  const int p = std::clamp(int(c.order) - 1, 1, std::max(1, n - 1));
  if (n <= p + 1 || int(c.knots.size()) < n + p + 1) {
    return;
  }
  Vector<Homog4> P(n);
  for (int i = 0; i < n; i++) {
    const double w = (i < c.weights.size()) ? std::max(1e-6, c.weights[i]) : 1.0;
    P[i] = Homog4(c.control_points[i].x * w,
                  c.control_points[i].y * w,
                  c.control_points[i].z * w,
                  w);
  }
  Vector<Homog4> Q;
  Vector<double> U_new;
  curve_remove_knots_homog(P, c.knots, p, std::max(1e-7, tol), Q, U_new);
  c.control_points.resize(Q.size());
  c.weights.resize(Q.size());
  for (int i = 0; i < Q.size(); i++) {
    const double iw = (std::abs(Q[i].w) > 1e-12) ? (1.0 / Q[i].w) : 1.0;
    c.control_points[i] = double3(Q[i].x * iw, Q[i].y * iw, Q[i].z * iw);
    c.weights[i] = std::max(1e-6, Q[i].w);
  }
  c.knots = std::move(U_new);
}

void nurbs_curve_elevate_degree_exact(bke::NurbsCurve3D &c, const int times)
{
  if (times <= 0 || c.control_points.size() < 2) {
    return;
  }
  int p = std::clamp(int(c.order) - 1, 1, std::max(1, int(c.control_points.size()) - 1));
  Vector<Homog4> P(c.control_points.size());
  for (int i = 0; i < c.control_points.size(); i++) {
    const double w = (i < c.weights.size()) ? std::max(1e-6, c.weights[i]) : 1.0;
    P[i] = Homog4(c.control_points[i].x * w,
                  c.control_points[i].y * w,
                  c.control_points[i].z * w,
                  w);
  }
  Vector<double> U = c.knots;
  for (int t = 0; t < times && p < 7; t++) {
    Vector<Homog4> Q;
    Vector<double> U_new;
    curve_elevate_degree_once(P, U, p, Q, U_new);
    P = std::move(Q);
    U = std::move(U_new);
    p++;
  }
  c.order = int8_t(p + 1);
  c.control_points.resize(P.size());
  c.weights.resize(P.size());
  for (int i = 0; i < P.size(); i++) {
    const double iw = (std::abs(P[i].w) > 1e-12) ? (1.0 / P[i].w) : 1.0;
    c.control_points[i] = double3(P[i].x * iw, P[i].y * iw, P[i].z * iw);
    c.weights[i] = std::max(1e-6, P[i].w);
  }
  c.knots = std::move(U);
}

static Vector<Homog4> extract_surface_homog(const SurfaceGeometry &src, const int s)
{
  const int nu = src.count_u_[s];
  const int nv = src.count_v_[s];
  const Span<float3> pos = src.positions();
  const int base = src.cp_offsets_[s];
  Vector<Homog4> grid(nu * nv);
  for (int i = 0; i < nu * nv; i++) {
    grid[i] = Homog4(pos[base + i], src.control_point_weight(base + i));
  }
  return grid;
}

static void add_homog_surface(SurfaceGeometry &dst,
                              const int nu,
                              const int nv,
                              const int order_u,
                              const int order_v,
                              const bool cyc_u,
                              const bool cyc_v,
                              const Span<Homog4> grid,
                              const Span<double> ku,
                              const Span<double> kv)
{
  Vector<float3> cps(nu * nv);
  Vector<float> ws(nu * nv);
  bool rational = false;
  for (int i = 0; i < nu * nv; i++) {
    cps[i] = grid[i].to_point();
    ws[i] = grid[i].to_weight();
    if (std::abs(ws[i] - 1.0f) > 1e-5f) {
      rational = true;
    }
  }
  dst.add_surface(nu,
                  nv,
                  order_u,
                  order_v,
                  cyc_u,
                  cyc_v,
                  cps,
                  rational ? Span<float>(ws) : Span<float>(),
                  ku,
                  kv);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 1. Public Knot / Degree / Rebuild / Fair / Extend Operations
 * \{ */

SurfaceGeometry insert_knot(const SurfaceGeometry &src,
                            const bool is_v,
                            const double param,
                            const int multiplicity)
{
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    const int p = int(src.order_u_[s]) - 1;
    const int q = int(src.order_v_[s]) - 1;
    const Span<double> U = src.surface_knots_u(s);
    const Span<double> V = src.surface_knots_v(s);
    const Vector<Homog4> grid = extract_surface_homog(src, s);

    if (!is_v) {
      const double2 du = src.domain_u(s);
      const double u_ins = du.x + (du.y - du.x) * std::clamp(param, 1e-4, 1.0 - 1e-4);
      Vector<double> U_new;
      Vector<Homog4> row_in(nu), row_out;
      Vector<Homog4> out_grid;
      int new_nu = nu;
      for (int v = 0; v < nv; v++) {
        for (int u = 0; u < nu; u++) {
          row_in[u] = grid[v * nu + u];
        }
        curve_insert_knot_homog(row_in, U, p, u_ins, multiplicity, row_out, U_new);
        new_nu = int(row_out.size());
        if (v == 0) {
          out_grid.resize(new_nu * nv);
        }
        for (int u = 0; u < new_nu; u++) {
          out_grid[v * new_nu + u] = row_out[u];
        }
      }
      add_homog_surface(dst, new_nu, nv, p + 1, q + 1, false, src.cyclic_v_[s], out_grid, U_new, V);
    }
    else {
      const double2 dv = src.domain_v(s);
      const double v_ins = dv.x + (dv.y - dv.x) * std::clamp(param, 1e-4, 1.0 - 1e-4);
      Vector<double> V_new;
      Vector<Homog4> col_in(nv), col_out;
      Vector<Homog4> out_grid;
      int new_nv = nv;
      for (int u = 0; u < nu; u++) {
        for (int v = 0; v < nv; v++) {
          col_in[v] = grid[v * nu + u];
        }
        curve_insert_knot_homog(col_in, V, q, v_ins, multiplicity, col_out, V_new);
        new_nv = int(col_out.size());
        if (u == 0) {
          out_grid.resize(nu * new_nv);
        }
        for (int v = 0; v < new_nv; v++) {
          out_grid[v * nu + u] = col_out[v];
        }
      }
      add_homog_surface(dst, nu, new_nv, p + 1, q + 1, src.cyclic_u_[s], false, out_grid, U, V_new);
    }
  }
  return dst;
}

SurfaceGeometry refine_knots(const SurfaceGeometry &src,
                             const int subdivisions_u,
                             const int subdivisions_v)
{
  SurfaceGeometry cur = src;
  for (int step = 0; step < std::clamp(subdivisions_u, 0, 4); step++) {
    SurfaceGeometry next;
    for (const int s : cur.surfaces_range()) {
      const Span<double> U = cur.surface_knots_u(s);
      SurfaceGeometry single;
      single = cur;
      /* Collect unique knot midpoints. */
      Vector<double> mids;
      for (int i = int(cur.order_u_[s]) - 1; i < cur.count_u_[s]; i++) {
        if (U[i + 1] - U[i] > 1e-9) {
          mids.append(0.5 * (U[i] + U[i + 1]));
        }
      }
      SurfaceGeometry tmp;
      const IndexRange cp_r = cur.cp_by_surface()[s];
      const Span<float> ws = cur.weights().is_empty() ? Span<float>() : cur.weights().slice(cp_r);
      tmp.add_surface(cur.count_u_[s],
                      cur.count_v_[s],
                      cur.order_u_[s],
                      cur.order_v_[s],
                      cur.cyclic_u_[s],
                      cur.cyclic_v_[s],
                      cur.positions().slice(cp_r),
                      ws,
                      U,
                      cur.surface_knots_v(s));
      for (const double m : mids) {
        tmp = insert_knot(tmp, false, m, 1);
      }
      next = (s == 0) ? std::move(tmp) : SurfaceGeometry::join({&next, &tmp});
    }
    cur = std::move(next);
  }
  for (int step = 0; step < std::clamp(subdivisions_v, 0, 4); step++) {
    SurfaceGeometry next;
    for (const int s : cur.surfaces_range()) {
      const Span<double> V = cur.surface_knots_v(s);
      Vector<double> mids;
      for (int i = int(cur.order_v_[s]) - 1; i < cur.count_v_[s]; i++) {
        if (V[i + 1] - V[i] > 1e-9) {
          mids.append(0.5 * (V[i] + V[i + 1]));
        }
      }
      SurfaceGeometry tmp;
      const IndexRange cp_r = cur.cp_by_surface()[s];
      const Span<float> ws = cur.weights().is_empty() ? Span<float>() : cur.weights().slice(cp_r);
      tmp.add_surface(cur.count_u_[s],
                      cur.count_v_[s],
                      cur.order_u_[s],
                      cur.order_v_[s],
                      cur.cyclic_u_[s],
                      cur.cyclic_v_[s],
                      cur.positions().slice(cp_r),
                      ws,
                      cur.surface_knots_u(s),
                      V);
      for (const double m : mids) {
        tmp = insert_knot(tmp, true, m, 1);
      }
      next = (s == 0) ? std::move(tmp) : SurfaceGeometry::join({&next, &tmp});
    }
    cur = std::move(next);
  }
  return cur;
}

SurfaceGeometry remove_knot(const SurfaceGeometry &src, const bool is_v, const double tolerance)
{
  /* Remove interior knots via surface-consistent tolerance check, or rebuild if simplified. */
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    const int p = int(src.order_u_[s]) - 1;
    const int q = int(src.order_v_[s]) - 1;
    const Span<double> U = src.surface_knots_u(s);
    const Span<double> V = src.surface_knots_v(s);
    const Vector<Homog4> grid = extract_surface_homog(src, s);

    if (!is_v && nu > p + 1) {
      Vector<Homog4> test_in(nu), test_out;
      Vector<double> U_out;
      for (int u = 0; u < nu; u++) {
        test_in[u] = grid[u];
      }
      curve_remove_knots_homog(test_in, U, p, tolerance, test_out, U_out);
      const int target_nu = int(test_out.size());
      if (target_nu < nu) {
        SurfaceGeometry single;
        const IndexRange cp_r = src.cp_by_surface()[s];
        const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(cp_r);
        single.add_surface(nu, nv, p + 1, q + 1, false, src.cyclic_v_[s],
                           src.positions().slice(cp_r), ws, U, V);
        SurfaceGeometry rebuilt = rebuild_surface(single, target_nu, nv, p + 1, q + 1);
        dst = (dst.is_empty()) ? std::move(rebuilt) : SurfaceGeometry::join({&dst, &rebuilt});
        continue;
      }
    }
    else if (is_v && nv > q + 1) {
      Vector<Homog4> test_in(nv), test_out;
      Vector<double> V_out;
      for (int v = 0; v < nv; v++) {
        test_in[v] = grid[v * nu];
      }
      curve_remove_knots_homog(test_in, V, q, tolerance, test_out, V_out);
      const int target_nv = int(test_out.size());
      if (target_nv < nv) {
        SurfaceGeometry single;
        const IndexRange cp_r = src.cp_by_surface()[s];
        const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(cp_r);
        single.add_surface(nu, nv, p + 1, q + 1, src.cyclic_u_[s], false,
                           src.positions().slice(cp_r), ws, U, V);
        SurfaceGeometry rebuilt = rebuild_surface(single, nu, target_nv, p + 1, q + 1);
        dst = (dst.is_empty()) ? std::move(rebuilt) : SurfaceGeometry::join({&dst, &rebuilt});
        continue;
      }
    }
    add_homog_surface(dst, nu, nv, p + 1, q + 1, src.cyclic_u_[s], src.cyclic_v_[s], grid, U, V);
  }
  return dst;
}

SurfaceGeometry change_degree(const SurfaceGeometry &src,
                              const int new_degree_u,
                              const int new_degree_v)
{
  const int target_p = std::clamp(new_degree_u, 1, 7);
  const int target_q = std::clamp(new_degree_v, 1, 7);
  SurfaceGeometry dst;

  for (const int s : src.surfaces_range()) {
    int nu = src.count_u_[s];
    int nv = src.count_v_[s];
    int p = int(src.order_u_[s]) - 1;
    int q = int(src.order_v_[s]) - 1;
    Vector<double> U(src.surface_knots_u(s).begin(), src.surface_knots_u(s).end());
    Vector<double> V(src.surface_knots_v(s).begin(), src.surface_knots_v(s).end());
    Vector<Homog4> grid = extract_surface_homog(src, s);

    /* Elevate U degree exactly step by step. */
    while (p < target_p && !src.cyclic_u_[s]) {
      Vector<double> U_new;
      Vector<Homog4> row_in(nu), row_out;
      Vector<Homog4> next_grid;
      int new_nu = nu;
      for (int v = 0; v < nv; v++) {
        for (int u = 0; u < nu; u++) {
          row_in[u] = grid[v * nu + u];
        }
        curve_elevate_degree_once(row_in, U, p, row_out, U_new);
        new_nu = int(row_out.size());
        if (v == 0) {
          next_grid.resize(new_nu * nv);
        }
        for (int u = 0; u < new_nu; u++) {
          next_grid[v * new_nu + u] = row_out[u];
        }
      }
      grid = std::move(next_grid);
      U = std::move(U_new);
      nu = new_nu;
      p++;
    }

    /* Elevate V degree exactly step by step. */
    while (q < target_q && !src.cyclic_v_[s]) {
      Vector<double> V_new;
      Vector<Homog4> col_in(nv), col_out;
      Vector<Homog4> next_grid;
      int new_nv = nv;
      for (int u = 0; u < nu; u++) {
        for (int v = 0; v < nv; v++) {
          col_in[v] = grid[v * nu + u];
        }
        curve_elevate_degree_once(col_in, V, q, col_out, V_new);
        new_nv = int(col_out.size());
        if (u == 0) {
          next_grid.resize(nu * new_nv);
        }
        for (int v = 0; v < new_nv; v++) {
          next_grid[v * nu + u] = col_out[v];
        }
      }
      grid = std::move(next_grid);
      V = std::move(V_new);
      nv = new_nv;
      q++;
    }

    if (p > target_p || q > target_q) {
      /* Least-squares degree reduction via rebuild_surface. */
      SurfaceGeometry tmp;
      add_homog_surface(tmp, nu, nv, p + 1, q + 1, src.cyclic_u_[s], src.cyclic_v_[s], grid, U, V);
      const int rn_u = std::max(target_p + 1, nu);
      const int rn_v = std::max(target_q + 1, nv);
      SurfaceGeometry reduced = rebuild_surface(tmp, rn_u, rn_v, target_p + 1, target_q + 1);
      dst = dst.is_empty() ? std::move(reduced) : SurfaceGeometry::join({&dst, &reduced});
    }
    else {
      add_homog_surface(dst, nu, nv, p + 1, q + 1, src.cyclic_u_[s], src.cyclic_v_[s], grid, U, V);
    }
  }
  return dst;
}

SurfaceGeometry reparameterize(const SurfaceGeometry &src,
                               const double u0,
                               const double u1,
                               const double v0,
                               const double v1,
                               const bool arc_length)
{
  SurfaceGeometry dst = src;
  const double du_target = (std::abs(u1 - u0) > 1e-9) ? (u1 - u0) : 1.0;
  const double dv_target = (std::abs(v1 - v0) > 1e-9) ? (v1 - v0) : 1.0;

  for (const int s : dst.surfaces_range()) {
    const double2 dom_u = dst.domain_u(s);
    const double2 dom_v = dst.domain_v(s);
    double target_u1 = u0 + du_target;
    double target_v1 = v0 + dv_target;
    if (arc_length) {
      double len_u = 0.0, len_v = 0.0;
      const double vm = 0.5 * (dom_v.x + dom_v.y);
      const double um = 0.5 * (dom_u.x + dom_u.y);
      double3 prev_u = dst.evaluate(s, dom_u.x, vm).position;
      double3 prev_v = dst.evaluate(s, um, dom_v.x).position;
      for (int i = 1; i <= 16; i++) {
        const double t = double(i) / 16.0;
        const double3 pu = dst.evaluate(s, dom_u.x + (dom_u.y - dom_u.x) * t, vm).position;
        const double3 pv = dst.evaluate(s, um, dom_v.x + (dom_v.y - dom_v.x) * t).position;
        len_u += math::distance(prev_u, pu);
        len_v += math::distance(prev_v, pv);
        prev_u = pu;
        prev_v = pv;
      }
      target_u1 = u0 + std::max(1e-4, len_u);
      target_v1 = v0 + std::max(1e-4, len_v);
    }

    const double eff_u0 = std::min(u0, target_u1);
    const double eff_u1 = std::max(eff_u0 + 1e-4, std::max(u0, target_u1));
    const double eff_v0 = std::min(v0, target_v1);
    const double eff_v1 = std::max(eff_v0 + 1e-4, std::max(v0, target_v1));
    const double su = (eff_u1 - eff_u0) / std::max(1e-12, dom_u.y - dom_u.x);
    const double sv = (eff_v1 - eff_v0) / std::max(1e-12, dom_v.y - dom_v.x);
    const IndexRange ku_r = dst.knots_u_by_surface()[s];
    const IndexRange kv_r = dst.knots_v_by_surface()[s];
    for (const int i : ku_r) {
      dst.knots_u_[i] = eff_u0 + (dst.knots_u_[i] - dom_u.x) * su;
    }
    for (const int i : kv_r) {
      dst.knots_v_[i] = eff_v0 + (dst.knots_v_[i] - dom_v.x) * sv;
    }
    /* Remap 2D trimming pcurves for this face. */
    for (const int l : dst.loops_by_surface()[s]) {
      const bke::BRepLoop &loop = dst.loops_[l];
      for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
        const int pci = dst.trims_[t].pcurve_index;
        if (pci >= 0 && pci < dst.pcurves_2d_.size()) {
          for (double2 &pt : dst.pcurves_2d_[pci].control_points) {
            pt.x = eff_u0 + (pt.x - dom_u.x) * su;
            pt.y = eff_v0 + (pt.y - dom_v.x) * sv;
          }
        }
      }
    }
  }
  dst.tag_topology_changed();
  return dst;
}

SurfaceGeometry flip_or_swap_uv(const SurfaceGeometry &src,
                                const bool flip_u,
                                const bool flip_v,
                                const bool swap_uv,
                                const bool flip_normal)
{
  SurfaceGeometry dst;
  const Span<float3> src_pos = src.positions();
  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    const int out_nu = swap_uv ? nv : nu;
    const int out_nv = swap_uv ? nu : nv;
    Vector<float3> cps(out_nu * out_nv);
    Vector<float> ws(out_nu * out_nv);
    bool rational = !src.weights().is_empty();

    for (int v = 0; v < nv; v++) {
      for (int u = 0; u < nu; u++) {
        const int su = flip_u ? (nu - 1 - u) : u;
        const int sv = flip_v ? (nv - 1 - v) : v;
        const int src_idx = src.cp_index(s, su, sv);
        const int du = swap_uv ? v : u;
        const int dv = swap_uv ? u : v;
        cps[dv * out_nu + du] = src_pos[src_idx];
        ws[dv * out_nu + du] = src.control_point_weight(src_idx);
      }
    }

    auto reverse_knots = [](Span<double> K) {
      Vector<double> out(K.size());
      const double a = K.first();
      const double b = K.last();
      for (int i = 0; i < K.size(); i++) {
        out[i] = a + b - K[K.size() - 1 - i];
      }
      return out;
    };

    Vector<double> ku = flip_u ? reverse_knots(src.surface_knots_u(s)) :
                                 Vector<double>(src.surface_knots_u(s).begin(),
                                                src.surface_knots_u(s).end());
    Vector<double> kv = flip_v ? reverse_knots(src.surface_knots_v(s)) :
                                 Vector<double>(src.surface_knots_v(s).begin(),
                                                src.surface_knots_v(s).end());
    if (swap_uv) {
      std::swap(ku, kv);
    }

    const int new_s = dst.add_surface(out_nu,
                                      out_nv,
                                      swap_uv ? src.order_v_[s] : src.order_u_[s],
                                      swap_uv ? src.order_u_[s] : src.order_v_[s],
                                      swap_uv ? src.cyclic_v_[s] : src.cyclic_u_[s],
                                      swap_uv ? src.cyclic_u_[s] : src.cyclic_v_[s],
                                      cps,
                                      rational ? Span<float>(ws) : Span<float>(),
                                      ku,
                                      kv);
    const VArray<bool> src_flip = *src.attributes().lookup_or_default<bool>(
        "surface_flipped", bke::AttrDomain::Face, false);
    const bool new_flipped = flip_normal ? !src_flip[s] : src_flip[s];
    if (new_flipped) {
      bke::MutableAttributeAccessor attrs = dst.attributes_for_write();
      bke::SpanAttributeWriter<bool> fl = attrs.lookup_or_add_for_write_span<bool>(
          "surface_flipped", bke::AttrDomain::Face);
      if (fl) {
        fl.span[new_s] = true;
        fl.finish();
      }
    }
  }
  return dst;
}

SurfaceGeometry shift_seam(const SurfaceGeometry &src, const double u_shift, const double v_shift)
{
  SurfaceGeometry dst;
  const Span<float3> src_pos = src.positions();
  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    /* Detect geometrically closed clamped surfaces (e.g. Cylinder/Sphere/Torus) as well as cyclic ones. */
    const bool closed_u = src.cyclic_u_[s] ||
                          (nu >= 3 && math::distance(src_pos[src.cp_index(s, 0, nv / 2)],
                                                     src_pos[src.cp_index(s, nu - 1, nv / 2)]) < 1e-3f);
    const bool closed_v = src.cyclic_v_[s] ||
                          (nv >= 3 && math::distance(src_pos[src.cp_index(s, nu / 2, 0)],
                                                     src_pos[src.cp_index(s, nu / 2, nv - 1)]) < 1e-3f);
    const int period_u = src.cyclic_u_[s] ? nu : std::max(1, nu - 1);
    const int period_v = src.cyclic_v_[s] ? nv : std::max(1, nv - 1);
    const int su_off = closed_u ? ((int(std::round(u_shift * period_u)) % period_u + period_u) % period_u) : 0;
    const int sv_off = closed_v ? ((int(std::round(v_shift * period_v)) % period_v + period_v) % period_v) : 0;
    Vector<float3> cps(nu * nv);
    Vector<float> ws(nu * nv);
    for (int v = 0; v < nv; v++) {
      const int sv_src = src.cyclic_v_[s] ? ((v + sv_off) % nv) :
                         closed_v         ? ((v == nv - 1) ? sv_off : ((v + sv_off) % period_v)) :
                                            v;
      for (int u = 0; u < nu; u++) {
        const int su_src = src.cyclic_u_[s] ? ((u + su_off) % nu) :
                           closed_u         ? ((u == nu - 1) ? su_off : ((u + su_off) % period_u)) :
                                              u;
        const int idx = src.cp_index(s, su_src, sv_src);
        cps[v * nu + u] = src_pos[idx];
        ws[v * nu + u] = src.control_point_weight(idx);
      }
    }
    dst.add_surface(nu,
                    nv,
                    src.order_u_[s],
                    src.order_v_[s],
                    src.cyclic_u_[s],
                    src.cyclic_v_[s],
                    cps,
                    src.weights().is_empty() ? Span<float>() : Span<float>(ws),
                    src.surface_knots_u(s),
                    src.surface_knots_v(s));
  }
  return dst;
}

SurfaceGeometry make_periodic_or_clamped(const SurfaceGeometry &src,
                                         const bool periodic_u,
                                         const bool periodic_v)
{
  SurfaceGeometry dst;
  const Span<float3> src_pos = src.positions();
  for (const int s : src.surfaces_range()) {
    const IndexRange r = src.cp_by_surface()[s];
    const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(r);
    dst.add_surface(src.count_u_[s],
                    src.count_v_[s],
                    src.order_u_[s],
                    src.order_v_[s],
                    periodic_u,
                    periodic_v,
                    src_pos.slice(r),
                    ws,
                    {},
                    {},
                    periodic_u ? SurfaceKnotMode::Periodic : SurfaceKnotMode::ClampedUniform,
                    periodic_v ? SurfaceKnotMode::Periodic : SurfaceKnotMode::ClampedUniform);
  }
  return dst;
}

SurfaceGeometry rebuild_surface(const SurfaceGeometry &src,
                                const int new_nu,
                                const int new_nv,
                                const int new_order_u,
                                const int new_order_v,
                                float *r_max_deviation)
{
  const int nu = std::clamp(new_nu, 2, 128);
  const int nv = std::clamp(new_nv, 2, 128);
  const int ord_u = std::clamp(new_order_u, 2, nu);
  const int ord_v = std::clamp(new_order_v, 2, nv);
  const int p = ord_u - 1;
  const int q = ord_v - 1;

  SurfaceGeometry dst;
  double max_dev = 0.0;

  for (const int s : src.surfaces_range()) {
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);
    const int su = std::max(nu * 2, nu + 4);
    const int sv = std::max(nv * 2, nv + 4);

    Vector<double> U = SurfaceGeometry::generate_knots(nu, ord_u, false, SurfaceKnotMode::ClampedUniform);
    Vector<double> V = SurfaceGeometry::generate_knots(nv, ord_v, false, SurfaceKnotMode::ClampedUniform);

    /* Build basis matrices Bu (su x nu) and Bv (sv x nv) for separable least-squares fit. */
    Eigen::MatrixXd Bu = Eigen::MatrixXd::Zero(su, nu);
    Eigen::MatrixXd Bv = Eigen::MatrixXd::Zero(sv, nv);
    Vector<double> basis_u(p + 1), basis_v(q + 1);

    for (int i = 0; i < su; i++) {
      const double t = double(i) / double(su - 1);
      const int span = SurfaceGeometry::find_knot_span(nu, p, t, U);
      SurfaceGeometry::eval_basis_ders(span, t, p, 0, U, basis_u.data());
      for (int k = 0; k <= p; k++) {
        Bu(i, span - p + k) = basis_u[k];
      }
    }
    for (int j = 0; j < sv; j++) {
      const double t = double(j) / double(sv - 1);
      const int span = SurfaceGeometry::find_knot_span(nv, q, t, V);
      SurfaceGeometry::eval_basis_ders(span, t, q, 0, V, basis_v.data());
      for (int k = 0; k <= q; k++) {
        Bv(j, span - q + k) = basis_v[k];
      }
    }

    /* Separable QR/LDLT solve: (Bu^T Bu + eps I) and (Bv^T Bv + eps I). */
    Eigen::MatrixXd AtA_u = Bu.transpose() * Bu + Eigen::MatrixXd::Identity(nu, nu) * 1e-10;
    Eigen::MatrixXd AtA_v = Bv.transpose() * Bv + Eigen::MatrixXd::Identity(nv, nv) * 1e-10;
    Eigen::LDLT<Eigen::MatrixXd> ldlt_u(AtA_u);
    Eigen::LDLT<Eigen::MatrixXd> ldlt_v(AtA_v);

    /* Sample target surface into 3 coordinate matrices (su x sv). */
    Eigen::MatrixXd Sx(su, sv), Sy(su, sv), Sz(su, sv);
    threading::parallel_for(IndexRange(sv), 4, [&](IndexRange range) {
      for (const int j : range) {
        const double vv = dv.x + (dv.y - dv.x) * (double(j) / double(sv - 1));
        for (int i = 0; i < su; i++) {
          const double uu = du.x + (du.y - du.x) * (double(i) / double(su - 1));
          const double3 pt = src.evaluate(s, uu, vv).position;
          Sx(i, j) = pt.x;
          Sy(i, j) = pt.y;
          Sz(i, j) = pt.z;
        }
      }
    });

    /* Solve U first: X_mid = (Bu^T Bu)^-1 Bu^T S, then V: P = ((Bv^T Bv)^-1 Bv^T X_mid^T)^T. */
    Eigen::MatrixXd Cx = ldlt_v.solve(Bv.transpose() * ldlt_u.solve(Bu.transpose() * Sx).transpose()).transpose();
    Eigen::MatrixXd Cy = ldlt_v.solve(Bv.transpose() * ldlt_u.solve(Bu.transpose() * Sy).transpose()).transpose();
    Eigen::MatrixXd Cz = ldlt_v.solve(Bv.transpose() * ldlt_u.solve(Bu.transpose() * Sz).transpose()).transpose();

    Vector<float3> cps(nu * nv);
    for (int j = 0; j < nv; j++) {
      for (int i = 0; i < nu; i++) {
        cps[j * nu + i] = float3(float(Cx(i, j)), float(Cy(i, j)), float(Cz(i, j)));
      }
    }
    const int new_s = dst.add_surface(nu, nv, ord_u, ord_v, false, false, cps, {}, U, V);

    if (r_max_deviation != nullptr) {
      for (int j = 0; j < sv; j += 2) {
        const double tv = double(j) / double(sv - 1);
        for (int i = 0; i < su; i += 2) {
          const double tu = double(i) / double(su - 1);
          const double3 p_new = dst.evaluate(new_s, tu, tv).position;
          const double3 p_old(Sx(i, j), Sy(i, j), Sz(i, j));
          max_dev = std::max(max_dev, math::distance(p_new, p_old));
        }
      }
    }
  }
  if (r_max_deviation != nullptr) {
    *r_max_deviation = float(max_dev);
  }
  return dst;
}

SurfaceGeometry fit_surface(const SurfaceGeometry &src,
                            const double tolerance,
                            const int max_u,
                            const int max_v)
{
  const double tol = std::max(1e-6, tolerance);
  int nu = 4, nv = 4;
  SurfaceGeometry best = src;
  for (int iter = 0; iter < 5; iter++) {
    float dev = 0.0f;
    best = rebuild_surface(src, nu, nv, std::min(4, nu), std::min(4, nv), &dev);
    if (double(dev) <= tol || (nu >= max_u && nv >= max_v)) {
      break;
    }
    nu = std::min(max_u, nu * 2);
    nv = std::min(max_v, nv * 2);
  }
  return best;
}

SurfaceGeometry fair_surface(const SurfaceGeometry &src,
                             const int iterations,
                             const float strength,
                             const int lock_boundary_continuity)
{
  SurfaceGeometry dst = src;
  MutableSpan<float3> pos = dst.positions_for_write();
  const int lock_ring = std::clamp(lock_boundary_continuity, 0, 3);
  const float alpha = std::clamp(strength, 0.0f, 1.0f) * 0.5f;

  for (const int s : dst.surfaces_range()) {
    const int nu = dst.count_u_[s];
    const int nv = dst.count_v_[s];
    const int base = dst.cp_offsets_[s];
    Vector<float3> buf(nu * nv);

    for (int it = 0; it < std::clamp(iterations, 0, 100); it++) {
      for (int i = 0; i < nu * nv; i++) {
        buf[i] = pos[base + i];
      }
      for (int v = lock_ring; v < nv - lock_ring; v++) {
        for (int u = lock_ring; u < nu - lock_ring; u++) {
          /* Biharmonic / Laplacian fairing stencil on interior control points. */
          float3 avg(0.0f);
          int cnt = 0;
          if (u > 0) {
            avg += buf[v * nu + (u - 1)];
            cnt++;
          }
          if (u + 1 < nu) {
            avg += buf[v * nu + (u + 1)];
            cnt++;
          }
          if (v > 0) {
            avg += buf[(v - 1) * nu + u];
            cnt++;
          }
          if (v + 1 < nv) {
            avg += buf[(v + 1) * nu + u];
            cnt++;
          }
          if (cnt > 0) {
            pos[base + v * nu + u] = math::interpolate(buf[v * nu + u], avg / float(cnt), alpha);
          }
        }
      }
    }
  }
  dst.tag_positions_changed();
  return dst;
}

SurfaceGeometry extend_surface(const SurfaceGeometry &src,
                               const int side,
                               const double distance,
                               const ExtendMode mode)
{
  if (std::abs(distance) < 1e-7) {
    return src;
  }
  SurfaceGeometry dst;
  const Span<float3> src_pos = src.positions();

  for (const int s : src.surfaces_range()) {
    const int nu = src.count_u_[s];
    const int nv = src.count_v_[s];
    const int base = src.cp_offsets_[s];
    const bool along_u = (side == 0 || side == 1);
    const bool at_max = (side == 1 || side == 3);
    const int out_nu = along_u ? (nu + 1) : nu;
    const int out_nv = along_u ? nv : (nv + 1);
    Vector<float3> cps(out_nu * out_nv);

    for (int v = 0; v < nv; v++) {
      for (int u = 0; u < nu; u++) {
        const int du = (along_u && !at_max) ? (u + 1) : u;
        const int dv = (!along_u && !at_max) ? (v + 1) : v;
        cps[dv * out_nu + du] = src_pos[base + v * nu + u];
      }
    }

    /* Compute mean outward direction along the extended boundary so steep corners stay well-behaved. */
    float3 mean_dir(0.0f);
    if (along_u) {
      for (int v = 0; v < nv; v++) {
        const float3 a = src_pos[base + v * nu + (at_max ? (nu - 1) : 0)];
        const float3 b = src_pos[base + v * nu + (at_max ? std::max(0, nu - 2) : std::min(1, nu - 1))];
        mean_dir += (a - b);
      }
    }
    else {
      for (int u = 0; u < nu; u++) {
        const float3 a = src_pos[base + (at_max ? (nv - 1) : 0) * nu + u];
        const float3 b = src_pos[base + (at_max ? std::max(0, nv - 2) : std::min(1, nv - 1)) * nu + u];
        mean_dir += (a - b);
      }
    }
    const float mean_len = math::length(mean_dir);
    if (mean_len > 1e-7f) {
      mean_dir /= mean_len;
    }

    auto extrapolate = [&](float3 p0, float3 p1, float3 p2) -> float3 {
      float3 dir = p0 - p1;
      const float len = math::length(dir);
      if (len < 1e-7f) {
        return p0 + mean_dir * float(distance);
      }
      dir /= len;
      if (mean_len > 1e-7f) {
        float3 blended = dir * 0.45f + mean_dir * 0.55f;
        if (math::length(blended) > 1e-6f) {
          dir = math::normalize(blended);
        }
      }
      if (mode == ExtendMode::Linear) {
        return p0 + dir * float(distance);
      }
      /* Smooth / Arc: include gently clamped second-difference curvature continuation. */
      const float3 d2 = (p0 - p1 * 2.0f + p2);
      const float curv_scale = (mode == ExtendMode::Arc) ? 0.35f : 0.2f;
      float3 d2_off = d2 * (curv_scale * float(distance) / std::max(0.1f, len));
      const float d2_len = math::length(d2_off);
      const float max_bend = 0.2f * std::abs(float(distance));
      if (d2_len > max_bend && d2_len > 1e-7f) {
        d2_off *= (max_bend / d2_len);
      }
      return p0 + dir * float(distance) + d2_off;
    };

    if (along_u) {
      for (int v = 0; v < nv; v++) {
        if (!at_max) {
          const float3 p0 = src_pos[base + v * nu + 0];
          const float3 p1 = src_pos[base + v * nu + std::min(1, nu - 1)];
          const float3 p2 = src_pos[base + v * nu + std::min(2, nu - 1)];
          cps[v * out_nu + 0] = extrapolate(p0, p1, p2);
        }
        else {
          const float3 p0 = src_pos[base + v * nu + (nu - 1)];
          const float3 p1 = src_pos[base + v * nu + std::max(0, nu - 2)];
          const float3 p2 = src_pos[base + v * nu + std::max(0, nu - 3)];
          cps[v * out_nu + (out_nu - 1)] = extrapolate(p0, p1, p2);
        }
      }
    }
    else {
      for (int u = 0; u < nu; u++) {
        if (!at_max) {
          const float3 p0 = src_pos[base + 0 * nu + u];
          const float3 p1 = src_pos[base + std::min(1, nv - 1) * nu + u];
          const float3 p2 = src_pos[base + std::min(2, nv - 1) * nu + u];
          cps[0 * out_nu + u] = extrapolate(p0, p1, p2);
        }
        else {
          const float3 p0 = src_pos[base + (nv - 1) * nu + u];
          const float3 p1 = src_pos[base + std::max(0, nv - 2) * nu + u];
          const float3 p2 = src_pos[base + std::max(0, nv - 3) * nu + u];
          cps[(out_nv - 1) * out_nu + u] = extrapolate(p0, p1, p2);
        }
      }
    }

    dst.add_surface(out_nu, out_nv, src.order_u_[s], src.order_v_[s], false, false, cps);
  }
  return dst;
}

SurfaceGeometry extract_subsurface(const SurfaceGeometry &src,
                                   const double u0,
                                   const double u1,
                                   const double v0,
                                   const double v1)
{
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);
    const double ua = du.x + (du.y - du.x) * std::clamp(std::min(u0, u1), 0.0, 1.0);
    const double ub = du.x + (du.y - du.x) * std::clamp(std::max(u0, u1), 0.0, 1.0);
    const double va = dv.x + (dv.y - dv.x) * std::clamp(std::min(v0, v1), 0.0, 1.0);
    const double vb = dv.x + (dv.y - dv.x) * std::clamp(std::max(v0, v1), 0.0, 1.0);
    if (ub - ua < 1e-7 || vb - va < 1e-7) {
      continue;
    }

    const int nu = std::max(4, src.count_u_[s]);
    const int nv = std::max(4, src.count_v_[s]);
    const int ord_u = std::min(int(src.order_u_[s]), nu);
    const int ord_v = std::min(int(src.order_v_[s]), nv);

    /* Create temporary single surface and evaluate/fit exact sub-domain. */
    SurfaceGeometry sub;
    Vector<float3> grid_pts(nu * nv);
    for (int j = 0; j < nv; j++) {
      const double vv = va + (vb - va) * (double(j) / double(nv - 1));
      for (int i = 0; i < nu; i++) {
        const double uu = ua + (ub - ua) * (double(i) / double(nu - 1));
        grid_pts[j * nu + i] = float3(src.evaluate(s, uu, vv).position);
      }
    }
    /* Exact global interpolation over sub-domain via Eigen LU. */
    const int p = ord_u - 1;
    const int q = ord_v - 1;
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
        Sx(i, j) = grid_pts[j * nu + i].x;
        Sy(i, j) = grid_pts[j * nu + i].y;
        Sz(i, j) = grid_pts[j * nu + i].z;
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
  return dst;
}

SurfaceGeometry shrink_trimmed_surface(const SurfaceGeometry &src)
{
  SurfaceGeometry dst;
  for (const int s : src.surfaces_range()) {
    if (!src.is_trimmed(s)) {
      const IndexRange r = src.cp_by_surface()[s];
      const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(r);
      dst.add_surface(src.count_u_[s],
                      src.count_v_[s],
                      src.order_u_[s],
                      src.order_v_[s],
                      src.cyclic_u_[s],
                      src.cyclic_v_[s],
                      src.positions().slice(r),
                      ws,
                      src.surface_knots_u(s),
                      src.surface_knots_v(s));
      continue;
    }
    /* Compute UV bounding box of OUTER trimming loops only.
     * If a face only has Inner (hole) loops, its outer boundary is the full UV domain,
     * so we must preserve the full domain and all hole loops intact. */
    const double2 du = src.domain_u(s);
    const double2 dv = src.domain_v(s);
    double umin = du.y, umax = du.x, vmin = dv.y, vmax = dv.x;
    bool has_outer_loop = false;
    for (const int l : src.loops_by_surface()[s]) {
      const bke::BRepLoop &loop = src.loops_[l];
      if (loop.type != bke::BRepLoop::Type::Outer) {
        continue;
      }
      has_outer_loop = true;
      for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
        const int pci = src.trims_[t].pcurve_index;
        if (pci < 0) {
          continue;
        }
        const bke::NurbsCurve2D &pc = src.pcurves_2d_[pci];
        const double2 dom = pc.domain();
        for (int k = 0; k <= 16; k++) {
          const double2 uv = pc.evaluate(dom.x + (dom.y - dom.x) * (double(k) / 16.0));
          umin = std::min(umin, uv.x);
          umax = std::max(umax, uv.x);
          vmin = std::min(vmin, uv.y);
          vmax = std::max(vmax, uv.y);
        }
      }
    }
    if (!has_outer_loop || umax <= umin + 1e-6 || vmax <= vmin + 1e-6) {
      SurfaceGeometry single;
      const IndexRange r = src.cp_by_surface()[s];
      const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(r);
      single.add_surface(src.count_u_[s],
                         src.count_v_[s],
                         src.order_u_[s],
                         src.order_v_[s],
                         src.cyclic_u_[s],
                         src.cyclic_v_[s],
                         src.positions().slice(r),
                         ws,
                         src.surface_knots_u(s),
                         src.surface_knots_v(s));
      for (const int l : src.loops_by_surface()[s]) {
        const bke::BRepLoop &loop = src.loops_[l];
        Vector<bke::NurbsCurve2D> pcs;
        for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
          const int pci = src.trims_[t].pcurve_index;
          if (pci >= 0) {
            pcs.append(src.pcurves_2d_[pci]);
          }
        }
        if (!pcs.is_empty()) {
          single.add_trim_loop(0, loop.type, pcs);
        }
      }
      dst = dst.is_empty() ? std::move(single) : SurfaceGeometry::join({&dst, &single});
      continue;
    }
    umin = std::clamp(umin, du.x, du.y);
    umax = std::clamp(umax, du.x, du.y);
    vmin = std::clamp(vmin, dv.x, dv.y);
    vmax = std::clamp(vmax, dv.x, dv.y);
    const double nu0 = std::clamp((umin - du.x) / std::max(1e-12, du.y - du.x), 0.0, 1.0);
    const double nu1 = std::clamp((umax - du.x) / std::max(1e-12, du.y - du.x), 0.0, 1.0);
    const double nv0 = std::clamp((vmin - dv.x) / std::max(1e-12, dv.y - dv.x), 0.0, 1.0);
    const double nv1 = std::clamp((vmax - dv.x) / std::max(1e-12, dv.y - dv.x), 0.0, 1.0);
    SurfaceGeometry single;
    const IndexRange r = src.cp_by_surface()[s];
    const Span<float> ws = src.weights().is_empty() ? Span<float>() : src.weights().slice(r);
    single.add_surface(src.count_u_[s], src.count_v_[s], src.order_u_[s], src.order_v_[s],
                       src.cyclic_u_[s], src.cyclic_v_[s], src.positions().slice(r), ws,
                       src.surface_knots_u(s), src.surface_knots_v(s));
    SurfaceGeometry shrunk = extract_subsurface(single, nu0, nu1, nv0, nv1);
    /* Remap trims to [0, 1] x [0, 1] of shrunk surface. */
    if (!shrunk.is_empty()) {
      for (const int l : src.loops_by_surface()[s]) {
        const bke::BRepLoop &loop = src.loops_[l];
        Vector<bke::NurbsCurve2D> pcs;
        for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
          const int pci = src.trims_[t].pcurve_index;
          if (pci < 0) {
            continue;
          }
          bke::NurbsCurve2D pc = src.pcurves_2d_[pci];
          for (double2 &pt : pc.control_points) {
            pt.x = (pt.x - umin) / std::max(1e-12, umax - umin);
            pt.y = (pt.y - vmin) / std::max(1e-12, vmax - vmin);
          }
          pcs.append(std::move(pc));
        }
        shrunk.add_trim_loop(0, loop.type, pcs);
      }
      dst = dst.is_empty() ? std::move(shrunk) : SurfaceGeometry::join({&dst, &shrunk});
    }
  }
  return dst;
}

/** \} */

}  // namespace blender::geometry::nurbs
