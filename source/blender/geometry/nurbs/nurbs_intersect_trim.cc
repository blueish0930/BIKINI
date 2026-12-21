/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Spatial Queries (Point Inversion / Closest Point, Raycast), Intersections (SSI, CSI),
 * Projections (Project, Pull), Extractions (Isocurve, Borders, Contour, Silhouette, Geodesic,
 * UV Curves), and Trimming / Splitting operations.
 */

#include <algorithm>
#include <cmath>

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::CurvesGeometry;
using bke::NurbsCurve2D;
using bke::NurbsCurve3D;
using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;

/* Helper: Create CurvesGeometry from polylines (converted to NURBS curves). */
static CurvesGeometry polylines_to_curves(const Span<Vector<float3>> polylines,
                                          const bool cyclic = false)
{
  int total = 0;
  int valid_curves = 0;
  for (const auto &pl : polylines) {
    if (pl.size() >= 2) {
      total += int(pl.size());
      valid_curves++;
    }
  }
  CurvesGeometry dst(total, valid_curves);
  if (valid_curves == 0) {
    return dst;
  }
  dst.fill_curve_types(CURVE_TYPE_NURBS);
  MutableSpan<int> offsets = dst.offsets_for_write();
  MutableSpan<float3> pos = dst.positions_for_write();
  MutableSpan<int8_t> orders = dst.nurbs_orders_for_write();
  MutableSpan<bool> cyclics = dst.cyclic_for_write();
  MutableSpan<int8_t> knots_modes = dst.nurbs_knots_modes_for_write();

  int ci = 0;
  int cursor = 0;
  for (const auto &pl : polylines) {
    if (pl.size() < 2) {
      continue;
    }
    offsets[ci] = cursor;
    orders[ci] = int8_t(std::min(4, int(pl.size())));
    cyclics[ci] = cyclic;
    knots_modes[ci] = cyclic ? NURBS_KNOT_MODE_NORMAL : NURBS_KNOT_MODE_ENDPOINT;
    for (int i = 0; i < pl.size(); i++) {
      pos[cursor + i] = pl[i];
    }
    cursor += int(pl.size());
    ci++;
  }
  offsets[valid_curves] = cursor;
  return dst;
}

ClosestPointResult surface_closest_point(const SurfaceGeometry &srf, const float3 query)
{
  ClosestPointResult best;
  best.distance = 1e30f;
  if (srf.is_empty()) {
    best.distance = 0.0f;
    return best;
  }

  const double3 q(query);
  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s);
    const double2 dv = srf.domain_v(s);

    /* Coarse grid seed (12x12) + 2D damped Newton-Raphson refinement. */
    double u_best = 0.5 * (du.x + du.y);
    double v_best = 0.5 * (dv.x + dv.y);
    double d2_best = 1e30;
    const int G = 10;
    for (int j = 0; j <= G; j++) {
      const double vv = dv.x + (dv.y - dv.x) * (double(j) / double(G));
      for (int i = 0; i <= G; i++) {
        const double uu = du.x + (du.y - du.x) * (double(i) / double(G));
        const double d2 = math::distance_squared(srf.evaluate(s, uu, vv).position, q);
        if (d2 < d2_best) {
          d2_best = d2;
          u_best = uu;
          v_best = vv;
        }
      }
    }

    double u = u_best, v = v_best;
    for (int it = 0; it < 10; it++) {
      const SurfaceEvalResult ev = srf.evaluate(s, u, v);
      const double3 r = ev.position - q;
      const double f1 = math::dot(r, ev.du);
      const double f2 = math::dot(r, ev.dv);
      const double j11 = math::dot(ev.du, ev.du) + math::dot(r, ev.duu) + 1e-10;
      const double j12 = math::dot(ev.du, ev.dv) + math::dot(r, ev.duv);
      const double j22 = math::dot(ev.dv, ev.dv) + math::dot(r, ev.dvv) + 1e-10;
      const double det = j11 * j22 - j12 * j12;
      if (std::abs(det) < 1e-14) {
        break;
      }
      const double step_u = -(f1 * j22 - f2 * j12) / det;
      const double step_v = -(j11 * f2 - j12 * f1) / det;
      u = std::clamp(u + step_u, du.x, du.y);
      v = std::clamp(v + step_v, dv.x, dv.y);
      if (std::abs(step_u) + std::abs(step_v) < 1e-8) {
        break;
      }
    }

    const SurfaceEvalResult ev = srf.evaluate(s, u, v);
    const float dist = float(math::distance(ev.position, q));
    if (dist < best.distance) {
      best.distance = dist;
      best.position = float3(ev.position);
      best.normal = float3(ev.normal);
      best.uv = float2(float(u), float(v));
      best.face_index = s;
    }
  }
  return best;
}

RaycastResult surface_raycast(const SurfaceGeometry &srf,
                              const float3 origin,
                              const float3 dir_in,
                              const float max_dist)
{
  RaycastResult best;
  best.distance = max_dist;
  if (srf.is_empty() || math::length(dir_in) < 1e-6f) {
    return best;
  }
  const double3 O(origin);
  const double3 D = math::normalize(double3(dir_in));
  /* Build orthonormal plane basis (P1, P2) perpendicular to ray D so ray = {P1.(X-O)=0, P2.(X-O)=0}. */
  const double3 ref = (std::abs(D.z) < 0.9) ? double3(0, 0, 1) : double3(1, 0, 0);
  const double3 P1 = math::normalize(math::cross(ref, D));
  const double3 P2 = math::normalize(math::cross(D, P1));

  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s);
    const double2 dv = srf.domain_v(s);
    const int G = 8;
    for (int j = 0; j < G; j++) {
      for (int i = 0; i < G; i++) {
        double u = du.x + (du.y - du.x) * ((double(i) + 0.5) / double(G));
        double v = dv.x + (dv.y - dv.x) * ((double(j) + 0.5) / double(G));
        bool converged = false;
        for (int it = 0; it < 10; it++) {
          const SurfaceEvalResult ev = srf.evaluate(s, u, v);
          const double3 rel = ev.position - O;
          const double f1 = math::dot(P1, rel);
          const double f2 = math::dot(P2, rel);
          if (std::abs(f1) + std::abs(f2) < 1e-6) {
            converged = true;
            break;
          }
          const double j11 = math::dot(P1, ev.du);
          const double j12 = math::dot(P1, ev.dv);
          const double j21 = math::dot(P2, ev.du);
          const double j22 = math::dot(P2, ev.dv);
          const double det = j11 * j22 - j12 * j21;
          if (std::abs(det) < 1e-14) {
            break;
          }
          const double step_u = -(f1 * j22 - f2 * j12) / det;
          const double step_v = -(j11 * f2 - j21 * f1) / det;
          u = std::clamp(u + step_u, du.x, du.y);
          v = std::clamp(v + step_v, dv.x, dv.y);
        }
        if (converged && srf.is_point_inside_trim(s, u, v)) {
          const SurfaceEvalResult ev = srf.evaluate(s, u, v);
          const double t = math::dot(ev.position - O, D);
          if (t > 1e-5 && t < double(best.distance)) {
            best.hit = true;
            best.distance = float(t);
            best.position = float3(ev.position);
            best.normal = float3(ev.normal);
            best.uv = float2(float(u), float(v));
            best.face_index = s;
          }
        }
      }
    }
  }
  return best;
}

SSIResult surface_ssi(const SurfaceGeometry &srf_a, const SurfaceGeometry &srf_b, const float tol)
{
  SSIResult out;
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return out;
  }

  Vector<Vector<float3>> curves_3d;
  const int G = 28;
  const float accept_tol = std::max(tol * 4.0f, 5e-3f);

  /* Newton-Raphson simultaneous projection onto S_a(u_a, v_a) ∩ S_b(u_b, v_b). */
  auto refine_ssi_point = [&](const int fa,
                              const double2 &uv_a_init,
                              double2 &r_uv_a,
                              double2 &r_uv_b,
                              float3 &r_pos) -> bool {
    double2 uva = uv_a_init;
    const double2 dua = srf_a.domain_u(fa), dva = srf_a.domain_v(fa);
    for (int it = 0; it < 6; it++) {
      uva.x = std::clamp(uva.x, dua.x, dua.y);
      uva.y = std::clamp(uva.y, dva.x, dva.y);
      const SurfaceEvalResult eva = srf_a.evaluate(fa, uva.x, uva.y);
      const ClosestPointResult cpb = surface_closest_point(srf_b, float3(eva.position));
      if (cpb.distance < 1e-5f) {
        r_uv_a = uva;
        r_uv_b = double2(cpb.uv);
        r_pos = float3(0.5 * (eva.position + double3(cpb.position)));
        return true;
      }
      /* Intersect tangent plane of A at eva with tangent plane of B at cpb -> step toward line. */
      const double3 pa = eva.position;
      const double3 pb = double3(cpb.position);
      const double3 nb = (math::length(cpb.normal) > 1e-6f) ? math::normalize(double3(cpb.normal)) :
                                                              double3(0, 0, 1);
      const double f_val = math::dot(pa - pb, nb);
      const double gu = math::dot(eva.du, nb);
      const double gv = math::dot(eva.dv, nb);
      const double g2 = gu * gu + gv * gv;
      if (g2 < 1e-12) {
        break;
      }
      const double step_u = -f_val * gu / g2;
      const double step_v = -f_val * gv / g2;
      uva.x += std::clamp(step_u, -0.15 * (dua.y - dua.x), 0.15 * (dua.y - dua.x));
      uva.y += std::clamp(step_v, -0.15 * (dva.y - dva.x), 0.15 * (dva.y - dva.x));
    }
    uva.x = std::clamp(uva.x, dua.x, dua.y);
    uva.y = std::clamp(uva.y, dva.x, dva.y);
    const SurfaceEvalResult eva = srf_a.evaluate(fa, uva.x, uva.y);
    const ClosestPointResult cpb = surface_closest_point(srf_b, float3(eva.position));
    if (cpb.distance <= accept_tol) {
      r_uv_a = uva;
      r_uv_b = double2(cpb.uv);
      r_pos = float3(0.5 * (eva.position + double3(cpb.position)));
      return true;
    }
    return false;
  };

  for (const int fa : srf_a.surfaces_range()) {
    const double2 dua = srf_a.domain_u(fa), dva = srf_a.domain_v(fa);
    Array<double> sd((G + 1) * (G + 1));
    Array<float> dist((G + 1) * (G + 1));
    for (int j = 0; j <= G; j++) {
      const double v = dva.x + (dva.y - dva.x) * (double(j) / double(G));
      for (int i = 0; i <= G; i++) {
        const double u = dua.x + (dua.y - dua.x) * (double(i) / double(G));
        const float3 pa = float3(srf_a.evaluate(fa, u, v).position);
        const ClosestPointResult cp = surface_closest_point(srf_b, pa);
        sd[j * (G + 1) + i] = double(math::dot(pa - cp.position, cp.normal));
        dist[j * (G + 1) + i] = cp.distance;
      }
    }

    /* Marching Squares edge zero-crossings + exact Newton refinement -> segments. */
    struct SegPt {
      float3 p;
      double2 uva;
      double2 uvb;
    };
    Vector<std::pair<SegPt, SegPt>> segs;

    auto edge_pt = [&](int i0, int j0, int i1, int j1, SegPt &r_sp) -> bool {
      const double d0 = sd[j0 * (G + 1) + i0];
      const double d1 = sd[j1 * (G + 1) + i1];
      if ((d0 > 0.0 && d1 > 0.0) || (d0 < 0.0 && d1 < 0.0)) {
        return false;
      }
      const double t = (std::abs(d1 - d0) > 1e-12) ? std::clamp(-d0 / (d1 - d0), 0.0, 1.0) : 0.5;
      const double u = dua.x + (dua.y - dua.x) * ((double(i0) + t * double(i1 - i0)) / double(G));
      const double v = dva.x + (dva.y - dva.x) * ((double(j0) + t * double(j1 - j0)) / double(G));
      return refine_ssi_point(fa, double2(u, v), r_sp.uva, r_sp.uvb, r_sp.p);
    };

    for (int j = 0; j < G; j++) {
      for (int i = 0; i < G; i++) {
        const double d00 = sd[j * (G + 1) + i];
        const double d10 = sd[j * (G + 1) + (i + 1)];
        const double d11 = sd[(j + 1) * (G + 1) + (i + 1)];
        const double d01 = sd[(j + 1) * (G + 1) + i];
        const double mn = std::min({d00, d10, d11, d01});
        const double mx = std::max({d00, d10, d11, d01});
        if (mn > 0.0 || mx < 0.0) {
          continue;
        }
        Vector<SegPt, 4> hits;
        SegPt sp;
        if (edge_pt(i, j, i + 1, j, sp)) hits.append(sp);
        if (edge_pt(i + 1, j, i + 1, j + 1, sp)) hits.append(sp);
        if (edge_pt(i, j + 1, i + 1, j + 1, sp)) hits.append(sp);
        if (edge_pt(i, j, i, j + 1, sp)) hits.append(sp);
        if (hits.size() >= 2) {
          segs.append({hits[0], hits[1]});
          if (hits.size() == 4) {
            segs.append({hits[2], hits[3]});
          }
        }
      }
    }

    /* Chain topological segments into clean smooth polylines / closed loops! */
    Vector<bool> used(segs.size(), false);
    const float stitch_eps = std::max(0.05f, accept_tol * 4.0f);
    for (int si = 0; si < segs.size(); si++) {
      if (used[si]) {
        continue;
      }
      used[si] = true;
      Vector<SegPt> chain = {segs[si].first, segs[si].second};
      bool extended = true;
      while (extended) {
        extended = false;
        /* Try extending tail. */
        int best_k = -1;
        bool flip_k = false;
        float best_d = stitch_eps;
        for (int k = 0; k < segs.size(); k++) {
          if (used[k]) continue;
          const float d0 = math::distance(chain.last().p, segs[k].first.p);
          const float d1 = math::distance(chain.last().p, segs[k].second.p);
          if (d0 < best_d) { best_d = d0; best_k = k; flip_k = false; }
          if (d1 < best_d) { best_d = d1; best_k = k; flip_k = true; }
        }
        if (best_k >= 0) {
          used[best_k] = true;
          chain.append(flip_k ? segs[best_k].first : segs[best_k].second);
          extended = true;
          continue;
        }
        /* Try extending head. */
        best_k = -1;
        best_d = stitch_eps;
        for (int k = 0; k < segs.size(); k++) {
          if (used[k]) continue;
          const float d0 = math::distance(chain.first().p, segs[k].first.p);
          const float d1 = math::distance(chain.first().p, segs[k].second.p);
          if (d0 < best_d) { best_d = d0; best_k = k; flip_k = true; }
          if (d1 < best_d) { best_d = d1; best_k = k; flip_k = false; }
        }
        if (best_k >= 0) {
          used[best_k] = true;
          std::reverse(chain.begin(), chain.end());
          chain.append(flip_k ? segs[best_k].second : segs[best_k].first);
          std::reverse(chain.begin(), chain.end());
          extended = true;
        }
      }
      if (chain.size() >= 2) {
        Vector<float3> pts3;
        Vector<double2> ua, ub;
        pts3.reserve(chain.size());
        ua.reserve(chain.size());
        ub.reserve(chain.size());
        for (const SegPt &sp : chain) {
          pts3.append(sp.p);
          ua.append(sp.uva);
          ub.append(sp.uvb);
          out.intersection_points.append(sp.p);
        }
        curves_3d.append(std::move(pts3));
        NurbsCurve2D pca, pcb;
        pca.order = 2;
        pca.control_points = std::move(ua);
        pca.knots = SurfaceGeometry::generate_knots(
            int(pca.control_points.size()), 2, false, bke::SurfaceKnotMode::ClampedUniform);
        pcb.order = 2;
        pcb.control_points = std::move(ub);
        pcb.knots = SurfaceGeometry::generate_knots(
            int(pcb.control_points.size()), 2, false, bke::SurfaceKnotMode::ClampedUniform);
        out.pcurves_a.append(std::move(pca));
        out.pcurves_b.append(std::move(pcb));
        out.face_indices_a.append(fa);
        out.face_indices_b.append(0);
      }
    }
  }
  out.curves_3d = polylines_to_curves(curves_3d, false);
  return out;
}

CSIResult surface_csi(const CurvesGeometry &curves, const SurfaceGeometry &srf, const float tol)
{
  CSIResult out;
  if (curves.curves_num() == 0 || srf.is_empty()) {
    return out;
  }
  for (const int ci : curves.curves_range()) {
    const Span<float3> eval = curves.evaluated_positions();
    const IndexRange er = curves.evaluated_points_by_curve()[ci];
    if (er.size() < 2) {
      continue;
    }
    for (int i = 0; i + 1 < er.size(); i++) {
      const float3 a = eval[er[i]];
      const float3 b = eval[er[i + 1]];
      const float seg_len = math::distance(a, b);
      if (seg_len < 1e-7f) {
        continue;
      }
      const RaycastResult hit = surface_raycast(srf, a, (b - a) / seg_len, seg_len + tol);
      if (hit.hit) {
        out.points.append(hit.position);
        out.curve_params.append((float(i) + hit.distance / seg_len) / float(er.size() - 1));
        out.surface_uvs.append(hit.uv);
        out.face_indices.append(hit.face_index);
      }
    }
  }
  return out;
}

void surface_project_curve(const CurvesGeometry &curves,
                           const SurfaceGeometry &srf,
                           const float3 direction,
                           CurvesGeometry &r_curves_3d,
                           Vector<NurbsCurve2D> &r_pcurves)
{
  if (curves.curves_num() == 0 || srf.is_empty()) {
    return;
  }
  const float3 dir = math::length(direction) > 1e-6f ? math::normalize(direction) :
                                                       float3(0.0f, 0.0f, -1.0f);
  Vector<Vector<float3>> lines_3d;
  for (const int ci : curves.curves_range()) {
    const Span<float3> eval = curves.evaluated_positions();
    const IndexRange er = curves.evaluated_points_by_curve()[ci];
    Vector<float3> line;
    NurbsCurve2D pc;
    pc.order = 2;
    for (const int i : er) {
      const float3 p = eval[i];
      /* Cast in both +dir and -dir to find closest projection onto surface. */
      RaycastResult h1 = surface_raycast(srf, p - dir * 100.0f, dir, 200.0f);
      if (h1.hit) {
        line.append(h1.position);
        pc.control_points.append(double2(h1.uv));
      }
    }
    if (line.size() >= 2) {
      lines_3d.append(std::move(line));
      pc.knots = SurfaceGeometry::generate_knots(
          int(pc.control_points.size()), 2, false, bke::SurfaceKnotMode::ClampedUniform);
      r_pcurves.append(std::move(pc));
    }
  }
  r_curves_3d = polylines_to_curves(lines_3d, false);
}

void surface_pull_curve(const CurvesGeometry &curves,
                        const SurfaceGeometry &srf,
                        CurvesGeometry &r_curves_3d,
                        Vector<NurbsCurve2D> &r_pcurves)
{
  if (curves.curves_num() == 0 || srf.is_empty()) {
    return;
  }
  Vector<Vector<float3>> lines_3d;
  for (const int ci : curves.curves_range()) {
    const Span<float3> eval = curves.evaluated_positions();
    const IndexRange er = curves.evaluated_points_by_curve()[ci];
    Vector<float3> line;
    NurbsCurve2D pc;
    pc.order = 2;
    for (const int i : er) {
      const ClosestPointResult cp = surface_closest_point(srf, eval[i]);
      line.append(cp.position);
      pc.control_points.append(double2(cp.uv));
    }
    if (line.size() >= 2) {
      lines_3d.append(std::move(line));
      pc.knots = SurfaceGeometry::generate_knots(
          int(pc.control_points.size()), 2, false, bke::SurfaceKnotMode::ClampedUniform);
      r_pcurves.append(std::move(pc));
    }
  }
  r_curves_3d = polylines_to_curves(lines_3d, false);
}

CurvesGeometry surface_extract_isocurve(const SurfaceGeometry &srf,
                                        const bool is_v,
                                        const Span<float> params)
{
  Vector<Vector<float3>> lines;
  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s);
    const double2 dv = srf.domain_v(s);
    for (const float p_norm : params) {
      const double p_clamped = std::clamp(double(p_norm), 0.0, 1.0);
      Vector<float3> line;
      const int N = 32;
      for (int i = 0; i <= N; i++) {
        const double t = double(i) / double(N);
        const double u = is_v ? (du.x + (du.y - du.x) * t) : (du.x + (du.y - du.x) * p_clamped);
        const double v = is_v ? (dv.x + (dv.y - dv.x) * p_clamped) : (dv.x + (dv.y - dv.x) * t);
        if (!srf.is_trimmed(s) || srf.is_point_inside_trim(s, u, v)) {
          line.append(float3(srf.evaluate(s, u, v).position));
        }
      }
      if (line.size() >= 2) {
        lines.append(std::move(line));
      }
    }
  }
  return polylines_to_curves(lines, false);
}

CurvesGeometry surface_extract_borders(const SurfaceGeometry &srf, const BorderFilter filter)
{
  Vector<Vector<float3>> lines;
  if (!srf.edges_.is_empty() &&
      (filter == BorderFilter::Naked || filter == BorderFilter::NonManifold))
  {
    for (const bke::BRepEdge &e : srf.edges_) {
      const bool match = (filter == BorderFilter::Naked && e.trim_indices.size() == 1) ||
                         (filter == BorderFilter::NonManifold && e.trim_indices.size() > 2);
      if (!match || e.curve3d_index < 0) {
        continue;
      }
      const NurbsCurve3D &c3 = srf.curves_3d_[e.curve3d_index];
      const double2 dom = c3.domain();
      Vector<float3> pl(24);
      for (int i = 0; i < 24; i++) {
        pl[i] = float3(c3.evaluate(dom.x + (dom.y - dom.x) * (double(i) / 23.0)));
      }
      lines.append(std::move(pl));
    }
    return polylines_to_curves(lines, false);
  }

  for (const int s : srf.surfaces_range()) {
    if (srf.is_trimmed(s)) {
      for (const int l : srf.loops_by_surface()[s]) {
        const bke::BRepLoop &loop = srf.loops_[l];
        if (filter == BorderFilter::Outer && loop.type != bke::BRepLoop::Type::Outer) {
          continue;
        }
        if (filter == BorderFilter::Inner && loop.type != bke::BRepLoop::Type::Inner) {
          continue;
        }
        Vector<float3> pl;
        for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
          const int pci = srf.trims_[t].pcurve_index;
          if (pci < 0) {
            continue;
          }
          const NurbsCurve2D &pc = srf.pcurves_2d_[pci];
          const double2 dom = pc.domain();
          for (int k = 0; k < 20; k++) {
            const double2 uv = pc.evaluate(dom.x + (dom.y - dom.x) * (double(k) / 19.0));
            pl.append(float3(srf.evaluate(s, uv.x, uv.y).position));
          }
        }
        if (pl.size() >= 2) {
          lines.append(std::move(pl));
        }
      }
    }
    else if (filter != BorderFilter::Inner) {
      const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
      auto sample_edge = [&](double u0, double v0, double u1, double v1) {
        Vector<float3> pl(20);
        for (int i = 0; i < 20; i++) {
          const double t = double(i) / 19.0;
          pl[i] = float3(srf.evaluate(s, u0 + (u1 - u0) * t, v0 + (v1 - v0) * t).position);
        }
        lines.append(std::move(pl));
      };
      sample_edge(du.x, dv.x, du.y, dv.x);
      sample_edge(du.y, dv.x, du.y, dv.y);
      sample_edge(du.y, dv.y, du.x, dv.y);
      sample_edge(du.x, dv.y, du.x, dv.x);
    }
  }
  return polylines_to_curves(lines, false);
}

static void extract_marching_squares_isoline(
    const SurfaceGeometry &srf,
    const int s,
    const int G,
    const Span<double> field,
    const FunctionRef<double2(double2)> refine_uv,
    Vector<Vector<float3>> &r_lines)
{
  const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
  auto uv_at = [&](const double gx, const double gy) -> double2 {
    return double2(du.x + (du.y - du.x) * (gx / double(G)),
                   dv.x + (dv.y - dv.x) * (gy / double(G)));
  };

  struct Seg3D {
    float3 a, b;
    bool used = false;
  };
  Vector<Seg3D> segs;

  for (int j = 0; j < G; j++) {
    for (int i = 0; i < G; i++) {
      const double f00 = field[j * (G + 1) + i];
      const double f10 = field[j * (G + 1) + (i + 1)];
      const double f11 = field[(j + 1) * (G + 1) + (i + 1)];
      const double f01 = field[(j + 1) * (G + 1) + i];

      Vector<double2, 4> crossings;
      auto check_edge = [&](double fa, double fb, double gx0, double gy0, double gx1, double gy1) {
        if ((fa <= 0.0 && fb > 0.0) || (fa > 0.0 && fb <= 0.0)) {
          const double denom = fb - fa;
          const double t = (std::abs(denom) > 1e-14) ? std::clamp(-fa / denom, 0.0, 1.0) : 0.5;
          crossings.append(uv_at(gx0 + (gx1 - gx0) * t, gy0 + (gy1 - gy0) * t));
        }
      };
      check_edge(f00, f10, double(i), double(j), double(i + 1), double(j));
      check_edge(f10, f11, double(i + 1), double(j), double(i + 1), double(j + 1));
      check_edge(f11, f01, double(i + 1), double(j + 1), double(i), double(j + 1));
      check_edge(f01, f00, double(i), double(j + 1), double(i), double(j));

      auto emit_seg = [&](const double2 &uv0, const double2 &uv1) {
        const double2 r0 = refine_uv(uv0);
        const double2 r1 = refine_uv(uv1);
        const float3 p0 = float3(srf.evaluate(s, r0.x, r0.y).position);
        const float3 p1 = float3(srf.evaluate(s, r1.x, r1.y).position);
        if (math::distance_squared(p0, p1) > 1e-10f) {
          segs.append({p0, p1, false});
        }
      };

      if (crossings.size() == 2) {
        emit_seg(crossings[0], crossings[1]);
      }
      else if (crossings.size() == 4) {
        const double fc = 0.25 * (f00 + f10 + f11 + f01);
        if ((fc > 0.0) == (f00 > 0.0)) {
          emit_seg(crossings[0], crossings[3]);
          emit_seg(crossings[1], crossings[2]);
        }
        else {
          emit_seg(crossings[0], crossings[1]);
          emit_seg(crossings[2], crossings[3]);
        }
      }
    }
  }

  /* Chain adjacent segments into ordered polylines. */
  const float link_tol2 = 1e-4f * 1e-4f;
  for (int si = 0; si < segs.size(); si++) {
    if (segs[si].used) {
      continue;
    }
    segs[si].used = true;
    Vector<float3> chain = {segs[si].a, segs[si].b};

    bool extended = true;
    while (extended) {
      extended = false;
      const float3 tail = chain.last();
      int best_k = -1;
      bool flip = false;
      float best_d2 = link_tol2;
      for (int k = 0; k < segs.size(); k++) {
        if (segs[k].used) {
          continue;
        }
        const float da = math::distance_squared(tail, segs[k].a);
        const float db = math::distance_squared(tail, segs[k].b);
        if (da < best_d2) {
          best_d2 = da;
          best_k = k;
          flip = false;
        }
        if (db < best_d2) {
          best_d2 = db;
          best_k = k;
          flip = true;
        }
      }
      if (best_k >= 0) {
        segs[best_k].used = true;
        chain.append(flip ? segs[best_k].a : segs[best_k].b);
        extended = true;
      }
    }

    extended = true;
    while (extended) {
      extended = false;
      const float3 head = chain.first();
      int best_k = -1;
      bool flip = false;
      float best_d2 = link_tol2;
      for (int k = 0; k < segs.size(); k++) {
        if (segs[k].used) {
          continue;
        }
        const float da = math::distance_squared(head, segs[k].a);
        const float db = math::distance_squared(head, segs[k].b);
        if (db < best_d2) {
          best_d2 = db;
          best_k = k;
          flip = false;
        }
        if (da < best_d2) {
          best_d2 = da;
          best_k = k;
          flip = true;
        }
      }
      if (best_k >= 0) {
        segs[best_k].used = true;
        chain.prepend(flip ? segs[best_k].b : segs[best_k].a);
        extended = true;
      }
    }

    if (chain.size() >= 2) {
      /* Close loop cleanly if endpoints meet across a periodic seam or closed contour. */
      if (chain.size() >= 4 && math::distance(chain.first(), chain.last()) < 0.02f) {
        chain.append(chain.first());
      }
      r_lines.append(std::move(chain));
    }
  }
}

CurvesGeometry surface_contour_section(const SurfaceGeometry &srf,
                                       const float3 origin,
                                       const float3 normal_in,
                                       const float spacing,
                                       const int count)
{
  if (srf.is_empty() || count <= 0) {
    return CurvesGeometry();
  }
  const double3 nrm = math::length(normal_in) > 1e-6f ? math::normalize(double3(normal_in)) :
                                                        double3(0, 0, 1);
  Vector<Vector<float3>> all_lines;
  const int G = 28;
  for (int c = 0; c < std::clamp(count, 1, 64); c++) {
    const double3 p0 = double3(origin) + nrm * (double(spacing) * double(c));
    for (const int s : srf.surfaces_range()) {
      const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
      Array<double> d((G + 1) * (G + 1));
      for (int j = 0; j <= G; j++) {
        const double v = dv.x + (dv.y - dv.x) * (double(j) / double(G));
        for (int i = 0; i <= G; i++) {
          const double u = du.x + (du.y - du.x) * (double(i) / double(G));
          const double3 pt = srf.evaluate(s, u, v).position;
          d[j * (G + 1) + i] = math::dot(pt - p0, nrm);
        }
      }
      auto refine_plane = [&](double2 uv) -> double2 {
        for (int it = 0; it < 3; it++) {
          const SurfaceEvalResult ev = srf.evaluate(s, uv.x, uv.y);
          const double f = math::dot(ev.position - p0, nrm);
          if (std::abs(f) < 1e-7) {
            break;
          }
          const double gu = math::dot(ev.du, nrm);
          const double gv = math::dot(ev.dv, nrm);
          const double g2 = gu * gu + gv * gv;
          if (g2 < 1e-12) {
            break;
          }
          uv.x = std::clamp(uv.x - f * gu / g2, du.x, du.y);
          uv.y = std::clamp(uv.y - f * gv / g2, dv.x, dv.y);
        }
        return uv;
      };
      extract_marching_squares_isoline(srf, s, G, d, refine_plane, all_lines);
    }
  }
  return polylines_to_curves(all_lines, false);
}

CurvesGeometry surface_silhouette(const SurfaceGeometry &srf,
                                  const float3 view_dir_in,
                                  const float draft_angle)
{
  const double3 V = math::normalize(
      math::length(view_dir_in) > 1e-6f ? double3(view_dir_in) : double3(0, 0, 1));
  const double target = std::sin(double(draft_angle));
  Vector<Vector<float3>> lines;
  const int G = 28;
  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
    Array<double> f((G + 1) * (G + 1));
    for (int j = 0; j <= G; j++) {
      const double v = dv.x + (dv.y - dv.x) * (double(j) / double(G));
      for (int i = 0; i <= G; i++) {
        const double u = du.x + (du.y - du.x) * (double(i) / double(G));
        f[j * (G + 1) + i] = math::dot(srf.evaluate(s, u, v).normal, V) - target;
      }
    }
    auto identity_uv = [](double2 uv) -> double2 { return uv; };
    extract_marching_squares_isoline(srf, s, G, f, identity_uv, lines);

    /* Also include open (non-periodic) boundary rims as silhouette curves (matching Rhino Silhouette). */
    const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
    const bool closed_u = srf.cyclic_u_[s] ||
                          math::distance(srf.evaluate(s, du.x, vm).position,
                                         srf.evaluate(s, du.y, vm).position) < 1e-3;
    const bool closed_v = srf.cyclic_v_[s] ||
                          math::distance(srf.evaluate(s, um, dv.x).position,
                                         srf.evaluate(s, um, dv.y).position) < 1e-3;
    auto add_iso_rim = [&](const bool const_u, const double val) {
      Vector<float3> pl(33);
      for (int k = 0; k <= 32; k++) {
        const double t = double(k) / 32.0;
        const double uu = const_u ? val : (du.x + (du.y - du.x) * t);
        const double vv = const_u ? (dv.x + (dv.y - dv.x) * t) : val;
        pl[k] = float3(srf.evaluate(s, uu, vv).position);
      }
      /* Skip degenerate pole rims (e.g. sphere poles). */
      double perim = 0.0;
      for (int k = 0; k < 32; k++) {
        perim += double(math::distance(pl[k], pl[k + 1]));
      }
      if (perim > 1e-3) {
        lines.append(std::move(pl));
      }
    };
    if (!closed_u) {
      add_iso_rim(true, du.x);
      add_iso_rim(true, du.y);
    }
    if (!closed_v) {
      add_iso_rim(false, dv.x);
      add_iso_rim(false, dv.y);
    }
  }
  return polylines_to_curves(lines, false);
}

CurvesGeometry surface_geodesic(const SurfaceGeometry &srf,
                                const int face_index,
                                const float2 uv_start,
                                const float2 uv_end,
                                const int steps_in)
{
  if (srf.is_empty()) {
    return CurvesGeometry();
  }
  const int f = std::clamp(face_index, 0, srf.surfaces_num() - 1);
  const double2 du = srf.domain_u(f), dv = srf.domain_v(f);
  const int N = std::clamp(steps_in, 4, 128);
  Vector<double2> uvs(N);
  for (int i = 0; i < N; i++) {
    const double t = double(i) / double(N - 1);
    uvs[i] = double2(du.x + (du.y - du.x) * double(math::interpolate(uv_start.x, uv_end.x, float(t))),
                     dv.x + (dv.y - dv.x) * double(math::interpolate(uv_start.y, uv_end.y, float(t))));
  }
  /* Geodesic relaxation: shorten 3D curve length while staying on the surface. */
  for (int it = 0; it < 20; it++) {
    for (int i = 1; i < N - 1; i++) {
      const float3 mid = 0.5f * (float3(srf.evaluate(f, uvs[i - 1].x, uvs[i - 1].y).position) +
                                 float3(srf.evaluate(f, uvs[i + 1].x, uvs[i + 1].y).position));
      const ClosestPointResult cp = surface_closest_point(srf, mid);
      uvs[i] = double2(cp.uv);
    }
  }
  Vector<float3> pts(N);
  for (int i = 0; i < N; i++) {
    pts[i] = float3(srf.evaluate(f, uvs[i].x, uvs[i].y).position);
  }
  return polylines_to_curves({pts}, false);
}

static double2 compute_surface_uv_arc_lengths(const SurfaceGeometry &srf, const int s)
{
  const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
  const int N = 16;
  double len_u = 0.0, len_v = 0.0;
  for (int row = 0; row < 3; row++) {
    const double vv = dv.x + (dv.y - dv.x) * (0.25 + 0.25 * double(row));
    double3 prev = srf.evaluate(s, du.x, vv).position;
    for (int k = 1; k <= N; k++) {
      const double3 cur = srf.evaluate(s, du.x + (du.y - du.x) * (double(k) / double(N)), vv).position;
      len_u += math::distance(prev, cur);
      prev = cur;
    }
  }
  for (int col = 0; col < 3; col++) {
    const double uu = du.x + (du.y - du.x) * (0.25 + 0.25 * double(col));
    double3 prev = srf.evaluate(s, uu, dv.x).position;
    for (int k = 1; k <= N; k++) {
      const double3 cur = srf.evaluate(s, uu, dv.x + (dv.y - dv.x) * (double(k) / double(N))).position;
      len_v += math::distance(prev, cur);
      prev = cur;
    }
  }
  return double2(std::max(1e-3, len_u / 3.0), std::max(1e-3, len_v / 3.0));
}

CurvesGeometry surface_create_uv_curves(const SurfaceGeometry &srf)
{
  Vector<Vector<float3>> lines;
  double x_cursor = 0.0;
  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
    const double inv_u = 1.0 / std::max(1e-12, du.y - du.x);
    const double inv_v = 1.0 / std::max(1e-12, dv.y - dv.x);
    const double2 arc = compute_surface_uv_arc_lengths(srf, s);
    const float x0 = float(x_cursor);
    const float w = float(arc.x);
    const float h = float(arc.y);
    /* Physical-aspect UV rectangle in XY (matching Rhino CreateUVCrv). */
    lines.append({float3(x0, 0, 0),
                  float3(x0 + w, 0, 0),
                  float3(x0 + w, h, 0),
                  float3(x0, h, 0),
                  float3(x0, 0, 0)});
    for (const int l : srf.loops_by_surface()[s]) {
      const bke::BRepLoop &loop = srf.loops_[l];
      Vector<float3> pl;
      for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
        const int pci = srf.trims_[t].pcurve_index;
        if (pci < 0) {
          continue;
        }
        const NurbsCurve2D &pc = srf.pcurves_2d_[pci];
        const double2 dom = pc.domain();
        for (int k = 0; k <= 24; k++) {
          const double2 uv = pc.evaluate(dom.x + (dom.y - dom.x) * (double(k) / 24.0));
          pl.append(float3(x0 + float((uv.x - du.x) * inv_u) * w,
                           float((uv.y - dv.x) * inv_v) * h,
                           0.0f));
        }
      }
      if (pl.size() >= 2) {
        lines.append(std::move(pl));
      }
    }
    x_cursor += arc.x + 0.25;
  }
  return polylines_to_curves(lines, false);
}

CurvesGeometry surface_apply_uv_curves(const SurfaceGeometry &srf, const CurvesGeometry &curves_2d)
{
  if (srf.is_empty() || curves_2d.curves_num() == 0) {
    return CurvesGeometry();
  }
  const double2 du = srf.domain_u(0), dv = srf.domain_v(0);
  const double2 arc = compute_surface_uv_arc_lengths(srf, 0);
  const Span<float3> eval = curves_2d.evaluated_positions();
  /* Detect input 2D curve bounds; if inside [0, arc.x] x [0, arc.y], use exact physical UV scale,
   * otherwise normalize cleanly from the input curve XY bounding box. */
  float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
  for (const float3 &p : eval) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  const bool fits_physical = (min_x >= -0.05f && max_x <= float(arc.x) + 0.05f &&
                              min_y >= -0.05f && max_y <= float(arc.y) + 0.05f);
  const double ox = fits_physical ? 0.0 : double(min_x);
  const double oy = fits_physical ? 0.0 : double(min_y);
  const double sx = fits_physical ? arc.x : std::max(1e-4, double(max_x - min_x));
  const double sy = fits_physical ? arc.y : std::max(1e-4, double(max_y - min_y));

  Vector<Vector<float3>> lines;
  for (const int ci : curves_2d.curves_range()) {
    const IndexRange er = curves_2d.evaluated_points_by_curve()[ci];
    Vector<float3> pl;
    for (const int i : er) {
      const double un = std::clamp((double(eval[i].x) - ox) / sx, 0.0, 1.0);
      const double vn = std::clamp((double(eval[i].y) - oy) / sy, 0.0, 1.0);
      const double u = du.x + (du.y - du.x) * un;
      const double v = dv.x + (dv.y - dv.x) * vn;
      pl.append(float3(srf.evaluate(0, u, v).position));
    }
    if (pl.size() >= 2) {
      lines.append(std::move(pl));
    }
  }
  return polylines_to_curves(lines, false);
}

SurfaceGeometry surface_trim_by_curve(const SurfaceGeometry &srf,
                                      const CurvesGeometry &curves,
                                      const float3 proj_dir,
                                      const bool keep_inside)
{
  if (srf.is_empty() || curves.curves_num() == 0) {
    return srf;
  }
  SurfaceGeometry dst = srf;
  CurvesGeometry c3;
  Vector<NurbsCurve2D> pcs;
  if (math::length(proj_dir) > 1e-5f) {
    surface_project_curve(curves, dst, proj_dir, c3, pcs);
  }
  else {
    surface_pull_curve(curves, dst, c3, pcs);
  }
  for (NurbsCurve2D &pc : pcs) {
    if (pc.control_points.size() >= 3) {
      if (math::distance(pc.control_points.first(), pc.control_points.last()) > 1e-4) {
        pc.control_points.append(pc.control_points.first());
        pc.knots = SurfaceGeometry::generate_knots(
            int(pc.control_points.size()), pc.order, false, bke::SurfaceKnotMode::ClampedUniform);
      }
      dst.add_trim_loop(0,
                        keep_inside ? bke::BRepLoop::Type::Outer : bke::BRepLoop::Type::Inner,
                        {pc});
    }
  }
  return dst;
}

SurfaceGeometry surface_trim_by_surface(const SurfaceGeometry &srf,
                                        const SurfaceGeometry &cutter,
                                        const bool keep_positive_side)
{
  if (srf.is_empty() || cutter.is_empty()) {
    return srf;
  }
  const SSIResult ssi = surface_ssi(srf, cutter, 1e-3f);
  if (ssi.pcurves_a.is_empty()) {
    return srf;
  }
  SurfaceGeometry dst = srf;
  for (int i = 0; i < ssi.pcurves_a.size(); i++) {
    const int fa = ssi.face_indices_a[i];
    NurbsCurve2D pc = ssi.pcurves_a[i];
    if (pc.control_points.size() >= 3) {
      if (math::distance(pc.control_points.first(), pc.control_points.last()) > 1e-4) {
        pc.control_points.append(pc.control_points.first());
        pc.knots = SurfaceGeometry::generate_knots(
            int(pc.control_points.size()), pc.order, false, bke::SurfaceKnotMode::ClampedUniform);
      }
      dst.add_trim_loop(
          fa, keep_positive_side ? bke::BRepLoop::Type::Outer : bke::BRepLoop::Type::Inner, {pc});
    }
  }
  return dst;
}

SurfaceGeometry surface_split_by_curve(const SurfaceGeometry &srf,
                                       const CurvesGeometry &curves,
                                       const float3 proj_dir)
{
  SurfaceGeometry a = surface_trim_by_curve(srf, curves, proj_dir, true);
  SurfaceGeometry b = surface_trim_by_curve(srf, curves, proj_dir, false);
  return SurfaceGeometry::join({&a, &b});
}

SurfaceGeometry surface_split_by_surface(const SurfaceGeometry &srf, const SurfaceGeometry &cutter)
{
  SurfaceGeometry a = surface_trim_by_surface(srf, cutter, true);
  SurfaceGeometry b = surface_trim_by_surface(srf, cutter, false);
  return SurfaceGeometry::join({&a, &b});
}

SurfaceGeometry surface_split_by_isocurve(const SurfaceGeometry &srf,
                                          const bool is_v,
                                          const double param)
{
  const double p = std::clamp(param, 0.01, 0.99);
  SurfaceGeometry a = is_v ? extract_subsurface(srf, 0.0, 1.0, 0.0, p) :
                             extract_subsurface(srf, 0.0, p, 0.0, 1.0);
  SurfaceGeometry b = is_v ? extract_subsurface(srf, 0.0, 1.0, p, 1.0) :
                             extract_subsurface(srf, p, 1.0, 0.0, 1.0);
  return SurfaceGeometry::join({&a, &b});
}

SurfaceGeometry surface_copy_trim(const SurfaceGeometry &src, const SurfaceGeometry &dst_in)
{
  SurfaceGeometry dst = dst_in;
  const int n = std::min(src.surfaces_num(), dst.surfaces_num());
  for (int s = 0; s < n; s++) {
    dst.untrim_face(s, false);
    for (const int l : src.loops_by_surface()[s]) {
      const bke::BRepLoop &loop = src.loops_[l];
      Vector<NurbsCurve2D> pcs;
      for (int t = loop.trim_start; t < loop.trim_start + loop.trim_count; t++) {
        if (src.trims_[t].pcurve_index >= 0) {
          pcs.append(src.pcurves_2d_[src.trims_[t].pcurve_index]);
        }
      }
      dst.add_trim_loop(s, loop.type, pcs);
    }
  }
  return dst;
}

}  // namespace blender::geometry::nurbs
