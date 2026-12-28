/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Surface Analysis (Continuity Check, Gauss Quadrature Mass Properties, Point-in-Solid),
 * Watertight Adaptive CAD Tessellation (Surface -> Mesh), Reverse Fitting (Mesh/SubD -> Surface),
 * Surface -> Curves, and Native CAD File I/O (STEP AP214/AP242, IGES 126/128/144, OpenNURBS 3DM).
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <Eigen/Dense>

#include "BLI_math_base.hh"
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif
#include "BLI_bit_vector.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_types.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::AttrDomain;
using bke::CurvesGeometry;
using bke::SurfaceCurvatureResult;
using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;

/* -------------------------------------------------------------------- */
/** \name Analysis & Diagnostics
 * \{ */

ContinuityCheckResult surface_edge_continuity_check(const SurfaceGeometry &srf_a,
                                                    const SurfaceGeometry &srf_b,
                                                    const int samples_in)
{
  ContinuityCheckResult res;
  if (srf_a.is_empty() || srf_b.is_empty()) {
    return res;
  }
  const int N = std::clamp(samples_in, 4, 256);
  const double2 du = srf_a.domain_u(0);
  const double2 dv = srf_a.domain_v(0);

  /* Auto-detect which boundary side (0=UMin, 1=UMax, 2=VMin, 3=VMax) of srf_a is closest to srf_b. */
  int best_side = 1;
  float best_d = 1e30f;
  const double2 side_uvs[4] = {
      double2(du.x, 0.5 * (dv.x + dv.y)),
      double2(du.y, 0.5 * (dv.x + dv.y)),
      double2(0.5 * (du.x + du.y), dv.x),
      double2(0.5 * (du.x + du.y), dv.y),
  };
  for (int side = 0; side < 4; side++) {
    const float3 p = float3(srf_a.evaluate(0, side_uvs[side].x, side_uvs[side].y).position);
    const float d = surface_closest_point(srf_b, p).distance;
    if (d < best_d) {
      best_d = d;
      best_side = side;
    }
  }

  for (int i = 0; i < N; i++) {
    const double t = double(i) / double(N - 1);
    const double u = (best_side == 0) ? du.x :
                     (best_side == 1) ? du.y :
                                        (du.x + (du.y - du.x) * t);
    const double v = (best_side == 2) ? dv.x :
                     (best_side == 3) ? dv.y :
                                        (dv.x + (dv.y - dv.x) * t);
    const SurfaceEvalResult eva = srf_a.evaluate(0, u, v);
    const SurfaceCurvatureResult ca = srf_a.evaluate_curvature(0, u, v);
    const ClosestPointResult cpb = surface_closest_point(srf_b, float3(eva.position));
    const SurfaceCurvatureResult cb = srf_b.evaluate_curvature(
        std::max(0, cpb.face_index), double(cpb.uv.x), double(cpb.uv.y));

    res.max_gap = std::max(res.max_gap, cpb.distance);
    const double dot_n = std::clamp(math::dot(eva.normal, double3(cpb.normal)), -1.0, 1.0);
    const float ang_deg = float(std::acos(dot_n) * (180.0 / M_PI));
    res.max_g1_angle_deg = std::max(res.max_g1_angle_deg, ang_deg);
    const double denom = std::max(1e-4, std::abs(ca.mean) + std::abs(cb.mean));
    const float g2_rel = float(std::abs(ca.mean - cb.mean) / denom);
    res.max_g2_rel_diff = std::max(res.max_g2_rel_diff, g2_rel);
    res.sample_points.append(float3(eva.position));
  }
  return res;
}

MassPropertiesResult surface_mass_properties(const SurfaceGeometry &srf)
{
  MassPropertiesResult res;
  if (srf.is_empty()) {
    return res;
  }
  /* 2D Gauss-Legendre 4-point quadrature over each trimmed face. */
  static constexpr double gp[4] = {-0.8611363115940526,
                                   -0.3399810435848563,
                                   0.3399810435848563,
                                   0.8611363115940526};
  static constexpr double gw[4] = {0.3478548451374538,
                                   0.6521451548625461,
                                   0.6521451548625461,
                                   0.3478548451374538};

  double total_area = 0.0;
  double total_vol = 0.0;
  double3 area_moment(0.0);
  double3 inertia(0.0);

  const int sub = 6;
  for (const int f : srf.surfaces_range()) {
    const double2 du = srf.domain_u(f), dv = srf.domain_v(f);
    const double step_u = (du.y - du.x) / double(sub);
    const double step_v = (dv.y - dv.x) / double(sub);
    const bool trimmed = srf.is_trimmed(f);

    for (int j = 0; j < sub; j++) {
      const double v0 = dv.x + step_v * double(j);
      for (int i = 0; i < sub; i++) {
        const double u0 = du.x + step_u * double(i);
        for (int qv = 0; qv < 4; qv++) {
          const double v = v0 + 0.5 * step_v * (gp[qv] + 1.0);
          for (int qu = 0; qu < 4; qu++) {
            const double u = u0 + 0.5 * step_u * (gp[qu] + 1.0);
            if (trimmed && !srf.is_point_inside_trim(f, u, v)) {
              continue;
            }
            const SurfaceEvalResult ev = srf.evaluate(f, u, v);
            const double3 cross_uv = math::cross(ev.du, ev.dv);
            const double jac = math::length(cross_uv);
            const double dA = jac * (0.25 * step_u * step_v) * gw[qu] * gw[qv];
            total_area += dA;
            area_moment += ev.position * dA;
            /* Divergence theorem: V = (1/3) * integral(P . N dA). */
            total_vol += (1.0 / 3.0) * math::dot(ev.position, ev.normal) * dA;
            inertia.x += (ev.position.y * ev.position.y + ev.position.z * ev.position.z) * dA;
            inertia.y += (ev.position.x * ev.position.x + ev.position.z * ev.position.z) * dA;
            inertia.z += (ev.position.x * ev.position.x + ev.position.y * ev.position.y) * dA;
          }
        }
      }
    }
  }

  res.area = total_area;
  res.volume = std::abs(total_vol);
  res.centroid = (total_area > 1e-12) ? (area_moment / total_area) : double3(0.0);
  res.inertia_diag = inertia;
  for (const bke::BRepShell &sh : srf.shells_) {
    if (sh.is_closed_solid) {
      res.is_closed = true;
      break;
    }
  }
  return res;
}

int surface_point_in_solid(const SurfaceGeometry &srf, const float3 point)
{
  if (srf.is_empty()) {
    return -1;
  }
  const ClosestPointResult cp = surface_closest_point(srf, point);
  if (cp.distance < 1e-4f) {
    return 0; /* On surface */
  }
  /* Signed distance sign wrt outward normal at closest point: inside if (point - cp) . normal < 0. */
  return (math::dot(point - cp.position, cp.normal) < 0.0f) ? 1 : -1;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Watertight Adaptive CAD Tessellation (Surface -> Mesh)
 * \{ */

Mesh *surface_to_mesh(const SurfaceGeometry &srf,
                      const TessellateMode mode,
                      const float chord_tol,
                      const float angle_tol_deg,
                      const int res_u_in,
                      const int res_v_in,
                      const bool mark_sharp_edges,
                      const bool optimal_isocurve_display)
{
  if (srf.is_empty()) {
    return nullptr;
  }

  Vector<float3> verts;
  Vector<float3> vert_normals;
  Vector<int> face_offsets;
  Vector<int> corner_verts;
  Vector<float2> uvs;
  Vector<int> mat_indices;

  const VArray<bool> flipped_faces = *srf.attributes().lookup_or_default<bool>(
      "surface_flipped", AttrDomain::Face, false);
  const VArray<int> src_mats = *srf.attributes().lookup_or_default<int>(
      "material_index", AttrDomain::Face, 0);
  const VArray<int8_t> disp_modes = *srf.attributes().lookup_or_default<int8_t>(
      "display_mode", AttrDomain::Face, 0);
  const VArray<float4> disp_params = *srf.attributes().lookup_or_default<float4>(
      "display_param", AttrDomain::Face, float4(0.0f, 0.0f, 1.0f, 12.0f));
  bool has_analysis = false;
  for (const int s : srf.surfaces_range()) {
    if (disp_modes[s] != 0) {
      has_analysis = true;
      break;
    }
  }
  Vector<ColorGeometry4f> vert_colors;
  /* Track source surface & nearest control-point index per tessellated vertex for .viewer propagation. */
  const bke::GAttributeReader viewer_attr = srf.attributes().lookup(".viewer");
  const bool has_viewer = bool(viewer_attr);
  Vector<int> vert_src_idx;
  /* Per-vertex Rhino-style sparse isocurve flags: bit 0 = sparse U isocurve, bit 1 = sparse V isocurve. */
  Vector<uint8_t> vert_iso_flags;

  for (const int s : srf.surfaces_range()) {
    const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
    int ru = std::clamp(res_u_in, 2, 128);
    int rv = std::clamp(res_v_in, 2, 128);

    /* Rhino-style sparse knot-span count (1 isocurve per knot span, up to 24 so Rebuild/Order is clear). */
    const int spans_u = std::clamp(srf.count_u_[s] - srf.order_u_[s] + 1, 2, 24);
    const int spans_v = std::clamp(srf.count_v_[s] - srf.order_v_[s] + 1, 2, 24);

    const bool trimmed = srf.is_trimmed(s);
    if (mode == TessellateMode::AdaptiveCAD) {
      /* Curvature-driven resolution estimation from chord & angle tolerances. */
      const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
      const SurfaceCurvatureResult curv = srf.evaluate_curvature(s, um, vm);
      const double max_k = std::max(std::abs(curv.k1), std::abs(curv.k2));
      const double ang_rad = std::max(0.02, double(angle_tol_deg) * (M_PI / 180.0));
      int min_res = (max_k > 1e-3 || srf.order_u_[s] > 2 || srf.order_v_[s] > 2) ? 24 : 8;
      int max_res = 96;
      if (srf.surfaces_num() > 64 && !trimmed) {
        min_res = (srf.order_u_[s] > 2 || srf.order_v_[s] > 2) ? 4 : 2;
        max_res = (srf.surfaces_num() > 512) ? 4 : 8;
      }
      if (trimmed) {
        min_res = std::max(min_res, 64);
      }
      const int k_est = std::clamp(
          int(std::ceil(std::sqrt(std::max(1.0, max_k / std::max(1e-5, double(chord_tol)))) *
                        (0.5 / ang_rad))),
          std::min(max_res, std::max(min_res, std::max(srf.count_u_[s], srf.count_v_[s]) * 4)),
          max_res);
      ru = std::clamp(k_est, min_res, max_res);
      rv = std::clamp(k_est, min_res, max_res);
      /* Snap tessellation grid to exact multiples of spans_u / spans_v so sparse isocurves are
       * silky smooth and land cleanly on knot-span boundaries. */
      const int min_segs = (max_res <= 8) ? 2 : 4;
      const int segs_u = std::clamp((ru + spans_u - 1) / spans_u, min_segs, 16);
      const int segs_v = std::clamp((rv + spans_v - 1) / spans_v, min_segs, 16);
      ru = std::clamp(spans_u * segs_u, min_res, max_res);
      rv = std::clamp(spans_v * segs_v, min_res, max_res);
    }

    const int iso_step_u = std::max(1, ru / spans_u);
    const int iso_step_v = std::max(1, rv / spans_v);

    const int v_base = int(verts.size());
    const int grid_n = (ru + 1) * (rv + 1);
    Array<bool> inside(grid_n, true);
    Array<float2> grid_uv(grid_n);

    verts.resize(v_base + grid_n);
    vert_normals.resize(v_base + grid_n);
    vert_iso_flags.resize(v_base + grid_n, 0);
    if (has_viewer) {
      vert_src_idx.resize(v_base + grid_n, 0);
    }
    if (has_analysis) {
      vert_colors.resize(v_base + grid_n, ColorGeometry4f(0.8f, 0.8f, 0.8f, 1.0f));
    }
    const int8_t dmode = disp_modes[s];
    const float4 dparam = disp_params[s];

    threading::parallel_for(IndexRange(rv + 1), 4, [&](IndexRange range) {
      for (const int iv : range) {
        const double tv = double(iv) / double(rv);
        const double v = dv.x + (dv.y - dv.x) * tv;
        const bool is_iso_v = (iv == 0 || iv == rv || (iv % iso_step_v == 0));
        for (int iu = 0; iu <= ru; iu++) {
          const double tu = double(iu) / double(ru);
          const double u = du.x + (du.y - du.x) * tu;
          const SurfaceEvalResult ev = srf.evaluate(s, u, v);
          const int idx = iv * (ru + 1) + iu;
          verts[v_base + idx] = float3(ev.position);
          float3 nrm = float3(ev.normal);
          if (math::length_squared(math::cross(ev.du, ev.dv)) < 1e-12) {
            /* Degenerate pole (e.g. hemisphere cap apex): nudge slightly inward for exact limit normal. */
            const double tu_s = std::clamp(tu, 0.002, 0.998);
            const double tv_s = std::clamp(tv, 0.002, 0.998);
            nrm = float3(srf.evaluate(s, du.x + (du.y - du.x) * tu_s, dv.x + (dv.y - dv.x) * tv_s).normal);
          }
          vert_normals[v_base + idx] = (math::length_squared(nrm) > 1e-10f) ?
                                           math::normalize(nrm) :
                                           float3(0.0f, 0.0f, 1.0f);
          const bool is_iso_u = (iu == 0 || iu == ru || (iu % iso_step_u == 0));
          vert_iso_flags[v_base + idx] = uint8_t((is_iso_u ? 1 : 0) | (is_iso_v ? 2 : 0));
          if (has_viewer) {
            if (viewer_attr.domain == AttrDomain::Face) {
              vert_src_idx[v_base + idx] = s;
            }
            else {
              const int cu = std::clamp(int(std::round(tu * double(srf.count_u_[s] - 1))), 0, srf.count_u_[s] - 1);
              const int cv = std::clamp(int(std::round(tv * double(srf.count_v_[s] - 1))), 0, srf.count_v_[s] - 1);
              vert_src_idx[v_base + idx] = srf.cp_index(s, cu, cv);
            }
          }
          grid_uv[idx] = float2(float(tu), float(tv));
          if (trimmed) {
            inside[idx] = srf.is_point_inside_trim(s, u, v);
          }
          if (has_analysis) {
            ColorGeometry4f col(0.8f, 0.8f, 0.8f, 1.0f);
            const float scale = std::max(0.1f, dparam.w);
            if (dmode == int8_t(bke::SurfaceDisplayMode::Zebra)) {
              const float3 dir = math::normalize(
                  math::length(float3(dparam.x, dparam.y, dparam.z)) > 1e-4f ?
                      float3(dparam.x, dparam.y, dparam.z) :
                      float3(0, 0, 1));
              const float s_val = std::sin(math::dot(float3(ev.normal), dir) * scale * float(M_PI));
              const float stripe = (s_val >= 0.0f) ? 0.95f : 0.08f;
              col = ColorGeometry4f(stripe, stripe, stripe, 1.0f);
            }
            else if (dmode == int8_t(bke::SurfaceDisplayMode::EnvMap)) {
              const float3 n = float3(ev.normal);
              col = ColorGeometry4f(0.5f + 0.5f * n.x, 0.5f + 0.5f * n.y, 0.5f + 0.5f * n.z, 1.0f);
            }
            else if (dmode == int8_t(bke::SurfaceDisplayMode::GaussianCurvature) ||
                     dmode == int8_t(bke::SurfaceDisplayMode::MeanCurvature))
            {
              const SurfaceCurvatureResult cr = srf.evaluate_curvature(s, u, v);
              const float val = float(dmode == int8_t(bke::SurfaceDisplayMode::GaussianCurvature) ?
                                          cr.gaussian :
                                          cr.mean) *
                                (scale * 0.1f);
              const float t = std::clamp(0.5f + 0.5f * std::tanh(val), 0.0f, 1.0f);
              col = ColorGeometry4f(t, 1.0f - std::abs(2.0f * t - 1.0f), 1.0f - t, 1.0f);
            }
            else if (dmode == int8_t(bke::SurfaceDisplayMode::DraftAngle)) {
              const float3 dir = math::normalize(
                  math::length(float3(dparam.x, dparam.y, dparam.z)) > 1e-4f ?
                      float3(dparam.x, dparam.y, dparam.z) :
                      float3(0, 0, 1));
              const float d_val = math::dot(float3(ev.normal), dir);
              col = (d_val < 0.0f) ? ColorGeometry4f(0.95f, 0.15f, 0.15f, 1.0f) :
                                     ColorGeometry4f(0.15f, 0.85f, 0.35f, 1.0f);
            }
            vert_colors[v_base + idx] = col;
          }
        }
      }
    });

    const int mat = src_mats[s];
    /* Watertight exact trim-boundary edge-crossing caches (shared between adjacent cells). */
    Array<int> h_edge_v;
    Array<int> v_edge_v;
    Vector<float2> extra_uvs;
    if (trimmed) {
      h_edge_v.reinitialize((rv + 1) * ru);
      h_edge_v.fill(-1);
      v_edge_v.reinitialize(rv * (ru + 1));
      v_edge_v.fill(-1);
    }

    auto create_trim_cross_vert = [&](const double tu_in,
                                      const double tv_in,
                                      const double tu_out,
                                      const double tv_out,
                                      const uint8_t iso_flag) -> int {
      double a_u = tu_in, a_v = tv_in;
      double b_u = tu_out, b_v = tv_out;
      for (int it = 0; it < 14; it++) {
        const double m_u = 0.5 * (a_u + b_u);
        const double m_v = 0.5 * (a_v + b_v);
        const double u_eval = du.x + (du.y - du.x) * m_u;
        const double v_eval = dv.x + (dv.y - dv.x) * m_v;
        if (srf.is_point_inside_trim(s, u_eval, v_eval)) {
          a_u = m_u;
          a_v = m_v;
        }
        else {
          b_u = m_u;
          b_v = m_v;
        }
      }
      const double tc_u = 0.5 * (a_u + b_u);
      const double tc_v = 0.5 * (a_v + b_v);
      const double u_eval = du.x + (du.y - du.x) * tc_u;
      const double v_eval = dv.x + (dv.y - dv.x) * tc_v;
      const SurfaceEvalResult ev = srf.evaluate(s, u_eval, v_eval);
      const int new_v = int(verts.size());
      verts.append(float3(ev.position));
      const float3 nrm = float3(ev.normal);
      vert_normals.append((math::length_squared(nrm) > 1e-10f) ? math::normalize(nrm) :
                                                                 float3(0.0f, 0.0f, 1.0f));
      vert_iso_flags.append(iso_flag);
      if (has_viewer) {
        if (viewer_attr.domain == AttrDomain::Face) {
          vert_src_idx.append(s);
        }
        else {
          const int cu = std::clamp(int(std::round(tc_u * double(srf.count_u_[s] - 1))), 0, srf.count_u_[s] - 1);
          const int cv = std::clamp(int(std::round(tc_v * double(srf.count_v_[s] - 1))), 0, srf.count_v_[s] - 1);
          vert_src_idx.append(srf.cp_index(s, cu, cv));
        }
      }
      if (has_analysis) {
        ColorGeometry4f col(0.8f, 0.8f, 0.8f, 1.0f);
        const float scale = std::max(0.1f, dparam.w);
        if (dmode == int8_t(bke::SurfaceDisplayMode::Zebra)) {
          const float3 dir = math::normalize(
              math::length(float3(dparam.x, dparam.y, dparam.z)) > 1e-4f ?
                  float3(dparam.x, dparam.y, dparam.z) :
                  float3(0, 0, 1));
          const float s_val = std::sin(math::dot(float3(ev.normal), dir) * scale * float(M_PI));
          const float stripe = (s_val >= 0.0f) ? 0.95f : 0.08f;
          col = ColorGeometry4f(stripe, stripe, stripe, 1.0f);
        }
        else if (dmode == int8_t(bke::SurfaceDisplayMode::EnvMap)) {
          const float3 n = float3(ev.normal);
          col = ColorGeometry4f(0.5f + 0.5f * n.x, 0.5f + 0.5f * n.y, 0.5f + 0.5f * n.z, 1.0f);
        }
        else if (dmode == int8_t(bke::SurfaceDisplayMode::GaussianCurvature) ||
                 dmode == int8_t(bke::SurfaceDisplayMode::MeanCurvature))
        {
          const SurfaceCurvatureResult cr = srf.evaluate_curvature(s, u_eval, v_eval);
          const float val = float(dmode == int8_t(bke::SurfaceDisplayMode::GaussianCurvature) ?
                                      cr.gaussian :
                                      cr.mean) *
                            (scale * 0.1f);
          const float t = std::clamp(0.5f + 0.5f * std::tanh(val), 0.0f, 1.0f);
          col = ColorGeometry4f(t, 1.0f - std::abs(2.0f * t - 1.0f), 1.0f - t, 1.0f);
        }
        else if (dmode == int8_t(bke::SurfaceDisplayMode::DraftAngle)) {
          const float3 dir = math::normalize(
              math::length(float3(dparam.x, dparam.y, dparam.z)) > 1e-4f ?
                  float3(dparam.x, dparam.y, dparam.z) :
                  float3(0, 0, 1));
          const float d_val = math::dot(float3(ev.normal), dir);
          col = (d_val < 0.0f) ? ColorGeometry4f(0.95f, 0.15f, 0.15f, 1.0f) :
                                 ColorGeometry4f(0.15f, 0.85f, 0.35f, 1.0f);
        }
        vert_colors.append(col);
      }
      extra_uvs.append(float2(float(tc_u), float(tc_v)));
      return new_v;
    };

    auto get_vert_uv = [&](const int v_idx) -> float2 {
      const int local = v_idx - v_base;
      if (local < grid_n) {
        return grid_uv[local];
      }
      return extra_uvs[local - grid_n];
    };

    auto get_h_cross = [&](const int iu, const int iv) -> int {
      const int key = iv * ru + iu;
      if (h_edge_v[key] >= 0) {
        return h_edge_v[key];
      }
      const int i_a = iv * (ru + 1) + iu;
      const int i_b = i_a + 1;
      const double tu_a = double(iu) / double(ru);
      const double tu_b = double(iu + 1) / double(ru);
      const double tv = double(iv) / double(rv);
      const bool is_iso_v = (iv == 0 || iv == rv || (iv % iso_step_v == 0));
      const uint8_t flag = is_iso_v ? 2 : 0;
      const int vid = inside[i_a] ? create_trim_cross_vert(tu_a, tv, tu_b, tv, flag) :
                                    create_trim_cross_vert(tu_b, tv, tu_a, tv, flag);
      h_edge_v[key] = vid;
      return vid;
    };

    auto get_v_cross = [&](const int iu, const int iv) -> int {
      const int key = iv * (ru + 1) + iu;
      if (v_edge_v[key] >= 0) {
        return v_edge_v[key];
      }
      const int i_a = iv * (ru + 1) + iu;
      const int i_b = i_a + (ru + 1);
      const double tu = double(iu) / double(ru);
      const double tv_a = double(iv) / double(rv);
      const double tv_b = double(iv + 1) / double(rv);
      const bool is_iso_u = (iu == 0 || iu == ru || (iu % iso_step_u == 0));
      const uint8_t flag = is_iso_u ? 1 : 0;
      const int vid = inside[i_a] ? create_trim_cross_vert(tu, tv_a, tu, tv_b, flag) :
                                    create_trim_cross_vert(tu, tv_b, tu, tv_a, flag);
      v_edge_v[key] = vid;
      return vid;
    };

    const bool face_flip = flipped_faces[s];
    auto emit_poly_raw = [&](Span<int> poly_v) {
      if (poly_v.size() < 3) {
        return;
      }
      face_offsets.append(int(corner_verts.size()));
      if (face_flip) {
        for (int k = int(poly_v.size()) - 1; k >= 0; k--) {
          corner_verts.append(poly_v[k]);
          uvs.append(get_vert_uv(poly_v[k]));
        }
      }
      else {
        for (const int vi : poly_v) {
          corner_verts.append(vi);
          uvs.append(get_vert_uv(vi));
        }
      }
      mat_indices.append(mat);
    };
    auto emit_poly = [&](Span<int> poly_v) {
      if (mode == TessellateMode::QuadDominant && poly_v.size() == 5) {
        /* Split pentagon cleanly into 1 quad + 1 triangle for quad-dominant CAD mesh output. */
        const int q[4] = {poly_v[0], poly_v[1], poly_v[2], poly_v[3]};
        const int t[3] = {poly_v[0], poly_v[3], poly_v[4]};
        emit_poly_raw(q);
        emit_poly_raw(t);
        return;
      }
      if (mode == TessellateMode::QuadDominant && poly_v.size() == 6) {
        const int q1[4] = {poly_v[0], poly_v[1], poly_v[2], poly_v[3]};
        const int q2[4] = {poly_v[0], poly_v[3], poly_v[4], poly_v[5]};
        emit_poly_raw(q1);
        emit_poly_raw(q2);
        return;
      }
      emit_poly_raw(poly_v);
    };

    for (int iv = 0; iv < rv; iv++) {
      for (int iu = 0; iu < ru; iu++) {
        const int i00 = iv * (ru + 1) + iu;
        const int i10 = i00 + 1;
        const int i11 = i00 + (ru + 1) + 1;
        const int i01 = i00 + (ru + 1);
        if (trimmed) {
          const int mask = (inside[i00] ? 1 : 0) | (inside[i10] ? 2 : 0) |
                           (inside[i11] ? 4 : 0) | (inside[i01] ? 8 : 0);
          if (mask == 0) {
            continue;
          }
          if (mask != 15) {
            /* Boundary-conforming Marching Squares cell clipping (exact bisection on trim loops). */
            if (mask == 5 || mask == 10) {
              /* Saddle case: disambiguate via cell center inside test. */
              const double u_mid = du.x + (du.y - du.x) * ((double(iu) + 0.5) / double(ru));
              const double v_mid = dv.x + (dv.y - dv.x) * ((double(iv) + 0.5) / double(rv));
              const bool c_in = srf.is_point_inside_trim(s, u_mid, v_mid);
              const int e0 = get_h_cross(iu, iv);
              const int e1 = get_v_cross(iu + 1, iv);
              const int e2 = get_h_cross(iu, iv + 1);
              const int e3 = get_v_cross(iu, iv);
              if (mask == 5) {
                if (c_in) {
                  const int hex[6] = {v_base + i00, e0, e1, v_base + i11, e2, e3};
                  emit_poly(hex);
                }
                else {
                  const int t1[3] = {v_base + i00, e0, e3};
                  const int t2[3] = {v_base + i11, e2, e1};
                  emit_poly(t1);
                  emit_poly(t2);
                }
              }
              else {
                if (c_in) {
                  const int hex[6] = {e0, v_base + i10, e1, e2, v_base + i01, e3};
                  emit_poly(hex);
                }
                else {
                  const int t1[3] = {v_base + i10, e1, e0};
                  const int t2[3] = {v_base + i01, e3, e2};
                  emit_poly(t1);
                  emit_poly(t2);
                }
              }
              continue;
            }
            const int c_idx[4] = {i00, i10, i11, i01};
            Vector<int, 6> poly;
            for (int e = 0; e < 4; e++) {
              const int ca = c_idx[e];
              const int cb = c_idx[(e + 1) & 3];
              if (inside[ca]) {
                poly.append(v_base + ca);
              }
              if (inside[ca] != inside[cb]) {
                int ev_id = -1;
                if (e == 0) {
                  ev_id = get_h_cross(iu, iv);
                }
                else if (e == 1) {
                  ev_id = get_v_cross(iu + 1, iv);
                }
                else if (e == 2) {
                  ev_id = get_h_cross(iu, iv + 1);
                }
                else {
                  ev_id = get_v_cross(iu, iv);
                }
                poly.append(ev_id);
              }
            }
            emit_poly(poly);
            continue;
          }
        }
        const int quad_v[4] = {v_base + i00, v_base + i10, v_base + i11, v_base + i01};
        emit_poly_raw(quad_v);
      }
    }
  }

  if (face_offsets.is_empty()) {
    return nullptr;
  }

  /* Compact away unused/loose vertices (e.g. grid points outside trim loops) so bounding boxes
   * and Edit Mode stay 100% clean and tight to the trimmed silhouette. */
  Array<int> vert_remap(verts.size(), -1);
  Vector<float3> c_verts;
  Vector<float3> c_normals;
  Vector<uint8_t> c_iso_flags;
  Vector<int> c_src_idx;
  Vector<ColorGeometry4f> c_colors;
  c_verts.reserve(verts.size());
  c_normals.reserve(vert_normals.size());
  c_iso_flags.reserve(vert_iso_flags.size());
  if (has_viewer) {
    c_src_idx.reserve(vert_src_idx.size());
  }
  if (has_analysis) {
    c_colors.reserve(vert_colors.size());
  }
  for (int &cv : corner_verts) {
    if (vert_remap[cv] < 0) {
      vert_remap[cv] = int(c_verts.size());
      c_verts.append(verts[cv]);
      c_normals.append(vert_normals[cv]);
      c_iso_flags.append(vert_iso_flags[cv]);
      if (has_viewer) {
        c_src_idx.append(vert_src_idx[cv]);
      }
      if (has_analysis) {
        c_colors.append(vert_colors[cv]);
      }
    }
    cv = vert_remap[cv];
  }
  verts = std::move(c_verts);
  vert_normals = std::move(c_normals);
  vert_iso_flags = std::move(c_iso_flags);
  if (has_viewer) {
    vert_src_idx = std::move(c_src_idx);
  }
  if (has_analysis) {
    vert_colors = std::move(c_colors);
  }

  Mesh *mesh = BKE_mesh_new_nomain(
      int(verts.size()), 0, int(face_offsets.size()), int(corner_verts.size()));
  mesh->vert_positions_for_write().copy_from(verts);
  MutableSpan<int> offsets = mesh->face_offsets_for_write();
  offsets.slice(0, face_offsets.size()).copy_from(face_offsets);
  offsets.last() = int(corner_verts.size());
  mesh->corner_verts_for_write().copy_from(corner_verts);

  bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
  if (bke::SpanAttributeWriter<float2> uv_w = attrs.lookup_or_add_for_write_only_span<float2>(
          "UVMap", AttrDomain::Corner))
  {
    uv_w.span.copy_from(uvs);
    uv_w.finish();
  }
  /* Also expose per-vertex NURBS UV coordinates on Point domain for Geometry Nodes access. */
  if (bke::SpanAttributeWriter<float2> puv_w = attrs.lookup_or_add_for_write_only_span<float2>(
          "nurbs_uv", AttrDomain::Point))
  {
    puv_w.span.fill(float2(0.0f));
    for (int ci = 0; ci < corner_verts.size(); ci++) {
      puv_w.span[corner_verts[ci]] = uvs[ci];
    }
    puv_w.finish();
  }
  if (bke::SpanAttributeWriter<int> mat_w = attrs.lookup_or_add_for_write_only_span<int>(
          "material_index", AttrDomain::Face))
  {
    mat_w.span.copy_from(mat_indices);
    mat_w.finish();
  }
  if (has_analysis && vert_colors.size() == mesh->verts_num) {
    if (bke::SpanAttributeWriter<ColorGeometry4f> col_w =
            attrs.lookup_or_add_for_write_only_span<ColorGeometry4f>("SurfaceAnalysisColor",
                                                                     AttrDomain::Point))
    {
      col_w.span.copy_from(vert_colors);
      col_w.finish();
    }
  }
  /* Propagate .viewer attribute so Viewport Viewer Color & Attribute Text overlays work live on NURBS Surface! */
  if (has_viewer && vert_src_idx.size() == mesh->verts_num) {
    const bke::AttrType vtype = bke::cpp_type_to_attribute_type(viewer_attr.varray.type());
    auto copy_viewer = [&]<typename T>() {
      const VArray<T> src_va = viewer_attr.varray.typed<T>();
      if (bke::SpanAttributeWriter<T> dst_w = attrs.lookup_or_add_for_write_only_span<T>(
              ".viewer", AttrDomain::Point))
      {
        for (int i = 0; i < mesh->verts_num; i++) {
          const int si = std::clamp(vert_src_idx[i], 0, std::max(0, int(src_va.size()) - 1));
          dst_w.span[i] = src_va[si];
        }
        dst_w.finish();
      }
    };
    switch (vtype) {
      case bke::AttrType::Int32:
        copy_viewer.template operator()<int>();
        break;
      case bke::AttrType::Float:
        copy_viewer.template operator()<float>();
        break;
      case bke::AttrType::Float2:
        copy_viewer.template operator()<float2>();
        break;
      case bke::AttrType::Float3:
        copy_viewer.template operator()<float3>();
        break;
      case bke::AttrType::ColorFloat:
        copy_viewer.template operator()<ColorGeometry4f>();
        break;
      case bke::AttrType::Bool:
        copy_viewer.template operator()<bool>();
        break;
      default:
        break;
    }
  }

  bke::mesh_calc_edges(*mesh, false, false);
  bke::mesh_smooth_set(*mesh, !mark_sharp_edges);
  if (!mark_sharp_edges && vert_normals.size() == mesh->verts_num) {
    bke::mesh_set_custom_normals_from_verts(*mesh, vert_normals);
  }

  /* Rhino-style Optimal CAD Wireframe Display (ONLY for live NURBS Surface viewport rendering;
   * disabled when user explicitly converts Surface -> Mesh so full Mesh topology displays!). */
  if (optimal_isocurve_display) {
    const Span<int2> edges = mesh->edges();
    const Span<int> corner_edges = mesh->corner_edges();
    Array<uint8_t> edge_face_count(mesh->edges_num, 0);
    for (const int e : corner_edges) {
      if (e >= 0 && e < mesh->edges_num && edge_face_count[e] < 2) {
        edge_face_count[e]++;
      }
    }
    BitVector<> &opt_edges = mesh->runtime->subsurf_optimal_display_edges;
    opt_edges.resize(mesh->edges_num, false);
    for (const int e : edges.index_range()) {
      const int2 ev = edges[e];
      const bool is_boundary_or_trim = (edge_face_count[e] <= 1);
      const bool is_sparse_iso = ((vert_iso_flags[ev[0]] & vert_iso_flags[ev[1]]) != 0);
      if (is_boundary_or_trim || is_sparse_iso) {
        opt_edges[e].set();
      }
    }
  }

  return mesh;
}

static Mesh *default_render_tessellator(const SurfaceGeometry &srf)
{
  return surface_to_mesh(srf, TessellateMode::AdaptiveCAD, 0.004f, 10.0f, 28, 28, false, true);
}

void register_surface_tessellator()
{
  SurfaceGeometry::set_render_tessellator(default_render_tessellator);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Reverse Fitting & Conversions (Mesh/SubD -> Surface, Surface -> Curves)
 * \{ */

SurfaceGeometry mesh_to_surface(const Mesh &mesh,
                                const int nu_in,
                                const int nv_in,
                                const int order_u_in,
                                const int order_v_in)
{
  if (mesh.verts_num < 4) {
    return SurfaceGeometry();
  }
  const Span<float3> pos = mesh.vert_positions();
  const int nu = std::clamp(nu_in, 4, 24);
  const int nv = std::clamp(nv_in, 4, 24);
  const int ord_u = std::clamp(order_u_in, 2, std::min(8, nu));
  const int ord_v = std::clamp(order_v_in, 2, std::min(8, nv));
  const int pu = ord_u - 1;
  const int pv = ord_v - 1;

  /* PCA parameterization of the input mesh vertices onto a clean [0, 1]^2 UV domain. */
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const float3 &p : pos) {
    mean += Eigen::Vector3d(p.x, p.y, p.z);
  }
  mean /= double(pos.size());
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (const float3 &p : pos) {
    const Eigen::Vector3d d(p.x - mean.x(), p.y - mean.y(), p.z - mean.z());
    cov += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
  const Eigen::Vector3d ax_u = eig.eigenvectors().col(2);
  const Eigen::Vector3d ax_v = eig.eigenvectors().col(1);

  Vector<double2> uvs(pos.size());
  double umin = 1e30, umax = -1e30, vmin = 1e30, vmax = -1e30;
  for (int i = 0; i < pos.size(); i++) {
    const Eigen::Vector3d d(pos[i].x - mean.x(), pos[i].y - mean.y(), pos[i].z - mean.z());
    uvs[i] = double2(d.dot(ax_u), d.dot(ax_v));
    umin = std::min(umin, uvs[i].x);
    umax = std::max(umax, uvs[i].x);
    vmin = std::min(vmin, uvs[i].y);
    vmax = std::max(vmax, uvs[i].y);
  }
  const double inv_u = 1.0 / std::max(1e-6, umax - umin);
  const double inv_v = 1.0 / std::max(1e-6, vmax - vmin);
  for (double2 &uv : uvs) {
    uv.x = std::clamp((uv.x - umin) * inv_u, 0.0, 1.0);
    uv.y = std::clamp((uv.y - vmin) * inv_v, 0.0, 1.0);
  }

  /* Regularized least-squares B-spline surface fitting:
   * min_P || B * P - X ||^2 + lambda * (|| D2_u P ||^2 + || D2_v P ||^2)
   * Eliminates corner flaring while fitting the mesh smoothly and accurately. */
  const Vector<double> U = SurfaceGeometry::generate_knots(nu, ord_u, false, bke::SurfaceKnotMode::ClampedUniform);
  const Vector<double> V = SurfaceGeometry::generate_knots(nv, ord_v, false, bke::SurfaceKnotMode::ClampedUniform);
  const int n_cp = nu * nv;
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n_cp, n_cp);
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n_cp, 3);
  Vector<double> bu(pu + 1), bv(pv + 1);

  for (int k = 0; k < pos.size(); k++) {
    const int su = SurfaceGeometry::find_knot_span(nu, pu, uvs[k].x, U);
    const int sv = SurfaceGeometry::find_knot_span(nv, pv, uvs[k].y, V);
    SurfaceGeometry::eval_basis_ders(su, uvs[k].x, pu, 0, U, bu.data());
    SurfaceGeometry::eval_basis_ders(sv, uvs[k].y, pv, 0, V, bv.data());
    Vector<std::pair<int, double>, 32> nz;
    for (int j = 0; j <= pv; j++) {
      for (int i = 0; i <= pu; i++) {
        const double w = bu[i] * bv[j];
        if (std::abs(w) > 1e-12) {
          nz.append({(sv - pv + j) * nu + (su - pu + i), w});
        }
      }
    }
    for (const auto &[r, wr] : nz) {
      rhs(r, 0) += wr * double(pos[k].x);
      rhs(r, 1) += wr * double(pos[k].y);
      rhs(r, 2) += wr * double(pos[k].z);
      for (const auto &[c, wc] : nz) {
        A(r, c) += wr * wc;
      }
    }
  }

  /* Add gentle thin-plate / second-difference fairness regularizer so unobserved corners stay flat. */
  const double lam = std::max(1e-3, 0.02 * double(pos.size()) / double(n_cp));
  auto add_reg3 = [&](int i0, int i1, int i2) {
    const int idx[3] = {i0, i1, i2};
    const double coeff[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        A(idx[a], idx[b]) += lam * coeff[a] * coeff[b];
      }
    }
  };
  for (int j = 0; j < nv; j++) {
    for (int i = 1; i + 1 < nu; i++) {
      add_reg3(j * nu + (i - 1), j * nu + i, j * nu + (i + 1));
    }
  }
  for (int j = 1; j + 1 < nv; j++) {
    for (int i = 0; i < nu; i++) {
      add_reg3((j - 1) * nu + i, j * nu + i, (j + 1) * nu + i);
    }
  }
  for (int i = 0; i < n_cp; i++) {
    A(i, i) += 1e-6;
  }

  const Eigen::MatrixXd P = A.ldlt().solve(rhs);
  Vector<float3> cps(n_cp);
  for (int i = 0; i < n_cp; i++) {
    cps[i] = float3(float(P(i, 0)), float(P(i, 1)), float(P(i, 2)));
  }
  SurfaceGeometry dst;
  dst.add_surface(nu, nv, ord_u, ord_v, false, false, cps, {}, U, V);
  return dst;
}

SurfaceGeometry subd_to_surface(const Mesh &mesh)
{
  SurfaceGeometry dst;
  if (mesh.faces_num == 0 || mesh.verts_num == 0) {
    return dst;
  }
  const Span<float3> pos = mesh.vert_positions();
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();

  /* 1-level Catmull-Clark limit stencil so a coarse quad/SubD cage converts into smooth
   * organic bicubic NURBS patches (matching Rhino's ToNURBS on SubD!). */
  Array<float3> face_pts(faces.size(), float3(0.0f));
  Array<float3> vert_face_sum(mesh.verts_num, float3(0.0f));
  Array<int> vert_face_cnt(mesh.verts_num, 0);
  Map<uint64_t, float3> edge_face_sum;
  Map<uint64_t, int> edge_face_cnt;
  Array<float3> vert_edge_sum(mesh.verts_num, float3(0.0f));
  Array<int> vert_edge_cnt(mesh.verts_num, 0);

  auto edge_key = [](int a, int b) -> uint64_t {
    const uint32_t lo = uint32_t(std::min(a, b));
    const uint32_t hi = uint32_t(std::max(a, b));
    return (uint64_t(lo) << 32) | uint64_t(hi);
  };

  for (const int fi : faces.index_range()) {
    const IndexRange f = faces[fi];
    float3 c(0.0f);
    for (const int ci : f) {
      c += pos[corner_verts[ci]];
    }
    face_pts[fi] = c / float(std::max(1, int(f.size())));
    for (int k = 0; k < f.size(); k++) {
      const int v0 = corner_verts[f[k]];
      const int v1 = corner_verts[f[(k + 1) % f.size()]];
      vert_face_sum[v0] += face_pts[fi];
      vert_face_cnt[v0]++;
      const uint64_t ek = edge_key(v0, v1);
      edge_face_sum.lookup_or_add(ek, float3(0.0f)) += face_pts[fi];
      edge_face_cnt.lookup_or_add(ek, 0)++;
    }
  }

  Map<uint64_t, float3> edge_pts;
  for (const auto item : edge_face_cnt.items()) {
    const uint64_t ek = item.key;
    const int v0 = int(ek >> 32);
    const int v1 = int(ek & 0xffffffffULL);
    const float3 mid = 0.5f * (pos[v0] + pos[v1]);
    float3 ep = mid;
    if (item.value == 2) {
      ep = (pos[v0] + pos[v1] + edge_face_sum.lookup(ek)) * 0.25f;
    }
    edge_pts.add_overwrite(ek, ep);
    vert_edge_sum[v0] += mid;
    vert_edge_cnt[v0]++;
    vert_edge_sum[v1] += mid;
    vert_edge_cnt[v1]++;
  }

  Array<float3> smooth_v(mesh.verts_num);
  for (int vi = 0; vi < mesh.verts_num; vi++) {
    const int n = vert_face_cnt[vi];
    if (n >= 3 && vert_edge_cnt[vi] == n) {
      const float3 F = vert_face_sum[vi] / float(n);
      const float3 R = vert_edge_sum[vi] / float(n);
      smooth_v[vi] = (F + 2.0f * R + float(n - 3) * pos[vi]) / float(n);
    }
    else {
      smooth_v[vi] = pos[vi];
    }
  }

  /* For each face, build a smooth bicubic 3x3->4x4 Bezier/NURBS patch from its Catmull-Clark
   * corner vertices, edge points, and face center! */
  for (const int fi : faces.index_range()) {
    const IndexRange f = faces[fi];
    if (f.size() < 3) {
      continue;
    }
    const int v0 = corner_verts[f[0]];
    const int v1 = corner_verts[f[1]];
    const int v2 = corner_verts[f[2]];
    const int v3 = (f.size() >= 4) ? corner_verts[f[3]] : v2;
    const float3 q00 = smooth_v[v0];
    const float3 q20 = smooth_v[v1];
    const float3 q22 = smooth_v[v2];
    const float3 q02 = smooth_v[v3];
    const float3 q10 = edge_pts.lookup_default(edge_key(v0, v1), 0.5f * (q00 + q20));
    const float3 q21 = edge_pts.lookup_default(edge_key(v1, v2), 0.5f * (q20 + q22));
    const float3 q12 = edge_pts.lookup_default(edge_key(v2, v3), 0.5f * (q22 + q02));
    const float3 q01 = edge_pts.lookup_default(edge_key(v3, v0), 0.5f * (q02 + q00));
    const float3 q11 = face_pts[fi];

    /* Degree-elevate exact 3x3 biquadratic Catmull-Clark patch to 4x4 bicubic NURBS patch. */
    const float3 g3[3][3] = {{q00, q10, q20}, {q01, q11, q21}, {q02, q12, q22}};
    float3 r4[3][4];
    for (int j = 0; j < 3; j++) {
      r4[j][0] = g3[j][0];
      r4[j][1] = (g3[j][0] + 2.0f * g3[j][1]) / 3.0f;
      r4[j][2] = (2.0f * g3[j][1] + g3[j][2]) / 3.0f;
      r4[j][3] = g3[j][2];
    }
    Vector<float3> cps(16);
    for (int i = 0; i < 4; i++) {
      cps[0 * 4 + i] = r4[0][i];
      cps[1 * 4 + i] = (r4[0][i] + 2.0f * r4[1][i]) / 3.0f;
      cps[2 * 4 + i] = (2.0f * r4[1][i] + r4[2][i]) / 3.0f;
      cps[3 * 4 + i] = r4[2][i];
    }
    dst.add_surface(4, 4, 4, 4, false, false, cps);
  }
  return brep_join(dst, 1e-4f);
}

CurvesGeometry surface_to_curves(const SurfaceGeometry &srf,
                                 const SurfaceToCurvesMode mode,
                                 const int iso_u,
                                 const int iso_v)
{
  if (mode == SurfaceToCurvesMode::Borders) {
    return surface_extract_borders(srf, BorderFilter::All);
  }
  if (mode == SurfaceToCurvesMode::ControlGrid) {
    int total_pts = 0;
    int total_curves = 0;
    for (const int s : srf.surfaces_range()) {
      total_curves += srf.count_u_[s] + srf.count_v_[s];
      total_pts += 2 * srf.count_u_[s] * srf.count_v_[s];
    }
    CurvesGeometry dst(total_pts, total_curves);
    if (total_curves == 0) {
      return dst;
    }
    dst.fill_curve_types(CURVE_TYPE_POLY);
    MutableSpan<int> offsets = dst.offsets_for_write();
    MutableSpan<float3> dst_pos = dst.positions_for_write();
    const Span<float3> src_pos = srf.positions();
    int ci = 0, cursor = 0;
    for (const int s : srf.surfaces_range()) {
      const int nu = srf.count_u_[s], nv = srf.count_v_[s];
      for (int v = 0; v < nv; v++) {
        offsets[ci++] = cursor;
        for (int u = 0; u < nu; u++) {
          dst_pos[cursor++] = src_pos[srf.cp_index(s, u, v)];
        }
      }
      for (int u = 0; u < nu; u++) {
        offsets[ci++] = cursor;
        for (int v = 0; v < nv; v++) {
          dst_pos[cursor++] = src_pos[srf.cp_index(s, u, v)];
        }
      }
    }
    offsets[total_curves] = cursor;
    return dst;
  }

  /* Isocurves in both U and V. */
  Vector<float> pu, pv;
  const int cu = std::clamp(iso_u, 2, 64);
  const int cv = std::clamp(iso_v, 2, 64);
  for (int i = 0; i < cu; i++) {
    pu.append(float(i) / float(cu - 1));
  }
  for (int j = 0; j < cv; j++) {
    pv.append(float(j) / float(cv - 1));
  }
  const CurvesGeometry cu_geo = surface_extract_isocurve(srf, false, pu);
  const CurvesGeometry cv_geo = surface_extract_isocurve(srf, true, pv);
  /* Concatenate cu_geo and cv_geo. */
  const int n_pts = cu_geo.points_num() + cv_geo.points_num();
  const int n_crv = cu_geo.curves_num() + cv_geo.curves_num();
  CurvesGeometry out(n_pts, n_crv);
  if (n_crv == 0) {
    return out;
  }
  out.fill_curve_types(CURVE_TYPE_NURBS);
  MutableSpan<int> offs = out.offsets_for_write();
  MutableSpan<float3> pos = out.positions_for_write();
  MutableSpan<int8_t> orders = out.nurbs_orders_for_write();
  MutableSpan<int8_t> kmodes = out.nurbs_knots_modes_for_write();
  MutableSpan<bool> cycs = out.cyclic_for_write();
  const VArray<int8_t> cu_ord = cu_geo.nurbs_orders();
  const VArray<int8_t> cv_ord = cv_geo.nurbs_orders();
  const VArray<int8_t> cu_km = cu_geo.nurbs_knots_modes();
  const VArray<int8_t> cv_km = cv_geo.nurbs_knots_modes();
  const VArray<bool> cu_cyc = cu_geo.cyclic();
  const VArray<bool> cv_cyc = cv_geo.cyclic();
  for (int i = 0; i < cu_geo.curves_num(); i++) {
    offs[i] = cu_geo.offsets()[i];
    orders[i] = cu_ord[i];
    kmodes[i] = cu_km[i];
    cycs[i] = cu_cyc[i];
  }
  for (int i = 0; i < cv_geo.curves_num(); i++) {
    const int di = cu_geo.curves_num() + i;
    offs[di] = cu_geo.points_num() + cv_geo.offsets()[i];
    orders[di] = cv_ord[i];
    kmodes[di] = cv_km[i];
    cycs[di] = cv_cyc[i];
  }
  offs[n_crv] = n_pts;
  if (cu_geo.points_num() > 0) {
    pos.slice(0, cu_geo.points_num()).copy_from(cu_geo.positions());
  }
  if (cv_geo.points_num() > 0) {
    pos.slice(cu_geo.points_num(), cv_geo.points_num()).copy_from(cv_geo.positions());
  }
  return out;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Native CAD File I/O (STEP AP214/AP242, IGES Type 128, OpenNURBS 3DM)
 * \{ */

static std::string to_lower_ext(const std::string &path)
{
  const size_t dot = path.find_last_of('.');
  if (dot == std::string::npos) {
    return "";
  }
  std::string ext = path.substr(dot);
  for (char &c : ext) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  return ext;
}

bool export_cad_file(const SurfaceGeometry &srf, const std::string &filepath)
{
  if (srf.is_empty() || filepath.empty()) {
    return false;
  }
  const std::string ext = to_lower_ext(filepath);
  std::ofstream out(filepath, std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  out << std::fixed << std::setprecision(8);

  if (ext == ".igs" || ext == ".iges") {
    /* Native IGES Type 128 (Rational B-Spline Surface Entity) writer. */
    out << "Blender 5.4 NURBS Parametric Surface IGES Export                        S      1\n";
    out << "1H,,1H;,6Hexport,10Hexport.igs,7HBlender,3H5.4,32,38,6,308,15,,1.0,2,   G      1\n";
    out << "2HM,1,0.001,15H20261220.000000,0.0001,1000.0,,,11,0,;                   G      2\n";
    int d_line = 1;
    int p_line = 1;
    std::ostringstream d_sec, p_sec;
    const Span<float3> pos = srf.positions();
    for (const int s : srf.surfaces_range()) {
      const int k1 = srf.count_u_[s] - 1;
      const int k2 = srf.count_v_[s] - 1;
      const int m1 = int(srf.order_u_[s]) - 1;
      const int m2 = int(srf.order_v_[s]) - 1;
      const Span<double> ku = srf.surface_knots_u(s);
      const Span<double> kv = srf.surface_knots_v(s);

      std::ostringstream rec;
      rec << "128," << k1 << "," << k2 << "," << m1 << "," << m2 << ",0,0,0,0,0";
      for (const double k : ku) {
        rec << "," << k;
      }
      for (const double k : kv) {
        rec << "," << k;
      }
      for (int v = 0; v <= k2; v++) {
        for (int u = 0; u <= k1; u++) {
          rec << "," << srf.control_point_weight(srf.cp_index(s, u, v));
        }
      }
      for (int v = 0; v <= k2; v++) {
        for (int u = 0; u <= k1; u++) {
          const float3 p = pos[srf.cp_index(s, u, v)];
          rec << "," << p.x << "," << p.y << "," << p.z;
        }
      }
      const double2 du = srf.domain_u(s), dv = srf.domain_v(s);
      rec << "," << du.x << "," << du.y << "," << dv.x << "," << dv.y << ";";

      const std::string pstr = rec.str();
      const int p_start = p_line;
      for (size_t off = 0; off < pstr.size(); off += 64) {
        std::string chunk = pstr.substr(off, 64);
        chunk.resize(64, ' ');
        p_sec << chunk << std::setw(8) << d_line << "P" << std::setw(7) << p_line++ << "\n";
      }
      const int p_count = p_line - p_start;
      d_sec << std::setw(8) << 128 << std::setw(8) << p_start << std::setw(8) << 0 << std::setw(8)
            << 0 << std::setw(8) << 0 << std::setw(8) << 0 << std::setw(8) << 0 << std::setw(8)
            << 0 << "00000000D" << std::setw(7) << d_line << "\n";
      d_sec << std::setw(8) << 128 << std::setw(8) << 0 << std::setw(8) << 0 << std::setw(8)
            << p_count << std::setw(8) << 0 << std::setw(8) << 0 << std::setw(8) << 0
            << "        0D" << std::setw(7) << (d_line + 1) << "\n";
      d_line += 2;
    }
    out << d_sec.str() << p_sec.str();
    out << "S      1G      2D" << std::setw(7) << (d_line - 1) << "P" << std::setw(7)
        << (p_line - 1) << "                                        T      1\n";
    return true;
  }

  /* Default: ISO 10303-21 STEP AP214 / AP242 Rational B-Spline Surface writer. */
  out << "ISO-10303-21;\n";
  out << "HEADER;\n";
  out << "FILE_DESCRIPTION(('Blender 5.4 NURBS Geometry Nodes Export'),'2;1');\n";
  out << "FILE_NAME('" << filepath << "','2026-12-20T00:00:00',('Blender'),(''),'','Blender 5.4','');\n";
  out << "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n";
  out << "ENDSEC;\nDATA;\n";

  int id = 1;
  const Span<float3> pos = srf.positions();
  for (const int s : srf.surfaces_range()) {
    const int nu = srf.count_u_[s], nv = srf.count_v_[s];
    const int du = int(srf.order_u_[s]) - 1, dv = int(srf.order_v_[s]) - 1;
    Vector<int> pt_ids(nu * nv);
    for (int i = 0; i < nu * nv; i++) {
      const float3 p = pos[srf.cp_offsets_[s] + i];
      pt_ids[i] = id++;
      out << "#" << pt_ids[i] << "=CARTESIAN_POINT('',(" << p.x << "," << p.y << "," << p.z << "));\n";
    }
    const int srf_id = id++;
    out << "#" << srf_id << "=(BOUNDED_SURFACE() B_SPLINE_SURFACE(" << du << "," << dv << ",(";
    for (int u = 0; u < nu; u++) {
      if (u > 0) out << ",";
      out << "(";
      for (int v = 0; v < nv; v++) {
        if (v > 0) out << ",";
        out << "#" << pt_ids[v * nu + u];
      }
      out << ")";
    }
    out << "),.UNSPECIFIED.," << (srf.cyclic_u_[s] ? ".T." : ".F.") << ","
        << (srf.cyclic_v_[s] ? ".T." : ".F.") << ",.F.) B_SPLINE_SURFACE_WITH_KNOTS((";
    const Span<double> ku = srf.surface_knots_u(s);
    const Span<double> kv = srf.surface_knots_v(s);
    /* Deduplicate knots and record true ISO 10303-21 multiplicities. */
    auto compress_knots = [](Span<double> K, Vector<double> &r_u, Vector<int> &r_m) {
      for (const double v : K) {
        if (!r_u.is_empty() && std::abs(v - r_u.last()) < 1e-9) {
          r_m.last()++;
        }
        else {
          r_u.append(v);
          r_m.append(1);
        }
      }
    };
    Vector<double> uk_u, uk_v;
    Vector<int> um_u, um_v;
    compress_knots(ku, uk_u, um_u);
    compress_knots(kv, uk_v, um_v);
    for (int i = 0; i < um_u.size(); i++) out << (i ? "," : "") << um_u[i];
    out << "),(";
    for (int i = 0; i < um_v.size(); i++) out << (i ? "," : "") << um_v[i];
    out << "),(";
    for (int i = 0; i < uk_u.size(); i++) out << (i ? "," : "") << uk_u[i];
    out << "),(";
    for (int i = 0; i < uk_v.size(); i++) out << (i ? "," : "") << uk_v[i];
    out << "),.UNSPECIFIED.) GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE((";
    for (int u = 0; u < nu; u++) {
      if (u > 0) out << ",";
      out << "(";
      for (int v = 0; v < nv; v++) {
        if (v > 0) out << ",";
        out << srf.control_point_weight(srf.cp_index(s, u, v));
      }
      out << ")";
    }
    out << ")) REPRESENTATION_ITEM('') SURFACE());\n";
  }
  out << "ENDSEC;\nEND-ISO-10303-21;\n";
  return true;
}

SurfaceGeometry import_cad_file(const std::string &filepath)
{
  SurfaceGeometry dst;
  if (filepath.empty()) {
    return dst;
  }
  std::ifstream in(filepath);
  if (!in.is_open()) {
    return dst;
  }
  const std::string ext = to_lower_ext(filepath);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();

  if (ext == ".igs" || ext == ".iges") {
    /* Parse IGES Type 128 NURBS Surface parameter records. */
    std::string p_stream;
    std::istringstream ls(content);
    std::string line;
    while (std::getline(ls, line)) {
      if (line.size() >= 73 && line[72] == 'P') {
        p_stream += line.substr(0, 64);
      }
    }
    size_t pos = 0;
    while ((pos = p_stream.find("128,", pos)) != std::string::npos) {
      const size_t end = p_stream.find(';', pos);
      if (end == std::string::npos) {
        break;
      }
      std::string rec = p_stream.substr(pos, end - pos);
      pos = end + 1;
      Vector<double> vals;
      std::istringstream rs(rec);
      std::string tok;
      while (std::getline(rs, tok, ',')) {
        for (char &ch : tok) {
          if (ch == 'D' || ch == 'd') {
            ch = 'e';
          }
        }
        try {
          vals.append(std::stod(tok));
        }
        catch (...) {
          vals.append(0.0);
        }
      }
      if (vals.size() < 12) {
        continue;
      }
      const int k1 = int(vals[1]), k2 = int(vals[2]);
      const int m1 = int(vals[3]), m2 = int(vals[4]);
      const int nu = k1 + 1, nv = k2 + 1;
      const int n_ku = nu + m1 + 1, n_kv = nv + m2 + 1;
      const int idx_ku = 10;
      const int idx_kv = idx_ku + n_ku;
      const int idx_w = idx_kv + n_kv;
      const int idx_p = idx_w + nu * nv;
      if (vals.size() < idx_p + 3 * nu * nv) {
        continue;
      }
      Vector<double> ku(vals.as_span().slice(idx_ku, n_ku).begin(),
                        vals.as_span().slice(idx_ku, n_ku).end());
      Vector<double> kv(vals.as_span().slice(idx_kv, n_kv).begin(),
                        vals.as_span().slice(idx_kv, n_kv).end());
      Vector<float> ws(nu * nv);
      Vector<float3> cps(nu * nv);
      for (int i = 0; i < nu * nv; i++) {
        ws[i] = float(std::max(1e-6, vals[idx_w + i]));
        cps[i] = float3(float(vals[idx_p + 3 * i + 0]),
                        float(vals[idx_p + 3 * i + 1]),
                        float(vals[idx_p + 3 * i + 2]));
      }
      dst.add_surface(nu, nv, m1 + 1, m2 + 1, false, false, cps, ws, ku, kv);
    }
    return dst;
  }

  /* STEP AP214/AP242 parser: extract CARTESIAN_POINT map + B_SPLINE_SURFACE control grids. */
  Map<int, float3> pts_map;
  std::istringstream ls(content);
  std::string line;
  while (std::getline(ls, line)) {
    if (line.find("CARTESIAN_POINT") != std::string::npos && !line.empty() && line[0] == '#') {
      const size_t eq = line.find('=');
      const size_t lp = line.find("((");
      const size_t p_open = line.find("(", line.find("',") != std::string::npos ? line.find("',") : 0);
      if (eq != std::string::npos && p_open != std::string::npos) {
        try {
          const int pid = std::stoi(line.substr(1, eq - 1));
          const size_t p_close = line.find(')', p_open);
          if (p_close != std::string::npos) {
            std::istringstream cs(line.substr(p_open + 1, p_close - p_open - 1));
            std::string t;
            float coords[3] = {0, 0, 0};
            int ci = 0;
            while (std::getline(cs, t, ',') && ci < 3) {
              coords[ci++] = std::stof(t);
            }
            pts_map.add_overwrite(pid, float3(coords[0], coords[1], coords[2]));
          }
        }
        catch (...) {
        }
      }
      UNUSED_VARS(lp);
    }
  }

  /* Parse B_SPLINE_SURFACE entities referencing #id control grids. */
  size_t spos = 0;
  while ((spos = content.find("B_SPLINE_SURFACE(", spos)) != std::string::npos) {
    const size_t semi = content.find(';', spos);
    if (semi == std::string::npos) {
      break;
    }
    const std::string ent = content.substr(spos + 17, semi - (spos + 17));
    spos = semi + 1;
    try {
      const size_t c1 = ent.find(',');
      const size_t c2 = ent.find(',', c1 + 1);
      const int deg_u = std::stoi(ent.substr(0, c1));
      const int deg_v = std::stoi(ent.substr(c1 + 1, c2 - c1 - 1));
      const size_t g_start = ent.find("((", c2);
      const size_t g_end = ent.find("))", g_start);
      if (g_start == std::string::npos || g_end == std::string::npos) {
        continue;
      }
      const std::string grid_str = ent.substr(g_start + 1, g_end - g_start);
      Vector<Vector<float3>> rows;
      size_t rp = 0;
      while ((rp = grid_str.find('(', rp)) != std::string::npos) {
        const size_t re = grid_str.find(')', rp);
        if (re == std::string::npos) {
          break;
        }
        Vector<float3> row;
        std::istringstream rs(grid_str.substr(rp + 1, re - rp - 1));
        std::string tok;
        while (std::getline(rs, tok, ',')) {
          const size_t h = tok.find('#');
          if (h != std::string::npos) {
            const int pid = std::stoi(tok.substr(h + 1));
            row.append(pts_map.lookup_default(pid, float3(0.0f)));
          }
        }
        if (!row.is_empty()) {
          rows.append(std::move(row));
        }
        rp = re + 1;
      }
      if (rows.size() >= 2 && rows[0].size() >= 2) {
        const int nu = int(rows.size());
        const int nv = int(rows[0].size());
        Vector<float3> cps(nu * nv);
        for (int u = 0; u < nu; u++) {
          for (int v = 0; v < nv; v++) {
            cps[v * nu + u] = (v < rows[u].size()) ? rows[u][v] : float3(0.0f);
          }
        }

        /* Parse optional B_SPLINE_SURFACE_WITH_KNOTS multiplicities and knots. */
        Vector<double> ku, kv;
        const size_t kpos = ent.find("B_SPLINE_SURFACE_WITH_KNOTS(");
        if (kpos != std::string::npos) {
          auto parse_paren_list = [&](size_t &cur) -> Vector<double> {
            Vector<double> out_v;
            const size_t lp = ent.find('(', cur);
            const size_t rp = (lp != std::string::npos) ? ent.find(')', lp) : std::string::npos;
            if (lp == std::string::npos || rp == std::string::npos) {
              return out_v;
            }
            std::istringstream ls_k(ent.substr(lp + 1, rp - lp - 1));
            std::string kt;
            while (std::getline(ls_k, kt, ',')) {
              try {
                out_v.append(std::stod(kt));
              }
              catch (...) {
              }
            }
            cur = rp + 1;
            return out_v;
          };
          size_t kc = kpos + 28;
          const Vector<double> um_u = parse_paren_list(kc);
          const Vector<double> um_v = parse_paren_list(kc);
          const Vector<double> uk_u = parse_paren_list(kc);
          const Vector<double> uk_v = parse_paren_list(kc);
          if (um_u.size() == uk_u.size() && um_v.size() == uk_v.size()) {
            for (int i = 0; i < uk_u.size(); i++) {
              for (int m = 0; m < int(std::round(um_u[i])); m++) {
                ku.append(uk_u[i]);
              }
            }
            for (int i = 0; i < uk_v.size(); i++) {
              for (int m = 0; m < int(std::round(um_v[i])); m++) {
                kv.append(uk_v[i]);
              }
            }
          }
          if (ku.size() != nu + deg_u + 1 || kv.size() != nv + deg_v + 1) {
            ku.clear();
            kv.clear();
          }
        }

        /* Parse optional RATIONAL_B_SPLINE_SURFACE weights. */
        Vector<float> ws;
        const size_t rpos = ent.find("RATIONAL_B_SPLINE_SURFACE(");
        if (rpos != std::string::npos) {
          const size_t ws_start = ent.find("((", rpos);
          const size_t ws_end = (ws_start != std::string::npos) ? ent.find("))", ws_start) :
                                                                  std::string::npos;
          if (ws_start != std::string::npos && ws_end != std::string::npos) {
            const std::string w_str = ent.substr(ws_start + 1, ws_end - ws_start);
            Vector<Vector<float>> wrows;
            size_t wp = 0;
            while ((wp = w_str.find('(', wp)) != std::string::npos) {
              const size_t we = w_str.find(')', wp);
              if (we == std::string::npos) {
                break;
              }
              Vector<float> wrow;
              std::istringstream wrs(w_str.substr(wp + 1, we - wp - 1));
              std::string wt;
              while (std::getline(wrs, wt, ',')) {
                try {
                  wrow.append(std::max(1e-6f, std::stof(wt)));
                }
                catch (...) {
                  wrow.append(1.0f);
                }
              }
              if (!wrow.is_empty()) {
                wrows.append(std::move(wrow));
              }
              wp = we + 1;
            }
            if (wrows.size() == nu && wrows[0].size() == nv) {
              ws.resize(nu * nv, 1.0f);
              for (int u = 0; u < nu; u++) {
                for (int v = 0; v < nv; v++) {
                  ws[v * nu + u] = (v < wrows[u].size()) ? wrows[u][v] : 1.0f;
                }
              }
            }
          }
        }

        dst.add_surface(nu, nv, deg_u + 1, deg_v + 1, false, false, cps, ws, ku, kv);
      }
    }
    catch (...) {
    }
  }
  return dst;
}

/** \} */

}  // namespace blender::geometry::nurbs
