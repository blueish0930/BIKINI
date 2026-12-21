/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * B-Rep Topology, Polysurfaces & Solid Operations:
 * Join (edge sewing), Explode, Cap Planar Holes, Unify Normals, B-Rep Booleans (Union/Diff/
 * Intersect/Split), Rolling-Ball Surface Fillet & Variable Fillet & Chamfer, B-Rep Edge Fillet &
 * Chamfer, Shell/Thicken, Draft Surface, Extract/Delete Faces.
 */

#include <algorithm>
#include <cmath>

#include "BLI_bounds.hh"
#include "BLI_math_vector.hh"

#include "BKE_attribute.hh"
#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::BRepEdge;
using bke::BRepLoop;
using bke::BRepShell;
using bke::BRepTrim;
using bke::CurvesGeometry;
using bke::NurbsCurve3D;
using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;

SurfaceGeometry brep_join(const SurfaceGeometry &src, const float tol)
{
  if (src.is_empty()) {
    return src;
  }
  SurfaceGeometry dst = src;
  /* Ensure every face has boundary trims & 3D edges. */
  for (const int f : dst.surfaces_range()) {
    dst.ensure_boundary_loops(f);
  }

  /* Match edges whose endpoints and midpoints coincide within tolerance (edge sewing). */
  const int n_edges = int(dst.edges_.size());
  Vector<int> edge_remap(n_edges);
  for (int i = 0; i < n_edges; i++) {
    edge_remap[i] = i;
  }

  auto edge_mid = [&](int ei) -> double3 {
    const int c3 = dst.edges_[ei].curve3d_index;
    if (c3 < 0 || c3 >= dst.curves_3d_.size()) {
      return double3(0.0);
    }
    const double2 dom = dst.curves_3d_[c3].domain();
    return dst.curves_3d_[c3].evaluate(0.5 * (dom.x + dom.y));
  };

  Vector<double3> mids(n_edges);
  for (int i = 0; i < n_edges; i++) {
    mids[i] = edge_mid(i);
  }

  for (int i = 0; i < n_edges; i++) {
    if (edge_remap[i] != i) {
      continue;
    }
    const double3 va0 = dst.vertices_[dst.edges_[i].vertex_start].position;
    const double3 va1 = dst.vertices_[dst.edges_[i].vertex_end].position;
    for (int j = i + 1; j < n_edges; j++) {
      if (edge_remap[j] != j) {
        continue;
      }
      if (math::distance(mids[i], mids[j]) > double(tol) * 4.0) {
        continue;
      }
      const double3 vb0 = dst.vertices_[dst.edges_[j].vertex_start].position;
      const double3 vb1 = dst.vertices_[dst.edges_[j].vertex_end].position;
      const bool match_fwd = (math::distance(va0, vb0) <= double(tol) &&
                              math::distance(va1, vb1) <= double(tol));
      const bool match_rev = (math::distance(va0, vb1) <= double(tol) &&
                              math::distance(va1, vb0) <= double(tol));
      if (match_fwd || match_rev) {
        edge_remap[j] = i;
        for (const int t_idx : dst.edges_[j].trim_indices) {
          dst.trims_[t_idx].edge_index = i;
          if (match_rev) {
            dst.trims_[t_idx].reversed_wrt_edge = !dst.trims_[t_idx].reversed_wrt_edge;
          }
          dst.edges_[i].trim_indices.append(t_idx);
        }
        dst.edges_[j].trim_indices.clear();
      }
    }
  }

  /* Build shell summary and detect closed solid (zero naked edges). */
  int naked_count = 0;
  for (int i = 0; i < n_edges; i++) {
    if (edge_remap[i] == i && dst.edges_[i].trim_indices.size() == 1) {
      naked_count++;
    }
  }
  dst.shells_.clear();
  BRepShell shell;
  for (const int f : dst.surfaces_range()) {
    shell.face_indices.append(f);
  }
  shell.is_closed_solid = (dst.surfaces_num() >= 2 && naked_count == 0);
  dst.shells_.append(std::move(shell));
  dst.tag_topology_changed();
  return dst;
}

SurfaceGeometry brep_explode(const SurfaceGeometry &src)
{
  SurfaceGeometry dst = src;
  dst.shells_.clear();
  /* Disconnect shared manifold edges so each face is an independent shell. */
  for (const int f : dst.surfaces_range()) {
    BRepShell sh;
    sh.face_indices.append(f);
    sh.is_closed_solid = false;
    dst.shells_.append(std::move(sh));
  }
  for (BRepEdge &e : dst.edges_) {
    if (e.trim_indices.size() > 1) {
      e.trim_indices.resize(1);
    }
  }
  dst.tag_topology_changed();
  return dst;
}

SurfaceGeometry brep_cap_planar_holes(const SurfaceGeometry &src, const float tol)
{
  SurfaceGeometry joined = brep_join(src, tol);
  if (joined.is_empty()) {
    return joined;
  }
  /* Extract open (non-periodic) boundary rims per face and cap each planar loop individually
   * so multi-opening solids (like a vase with top + bottom openings) get every opening capped! */
  SurfaceGeometry result = joined;
  const CurvesGeometry naked = surface_extract_borders(joined, BorderFilter::Naked);
  if (naked.curves_num() == 0) {
    return joined;
  }
  const Span<float3> eval = naked.evaluated_positions();
  const OffsetIndices<int> crv_pts = naked.evaluated_points_by_curve();
  Vector<Vector<float3>> raw_segs;
  for (const int ci : naked.curves_range()) {
    const IndexRange r = crv_pts[ci];
    if (r.size() < 2) {
      continue;
    }
    Vector<float3> pl(r.size());
    for (int k = 0; k < r.size(); k++) {
      pl[k] = eval[r[k]];
    }
    /* Skip degenerate zero-length edges (e.g. poles). */
    float perim = 0.0f;
    for (int k = 0; k + 1 < pl.size(); k++) {
      perim += math::distance(pl[k], pl[k + 1]);
    }
    if (perim > 1e-3f) {
      raw_segs.append(std::move(pl));
    }
  }
  /* Chain connected naked curves into independent closed loops. */
  const float link_tol = std::max(tol * 10.0f, 1e-2f);
  Array<bool> used(raw_segs.size(), false);
  for (int i = 0; i < raw_segs.size(); i++) {
    if (used[i]) {
      continue;
    }
    used[i] = true;
    Vector<float3> loop = raw_segs[i];
    bool extended = true;
    while (extended && math::distance(loop.first(), loop.last()) > link_tol) {
      extended = false;
      for (int j = 0; j < raw_segs.size(); j++) {
        if (used[j]) {
          continue;
        }
        if (math::distance(loop.last(), raw_segs[j].first()) <= link_tol) {
          used[j] = true;
          for (int k = 1; k < raw_segs[j].size(); k++) {
            loop.append(raw_segs[j][k]);
          }
          extended = true;
          break;
        }
        if (math::distance(loop.last(), raw_segs[j].last()) <= link_tol) {
          used[j] = true;
          for (int k = int(raw_segs[j].size()) - 2; k >= 0; k--) {
            loop.append(raw_segs[j][k]);
          }
          extended = true;
          break;
        }
      }
    }
    if (loop.size() >= 3 && math::distance(loop.first(), loop.last()) <= link_tol * 4.0f) {
      CurvesGeometry single_loop(int(loop.size()), 1);
      single_loop.fill_curve_types(CURVE_TYPE_POLY);
      single_loop.offsets_for_write()[0] = 0;
      single_loop.offsets_for_write()[1] = int(loop.size());
      single_loop.cyclic_for_write().fill(true);
      single_loop.positions_for_write().copy_from(loop);
      const SurfaceGeometry cap = surface_planar(single_loop, std::max(tol * 10.0f, 1e-2f));
      if (!cap.is_empty()) {
        result = SurfaceGeometry::join({&result, &cap});
      }
    }
  }
  return brep_join(result, tol);
}

SurfaceGeometry brep_unify_normals(const SurfaceGeometry &src, const bool flip)
{
  if (src.is_empty()) {
    return src;
  }
  SurfaceGeometry dst = src;
  const std::optional<Bounds<float3>> b = dst.bounds_min_max();
  const double3 center = b ? double3(b->center()) : double3(0.0);

  bke::MutableAttributeAccessor attrs = dst.attributes_for_write();
  bke::SpanAttributeWriter<bool> flipped = attrs.lookup_or_add_for_write_span<bool>(
      "surface_flipped", bke::AttrDomain::Face);
  if (flipped) {
    for (const int f : dst.surfaces_range()) {
      const double2 du = dst.domain_u(f), dv = dst.domain_v(f);
      const SurfaceEvalResult ev = dst.evaluate(f, 0.5 * (du.x + du.y), 0.5 * (dv.x + dv.y));
      /* Use raw un-flipped cross(du, dv) normal so repeated calls don't toggle back inward! */
      const double3 raw_n = math::cross(ev.du, ev.dv);
      const double3 n_use = (math::length(raw_n) > 1e-12) ? math::normalize(raw_n) : ev.normal;
      const bool outward = math::dot(n_use, ev.position - center) >= 0.0;
      flipped.span[f] = flip ? outward : !outward;
    }
    flipped.finish();
  }
  dst.tag_topology_changed();
  return dst;
}

SurfaceGeometry brep_boolean(const SurfaceGeometry &srf_a,
                             const SurfaceGeometry &srf_b,
                             const BooleanOp op,
                             const float tol)
{
  if (srf_a.is_empty()) {
    return (op == BooleanOp::Union) ? srf_b : SurfaceGeometry();
  }
  if (srf_b.is_empty()) {
    return (op == BooleanOp::Intersection) ? SurfaceGeometry() : srf_a;
  }

  /* Helper: trim faces of `srf` against `cutter` using closed SSI loops or keep/discard whole faces
   * based on whether their interior lies inside `cutter`. */
  auto classify_and_trim = [&](const SurfaceGeometry &srf,
                               const SurfaceGeometry &cutter,
                               const bool keep_inside) -> SurfaceGeometry {
    const SSIResult ssi = surface_ssi(srf, cutter, std::max(tol, 2e-3f));
    SurfaceGeometry out;
    for (const int f : srf.surfaces_range()) {
      /* Gather SSI pcurves belonging to face f. */
      Vector<bke::NurbsCurve2D> face_pcs;
      for (int i = 0; i < ssi.pcurves_a.size(); i++) {
        if (ssi.face_indices_a[i] == f && ssi.pcurves_a[i].control_points.size() >= 3) {
          face_pcs.append(ssi.pcurves_a[i]);
        }
      }
      IndexMaskMemory mem;
      SurfaceGeometry single = srf;
      single.remove_surfaces(IndexMask::from_indices(Span<int>(&f, 1), mem));

      if (!face_pcs.is_empty()) {
        /* Check whether the corners of face f are inside or outside `cutter`. */
        const double2 du = srf.domain_u(f), dv = srf.domain_v(f);
        int corners_in = 0;
        const double2 corner_uvs[4] = {
            {du.x, dv.x}, {du.y, dv.x}, {du.y, dv.y}, {du.x, dv.y}};
        for (const double2 &cuv : corner_uvs) {
          const float3 cp = float3(srf.evaluate(f, cuv.x, cuv.y).position);
          if (surface_point_in_solid(cutter, cp) > 0) {
            corners_in++;
          }
        }
        /* For closed pcurve loops on face f:
         * - If corners are outside and we want outside -> Inner hole loop cuts out the inside.
         * - If corners are outside and we want inside  -> Outer loop keeps only the inside. */
        for (bke::NurbsCurve2D &pc : face_pcs) {
          if (math::distance(pc.control_points.first(), pc.control_points.last()) > 1e-3) {
            /* Open pcurve crossing face boundary: close along nearest boundary corner. */
            const double2 p_start = pc.control_points.first();
            const double2 p_end = pc.control_points.last();
            /* Determine which corner lies inside `cutter` vs outside. */
            double2 best_corner = corner_uvs[0];
            double best_score = 1e30;
            for (const double2 &cuv : corner_uvs) {
              const bool c_in = (surface_point_in_solid(
                                     cutter, float3(srf.evaluate(f, cuv.x, cuv.y).position)) > 0);
              if (c_in != keep_inside) {
                const double sc = math::distance(cuv, p_start) + math::distance(cuv, p_end);
                if (sc < best_score) {
                  best_score = sc;
                  best_corner = cuv;
                }
              }
            }
            pc.control_points.append(best_corner);
            pc.control_points.append(p_start);
            pc.knots = SurfaceGeometry::generate_knots(
                int(pc.control_points.size()), pc.order, false, bke::SurfaceKnotMode::ClampedUniform);
          }
          const bool corners_match_keep = ((corners_in >= 2) == keep_inside);
          single.add_trim_loop(
              0,
              corners_match_keep ? BRepLoop::Type::Inner : BRepLoop::Type::Outer,
              {pc});
        }
        out = out.is_empty() ? std::move(single) : SurfaceGeometry::join({&out, &single});
      }
      else {
        const double2 du = srf.domain_u(f), dv = srf.domain_v(f);
        const float3 mid = float3(
            srf.evaluate(f, 0.5 * (du.x + du.y), 0.5 * (dv.x + dv.y)).position);
        const bool inside = (surface_point_in_solid(cutter, mid) > 0);
        if (inside == keep_inside) {
          out = out.is_empty() ? std::move(single) : SurfaceGeometry::join({&out, &single});
        }
      }
    }
    return out;
  };

  if (op == BooleanOp::Split) {
    SurfaceGeometry a_out = classify_and_trim(srf_a, srf_b, false);
    SurfaceGeometry a_in = classify_and_trim(srf_a, srf_b, true);
    return SurfaceGeometry::join({&a_out, &a_in});
  }

  SurfaceGeometry keep_a, keep_b;
  if (op == BooleanOp::Union) {
    keep_a = classify_and_trim(srf_a, srf_b, false);
    keep_b = classify_and_trim(srf_b, srf_a, false);
  }
  else if (op == BooleanOp::Difference) {
    keep_a = classify_and_trim(srf_a, srf_b, false);
    keep_b = flip_or_swap_uv(classify_and_trim(srf_b, srf_a, true), false, false, false, true);
  }
  else {
    /* Intersection */
    keep_a = classify_and_trim(srf_a, srf_b, true);
    keep_b = classify_and_trim(srf_b, srf_a, true);
  }
  return brep_join(SurfaceGeometry::join({&keep_a, &keep_b}), tol);
}

/* Rolling-ball fillet/chamfer strip along an intersection spine or direct B-Rep edge curve. */
static SurfaceGeometry build_rolling_ball_fillet(const SurfaceGeometry &srf_a,
                                                 const SurfaceGeometry &srf_b,
                                                 const float radius_start,
                                                 const float radius_end,
                                                 const FilletSectionType section_type,
                                                 const bool is_chamfer,
                                                 const float chamfer_dist_b,
                                                 const bke::NurbsCurve3D *direct_spine = nullptr)
{
  Vector<float3> spine_pts;
  if (direct_spine != nullptr && direct_spine->control_points.size() >= 2) {
    const double2 dom = direct_spine->domain();
    const int n = 16;
    spine_pts.resize(n);
    for (int j = 0; j < n; j++) {
      const double t = dom.x + (dom.y - dom.x) * (double(j) / double(n - 1));
      spine_pts[j] = float3(direct_spine->evaluate(t));
    }
  }
  else {
    const SSIResult ssi = surface_ssi(srf_a, srf_b, 1e-3f);
    if (ssi.curves_3d.curves_num() == 0) {
      /* Non-intersecting surfaces: find closest boundary sides and synthesize a virtual spine
       * halfway between them so Radius / Chamfer Distance still visibly sculpts the transition! */
      auto side_mid = [](const SurfaceGeometry &srf, const int side) -> double3 {
        const double2 du = srf.domain_u(0), dv = srf.domain_v(0);
        const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
        switch (side) {
          case 0: return srf.evaluate(0, du.x, vm).position;
          case 1: return srf.evaluate(0, du.y, vm).position;
          case 2: return srf.evaluate(0, um, dv.x).position;
          default: return srf.evaluate(0, um, dv.y).position;
        }
      };
      int best_sa = 1, best_sb = 0;
      double best_d2 = 1e30;
      for (int sa = 0; sa < 4; sa++) {
        for (int sb = 0; sb < 4; sb++) {
          const double d2 = math::distance_squared(side_mid(srf_a, sa), side_mid(srf_b, sb));
          if (d2 < best_d2) {
            best_d2 = d2;
            best_sa = sa;
            best_sb = sb;
          }
        }
      }
      const int nv_s = 16;
      spine_pts.resize(nv_s);
      const double2 dua = srf_a.domain_u(0), dva = srf_a.domain_v(0);
      const double2 dub = srf_b.domain_u(0), dvb = srf_b.domain_v(0);
      auto eval_side = [](const SurfaceGeometry &srf, const double2 du, const double2 dv, int side, double t) {
        switch (side) {
          case 0: return float3(srf.evaluate(0, du.x, dv.x + (dv.y - dv.x) * t).position);
          case 1: return float3(srf.evaluate(0, du.y, dv.x + (dv.y - dv.x) * t).position);
          case 2: return float3(srf.evaluate(0, du.x + (du.y - du.x) * t, dv.x).position);
          default: return float3(srf.evaluate(0, du.x + (du.y - du.x) * t, dv.y).position);
        }
      };
      for (int j = 0; j < nv_s; j++) {
        const double t = double(j) / double(nv_s - 1);
        spine_pts[j] = 0.5f * (eval_side(srf_a, dua, dva, best_sa, t) +
                               eval_side(srf_b, dub, dvb, best_sb, t));
      }
    }
    else {
      const Span<float3> ev = ssi.curves_3d.evaluated_positions();
      const IndexRange er = ssi.curves_3d.evaluated_points_by_curve()[0];
      const int nv_s = std::clamp(int(er.size()), 4, 32);
      spine_pts.resize(nv_s);
      for (int j = 0; j < nv_s; j++) {
        const float t = float(j) / float(nv_s - 1);
        const int idx = er[std::min(int(er.size()) - 1, int(std::round(t * float(er.size() - 1))))];
        spine_pts[j] = ev[idx];
      }
    }
  }

  const int nv = int(spine_pts.size());
  if (nv < 2) {
    return SurfaceGeometry();
  }
  const int nu = is_chamfer ? 2 : (section_type == FilletSectionType::BlendG2 ? 4 : 3);
  Vector<float3> cps(nu * nv);
  Vector<float> ws(nu * nv, 1.0f);

  const double2 dua = srf_a.domain_u(0), dva = srf_a.domain_v(0);
  const double2 dub = srf_b.domain_u(0), dvb = srf_b.domain_v(0);
  const float3 center_a = float3(
      srf_a.evaluate(0, 0.5 * (dua.x + dua.y), 0.5 * (dva.x + dva.y)).position);
  const float3 center_b = float3(
      srf_b.evaluate(0, 0.5 * (dub.x + dub.y), 0.5 * (dvb.x + dvb.y)).position);

  for (int j = 0; j < nv; j++) {
    const float t = float(j) / float(nv - 1);
    const float3 p_spine = spine_pts[j];
    const float r_in = std::max(1e-4f, math::interpolate(radius_start, radius_end, t));
    const float rb_in = is_chamfer ? std::max(1e-4f, chamfer_dist_b) : r_in;

    const ClosestPointResult ca = surface_closest_point(srf_a, p_spine);
    const ClosestPointResult cb = surface_closest_point(srf_b, p_spine);
    const float3 na = (math::length(ca.normal) > 1e-6f) ? math::normalize(ca.normal) :
                                                          float3(0, 0, 1);
    const float3 nb = (math::length(cb.normal) > 1e-6f) ? math::normalize(cb.normal) :
                                                          float3(0, 1, 0);
    float3 tang = (j + 1 < nv) ? (spine_pts[j + 1] - p_spine) : (p_spine - spine_pts[j - 1]);
    if (math::length(tang) < 1e-6f) {
      tang = math::cross(na, nb);
    }
    tang = (math::length(tang) > 1e-6f) ? math::normalize(tang) : float3(0, 0, 1);

    float3 dir_a = math::cross(tang, na);
    if (math::length(dir_a) > 1e-6f) {
      dir_a = math::normalize(dir_a);
      if (math::dot(dir_a, center_a - p_spine) < 0.0f) {
        dir_a = -dir_a;
      }
    }
    float3 dir_b = math::cross(nb, tang);
    if (math::length(dir_b) > 1e-6f) {
      dir_b = math::normalize(dir_b);
      if (math::dot(dir_b, center_b - p_spine) < 0.0f) {
        dir_b = -dir_b;
      }
    }

    const float cos_dihed = std::clamp(math::dot(dir_a, dir_b), -0.98f, 0.98f);
    const float half_ang = 0.5f * std::acos(cos_dihed);
    const float sin_half = std::max(0.1f, std::sin(half_ang));
    const float tan_half = std::max(0.1f, std::tan(half_ang));

    /* True tangent offset distance:
     * - Chamfer: exact user distances r_in, rb_in
     * - Chordal fillet: constant chord width r_in -> effective rail offset = 0.5 * r_in / sin(half_ang)
     * - Circular/G2 fillet: rolling-ball rail offset = r_in / tan(half_ang) */
    const float off_a = is_chamfer ? r_in :
                        (section_type == FilletSectionType::Chordal) ? (0.5f * r_in / sin_half) :
                                                                       (r_in / tan_half);
    const float off_b = is_chamfer ? rb_in : off_a;

    const float3 rail_a = surface_closest_point(srf_a, p_spine + dir_a * off_a).position;
    const float3 rail_b = surface_closest_point(srf_b, p_spine + dir_b * off_b).position;

    if (is_chamfer) {
      cps[j * 2 + 0] = rail_a;
      cps[j * 2 + 1] = rail_b;
    }
    else if (section_type == FilletSectionType::BlendG2) {
      cps[j * 4 + 0] = rail_a;
      cps[j * 4 + 1] = math::interpolate(rail_a, p_spine, 0.58f);
      cps[j * 4 + 2] = math::interpolate(rail_b, p_spine, 0.58f);
      cps[j * 4 + 3] = rail_b;
    }
    else {
      /* Exact rational circular arc (CircularG1) or Chordal arc (degree 2, 3 CPs). */
      const float w_mid = (section_type == FilletSectionType::Chordal) ?
                              std::clamp(sin_half * 0.85f, 0.15f, 0.99f) :
                              std::clamp(sin_half, 0.1f, 0.999f);
      cps[j * 3 + 0] = rail_a;
      cps[j * 3 + 1] = p_spine;
      cps[j * 3 + 2] = rail_b;
      ws[j * 3 + 1] = w_mid;
    }
  }

  SurfaceGeometry fillet;
  fillet.add_surface(nu, nv, nu, std::min(4, nv), false, false, cps,
                     (!is_chamfer && section_type != FilletSectionType::BlendG2) ? Span<float>(ws) :
                                                                                   Span<float>());
  return fillet;
}

static SurfaceGeometry trim_surface_back_for_fillet(const SurfaceGeometry &srf,
                                                    const SurfaceGeometry &fillet,
                                                    const bool use_u0_rail,
                                                    const float setback_world)
{
  if (srf.is_empty() || fillet.is_empty() || setback_world <= 1e-5f) {
    return srf;
  }
  const double2 dfu = fillet.domain_u(0), dfv = fillet.domain_v(0);
  const float3 rail_mid = float3(
      fillet.evaluate(0, use_u0_rail ? dfu.x : dfu.y, 0.5 * (dfv.x + dfv.y)).position);
  const double2 du = srf.domain_u(0), dv = srf.domain_v(0);
  const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
  const float3 m_u0 = float3(srf.evaluate(0, du.x, vm).position);
  const float3 m_u1 = float3(srf.evaluate(0, du.y, vm).position);
  const float3 m_v0 = float3(srf.evaluate(0, um, dv.x).position);
  const float3 m_v1 = float3(srf.evaluate(0, um, dv.y).position);
  const float d[4] = {
      math::distance_squared(m_u0, rail_mid),
      math::distance_squared(m_u1, rail_mid),
      math::distance_squared(m_v0, rail_mid),
      math::distance_squared(m_v1, rail_mid),
  };
  int side = 0;
  for (int k = 1; k < 4; k++) {
    if (d[k] < d[side]) {
      side = k;
    }
  }
  const double span_u = std::max(1e-4, double(math::distance(m_u0, m_u1)));
  const double span_v = std::max(1e-4, double(math::distance(m_v0, m_v1)));
  double u0 = 0.0, u1 = 1.0, v0 = 0.0, v1 = 1.0;
  if (side == 0) {
    u0 = std::clamp(double(setback_world) / span_u, 0.0, 0.45);
  }
  else if (side == 1) {
    u1 = 1.0 - std::clamp(double(setback_world) / span_u, 0.0, 0.45);
  }
  else if (side == 2) {
    v0 = std::clamp(double(setback_world) / span_v, 0.0, 0.45);
  }
  else {
    v1 = 1.0 - std::clamp(double(setback_world) / span_v, 0.0, 0.45);
  }
  return extract_subsurface(srf, u0, u1, v0, v1);
}

SurfaceGeometry surface_fillet(const SurfaceGeometry &srf_a,
                               const SurfaceGeometry &srf_b,
                               const float radius,
                               const FilletSectionType section_type,
                               const bool trim_originals)
{
  SurfaceGeometry fillet = build_rolling_ball_fillet(
      srf_a, srf_b, radius, radius, section_type, false, radius);
  if (!trim_originals) {
    return fillet;
  }
  SurfaceGeometry ta = trim_surface_back_for_fillet(srf_a, fillet, true, radius);
  SurfaceGeometry tb = trim_surface_back_for_fillet(srf_b, fillet, false, radius);
  return brep_join(SurfaceGeometry::join({&ta, &tb, &fillet}), 1e-3f);
}

SurfaceGeometry surface_variable_fillet(const SurfaceGeometry &srf_a,
                                        const SurfaceGeometry &srf_b,
                                        const float radius_start,
                                        const float radius_end,
                                        const bool trim_originals)
{
  SurfaceGeometry fillet = build_rolling_ball_fillet(
      srf_a, srf_b, radius_start, radius_end, FilletSectionType::CircularG1, false, radius_end);
  if (!trim_originals) {
    return fillet;
  }
  const float r_avg = 0.5f * (radius_start + radius_end);
  SurfaceGeometry ta = trim_surface_back_for_fillet(srf_a, fillet, true, r_avg);
  SurfaceGeometry tb = trim_surface_back_for_fillet(srf_b, fillet, false, r_avg);
  return brep_join(SurfaceGeometry::join({&ta, &tb, &fillet}), 1e-3f);
}

SurfaceGeometry surface_chamfer(const SurfaceGeometry &srf_a,
                                const SurfaceGeometry &srf_b,
                                const float dist_a,
                                const float dist_b,
                                const bool trim_originals)
{
  SurfaceGeometry ch = build_rolling_ball_fillet(
      srf_a, srf_b, dist_a, dist_a, FilletSectionType::CircularG1, true, dist_b);
  if (!trim_originals) {
    return ch;
  }
  SurfaceGeometry ta = trim_surface_back_for_fillet(srf_a, ch, true, dist_a);
  SurfaceGeometry tb = trim_surface_back_for_fillet(srf_b, ch, false, dist_b);
  return brep_join(SurfaceGeometry::join({&ta, &tb, &ch}), 1e-3f);
}

static SurfaceGeometry brep_edge_bevel_impl(const SurfaceGeometry &src,
                                            const IndexMask &edge_mask,
                                            const float dist,
                                            const bool is_chamfer,
                                            const int continuity)
{
  SurfaceGeometry joined = brep_join(src, 1e-3f);
  if (joined.is_empty() || dist <= 1e-5f) {
    return joined;
  }

  /* Track per-face normalized UV inset [u0, u1, v0, v1] for faces bordering selected edges. */
  struct FaceInset {
    double u0 = 0.0, u1 = 1.0, v0 = 0.0, v1 = 1.0;
    bool modified = false;
  };
  Array<FaceInset> insets(joined.surfaces_num());

  auto record_face_inset = [&](const int f, const double3 &edge_mid, const float off_world) {
    const double2 du = joined.domain_u(f), dv = joined.domain_v(f);
    const double um = 0.5 * (du.x + du.y), vm = 0.5 * (dv.x + dv.y);
    const double3 m_u0 = joined.evaluate(f, du.x, vm).position;
    const double3 m_u1 = joined.evaluate(f, du.y, vm).position;
    const double3 m_v0 = joined.evaluate(f, um, dv.x).position;
    const double3 m_v1 = joined.evaluate(f, um, dv.y).position;
    const double d[4] = {
        math::distance_squared(m_u0, edge_mid),
        math::distance_squared(m_u1, edge_mid),
        math::distance_squared(m_v0, edge_mid),
        math::distance_squared(m_v1, edge_mid),
    };
    int side = 0;
    for (int k = 1; k < 4; k++) {
      if (d[k] < d[side]) {
        side = k;
      }
    }
    const double span_u = std::max(1e-4, math::distance(m_u0, m_u1));
    const double span_v = std::max(1e-4, math::distance(m_v0, m_v1));
    if (side == 0) {
      insets[f].u0 = std::max(insets[f].u0, std::clamp(double(off_world) / span_u, 0.0, 0.42));
      insets[f].modified = true;
    }
    else if (side == 1) {
      insets[f].u1 = std::min(insets[f].u1, 1.0 - std::clamp(double(off_world) / span_u, 0.0, 0.42));
      insets[f].modified = true;
    }
    else if (side == 2) {
      insets[f].v0 = std::max(insets[f].v0, std::clamp(double(off_world) / span_v, 0.0, 0.42));
      insets[f].modified = true;
    }
    else {
      insets[f].v1 = std::min(insets[f].v1, 1.0 - std::clamp(double(off_world) / span_v, 0.0, 0.42));
      insets[f].modified = true;
    }
  };

  Vector<SurfaceGeometry> strips;
  edge_mask.foreach_index([&](const int ei) {
    if (ei < 0 || ei >= joined.edges_.size()) {
      return;
    }
    const BRepEdge &e = joined.edges_[ei];
    if (e.trim_indices.size() < 2) {
      return;
    }
    const int f0 = joined.loops_[joined.trims_[e.trim_indices[0]].loop_index].face_index;
    const int f1 = joined.loops_[joined.trims_[e.trim_indices[1]].loop_index].face_index;
    if (f0 < 0 || f1 < 0 || f0 == f1) {
      return;
    }
    IndexMaskMemory m0, m1;
    SurfaceGeometry s0 = joined, s1 = joined;
    s0.remove_surfaces(IndexMask::from_indices(Span<int>(&f0, 1), m0));
    s1.remove_surfaces(IndexMask::from_indices(Span<int>(&f1, 1), m1));
    const bke::NurbsCurve3D *edge_c3 = (e.curve3d_index >= 0 && e.curve3d_index < joined.curves_3d_.size()) ?
                                           &joined.curves_3d_[e.curve3d_index] :
                                           nullptr;
    SurfaceGeometry st = build_rolling_ball_fillet(
        s0,
        s1,
        dist,
        dist,
        (!is_chamfer && continuity >= 2) ? FilletSectionType::BlendG2 : FilletSectionType::CircularG1,
        is_chamfer,
        dist,
        edge_c3);
    if (!st.is_empty()) {
      if (edge_c3 != nullptr) {
        const double2 ed = edge_c3->domain();
        const double3 emid = edge_c3->evaluate(0.5 * (ed.x + ed.y));
        const double edge_len = std::max(
            1e-4, math::distance(edge_c3->evaluate(ed.x), edge_c3->evaluate(ed.y)));
        const double inset_t = std::clamp(double(dist) / edge_len, 0.0, 0.42);
        if (inset_t > 1e-4 && 1.0 - 2.0 * inset_t > 1e-3) {
          st = extract_subsurface(st, 0.0, 1.0, inset_t, 1.0 - inset_t);
        }
        record_face_inset(f0, emid, dist);
        record_face_inset(f1, emid, dist);
      }
      strips.append(std::move(st));
    }
  });

  /* Rebuild faces with exact NURBS subsurface inset so the beveled/filleted strips are exposed. */
  SurfaceGeometry dst;
  for (const int f : joined.surfaces_range()) {
    IndexMaskMemory mf;
    SurfaceGeometry single = joined;
    single.remove_surfaces(IndexMask::from_indices(Span<int>(&f, 1), mf));
    if (insets[f].modified && insets[f].u1 > insets[f].u0 + 1e-3 &&
        insets[f].v1 > insets[f].v0 + 1e-3)
    {
      single = extract_subsurface(single, insets[f].u0, insets[f].u1, insets[f].v0, insets[f].v1);
    }
    dst = dst.is_empty() ? std::move(single) : SurfaceGeometry::join({&dst, &single});
  }

  /* Close 3-way corner setbacks where 3 beveled/filleted strips meet around a shared corner. */
  struct StripEnd {
    float3 p_a, p_mid, p_b;
    float3 corner_hint;
  };
  Vector<StripEnd> strip_ends;
  for (const SurfaceGeometry &st : strips) {
    const double2 du = st.domain_u(0), dv = st.domain_v(0);
    const double um = 0.5 * (du.x + du.y);
    for (const double v_end : {dv.x, dv.y}) {
      const float3 pa = float3(st.evaluate(0, du.x, v_end).position);
      const float3 pm = float3(st.evaluate(0, um, v_end).position);
      const float3 pb = float3(st.evaluate(0, du.y, v_end).position);
      strip_ends.append({pa, pm, pb, (pa + pb) * 0.5f});
    }
  }
  const float corner_tol = std::max(dist * 2.2f, 0.05f);
  Array<bool> end_used(strip_ends.size(), false);
  for (int i = 0; i < strip_ends.size(); i++) {
    if (end_used[i]) {
      continue;
    }
    Vector<int> cluster = {i};
    for (int j = i + 1; j < strip_ends.size(); j++) {
      if (!end_used[j] && math::distance(strip_ends[i].corner_hint, strip_ends[j].corner_hint) < corner_tol) {
        cluster.append(j);
      }
    }
    if (cluster.size() == 3) {
      for (const int idx : cluster) {
        end_used[idx] = true;
      }
      /* Collect the 3 distinct corner vertices (each shared by two of the 3 strip ends). */
      Vector<float3> verts;
      auto add_unique = [&](const float3 &p) {
        for (const float3 &q : verts) {
          if (math::distance(p, q) < std::max(dist * 0.35f, 1e-3f)) {
            return;
          }
        }
        verts.append(p);
      };
      for (const int idx : cluster) {
        add_unique(strip_ends[idx].p_a);
        add_unique(strip_ends[idx].p_b);
      }
      if (verts.size() >= 3) {
        float3 p0 = verts[0], p1 = verts[1], p2 = verts[2];
        const std::optional<Bounds<float3>> sb = joined.bounds_min_max();
        const float3 solid_center = sb ? sb->center() : float3(0.0f);
        const float3 tri_mid = (p0 + p1 + p2) / 3.0f;
        const float3 tri_n = math::cross(p1 - p0, p2 - p0);
        /* Orient corner cap outward away from solid_center so normals never invert. */
        if (math::dot(tri_n, tri_mid - solid_center) < 0.0f) {
          std::swap(p1, p2);
        }
        SurfaceGeometry cap;
        if (is_chamfer) {
          const float3 cps[4] = {p0, p1, p2, p2};
          cap.add_surface(2, 2, 2, 2, false, false, Span<float3>(cps, 4));
        }
        else {
          /* Smooth biquadratic corner blend patch matching the 3 fillet end arcs & outward bulge. */
          auto find_mid = [&](const float3 &a, const float3 &b) -> float3 {
            float best_d = 1e30f;
            float3 best_m = 0.5f * (a + b);
            for (const int idx : cluster) {
              const float d1 = math::distance(strip_ends[idx].p_a, a) + math::distance(strip_ends[idx].p_b, b);
              const float d2 = math::distance(strip_ends[idx].p_a, b) + math::distance(strip_ends[idx].p_b, a);
              const float d = std::min(d1, d2);
              if (d < best_d) {
                best_d = d;
                best_m = strip_ends[idx].p_mid;
              }
            }
            return best_m;
          };
          const float3 m01 = find_mid(p0, p1);
          const float3 m12 = find_mid(p1, p2);
          const float3 m20 = find_mid(p2, p0);
          const float3 c01 = m01 * 2.0f - (p0 + p1) * 0.5f;
          const float3 c12 = m12 * 2.0f - (p1 + p2) * 0.5f;
          const float3 c20 = m20 * 2.0f - (p2 + p0) * 0.5f;
          const float3 out_dir = math::normalize(tri_mid - solid_center);
          const float3 center = (m01 + m12 + m20) / 3.0f + out_dir * (dist * 0.28f);
          const float3 cps[9] = {
              p0,  c01, p1,
              c20, center, c12,
              p2,  p2,  p2,
          };
          cap.add_surface(3, 3, 3, 3, false, false, Span<float3>(cps, 9));
        }
        dst = SurfaceGeometry::join({&dst, &cap});
      }
    }
  }

  for (const SurfaceGeometry &st : strips) {
    dst = SurfaceGeometry::join({&dst, &st});
  }
  return brep_join(dst, 1e-3f);
}

SurfaceGeometry brep_edge_fillet(const SurfaceGeometry &src,
                                 const IndexMask &edge_mask,
                                 const float radius,
                                 const int continuity)
{
  return brep_edge_bevel_impl(src, edge_mask, radius, false, continuity);
}

SurfaceGeometry brep_edge_chamfer(const SurfaceGeometry &src,
                                  const IndexMask &edge_mask,
                                  const float distance)
{
  return brep_edge_bevel_impl(src, edge_mask, distance, true, 0);
}

SurfaceGeometry brep_shell_thicken(const SurfaceGeometry &src,
                                   const IndexMask &open_faces_mask,
                                   const float thickness)
{
  if (src.is_empty() || std::abs(thickness) < 1e-6f) {
    return src;
  }
  /* Remove open faces, offset remaining shell inward by thickness, and stitch boundary walls. */
  SurfaceGeometry outer = src;
  if (!open_faces_mask.is_empty() && open_faces_mask.size() < src.surfaces_num()) {
    IndexMaskMemory mem;
    const IndexMask keep = open_faces_mask.complement(src.surfaces_range(), mem);
    outer.remove_surfaces(keep);
  }
  return surface_offset(outer, thickness, true, false);
}

SurfaceGeometry brep_draft_surface(const CurvesGeometry &profile,
                                   const float3 pull_dir,
                                   const float draft_angle,
                                   const float height)
{
  return surface_extrude(profile, pull_dir, height, false, draft_angle, false, float3(0.0f), false);
}

SurfaceGeometry brep_extract_faces(const SurfaceGeometry &src,
                                   const IndexMask &face_mask,
                                   const bool delete_selected)
{
  SurfaceGeometry dst = src;
  if (delete_selected) {
    IndexMaskMemory mem;
    const IndexMask keep = face_mask.complement(src.surfaces_range(), mem);
    dst.remove_surfaces(keep);
  }
  else {
    dst.remove_surfaces(face_mask);
  }
  return dst;
}

}  // namespace blender::geometry::nurbs
