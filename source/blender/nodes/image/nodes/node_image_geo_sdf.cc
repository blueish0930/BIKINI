/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process: Geo SDF
 *
 * Geometry XY in [0,1] maps 1:1 onto the texture grid (no world projection).
 *
 * - Mesh that is a 3D solid: Geometry Clip at z=0, separate clip-boundary edges.
 *   Closed loops are filled (signed SDF); open chains are unsigned.
 * - Planar mesh: rasterize faces in XY (signed).
 * - Curves: project to XY; cyclic curves are filled (signed), open are unsigned.
 * - Point cloud and instances: treated as points in XY (unsigned).
 *
 * GPU: hardware raster occupancy → 1+JFA → UV-space distance.
 */

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>
#include <utility>

#include "BLI_array.hh"
#include "BLI_delaunay_2d.hh"
#include "BLI_index_range.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_base_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "BLT_translation.hh"

#include "COM_algorithm_jump_flooding.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "GEO_mesh_clip_plane.hh"

#include "GPU_batch.hh"
#include "GPU_framebuffer.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"
#include "GPU_vertex_buffer.hh"
#include "GPU_vertex_format.hh"

#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_geo_sdf_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_points;

enum class GeoSDFMode : int {
  Mode2DXY = 0,
  Mode3DPosition = 1,
};

static const EnumPropertyItem geo_sdf_mode_items[] = {
    {int(GeoSDFMode::Mode2DXY),
     "2D_XY",
     0,
     N_("2D XY"),
     N_("Compute a 2D signed/unsigned distance field on the [0,1] XY texture grid "
        "(3D solids are sliced at z=0)")},
    {int(GeoSDFMode::Mode3DPosition),
     "3D_POSITION",
     0,
     N_("3D Position"),
     N_("Evaluate exact 3D distance from per-pixel 3D query positions against 3D meshes, "
        "point clouds, and instances")},
};

static GeoSDFMode geo_sdf_mode_from_node(const bNode *node, bool *r_linked = nullptr)
{
  if (r_linked) {
    *r_linked = false;
  }
  if (!node) {
    return GeoSDFMode::Mode2DXY;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode") {
      if (r_linked) {
        *r_linked = (s.link != nullptr);
      }
      if (s.default_value) {
        return GeoSDFMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
      }
      break;
    }
  }
  return GeoSDFMode::Mode2DXY;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  bool mode_linked = false;
  const GeoSDFMode mode = geo_sdf_mode_from_node(b.node_or_null(), &mode_linked);
  const bool use_3d = mode_linked || mode == GeoSDFMode::Mode3DPosition;

  b.add_output<decl::Float>("Distance"_ustr)
      .structure_type(StructureType::Dynamic)
      .description(
          "Signed or unsigned distance to the geometry. In 2D XY mode, distance is in "
          "unit-square UV ([0,1]²) space; in 3D Position mode, distance is in 3D "
          "geometry/world units (negative inside closed meshes or within point radii)");
  b.add_output<decl::Float>("Mask"_ustr)
      .structure_type(StructureType::Dynamic)
      .description(
          "1 inside filled regions or within surface/point threshold (Distance <= 0 for "
          "signed meshes and points, Distance <= Radius for unsigned meshes), 0 elsewhere");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description(
          "Geometry from Import Geo. Used in 2D XY mode (sliced at z=0) or queried in "
          "3D space in 3D Position mode");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(GeoSDFMode::Mode2DXY)
      .static_items(geo_sdf_mode_items)
      .structure_type(StructureType::Single)
      .description("Evaluation space for the distance field: 2D XY texture grid or 3D query positions");
  b.add_input<decl::Vector>("Position"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(use_3d)
      .structure_type(StructureType::Dynamic)
      .description(
          "Per-pixel 3D query position (for example, the Position output of Rasterize "
          "Geometry in UV mode)");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.005f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .available(use_3d)
      .structure_type(StructureType::Single)
      .description(
          "Fallback sphere radius for point clouds and instances without a radius "
          "attribute, and mask thickness threshold for unsigned meshes");
  b.add_input<decl::Bool>("Signed"_ustr)
      .default_value(true)
      .available(use_3d)
      .structure_type(StructureType::Single)
      .description(
          "Compute signed distance for closed meshes (negative inside, positive outside); "
          "when disabled, mesh distance is unsigned");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  bool mode_linked = false;
  const GeoSDFMode mode = geo_sdf_mode_from_node(node, &mode_linked);
  const bool use_3d = mode_linked || mode == GeoSDFMode::Mode3DPosition;

  for (bNodeSocket &sock : node->inputs) {
    const StringRef id(sock.identifier);
    if (ELEM(id, "Position", "Radius", "Signed")) {
      bke::node_set_socket_availability(*ntree, sock, use_3d);
    }
  }
}

static bool bary_2d(const float2 p, const float2 a, const float2 b, const float2 c, float3 &r_w)
{
  const float2 v0 = b - a;
  const float2 v1 = c - a;
  const float2 v2 = p - a;
  const float den = v0.x * v1.y - v1.x * v0.y;
  if (math::abs(den) < 1e-12f) {
    return false;
  }
  const float inv = 1.0f / den;
  const float w1 = (v2.x * v1.y - v1.x * v2.y) * inv;
  const float w2 = (v0.x * v2.y - v2.x * v0.y) * inv;
  const float w0 = 1.0f - w1 - w2;
  if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) {
    return false;
  }
  r_w = float3(w0, w1, w2);
  return true;
}

static float2 uv_to_ndc(const float2 uv)
{
  return uv * 2.0f - float2(1.0f);
}

/* -------------------------------------------------------------------- */
/*  Primitive collection (UV [0,1] space)                               */
/* -------------------------------------------------------------------- */

struct GeoSDFPrims {
  Vector<float2> fill_tris;
  Vector<float2> segs;
  Vector<float2> points;

  bool has_fill() const
  {
    return !fill_tris.is_empty();
  }
  bool is_empty() const
  {
    return fill_tris.is_empty() && segs.is_empty() && points.is_empty();
  }
};

static void append_tri(Vector<float2> &tris, const float2 a, const float2 b, const float2 c)
{
  tris.append(a);
  tris.append(b);
  tris.append(c);
}

static void append_filled_loops_xy(const Span<Vector<float2>> loops, Vector<float2> &fill_tris)
{
  Vector<double2> verts;
  Vector<int> face_verts;
  Vector<int> offs;
  offs.append(0);
  for (const Vector<float2> &loop : loops) {
    if (loop.size() < 3) {
      continue;
    }
    for (const float2 &p : loop) {
      face_verts.append(int(verts.size()));
      verts.append(double2(p));
    }
    offs.append(int(verts.size()));
  }
  if (verts.is_empty()) {
    return;
  }

  meshintersect::CDT_input<double> input;
  input.vert = verts;
  input.face_offsets = OffsetIndices<int>(offs.as_span());
  input.face_vert_indices = face_verts;
  const meshintersect::CDT_result<double> result = meshintersect::delaunay_2d_calc(
      input, CDT_INSIDE_WITH_HOLES);

  const int64_t before = fill_tris.size();
  for (const Vector<int> &face : result.face) {
    if (face.size() < 3) {
      continue;
    }
    const float2 a(float(result.vert[face[0]].x), float(result.vert[face[0]].y));
    for (int i = 1; i + 1 < face.size(); i++) {
      append_tri(fill_tris,
                 a,
                 float2(float(result.vert[face[i]].x), float(result.vert[face[i]].y)),
                 float2(float(result.vert[face[i + 1]].x), float(result.vert[face[i + 1]].y)));
    }
  }
  if (fill_tris.size() == before && loops.size() == 1 && loops[0].size() >= 3) {
    const Span<float2> loop = loops[0];
    const int n = int(loop.size());
    const float2 a = loop[0];
    for (int i = 1; i + 1 < n; i++) {
      append_tri(fill_tris, a, loop[i], loop[i + 1]);
    }
  }
}

static void append_mesh_faces_xy(const Mesh &mesh, Vector<float2> &fill_tris)
{
  const Span<float3> pos = mesh.vert_positions();
  const Span<int> cv = mesh.corner_verts();
  const Span<int3> tris = mesh.corner_tris();
  fill_tris.reserve(fill_tris.size() + tris.size() * 3);
  for (const int3 t : tris) {
    append_tri(fill_tris,
               float2(pos[cv[t[0]]].x, pos[cv[t[0]]].y),
               float2(pos[cv[t[1]]].x, pos[cv[t[1]]].y),
               float2(pos[cv[t[2]]].x, pos[cv[t[2]]].y));
  }
}

static bool mesh_is_3d_solid(const Mesh &mesh)
{
  if (mesh.faces_num == 0 || mesh.verts_num == 0) {
    return false;
  }
  const Span<float3> pos = mesh.vert_positions();
  float zmin = FLT_MAX;
  float zmax = -FLT_MAX;
  for (const float3 &p : pos) {
    zmin = math::min(zmin, p.z);
    zmax = math::max(zmax, p.z);
  }
  return (zmax - zmin) > 1.0e-4f;
}

static void walk_contour_polylines(const Span<int2> contour_edges,
                                   const int verts_num,
                                   Vector<Vector<int>> &r_closed,
                                   Vector<Vector<int>> &r_open)
{
  if (contour_edges.is_empty()) {
    return;
  }

  struct Adj {
    int vert;
    int edge_i;
  };
  Vector<Vector<Adj>> adj(verts_num);
  for (const int i : contour_edges.index_range()) {
    const int2 e = contour_edges[i];
    adj[e.x].append({e.y, i});
    adj[e.y].append({e.x, i});
  }

  Array<int> degree(verts_num, 0);
  for (const int2 e : contour_edges) {
    degree[e.x]++;
    degree[e.y]++;
  }

  Array<bool> used(contour_edges.size(), false);

  auto take_unused = [&](const int v, const int prev) -> int {
    for (const Adj &a : adj[v]) {
      if (!used[a.edge_i] && a.vert != prev) {
        used[a.edge_i] = true;
        return a.vert;
      }
    }
    return -1;
  };

  auto walk_from = [&](const int start, const bool prefer_closed) {
    Vector<int> chain;
    chain.append(start);
    int prev = -1;
    int cur = start;
    while (true) {
      const int next = take_unused(cur, prev);
      if (next < 0) {
        break;
      }
      chain.append(next);
      prev = cur;
      cur = next;
      if (prefer_closed && next == start && chain.size() > 2) {
        break;
      }
    }
    if (chain.size() >= 2 && chain.first() == chain.last()) {
      chain.pop_last();
      if (chain.size() >= 3) {
        r_closed.append(std::move(chain));
        return;
      }
    }
    if (chain.size() >= 2) {
      r_open.append(std::move(chain));
    }
  };

  /* Open chains first (degree-1 starts). */
  for (int v = 0; v < verts_num; v++) {
    bool has_unused = false;
    for (const Adj &a : adj[v]) {
      if (!used[a.edge_i]) {
        has_unused = true;
        break;
      }
    }
    if (!has_unused) {
      continue;
    }
    if (degree[v] == 1) {
      walk_from(v, false);
    }
  }
  /* Remaining closed loops. */
  for (int v = 0; v < verts_num; v++) {
    bool has_unused = false;
    for (const Adj &a : adj[v]) {
      if (!used[a.edge_i]) {
        has_unused = true;
        break;
      }
    }
    if (has_unused) {
      walk_from(v, true);
    }
  }
}

static void collect_clip_contour_edges(const Mesh &mesh,
                                       const Span<bool> clip_boundary,
                                       Vector<int2> &r_edges)
{
  const Span<int2> edges = mesh.edges();
  const Span<int> corner_edges = mesh.corner_edges();
  const OffsetIndices faces = mesh.faces();
  Array<int> face_count(edges.size(), 0);
  for (const int face_i : faces.index_range()) {
    for (const int corner : faces[face_i]) {
      face_count[corner_edges[corner]]++;
    }
  }
  for (const int i : edges.index_range()) {
    const int2 e = edges[i];
    if (face_count[i] == 1 && clip_boundary[e.x] && clip_boundary[e.y]) {
      r_edges.append(e);
    }
  }
}

static void add_mesh_prims(const Mesh &mesh, GeoSDFPrims &prims)
{
  if (mesh.verts_num == 0) {
    return;
  }
  const Span<float3> pos = mesh.vert_positions();

  if (mesh.faces_num == 0) {
    if (mesh.edges_num > 0) {
      for (const int2 e : mesh.edges()) {
        prims.segs.append(float2(pos[e.x].x, pos[e.x].y));
        prims.segs.append(float2(pos[e.y].x, pos[e.y].y));
      }
    }
    else {
      for (const float3 &p : pos) {
        prims.points.append(float2(p.x, p.y));
      }
    }
    return;
  }

  if (!mesh_is_3d_solid(mesh)) {
    append_mesh_faces_xy(mesh, prims.fill_tris);
    return;
  }

  /* 3D solid: Geometry Clip at z=0, then separate clip-boundary edges. */
  geometry::MeshPlaneClipResult clipped = geometry::mesh_clip_by_plane_both(
      mesh, float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 1.0f), true, false);
  if (clipped.below) {
    BKE_id_free(nullptr, clipped.below);
  }
  Mesh *slice = clipped.above;
  if (!slice) {
    return;
  }

  Vector<int2> contour;
  if (clipped.above_clip_boundary.size() == slice->verts_num) {
    collect_clip_contour_edges(*slice, clipped.above_clip_boundary, contour);
  }

  Vector<Vector<int>> closed_loops;
  Vector<Vector<int>> open_chains;
  walk_contour_polylines(contour, slice->verts_num, closed_loops, open_chains);

  const Span<float3> spos = slice->vert_positions();
  /* Slice contours are unoriented. Triangulate together so nested loops cut holes. */
  Vector<Vector<float2>> contours;
  for (const Vector<int> &loop : closed_loops) {
    Vector<float2> xy;
    xy.reserve(loop.size());
    for (const int v : loop) {
      xy.append(float2(spos[v].x, spos[v].y));
    }
    contours.append(std::move(xy));
  }
  append_filled_loops_xy(contours, prims.fill_tris);
  for (const Vector<int> &chain : open_chains) {
    for (int i = 0; i + 1 < chain.size(); i++) {
      prims.segs.append(float2(spos[chain[i]].x, spos[chain[i]].y));
      prims.segs.append(float2(spos[chain[i + 1]].x, spos[chain[i + 1]].y));
    }
  }

  BKE_id_free(nullptr, slice);
}

static void add_curves_prims(const bke::CurvesGeometry &curves, GeoSDFPrims &prims)
{
  const OffsetIndices points_by_curve = curves.evaluated_points_by_curve();
  const Span<float3> positions = curves.evaluated_positions();
  const VArray<bool> cyclic = curves.cyclic();
  for (const int curve_i : points_by_curve.index_range()) {
    const IndexRange pts = points_by_curve[curve_i];
    if (pts.size() < 2) {
      if (pts.size() == 1) {
        prims.points.append(float2(positions[pts[0]].x, positions[pts[0]].y));
      }
      continue;
    }
    const bool is_cyclic = cyclic[curve_i] && pts.size() >= 3;
    if (is_cyclic) {
      Vector<float2> loop;
      loop.reserve(pts.size());
      for (const int i : pts) {
        loop.append(float2(positions[i].x, positions[i].y));
      }
      append_filled_loops_xy(Span<Vector<float2>>(&loop, 1), prims.fill_tris);
    }
    else {
      const int segs = bke::curves::segments_num(int(pts.size()), cyclic[curve_i]);
      for (int i = 0; i < segs; i++) {
        const int a = pts[i];
        const int b = pts[(i + 1) % pts.size()];
        prims.segs.append(float2(positions[a].x, positions[a].y));
        prims.segs.append(float2(positions[b].x, positions[b].y));
      }
    }
  }
}

static void collect_prims(const bke::GeometrySet &geometry, GeoSDFPrims &prims)
{
  if (const Mesh *mesh = geometry.get_mesh()) {
    add_mesh_prims(*mesh, prims);
  }
  if (const Curves *curves_id = geometry.get_curves()) {
    add_curves_prims(curves_id->geometry.wrap(), prims);
  }
  if (const PointCloud *points = geometry.get_pointcloud()) {
    for (const float3 &p : points->positions()) {
      prims.points.append(float2(p.x, p.y));
    }
  }
  if (const bke::Instances *instances = geometry.get_instances()) {
    for (const float4x4 &tf : instances->transforms()) {
      const float3 loc = tf.location();
      prims.points.append(float2(loc.x, loc.y));
    }
  }
}

static void append_seg_quad_ndc(const float2 a_uv,
                                const float2 b_uv,
                                const float2 half_px_ndc,
                                Vector<float2> &ndc_tris)
{
  const float2 a = uv_to_ndc(a_uv);
  const float2 b = uv_to_ndc(b_uv);
  float2 dir = b - a;
  const float len2 = math::length_squared(dir);
  float2 n;
  if (len2 < 1e-20f) {
    n = float2(0.0f, 1.0f);
  }
  else {
    dir *= (1.0f / math::sqrt(len2));
    n = float2(-dir.y, dir.x);
  }
  const float w = math::max(half_px_ndc.x, half_px_ndc.y);
  const float2 o = n * w;
  append_tri(ndc_tris, a + o, a - o, b + o);
  append_tri(ndc_tris, a - o, b - o, b + o);
}

static void append_point_diamond_ndc(const float2 p_uv,
                                     const float2 half_px_ndc,
                                     Vector<float2> &ndc_tris)
{
  const float2 p = uv_to_ndc(p_uv);
  const float2 rx(half_px_ndc.x, 0.0f);
  const float2 ry(0.0f, half_px_ndc.y);
  append_tri(ndc_tris, p + rx, p + ry, p - rx);
  append_tri(ndc_tris, p + ry, p - rx, p - ry);
}

static Vector<float2> dynamic_prims_to_ndc_tris(const Span<float2> segs,
                                                const Span<float2> points,
                                                const int2 res)
{
  Vector<float2> ndc;
  if (segs.is_empty() && points.is_empty()) {
    return ndc;
  }
  ndc.reserve(segs.size() * 3 + points.size() * 6);
  const float2 half_px_ndc(1.0f / float(res.x), 1.0f / float(res.y));
  for (int64_t i = 0; i + 1 < segs.size(); i += 2) {
    append_seg_quad_ndc(segs[i], segs[i + 1], half_px_ndc, ndc);
  }
  for (const float2 &p : points) {
    append_point_diamond_ndc(p, half_px_ndc, ndc);
  }
  return ndc;
}

static Vector<float2> prims_to_ndc_tris(const Span<float2> fill_tris,
                                        const Span<float2> segs,
                                        const Span<float2> points,
                                        const int2 res)
{
  Vector<float2> ndc;
  ndc.reserve(fill_tris.size() + segs.size() * 3 + points.size() * 6);
  for (const float2 &uv : fill_tris) {
    ndc.append(uv_to_ndc(uv));
  }
  const float2 half_px_ndc(1.0f / float(res.x), 1.0f / float(res.y));
  for (int64_t i = 0; i + 1 < segs.size(); i += 2) {
    append_seg_quad_ndc(segs[i], segs[i + 1], half_px_ndc, ndc);
  }
  for (const float2 &p : points) {
    append_point_diamond_ndc(p, half_px_ndc, ndc);
  }
  return ndc;
}

/* -------------------------------------------------------------------- */
/*  3D Primitive Collection & Fast 8-Bin SAH Flat BVH2                  */
/* -------------------------------------------------------------------- */

struct Tri3D {
  float3 a;
  float3 b;
  float3 c;
};

static void collect_3d_prims(const bke::GeometrySet &geometry,
                             Vector<Tri3D> &r_tris,
                             Vector<float4> &r_spheres)
{
  if (const Mesh *mesh = geometry.get_mesh()) {
    const Span<float3> pos = mesh->vert_positions();
    if (mesh->faces_num > 0) {
      const Span<int> cv = mesh->corner_verts();
      const Span<int3> tris = mesh->corner_tris();
      r_tris.reserve(r_tris.size() + tris.size());
      for (const int3 t : tris) {
        r_tris.append(Tri3D{pos[cv[t[0]]], pos[cv[t[1]]], pos[cv[t[2]]]});
      }
    }
    else if (mesh->verts_num > 0) {
      r_spheres.reserve(r_spheres.size() + pos.size());
      for (const float3 &p : pos) {
        r_spheres.append(float4(p.x, p.y, p.z, -1.0f));
      }
    }
  }

  if (const PointCloud *pc = geometry.get_pointcloud()) {
    const Span<float3> pos = pc->positions();
    if (!pos.is_empty()) {
      r_spheres.reserve(r_spheres.size() + pos.size());
      if (const auto rad_reader = pc->attributes().lookup<float>("radius", bke::AttrDomain::Point))
      {
        const VArraySpan<float> radii = *rad_reader;
        for (const int64_t i : pos.index_range()) {
          const float3 &p = pos[i];
          r_spheres.append(float4(p.x, p.y, p.z, math::max(0.0f, radii[i])));
        }
      }
      else {
        for (const float3 &p : pos) {
          r_spheres.append(float4(p.x, p.y, p.z, -1.0f));
        }
      }
    }
  }

  if (const bke::Instances *instances = geometry.get_instances()) {
    const Span<float4x4> transforms = instances->transforms();
    if (!transforms.is_empty()) {
      r_spheres.reserve(r_spheres.size() + transforms.size());
      if (const auto rad_reader = instances->attributes().lookup<float>("radius",
                                                                        bke::AttrDomain::Instance))
      {
        const VArraySpan<float> radii = *rad_reader;
        for (const int64_t i : transforms.index_range()) {
          const float3 loc = transforms[i].location();
          r_spheres.append(float4(loc.x, loc.y, loc.z, math::max(0.0f, radii[i])));
        }
      }
      else {
        for (const float4x4 &tf : transforms) {
          const float3 loc = tf.location();
          r_spheres.append(float4(loc.x, loc.y, loc.z, -1.0f));
        }
      }
    }
  }

  if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const Span<float3> positions = curves.evaluated_positions();
    if (!positions.is_empty()) {
      r_spheres.reserve(r_spheres.size() + positions.size());
      if (curves.attributes().contains("radius")) {
        const VArraySpan<float> src_radii(curves.radius());
        Array<float> eval_radii(positions.size());
        curves.interpolate_to_evaluated(GSpan(src_radii), eval_radii.as_mutable_span());
        for (const int64_t i : positions.index_range()) {
          const float3 &p = positions[i];
          r_spheres.append(float4(p.x, p.y, p.z, math::max(0.0f, eval_radii[i])));
        }
      }
      else {
        for (const float3 &p : positions) {
          r_spheres.append(float4(p.x, p.y, p.z, -1.0f));
        }
      }
    }
  }
}

static inline float aabb_half_area(const float3 &bmin, const float3 &bmax)
{
  const float3 e = math::max(bmax - bmin, float3(0.0f));
  return e.x * e.y + e.y * e.z + e.z * e.x;
}

static void build_tri_bvh2(const Span<Tri3D> tris,
                           Vector<float4> &r_nodes,
                           Vector<float4> &r_verts)
{
  r_nodes.clear();
  r_verts.clear();
  const int n = int(tris.size());
  if (n <= 0) {
    return;
  }

  Array<float3> prim_min(n);
  Array<float3> prim_max(n);
  Array<float3> prim_cen(n);
  Array<int> indices(n);

  for (int i = 0; i < n; i++) {
    const Tri3D &t = tris[i];
    const float3 bmin = math::min(math::min(t.a, t.b), t.c);
    const float3 bmax = math::max(math::max(t.a, t.b), t.c);
    prim_min[i] = bmin;
    prim_max[i] = bmax;
    prim_cen[i] = (bmin + bmax) * 0.5f;
    indices[i] = i;
  }

  r_nodes.reserve(size_t(n) * 4);
  r_nodes.resize(2);

  constexpr int kBins = 8;
  struct BuildTask {
    int node_idx;
    int start;
    int end;
    int depth;
  };
  Vector<BuildTask> stack;
  stack.reserve(128);
  stack.append(BuildTask{0, 0, n, 0});

  while (!stack.is_empty()) {
    const BuildTask task = stack.pop_last();
    const int count = task.end - task.start;

    float3 bmin(FLT_MAX);
    float3 bmax(-FLT_MAX);
    float3 cmin(FLT_MAX);
    float3 cmax(-FLT_MAX);
    for (int i = task.start; i < task.end; i++) {
      const int pi = indices[i];
      bmin = math::min(bmin, prim_min[pi]);
      bmax = math::max(bmax, prim_max[pi]);
      cmin = math::min(cmin, prim_cen[pi]);
      cmax = math::max(cmax, prim_cen[pi]);
    }

    if (count <= 4 || task.depth >= 58) {
      r_nodes[task.node_idx * 2 + 0] = float4(
          bmin.x, bmin.y, bmin.z, std::bit_cast<float>(int32_t(task.start)));
      r_nodes[task.node_idx * 2 + 1] = float4(
          bmax.x, bmax.y, bmax.z, std::bit_cast<float>(int32_t(count)));
      continue;
    }

    const float3 cext = cmax - cmin;
    int axis = 0;
    if (cext.y > cext.x) {
      axis = 1;
    }
    if (cext.z > cext[axis]) {
      axis = 2;
    }

    int mid = (task.start + task.end) / 2;
    if (task.depth < 36 && cext[axis] > 1e-7f) {
      float3 bin_min[kBins];
      float3 bin_max[kBins];
      int bin_cnt[kBins] = {0};
      for (int b = 0; b < kBins; b++) {
        bin_min[b] = float3(FLT_MAX);
        bin_max[b] = float3(-FLT_MAX);
      }

      const float inv_ext = float(kBins) / cext[axis];
      const float c0 = cmin[axis];
      for (int i = task.start; i < task.end; i++) {
        const int pi = indices[i];
        int b = int((prim_cen[pi][axis] - c0) * inv_ext);
        b = math::clamp(b, 0, kBins - 1);
        bin_cnt[b]++;
        bin_min[b] = math::min(bin_min[b], prim_min[pi]);
        bin_max[b] = math::max(bin_max[b], prim_max[pi]);
      }

      float left_area[kBins - 1];
      int left_cnt[kBins - 1];
      {
        float3 cur_min(FLT_MAX);
        float3 cur_max(-FLT_MAX);
        int cur_cnt = 0;
        for (int b = 0; b < kBins - 1; b++) {
          cur_cnt += bin_cnt[b];
          if (bin_cnt[b] > 0) {
            cur_min = math::min(cur_min, bin_min[b]);
            cur_max = math::max(cur_max, bin_max[b]);
          }
          left_cnt[b] = cur_cnt;
          left_area[b] = (cur_cnt > 0) ? aabb_half_area(cur_min, cur_max) : 0.0f;
        }
      }

      float best_cost = FLT_MAX;
      int best_split = -1;
      {
        float3 cur_min(FLT_MAX);
        float3 cur_max(-FLT_MAX);
        int cur_cnt = 0;
        for (int b = kBins - 1; b > 0; b--) {
          cur_cnt += bin_cnt[b];
          if (bin_cnt[b] > 0) {
            cur_min = math::min(cur_min, bin_min[b]);
            cur_max = math::max(cur_max, bin_max[b]);
          }
          const int lc = left_cnt[b - 1];
          if (lc > 0 && cur_cnt > 0) {
            const float cost = float(lc) * left_area[b - 1] +
                               float(cur_cnt) * aabb_half_area(cur_min, cur_max);
            if (cost < best_cost) {
              best_cost = cost;
              best_split = b;
            }
          }
        }
      }

      if (best_split > 0) {
        const float split_pos = c0 + (float(best_split) / float(kBins)) * cext[axis];
        int *it = std::partition(indices.data() + task.start,
                                 indices.data() + task.end,
                                 [&](const int pi) { return prim_cen[pi][axis] < split_pos; });
        const int part_mid = int(it - indices.data());
        if (part_mid > task.start && part_mid < task.end) {
          mid = part_mid;
        }
      }
    }

    const int left_idx = int(r_nodes.size() / 2);
    r_nodes.resize(r_nodes.size() + 4);
    r_nodes[task.node_idx * 2 + 0] = float4(
        bmin.x, bmin.y, bmin.z, std::bit_cast<float>(int32_t(left_idx)));
    r_nodes[task.node_idx * 2 + 1] = float4(
        bmax.x, bmax.y, bmax.z, std::bit_cast<float>(int32_t(0)));

    stack.append(BuildTask{left_idx + 1, mid, task.end, task.depth + 1});
    stack.append(BuildTask{left_idx, task.start, mid, task.depth + 1});
  }

  r_verts.resize(size_t(n) * 3);
  for (int i = 0; i < n; i++) {
    const Tri3D &t = tris[indices[i]];
    r_verts[i * 3 + 0] = float4(t.a.x, t.a.y, t.a.z, 0.0f);
    r_verts[i * 3 + 1] = float4(t.b.x, t.b.y, t.b.z, 0.0f);
    r_verts[i * 3 + 2] = float4(t.c.x, t.c.y, t.c.z, 0.0f);
  }
}

static void build_sphere_bvh2(const Span<float4> spheres,
                              Vector<float4> &r_nodes,
                              Vector<float4> &r_spheres)
{
  r_nodes.clear();
  r_spheres.clear();
  const int n = int(spheres.size());
  if (n <= 0) {
    return;
  }

  Array<int> indices(n);
  for (int i = 0; i < n; i++) {
    indices[i] = i;
  }

  r_nodes.reserve(size_t(n) * 4);
  r_nodes.resize(2);

  constexpr int kBins = 8;
  struct BuildTask {
    int node_idx;
    int start;
    int end;
    int depth;
  };
  Vector<BuildTask> stack;
  stack.reserve(128);
  stack.append(BuildTask{0, 0, n, 0});

  while (!stack.is_empty()) {
    const BuildTask task = stack.pop_last();
    const int count = task.end - task.start;

    float3 bmin(FLT_MAX);
    float3 bmax(-FLT_MAX);
    float max_attr_r = 0.0f;
    bool has_fallback = false;
    for (int i = task.start; i < task.end; i++) {
      const float4 &s = spheres[indices[i]];
      const float3 c(s.x, s.y, s.z);
      bmin = math::min(bmin, c);
      bmax = math::max(bmax, c);
      if (s.w >= 0.0f) {
        max_attr_r = math::max(max_attr_r, s.w);
      }
      else {
        has_fallback = true;
      }
    }

    if (count <= 4 || (count <= 16 && task.depth >= 58)) {
      const uint32_t meta = (uint32_t(count) << 27u) | (has_fallback ? (1u << 26u) : 0u) |
                            (uint32_t(task.start) & 0x03FFFFFFu);
      r_nodes[task.node_idx * 2 + 0] = float4(
          bmin.x, bmin.y, bmin.z, std::bit_cast<float>(meta));
      r_nodes[task.node_idx * 2 + 1] = float4(bmax.x, bmax.y, bmax.z, max_attr_r);
      continue;
    }

    const float3 ext = bmax - bmin;
    int axis = 0;
    if (ext.y > ext.x) {
      axis = 1;
    }
    if (ext.z > ext[axis]) {
      axis = 2;
    }

    int mid = (task.start + task.end) / 2;
    if (task.depth < 36 && ext[axis] > 1e-7f) {
      float3 bin_min[kBins];
      float3 bin_max[kBins];
      int bin_cnt[kBins] = {0};
      for (int b = 0; b < kBins; b++) {
        bin_min[b] = float3(FLT_MAX);
        bin_max[b] = float3(-FLT_MAX);
      }

      const float inv_ext = float(kBins) / ext[axis];
      const float c0 = bmin[axis];
      for (int i = task.start; i < task.end; i++) {
        const float4 &s = spheres[indices[i]];
        const float3 c(s.x, s.y, s.z);
        int b = int((c[axis] - c0) * inv_ext);
        b = math::clamp(b, 0, kBins - 1);
        bin_cnt[b]++;
        bin_min[b] = math::min(bin_min[b], c);
        bin_max[b] = math::max(bin_max[b], c);
      }

      float left_area[kBins - 1];
      int left_cnt[kBins - 1];
      {
        float3 cur_min(FLT_MAX);
        float3 cur_max(-FLT_MAX);
        int cur_cnt = 0;
        for (int b = 0; b < kBins - 1; b++) {
          cur_cnt += bin_cnt[b];
          if (bin_cnt[b] > 0) {
            cur_min = math::min(cur_min, bin_min[b]);
            cur_max = math::max(cur_max, bin_max[b]);
          }
          left_cnt[b] = cur_cnt;
          left_area[b] = (cur_cnt > 0) ? aabb_half_area(cur_min, cur_max) : 0.0f;
        }
      }

      float best_cost = FLT_MAX;
      int best_split = -1;
      {
        float3 cur_min(FLT_MAX);
        float3 cur_max(-FLT_MAX);
        int cur_cnt = 0;
        for (int b = kBins - 1; b > 0; b--) {
          cur_cnt += bin_cnt[b];
          if (bin_cnt[b] > 0) {
            cur_min = math::min(cur_min, bin_min[b]);
            cur_max = math::max(cur_max, bin_max[b]);
          }
          const int lc = left_cnt[b - 1];
          if (lc > 0 && cur_cnt > 0) {
            const float cost = float(lc) * left_area[b - 1] +
                               float(cur_cnt) * aabb_half_area(cur_min, cur_max);
            if (cost < best_cost) {
              best_cost = cost;
              best_split = b;
            }
          }
        }
      }

      if (best_split > 0) {
        const float split_pos = c0 + (float(best_split) / float(kBins)) * ext[axis];
        int *it = std::partition(indices.data() + task.start,
                                 indices.data() + task.end,
                                 [&](const int pi) { return spheres[pi][axis] < split_pos; });
        const int part_mid = int(it - indices.data());
        if (part_mid > task.start && part_mid < task.end) {
          mid = part_mid;
        }
      }
    }

    const int left_idx = int(r_nodes.size() / 2);
    r_nodes.resize(r_nodes.size() + 4);
    const uint32_t meta = (has_fallback ? (1u << 26u) : 0u) | (uint32_t(left_idx) & 0x03FFFFFFu);
    r_nodes[task.node_idx * 2 + 0] = float4(bmin.x, bmin.y, bmin.z, std::bit_cast<float>(meta));
    r_nodes[task.node_idx * 2 + 1] = float4(bmax.x, bmax.y, bmax.z, max_attr_r);

    stack.append(BuildTask{left_idx + 1, mid, task.end, task.depth + 1});
    stack.append(BuildTask{left_idx, task.start, mid, task.depth + 1});
  }

  r_spheres.resize(n);
  for (int i = 0; i < n; i++) {
    r_spheres[i] = spheres[indices[i]];
  }
}

static void ensure_cache_3d_bvh(const bke::GeometrySet &geometry,
                                image_geometry_cache::GeoSDFCacheEntry &entry)
{
  if (entry.has_3d_bvh) {
    return;
  }
  Vector<Tri3D> tris;
  Vector<float4> spheres;
  collect_3d_prims(geometry, tris, spheres);
  entry.tri_count = int(tris.size());
  entry.pt_count = int(spheres.size());
  build_tri_bvh2(tris, entry.tri_bvh_nodes, entry.tri_verts);
  build_sphere_bvh2(spheres, entry.pt_bvh_nodes, entry.pt_spheres);
  entry.has_3d_bvh = true;
}

/* -------------------------------------------------------------------- */
/*  CPU 3D BVH2 Query (matches compositor_geo_sdf_3d.glsl semantics)    */
/* -------------------------------------------------------------------- */

static inline float aabb_dist_sq_cpu(const float3 &p, const float3 &bmin, const float3 &bmax)
{
  const float3 d = math::max(math::max(bmin - p, float3(0.0f)), p - bmax);
  return math::dot(d, d);
}

static float point_triangle_dist_sq_cpu(const float3 &p,
                                        const float3 &a,
                                        const float3 &b,
                                        const float3 &c)
{
  const float3 ab = b - a;
  const float3 ac = c - a;
  const float3 ap = p - a;

  const float d1 = math::dot(ab, ap);
  const float d2 = math::dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    return math::dot(ap, ap);
  }

  const float3 bp = p - b;
  const float d3 = math::dot(ab, bp);
  const float d4 = math::dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    return math::dot(bp, bp);
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / math::max(d1 - d3, 1e-20f);
    const float3 d = p - (a + v * ab);
    return math::dot(d, d);
  }

  const float3 cp = p - c;
  const float d5 = math::dot(ab, cp);
  const float d6 = math::dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    return math::dot(cp, cp);
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / math::max(d2 - d6, 1e-20f);
    const float3 d = p - (a + w * ac);
    return math::dot(d, d);
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / math::max((d4 - d3) + (d5 - d6), 1e-20f);
    const float3 d = p - (b + w * (c - b));
    return math::dot(d, d);
  }

  const float denom = va + vb + vc;
  if (denom <= 1e-20f) {
    return math::min(math::dot(ap, ap), math::min(math::dot(bp, bp), math::dot(cp, cp)));
  }
  const float inv_denom = 1.0f / denom;
  const float v = vb * inv_denom;
  const float w = vc * inv_denom;
  const float3 d = p - (a + ab * v + ac * w);
  return math::dot(d, d);
}

static inline int edge_sign_yz_cpu(const float2 &a, const float2 &b)
{
  const bool swap_ab = (a.x > b.x) || (a.x == b.x && a.y > b.y);
  const float2 p = swap_ab ? b : a;
  const float2 q = swap_ab ? a : b;
  const float d = p.x * q.y - p.y * q.x;
  int s = 0;
  if (d != 0.0f) {
    s = (d > 0.0f) ? 1 : -1;
  }
  else if (p.y != q.y) {
    s = (p.y > q.y) ? 1 : -1;
  }
  else if (p.x != q.x) {
    s = (q.x > p.x) ? 1 : -1;
  }
  return swap_ab ? -s : s;
}

static float query_mesh_distance_cpu(const Span<float4> bvh_nodes,
                                     const Span<float4> tri_verts,
                                     const float3 &p,
                                     const bool compute_signed)
{
  float best_dist_sq = FLT_MAX;
  int stack_node[64];
  float stack_dist[64];
  int sp = 0;

  const float3 root_min = bvh_nodes[0].xyz();
  const float3 root_max = bvh_nodes[1].xyz();
  stack_node[sp] = 0;
  stack_dist[sp] = aabb_dist_sq_cpu(p, root_min, root_max);
  sp++;

  while (sp > 0) {
    sp--;
    const int node_idx = stack_node[sp];
    if (stack_dist[sp] >= best_dist_sq) {
      continue;
    }

    const float4 &n0 = bvh_nodes[node_idx * 2];
    const float4 &n1 = bvh_nodes[node_idx * 2 + 1];
    const int left_or_first = std::bit_cast<int32_t>(n0.w);
    const int count = std::bit_cast<int32_t>(n1.w);

    if (count > 0) {
      for (int i = 0; i < count; i++) {
        const int base = (left_or_first + i) * 3;
        const float d2 = point_triangle_dist_sq_cpu(
            p, tri_verts[base + 0].xyz(), tri_verts[base + 1].xyz(), tri_verts[base + 2].xyz());
        best_dist_sq = math::min(best_dist_sq, d2);
      }
    }
    else {
      const int child_l = left_or_first;
      const int child_r = left_or_first + 1;
      const float dL = aabb_dist_sq_cpu(
          p, bvh_nodes[child_l * 2].xyz(), bvh_nodes[child_l * 2 + 1].xyz());
      const float dR = aabb_dist_sq_cpu(
          p, bvh_nodes[child_r * 2].xyz(), bvh_nodes[child_r * 2 + 1].xyz());
      const bool hit_l = dL < best_dist_sq;
      const bool hit_r = dR < best_dist_sq;
      if (hit_l && hit_r) {
        if (dL < dR) {
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
        }
        else {
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
        }
      }
      else if (hit_l && sp < 64) {
        stack_node[sp] = child_l;
        stack_dist[sp] = dL;
        sp++;
      }
      else if (hit_r && sp < 64) {
        stack_node[sp] = child_r;
        stack_dist[sp] = dR;
        sp++;
      }
    }
  }

  const float dist = math::sqrt(math::max(best_dist_sq, 0.0f));
  if (!compute_signed || dist <= 0.0f) {
    return dist;
  }

  if (p.x < root_min.x || p.y < root_min.y || p.z < root_min.z || p.x > root_max.x ||
      p.y > root_max.y || p.z > root_max.z)
  {
    return dist;
  }

  int crossings = 0;
  sp = 0;
  stack_node[sp++] = 0;

  while (sp > 0) {
    const int node_idx = stack_node[--sp];
    const float4 &n0 = bvh_nodes[node_idx * 2];
    const float4 &n1 = bvh_nodes[node_idx * 2 + 1];
    const float3 bmin = n0.xyz();
    const float3 bmax = n1.xyz();
    if (p.x > bmax.x || p.y < bmin.y || p.y > bmax.y || p.z < bmin.z || p.z > bmax.z) {
      continue;
    }

    const int left_or_first = std::bit_cast<int32_t>(n0.w);
    const int count = std::bit_cast<int32_t>(n1.w);
    if (count > 0) {
      for (int i = 0; i < count; i++) {
        const int base = (left_or_first + i) * 3;
        const float3 a = tri_verts[base + 0].xyz();
        const float3 b = tri_verts[base + 1].xyz();
        const float3 c = tri_verts[base + 2].xyz();
        if (math::max(a.x, math::max(b.x, c.x)) < p.x) {
          continue;
        }
        const float2 yz0(a.y - p.y, a.z - p.z);
        const float2 yz1(b.y - p.y, b.z - p.z);
        const float2 yz2(c.y - p.y, c.z - p.z);
        const int s0 = edge_sign_yz_cpu(yz0, yz1);
        const int s1 = edge_sign_yz_cpu(yz1, yz2);
        if (s0 == 0 || s0 != s1) {
          continue;
        }
        const int s2 = edge_sign_yz_cpu(yz2, yz0);
        if (s1 != s2) {
          continue;
        }
        const float u0 = yz1.x * yz2.y - yz1.y * yz2.x;
        const float u1 = yz2.x * yz0.y - yz2.y * yz0.x;
        const float u2 = yz0.x * yz1.y - yz0.y * yz1.x;
        const float sum = u0 + u1 + u2;
        if (sum != 0.0f) {
          const float x_hit = (u0 * a.x + u1 * b.x + u2 * c.x) / sum;
          if (x_hit > p.x) {
            crossings ^= 1;
          }
        }
      }
    }
    else {
      if (sp < 64) {
        stack_node[sp++] = left_or_first + 1;
      }
      if (sp < 64) {
        stack_node[sp++] = left_or_first;
      }
    }
  }

  return (crossings != 0) ? -dist : dist;
}

static inline float pt_node_lower_bound_cpu(const Span<float4> pt_bvh,
                                            const float3 &p,
                                            const int node_idx,
                                            const float fallback_radius)
{
  const float4 &n0 = pt_bvh[node_idx * 2];
  const float4 &n1 = pt_bvh[node_idx * 2 + 1];
  const uint32_t meta = std::bit_cast<uint32_t>(n0.w);
  const bool has_fallback = ((meta >> 26u) & 1u) != 0u;
  const float max_r = has_fallback ? math::max(n1.w, fallback_radius) : n1.w;
  return math::sqrt(aabb_dist_sq_cpu(p, n0.xyz(), n1.xyz())) - max_r;
}

static float query_points_distance_cpu(const Span<float4> pt_bvh,
                                       const Span<float4> pt_spheres,
                                       const float3 &p,
                                       const float fallback_radius)
{
  float best_dist = FLT_MAX;
  int stack_node[64];
  float stack_dist[64];
  int sp = 0;

  stack_node[sp] = 0;
  stack_dist[sp] = pt_node_lower_bound_cpu(pt_bvh, p, 0, fallback_radius);
  sp++;

  while (sp > 0) {
    sp--;
    const int node_idx = stack_node[sp];
    if (stack_dist[sp] >= best_dist) {
      continue;
    }

    const float4 &n0 = pt_bvh[node_idx * 2];
    const uint32_t meta = std::bit_cast<uint32_t>(n0.w);
    const uint32_t count = (meta >> 27u) & 31u;
    const int idx_or_first = int(meta & 0x03FFFFFFu);

    if (count > 0u) {
      const int end_i = idx_or_first + int(count);
      for (int i = idx_or_first; i < end_i; i++) {
        const float4 &sph = pt_spheres[i];
        const float r = (sph.w >= 0.0f) ? sph.w : fallback_radius;
        const float d = math::length(p - sph.xyz()) - r;
        best_dist = math::min(best_dist, d);
      }
    }
    else {
      const int child_l = idx_or_first;
      const int child_r = idx_or_first + 1;
      const float dL = pt_node_lower_bound_cpu(pt_bvh, p, child_l, fallback_radius);
      const float dR = pt_node_lower_bound_cpu(pt_bvh, p, child_r, fallback_radius);
      const bool hit_l = dL < best_dist;
      const bool hit_r = dR < best_dist;
      if (hit_l && hit_r) {
        if (dL < dR) {
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
        }
        else {
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
        }
      }
      else if (hit_l && sp < 64) {
        stack_node[sp] = child_l;
        stack_dist[sp] = dL;
        sp++;
      }
      else if (hit_r && sp < 64) {
        stack_node[sp] = child_r;
        stack_dist[sp] = dR;
        sp++;
      }
    }
  }

  return best_dist;
}

static void evaluate_3d_point_cpu(const image_geometry_cache::GeoSDFCacheEntry *entry,
                                  const float3 &p,
                                  const float radius,
                                  const bool signed_mode,
                                  const float empty_dist,
                                  float &r_dist,
                                  float &r_mask)
{
  if (!entry || (entry->tri_count <= 0 && entry->pt_count <= 0) || !std::isfinite(p.x) ||
      !std::isfinite(p.y) || !std::isfinite(p.z))
  {
    r_dist = empty_dist;
    r_mask = 0.0f;
    return;
  }

  float final_dist = empty_dist;
  float final_mask = 0.0f;

  if (entry->tri_count > 0) {
    const float mesh_dist = query_mesh_distance_cpu(
        entry->tri_bvh_nodes, entry->tri_verts, p, signed_mode);
    const float mesh_mask = signed_mode ? ((mesh_dist <= 0.0f) ? 1.0f : 0.0f) :
                                          ((mesh_dist <= radius) ? 1.0f : 0.0f);
    final_dist = mesh_dist;
    final_mask = mesh_mask;
  }

  if (entry->pt_count > 0) {
    const float pt_dist = query_points_distance_cpu(
        entry->pt_bvh_nodes, entry->pt_spheres, p, radius);
    const float pt_mask = (pt_dist <= 0.0f) ? 1.0f : 0.0f;
    final_dist = math::min(final_dist, pt_dist);
    final_mask = math::max(final_mask, pt_mask);
  }

  r_dist = final_dist;
  r_mask = final_mask;
}

/* -------------------------------------------------------------------- */
/*  COM evaluation                                                      */
/* -------------------------------------------------------------------- */

class GeoSDFOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  GeoSDFMode get_mode()
  {
    if (this->has_input("Mode")) {
      return GeoSDFMode(this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value);
    }
    return GeoSDFMode::Mode2DXY;
  }

  Domain compute_domain() override
  {
    if (this->get_mode() == GeoSDFMode::Mode3DPosition && this->has_input("Position")) {
      const Result &pos_in = this->get_input("Position"_ustr);
      if (pos_in.is_allocated() && !pos_in.is_single_value()) {
        return pos_in.domain();
      }
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &dist_out = this->get_result("Distance"_ustr);
    const bool need_dist = this->is_result_needed("Distance"_ustr);
    const bool need_mask = this->has_result("Mask") && this->is_result_needed("Mask"_ustr);
    if (!need_dist && !need_mask) {
      return;
    }

    const bke::GeometrySet *imported = nullptr;
    if (this->has_input("Geometry")) {
      const Result &geo_in = this->get_input("Geometry"_ustr);
      if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
        imported = geo_in.get_single_value<GeometryPtr>().get();
      }
    }

    std::shared_ptr<image_geometry_cache::GeoSDFCacheEntry> cache_entry;
    if (imported && !imported->is_empty()) {
      const uint64_t geo_hash = image_geometry_cache::compute_geometry_hash(*imported);
      cache_entry = image_geometry_cache::lookup_geo_sdf_cache(geo_hash);
      if (!cache_entry) {
        cache_entry = std::make_shared<image_geometry_cache::GeoSDFCacheEntry>();
        cache_entry->geometry_hash = geo_hash;
        image_geometry_cache::store_geo_sdf_cache(cache_entry);
      }
    }

    if (this->get_mode() == GeoSDFMode::Mode3DPosition) {
      if (imported && cache_entry) {
        ensure_cache_3d_bvh(*imported, *cache_entry);
      }
      this->execute_3d(cache_entry.get(), need_dist, need_mask);
      return;
    }

    /* 2D XY mode (legacy / default behavior). */
    if (imported && cache_entry && !cache_entry->has_2d_prims) {
      GeoSDFPrims prims;
      collect_prims(*imported, prims);
      cache_entry->fill_tris = std::move(prims.fill_tris);
      cache_entry->segs = std::move(prims.segs);
      cache_entry->points = std::move(prims.points);
      cache_entry->has_2d_prims = true;
    }

    const Domain domain = this->compute_domain();
    const int2 res = math::max(domain.data_size, int2(1));
    const float2 pixel_size(1.0f / float(res.x), 1.0f / float(res.y));

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_geo_sdf_raster") != nullptr)
    {
      if (gpu::Shader *raster = this->context().get_shader("compositor_geo_sdf_raster")) {
        if (this->execute_gpu(raster, cache_entry.get(), domain, res, need_dist, need_mask)) {
          return;
        }
      }
    }

    const Vector<float2> ndc_tris =
        cache_entry ? prims_to_ndc_tris(
                          cache_entry->fill_tris, cache_entry->segs, cache_entry->points, res) :
                      Vector<float2>{};
    this->execute_cpu(ndc_tris, domain, res, pixel_size, need_dist, need_mask);
  }

 private:
  void execute_3d(image_geometry_cache::GeoSDFCacheEntry *cache_entry,
                  const bool need_dist,
                  const bool need_mask)
  {
    const float radius = this->has_input("Radius") ?
                             math::max(0.0f,
                                       this->get_input("Radius"_ustr).get_single_value_default<float>()) :
                             0.005f;
    const bool signed_mode = this->has_input("Signed") ?
                                 this->get_input("Signed"_ustr).get_single_value_default<bool>() :
                                 true;
    const float empty_dist = (this->context().get_precision() == ResultPrecision::Full) ? 1.0e6f :
                                                                                          60000.0f;

    const bool has_pos_input = this->has_input("Position");
    const Result *pos_in = has_pos_input ? &this->get_input("Position"_ustr) : nullptr;

    /* Single-value Position input: evaluate single 3D query directly on CPU. */
    if (!pos_in || !pos_in->is_allocated() || pos_in->is_single_value()) {
      const float3 p = (pos_in && pos_in->is_allocated()) ?
                           pos_in->get_single_value_default<float3>() :
                           float3(0.0f);
      float d = empty_dist;
      float m = 0.0f;
      evaluate_3d_point_cpu(cache_entry, p, radius, signed_mode, empty_dist, d, m);
      if (need_dist) {
        Result &dist_out = this->get_result("Distance"_ustr);
        dist_out.allocate_single_value();
        dist_out.set_single_value(d);
      }
      if (need_mask) {
        Result &mask_out = this->get_result("Mask"_ustr);
        mask_out.allocate_single_value();
        mask_out.set_single_value(m);
      }
      return;
    }

    const Domain domain = pos_in->domain();
    const int2 res = math::max(domain.data_size, int2(1));

    const bool is_empty_geo = (!cache_entry ||
                               (cache_entry->tri_count <= 0 && cache_entry->pt_count <= 0));

    if (this->context().use_gpu() && pos_in->gpu_texture() != nullptr &&
        GPU_shader_create_info_get("compositor_geo_sdf_3d") != nullptr)
    {
      if (gpu::Shader *shader = this->context().get_shader("compositor_geo_sdf_3d")) {
        std::shared_ptr<image_geometry_cache::GeoSDFCacheEntry> empty_entry;
        image_geometry_cache::GeoSDFCacheEntry *entry_for_gpu = cache_entry;
        if (!entry_for_gpu) {
          /* Reuse a cached empty entry (freed cleanly in clear_all_caches() before GPU_exit). */
          empty_entry = image_geometry_cache::lookup_geo_sdf_cache(0ULL);
          if (!empty_entry) {
            empty_entry = std::make_shared<image_geometry_cache::GeoSDFCacheEntry>();
            empty_entry->geometry_hash = 0ULL;
            empty_entry->has_3d_bvh = true;
            image_geometry_cache::store_geo_sdf_cache(empty_entry);
          }
          entry_for_gpu = empty_entry.get();
        }
        if (this->execute_3d_gpu(shader,
                                 *entry_for_gpu,
                                 *pos_in,
                                 domain,
                                 res,
                                 radius,
                                 signed_mode,
                                 empty_dist,
                                 need_dist,
                                 need_mask))
        {
          return;
        }
      }
    }

    if (is_empty_geo) {
      if (need_dist) {
        Result cpu = this->context().create_result(ResultType::Float);
        cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
        parallel_for(res, [&](const int2 texel) { cpu.store_pixel(texel, empty_dist); });
        this->publish_cpu_or_upload(cpu, this->get_result("Distance"_ustr));
      }
      if (need_mask) {
        Result cpu = this->context().create_result(ResultType::Float);
        cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
        parallel_for(res, [&](const int2 texel) { cpu.store_pixel(texel, 0.0f); });
        this->publish_cpu_or_upload(cpu, this->get_result("Mask"_ustr));
      }
      return;
    }

    this->execute_3d_cpu(
        *cache_entry, *pos_in, domain, res, radius, signed_mode, empty_dist, need_dist, need_mask);
  }

  bool execute_3d_gpu(gpu::Shader *shader,
                      image_geometry_cache::GeoSDFCacheEntry &cache_entry,
                      const Result &pos_in,
                      const Domain &domain,
                      const int2 res,
                      const float radius,
                      const bool signed_mode,
                      const float empty_dist,
                      const bool need_dist,
                      const bool need_mask)
  {
    if (!cache_entry.ensure_3d_ssbos()) {
      return false;
    }

    Result dummy_dist = this->context().create_result(ResultType::Float);
    Result dummy_mask = this->context().create_result(ResultType::Float);

    Result &dist_target = need_dist ? this->get_result("Distance"_ustr) : dummy_dist;
    Result &mask_target = need_mask ? this->get_result("Mask"_ustr) : dummy_mask;

    dist_target.allocate_texture(need_dist ? domain : Domain(int2(1, 1)));
    mask_target.allocate_texture(need_mask ? domain : Domain(int2(1, 1)));

    const int write_flags = (need_dist ? 1 : 0) | (need_mask ? 2 : 0);

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "u_size", &res.x);
    GPU_shader_uniform_1i(shader, "u_tri_count", cache_entry.tri_count);
    GPU_shader_uniform_1i(shader, "u_pt_count", cache_entry.pt_count);
    GPU_shader_uniform_1i(shader, "u_signed", signed_mode ? 1 : 0);
    GPU_shader_uniform_1i(shader, "u_write_flags", write_flags);
    GPU_shader_uniform_1f(shader, "u_radius", radius);
    GPU_shader_uniform_1f(shader, "u_empty_dist", empty_dist);

    pos_in.bind_as_texture(shader, "position_tx");
    dist_target.bind_as_image(shader, "distance_img");
    mask_target.bind_as_image(shader, "mask_img");

    GPU_storagebuf_bind(cache_entry.tri_bvh_ssbo, 0);
    GPU_storagebuf_bind(cache_entry.tri_vert_ssbo, 1);
    GPU_storagebuf_bind(cache_entry.pt_bvh_ssbo, 2);
    GPU_storagebuf_bind(cache_entry.pt_sphere_ssbo, 3);

    compute_dispatch_threads_at_least(shader, res);

    GPU_storagebuf_unbind(cache_entry.tri_bvh_ssbo);
    GPU_storagebuf_unbind(cache_entry.tri_vert_ssbo);
    GPU_storagebuf_unbind(cache_entry.pt_bvh_ssbo);
    GPU_storagebuf_unbind(cache_entry.pt_sphere_ssbo);

    pos_in.unbind_as_texture();
    dist_target.unbind_as_image();
    mask_target.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    dummy_dist.reset();
    dummy_mask.reset();
    return true;
  }

  void execute_3d_cpu(const image_geometry_cache::GeoSDFCacheEntry &cache_entry,
                      const Result &pos_in,
                      const Domain &domain,
                      const int2 res,
                      const float radius,
                      const bool signed_mode,
                      const float empty_dist,
                      const bool need_dist,
                      const bool need_mask)
  {
    /* If pos_in lives on GPU (e.g. shader failed), read it back to CPU cleanly. */
    Array<float3> gpu_readback;
    const bool readback_from_gpu = (pos_in.gpu_texture() != nullptr);
    if (readback_from_gpu) {
      const size_t px_count = size_t(res.x) * size_t(res.y);
      gpu_readback.reinitialize(px_count);
      const size_t read_bytes = GPU_texture_read_size_get(pos_in.gpu_texture(), GPU_DATA_FLOAT, 0);
      if (read_bytes == px_count * sizeof(float3)) {
        GPU_texture_read(pos_in.gpu_texture(), GPU_DATA_FLOAT, 0, gpu_readback.data());
      }
      else if (read_bytes == px_count * sizeof(float4)) {
        Array<float4> tmp(px_count);
        GPU_texture_read(pos_in.gpu_texture(), GPU_DATA_FLOAT, 0, tmp.data());
        for (size_t i = 0; i < px_count; i++) {
          gpu_readback[i] = tmp[i].xyz();
        }
      }
      else {
        gpu_readback.fill(float3(0.0f));
      }
    }

    Result dist_cpu = this->context().create_result(ResultType::Float);
    Result mask_cpu = this->context().create_result(ResultType::Float);
    if (need_dist) {
      dist_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
    }
    if (need_mask) {
      mask_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
    }

    parallel_for(res, [&](const int2 texel) {
      float3 p(0.0f);
      if (readback_from_gpu) {
        p = gpu_readback[size_t(texel.y) * size_t(res.x) + size_t(texel.x)];
      }
      else {
        p = pos_in.load_pixel<float3>(texel);
      }
      float d = empty_dist;
      float m = 0.0f;
      evaluate_3d_point_cpu(&cache_entry, p, radius, signed_mode, empty_dist, d, m);
      if (need_dist) {
        dist_cpu.store_pixel(texel, d);
      }
      if (need_mask) {
        mask_cpu.store_pixel(texel, m);
      }
    });

    if (need_dist) {
      this->publish_cpu_or_upload(dist_cpu, this->get_result("Distance"_ustr));
    }
    if (need_mask) {
      this->publish_cpu_or_upload(mask_cpu, this->get_result("Mask"_ustr));
    }
  }
  bool execute_gpu(gpu::Shader *raster_shader,
                   image_geometry_cache::GeoSDFCacheEntry *cache_entry,
                   const Domain &domain,
                   const int2 res,
                   const bool need_dist,
                   const bool need_mask)
  {
    /* Single-channel R16F occupancy texture (4x less VRAM/bandwidth than RGBA Color). */
    Result occupancy = this->context().create_result(ResultType::Float, ResultPrecision::Half);
    occupancy.allocate_texture(domain, true, ResultStorageType::GPUImage);
    if (!occupancy.gpu_texture()) {
      occupancy.reset();
      return false;
    }

    gpu::FrameBuffer *fb = nullptr;
    GPU_framebuffer_ensure_config(&fb,
                                  {
                                      GPU_ATTACHMENT_NONE,
                                      GPU_ATTACHMENT_TEXTURE(occupancy.gpu_texture()),
                                  });
    GPU_framebuffer_bind(fb);
    GPU_framebuffer_clear_color(fb, double4(0.0, 0.0, 0.0, 0.0));

    if (cache_entry) {
      const GPUDepthTest prev_depth = GPU_depth_test_get();
      const GPUFaceCullTest prev_cull = GPU_face_culling_get();
      const GPUBlend prev_blend = GPU_blend_get();
      GPU_clip_control_unit_range(false);
      GPU_scissor_test(false);
      GPU_depth_test(GPU_DEPTH_NONE);
      GPU_face_culling(GPU_CULL_NONE);
      GPU_blend(GPU_BLEND_NONE);

      /* 1) Persistent cached fill VBO (resolution-independent NDC triangles). */
      if (gpu::VertBuf *fill_vbo = cache_entry->ensure_fill_ndc_vbo()) {
        gpu::Batch *batch = GPU_batch_create_ex(GPU_PRIM_TRIS, fill_vbo, nullptr, GPUBatchFlag(0));
        GPU_batch_set_shader(batch, raster_shader);
        GPU_batch_draw(batch);
        GPU_shader_unbind();
        GPU_batch_discard(batch);
      }

      /* 2) Transient resolution-dependent 1px line quads & point diamonds (if any). */
      const Vector<float2> dyn_ndc = dynamic_prims_to_ndc_tris(
          cache_entry->segs, cache_entry->points, res);
      if (!dyn_ndc.is_empty()) {
        GPUVertFormat format = {0};
        const uint a_ndc = GPU_vertformat_attr_add(
            &format, "pos_ndc", gpu::VertAttrType::SFLOAT_32_32);

        gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
        GPU_vertbuf_data_alloc(*vbo, uint(dyn_ndc.size()));
        GPU_vertbuf_attr_fill(vbo, a_ndc, dyn_ndc.data());

        gpu::Batch *batch = GPU_batch_create_ex(GPU_PRIM_TRIS, vbo, nullptr, GPU_BATCH_OWNS_VBO);
        GPU_batch_set_shader(batch, raster_shader);
        GPU_batch_draw(batch);
        GPU_shader_unbind();
        GPU_batch_discard(batch);
      }

      GPU_depth_test(prev_depth);
      GPU_face_culling(prev_cull);
      GPU_blend(prev_blend);
    }

    GPU_framebuffer_restore();
    GPU_framebuffer_free(fb);
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                                  GPU_BARRIER_SHADER_IMAGE_ACCESS));

    Result mask = this->float_to_bool(occupancy);
    occupancy.reset();
    if (!mask.is_allocated() || mask.is_single_value()) {
      mask.reset();
      return false;
    }

    if (need_mask) {
      this->bool_to_float_gpu(mask, this->get_result("Mask"_ustr));
    }

    if (need_dist) {
      if (!this->compute_distance_from_mask_gpu(mask)) {
        mask.reset();
        return false;
      }
    }

    mask.reset();
    return true;
  }

  Result float_to_bool(const Result &occupancy)
  {
    Result mask = this->context().create_result(ResultType::Bool);
    gpu::Shader *shader = this->context().get_shader("compositor_convert_float_to_bool");
    if (!shader) {
      mask.allocate_invalid();
      return mask;
    }
    GPU_shader_bind(shader);
    occupancy.bind_as_texture(shader, "input_tx");
    mask.allocate_texture(occupancy.domain());
    mask.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, occupancy.domain().data_size);
    occupancy.unbind_as_texture();
    mask.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
    return mask;
  }

  void bool_to_float_gpu(const Result &mask, Result &out)
  {
    gpu::Shader *shader = this->context().get_shader("compositor_convert_bool_to_float");
    if (!shader) {
      out.allocate_invalid();
      return;
    }
    GPU_shader_bind(shader);
    mask.bind_as_texture(shader, "input_tx");
    out.allocate_texture(mask.domain());
    out.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, mask.domain().data_size);
    mask.unbind_as_texture();
    out.unbind_as_image();
    GPU_shader_unbind();
  }

  bool compute_distance_from_mask_gpu(const Result &mask)
  {
    /* Identical to Mask To SDF: boundary seeds → 1+JFA → unit-square UV distance. */
    gpu::Shader *boundary_shader = this->context().get_shader(
        "compositor_mask_to_sdf_compute_boundary", ResultPrecision::Half);
    gpu::Shader *distance_shader = this->context().get_shader(
        "compositor_mask_to_sdf_compute_distance");
    gpu::Shader *jfa_shader = this->context().get_shader("compositor_jump_flooding",
                                                         ResultPrecision::Half);
    if (!boundary_shader || !distance_shader || !jfa_shader) {
      return false;
    }

    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    Result boundary = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
    GPU_shader_bind(boundary_shader);
    mask.bind_as_texture(boundary_shader, "mask_tx");
    boundary.allocate_texture(mask.domain());
    boundary.bind_as_image(boundary_shader, "boundary_img");
    compute_dispatch_threads_at_least(boundary_shader, mask.domain().data_size);
    mask.unbind_as_texture();
    boundary.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    Result flooded = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
    jump_flooding(this->context(), boundary, flooded);
    boundary.reset();
    if (!flooded.is_allocated() || flooded.is_single_value()) {
      flooded.reset();
      return false;
    }
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    Result &dist_out = this->get_result("Distance"_ustr);
    GPU_shader_bind(distance_shader);
    mask.bind_as_texture(distance_shader, "mask_tx");
    flooded.bind_as_texture(distance_shader, "flooded_boundary_tx");
    dist_out.allocate_texture(mask.domain());
    dist_out.bind_as_image(distance_shader, "distance_img");
    compute_dispatch_threads_at_least(distance_shader, mask.domain().data_size);
    mask.unbind_as_texture();
    flooded.unbind_as_texture();
    dist_out.unbind_as_image();
    GPU_shader_unbind();

    flooded.reset();
    return true;
  }

  void execute_cpu(const Span<float2> ndc_tris,
                   const Domain &domain,
                   const int2 res,
                   const float2 pixel_size,
                   const bool need_dist,
                   const bool need_mask)
  {
    Result mask = this->context().create_result(ResultType::Bool);
    mask.allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(res, [&](const int2 texel) { mask.store_pixel(texel, false); });

    const float2 res_f(float(res.x), float(res.y));
    for (int64_t i = 0; i + 2 < ndc_tris.size(); i += 3) {
      const float2 p0 = (ndc_tris[i] * 0.5f + 0.5f) * res_f;
      const float2 p1 = (ndc_tris[i + 1] * 0.5f + 0.5f) * res_f;
      const float2 p2 = (ndc_tris[i + 2] * 0.5f + 0.5f) * res_f;
      this->raster_tri_occupancy(mask, res, p0, p1, p2);
    }

    if (need_mask) {
      Result &out = this->get_result("Mask"_ustr);
      Result cpu = this->context().create_result(ResultType::Float);
      cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
      parallel_for(res, [&](const int2 texel) {
        cpu.store_pixel(texel, mask.load_pixel<bool>(texel) ? 1.0f : 0.0f);
      });
      this->publish_cpu_or_upload(cpu, out);
    }

    if (need_dist) {
      Result boundary = this->compute_boundary_cpu(mask);
      Result flooded = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
      flooded.allocate_texture(domain, false, ResultStorageType::CPUImage);
      this->jump_flooding_cpu(boundary, flooded);
      boundary.reset();

      Result cpu = this->context().create_result(ResultType::Float);
      cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
      this->store_distance_cpu(mask, flooded, cpu, pixel_size);
      this->publish_cpu_or_upload(cpu, this->get_result("Distance"_ustr));
      flooded.reset();
    }

    mask.reset();
  }

  void raster_tri_occupancy(
      Result &mask, const int2 res, const float2 p0, const float2 p1, const float2 p2)
  {
    const float2 lo = math::min(math::min(p0, p1), p2);
    const float2 hi = math::max(math::max(p0, p1), p2);
    const int2 b0 = math::clamp(int2(lo), int2(0), res - 1);
    const int2 b1 = math::clamp(int2(math::ceil(hi)), int2(0), res - 1);
    for (int y = b0.y; y <= b1.y; y++) {
      for (int x = b0.x; x <= b1.x; x++) {
        float3 w;
        if (!bary_2d(float2(x + 0.5f, y + 0.5f), p0, p1, p2, w)) {
          continue;
        }
        mask.store_pixel(int2(x, y), true);
      }
    }
  }

  void store_distance_cpu(const Result &mask,
                          const Result &flooded,
                          Result &dist_cpu,
                          const float2 pixel_size)
  {
    const int2 size = mask.domain().data_size;
    const float fallback = math::sqrt(2.0f);
    parallel_for(size, [&](const int2 texel) {
      const bool is_inside = mask.load_pixel<bool>(texel);
      const int2 closest = flooded.load_pixel<int2>(texel);
      float d;
      if (closest.x < 0) {
        d = fallback;
      }
      else {
        d = math::length((float2(closest) - float2(texel)) * pixel_size);
      }
      dist_cpu.store_pixel(texel, is_inside ? -d : d);
    });
  }

  void jump_flooding_pass_cpu(const Result &input, Result &output, const int step_size)
  {
    parallel_for(input.domain().data_size, [&](const int2 texel) {
      int2 closest_seed_texel = int2(0);
      float minimum_squared_distance = std::numeric_limits<float>::max();
      for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
          const int2 offset = int2(i, j) * step_size;
          const int2 jump_flooding_value = input.load_pixel_fallback(
              texel + offset, JUMP_FLOODING_NON_FLOODED_VALUE);
          if (jump_flooding_value == JUMP_FLOODING_NON_FLOODED_VALUE) {
            continue;
          }
          const float squared_distance = math::distance_squared(float2(jump_flooding_value),
                                                                float2(texel));
          if (squared_distance < minimum_squared_distance) {
            minimum_squared_distance = squared_distance;
            closest_seed_texel = jump_flooding_value;
          }
        }
      }
      const bool flooding_happened = minimum_squared_distance !=
                                     std::numeric_limits<float>::max();
      output.store_pixel(texel,
                         encode_jump_flooding_value(closest_seed_texel, flooding_happened));
    });
  }

  void jump_flooding_cpu(Result &input, Result &output)
  {
    Result a = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
    a.allocate_texture(input.domain(), false, ResultStorageType::CPUImage);
    this->jump_flooding_pass_cpu(input, a, 1);

    Result b = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
    b.allocate_texture(input.domain(), false, ResultStorageType::CPUImage);

    Result *from = &a;
    Result *to = &b;
    const int max_size = math::max(input.domain().data_size.x, input.domain().data_size.y);
    int step_size = power_of_2_max_i(max_size) / 2;
    while (step_size != 0) {
      this->jump_flooding_pass_cpu(*from, *to, step_size);
      std::swap(from, to);
      step_size /= 2;
    }

    parallel_for(input.domain().data_size, [&](const int2 texel) {
      output.store_pixel(texel, from->load_pixel<int2>(texel));
    });
    a.reset();
    b.reset();
  }

  Result compute_boundary_cpu(const Result &mask)
  {
    Result boundary = this->context().create_result(ResultType::Int2, ResultPrecision::Half);
    boundary.allocate_texture(mask.domain(), false, ResultStorageType::CPUImage);
    const int2 size = mask.domain().data_size;
    parallel_for(size, [&](const int2 texel) {
      bool has_unmasked_neighbors = false;
      for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
          const int2 offset(i, j);
          if (offset == int2(0)) {
            continue;
          }
          if (!mask.load_pixel_extended<bool>(texel + offset)) {
            has_unmasked_neighbors = true;
            break;
          }
        }
        if (has_unmasked_neighbors) {
          break;
        }
      }
      const bool is_masked = mask.load_pixel<bool>(texel);
      const bool is_boundary = is_masked && has_unmasked_neighbors;
      boundary.store_pixel(texel, initialize_jump_flooding_value(texel, is_boundary));
    });
    return boundary;
  }

  void publish_cpu_or_upload(Result &cpu, Result &out)
  {
    if (this->context().use_gpu()) {
      Result gpu = cpu.upload_to_gpu(false);
      GPU_memory_barrier(GPUBarrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH |
                                    GPU_BARRIER_SHADER_IMAGE_ACCESS));
      out.share_data(gpu);
      gpu.reset();
    }
    else {
      out.share_data(cpu);
    }
    cpu.reset();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new GeoSDFOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeGeoSDF"_ustr, IMG_NODE_GEO_SDF);
  ntype.ui_name = "Geo SDF";
  ntype.ui_description =
      "Compute a per-pixel signed or unsigned distance field from geometry, either on the "
      "0–1 XY texture grid (2D XY) or evaluated at per-pixel 3D query positions (3D Position)";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_geo_sdf_cc
