/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 9 Core Surface Intersection, Projection & Curve Extraction Nodes (Bikini-NURBS).
 */

#include "BKE_curves.hh"
#include "BKE_pointcloud.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_intersect_cc {

using namespace blender::geometry::nurbs;
using bke::CurvesGeometry;
using bke::SurfaceGeometry;

static GeometrySet geo_from_curves(CurvesGeometry &&geo)
{
  if (geo.curves_num() == 0) {
    return GeometrySet();
  }
  return GeometrySet::from_curves(bke::curves_new_nomain(std::move(geo)));
}

static GeometrySet geo_from_pts(Span<float3> pts)
{
  if (pts.is_empty()) {
    return GeometrySet();
  }
  PointCloud *pc = BKE_pointcloud_new_nomain(PointCloudType::Points, int(pts.size()));
  pc->positions_for_write().copy_from(pts);
  return GeometrySet::from_pointcloud(pc);
}

static void reg_node(const char *idname,
                     const char *ui_name,
                     const char *desc,
                     void (*declare_fn)(NodeDeclarationBuilder &),
                     void (*exec_fn)(GeoNodeExecParams))
{
  static Vector<std::unique_ptr<bke::bNodeType>> storage;
  auto ntype = std::make_unique<bke::bNodeType>();
  geo_node_type_base(ntype.get(), UString(idname));
  ntype->ui_name = ui_name;
  ntype->ui_description = desc;
  ntype->nclass = NODE_CLASS_GEOMETRY;
  ntype->declare = declare_fn;
  ntype->geometry_node_execute = exec_fn;
  bke::node_register_type(*ntype);
  storage.append(std::move(ntype));
}

/* 44. GeometryNodeSurfaceSSI */
static void dec_ssi(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First NURBS surface");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second NURBS surface");
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.005f).min(1e-5f).description("Intersection tracing tolerance");
  b.add_output<decl::Geometry>("Curves"_ustr).description("3D intersection NURBS curves");
}
static void exec_ssi(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_default_remaining_outputs();
    return;
  }
  SSIResult r = surface_ssi(*ga.get_surface(), *gb.get_surface(), params.extract_input<float>("Tolerance"_ustr));
  params.set_output("Curves"_ustr, geo_from_curves(std::move(r.curves_3d)));
}

/* 47. GeometryNodeSurfaceProjectCurve */
static void dec_proj(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curves"_ustr).supported_type(GeometryComponent::Type::Curve).description("3D curves to project");
  b.add_output<decl::Geometry>("Curves"_ustr).description("Projected curves lying on the surface").align_with_previous();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Target NURBS surface");
  b.add_input<decl::Vector>("Direction"_ustr).default_value(float3(0, 0, -1)).description("Projection direction vector");
}
static void exec_proj(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Curves"_ustr);
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gc.has_curves() || !gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  CurvesGeometry c3;
  Vector<bke::NurbsCurve2D> pcs;
  surface_project_curve(gc.get_curves()->geometry.wrap(),
                        *gs.get_surface(),
                        params.extract_input<float3>("Direction"_ustr),
                        c3,
                        pcs);
  params.set_output("Curves"_ustr, geo_from_curves(std::move(c3)));
}

/* 48. GeometryNodeSurfacePullCurve */
static void dec_pull(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curves"_ustr).supported_type(GeometryComponent::Type::Curve).description("3D curves to pull onto the surface");
  b.add_output<decl::Geometry>("Curves"_ustr).description("Curves pulled onto the surface via closest-point inversion").align_with_previous();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Target NURBS surface");
}
static void exec_pull(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Curves"_ustr);
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gc.has_curves() || !gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  CurvesGeometry c3;
  Vector<bke::NurbsCurve2D> pcs;
  surface_pull_curve(gc.get_curves()->geometry.wrap(), *gs.get_surface(), c3, pcs);
  params.set_output("Curves"_ustr, geo_from_curves(std::move(c3)));
}

/* 49. GeometryNodeSurfaceContour */
static void dec_contour(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_input<decl::Vector>("Origin"_ustr).default_value(float3(0, 0, -1)).description("Starting point for the first section plane");
  b.add_input<decl::Vector>("Normal"_ustr).default_value(float3(0, 0, 1)).description("Normal direction of the parallel slicing planes");
  b.add_input<decl::Float>("Spacing"_ustr).default_value(0.25f).min(1e-4f).description("Distance between consecutive section planes");
  b.add_input<decl::Int>("Count"_ustr).default_value(9).min(1).max(64).description("Number of parallel contour slices");
  b.add_output<decl::Geometry>("Curves"_ustr).description("Extracted contour section curves");
}
static void exec_contour(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  params.set_output("Curves"_ustr,
                    geo_from_curves(surface_contour_section(
                        *gs.get_surface(),
                        params.extract_input<float3>("Origin"_ustr),
                        params.extract_input<float3>("Normal"_ustr),
                        params.extract_input<float>("Spacing"_ustr),
                        params.extract_input<int>("Count"_ustr))));
}

/* 50. GeometryNodeSurfaceSilhouette */
static void dec_sil(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_input<decl::Vector>("View Direction"_ustr).default_value(float3(0, 0, 1)).description("Viewing or mold pull direction");
  b.add_input<decl::Float>("Draft Angle"_ustr).default_value(0.0f).subtype(PROP_ANGLE).description("Target draft angle (0 = pure silhouette / parting line)");
  b.add_output<decl::Geometry>("Curves"_ustr).description("Extracted silhouette or mold parting curves");
}
static void exec_sil(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  params.set_output("Curves"_ustr,
                    geo_from_curves(surface_silhouette(*gs.get_surface(),
                                                       params.extract_input<float3>("View Direction"_ustr),
                                                       params.extract_input<float>("Draft Angle"_ustr))));
}

/* 51. GeometryNodeSurfaceGeodesic */
static void dec_geo(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_input<decl::Int>("Face Index"_ustr).default_value(0).min(0).description("Index of the face on which to trace the geodesic");
  b.add_input<decl::Vector>("Start UV"_ustr).default_value(float3(0.1f, 0.1f, 0.0f)).description("Starting normalized (U, V, 0) coordinate");
  b.add_input<decl::Vector>("End UV"_ustr).default_value(float3(0.9f, 0.9f, 0.0f)).description("Ending normalized (U, V, 0) coordinate");
  b.add_input<decl::Int>("Steps"_ustr).default_value(24).min(4).max(128).description("Geodesic relaxation resolution");
  b.add_output<decl::Geometry>("Curve"_ustr).description("Shortest geodesic NURBS curve lying on the surface");
}
static void exec_geo(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Curve"_ustr, GeometrySet());
    return;
  }
  const float3 a = params.extract_input<float3>("Start UV"_ustr);
  const float3 b = params.extract_input<float3>("End UV"_ustr);
  params.set_output("Curve"_ustr,
                    geo_from_curves(surface_geodesic(*gs.get_surface(),
                                                     params.extract_input<int>("Face Index"_ustr),
                                                     float2(a.x, a.y),
                                                     float2(b.x, b.y),
                                                     params.extract_input<int>("Steps"_ustr))));
}

/* 52. GeometryNodeSurfaceUVCurves */
static const EnumPropertyItem uv_crv_mode_items[] = {
    {0, "EXTRACT", 0, N_("Extract 2D UV"), "Flatten surface borders and trim loops into XY 2D curves"},
    {1, "APPLY", 0, N_("Apply 2D to Surface"), "Map 2D XY curves into 3D space on the surface"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_uvcrv(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_input<decl::Menu>("Mode"_ustr).static_items(uv_crv_mode_items).default_value(MenuValue(0)).description("Extract 2D UV boundary curves or apply 2D curves onto the 3D surface");
  b.add_input<decl::Geometry>("2D Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("2D curves in XY space to map onto the surface UV domain")
      .usage_by_menu("Mode"_ustr, 1);
  b.add_output<decl::Geometry>("Curves"_ustr).description("Extracted 2D UV curves or mapped 3D surface curves");
}
static void exec_uvcrv(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const int mode = params.extract_input<MenuValue>("Mode"_ustr).value;
  const GeometrySet gc = params.extract_input<GeometrySet>("2D Curves"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  if (mode == 1) {
    if (!gc.has_curves()) {
      params.set_output("Curves"_ustr, GeometrySet());
      return;
    }
    params.set_output("Curves"_ustr,
                      geo_from_curves(surface_apply_uv_curves(*gs.get_surface(),
                                                              gc.get_curves()->geometry.wrap())));
  }
  else {
    params.set_output("Curves"_ustr, geo_from_curves(surface_create_uv_curves(*gs.get_surface())));
  }
}

static void register_surface_intersect_nodes()
{
  reg_node("GeometryNodeSurfaceSSI", "NURBS Surface Intersection",
           "Compute exact intersection curves between two NURBS surfaces", dec_ssi, exec_ssi);
  reg_node("GeometryNodeSurfaceProjectCurve", "NURBS Project Curve",
           "Project 3D curves along a vector onto a NURBS surface", dec_proj, exec_proj);
  reg_node("GeometryNodeSurfacePullCurve", "NURBS Pull Curve",
           "Pull 3D curves onto a NURBS surface via closest-point inversion", dec_pull, exec_pull);
  reg_node("GeometryNodeSurfaceContour", "NURBS Surface Contour",
           "Slice NURBS surfaces with parallel planes to extract section curves", dec_contour, exec_contour);
  reg_node("GeometryNodeSurfaceSilhouette", "NURBS Surface Silhouette",
           "Extract view-dependent silhouette or mold parting lines", dec_sil, exec_sil);
  reg_node("GeometryNodeSurfaceGeodesic", "NURBS Geodesic Curve",
           "Compute shortest geodesic path between two UV coordinates on a surface", dec_geo, exec_geo);
  reg_node("GeometryNodeSurfaceUVCurves", "NURBS Surface UV Curves",
           "Extract 2D UV boundary/trim curves or map 2D curves onto a 3D surface", dec_uvcrv, exec_uvcrv);
}
NOD_REGISTER_NODE(register_surface_intersect_nodes)

}  // namespace blender::nodes::node_geo_surface_intersect_cc
