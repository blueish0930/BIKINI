/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 5 Core Trimming, Splitting & UV Loop Nodes (Bikini-NURBS -> Trim, Intersect & Extract).
 */

#include "BKE_curves.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_trim_cc {

using namespace blender::geometry::nurbs;
using bke::SurfaceGeometry;

static GeometrySet geo_from_srf(SurfaceGeometry &&srf)
{
  if (srf.is_empty()) {
    return GeometrySet();
  }
  return GeometrySet::from_surface(std::make_unique<SurfaceGeometry>(std::move(srf)));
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

static const EnumPropertyItem cutter_mode_items[] = {
    {0, "CURVE", 0, N_("Curve"), "Use projected 2D/3D curves to trim or split the surface"},
    {1, "SURFACE", 0, N_("Surface"), "Intersect with a cutter NURBS surface to trim or split"},
    {0, nullptr, 0, nullptr, nullptr},
};

/* 53. GeometryNodeSurfaceTrimCurve (Merged Trim Surface: Curve or Surface cutter!) */
static void dec_trim(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface to trim");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Non-destructively trimmed NURBS surface").align_with_previous();
  b.add_input<decl::Menu>("Cutter Type"_ustr).static_items(cutter_mode_items).default_value(MenuValue(0)).description("Trim using projected curves or an intersecting cutter surface");
  b.add_input<decl::Geometry>("Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Closed or open trimming curves")
      .usage_by_menu("Cutter Type"_ustr, 0);
  b.add_input<decl::Vector>("Projection Direction"_ustr)
      .default_value(float3(0, 0, -1))
      .description("Direction along which trimming curves are projected onto the surface")
      .usage_by_menu("Cutter Type"_ustr, 0);
  b.add_input<decl::Bool>("Keep Inside"_ustr)
      .default_value(false)
      .description("Keep the region inside the closed curve (false = cut a hole)")
      .usage_by_menu("Cutter Type"_ustr, 0);
  b.add_input<decl::Geometry>("Cutter Surface"_ustr)
      .supported_type(GeometryComponent::Type::Surface)
      .description("Intersecting NURBS surface used as the trimming cutter")
      .usage_by_menu("Cutter Type"_ustr, 1);
  b.add_input<decl::Bool>("Keep Positive Side"_ustr)
      .default_value(true)
      .description("Keep the region on the positive normal side of Cutter Surface")
      .usage_by_menu("Cutter Type"_ustr, 1);
}
static void exec_trim(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const int mode = params.extract_input<MenuValue>("Cutter Type"_ustr).value;
  const GeometrySet gc = params.extract_input<GeometrySet>("Curves"_ustr);
  const float3 proj_dir = params.extract_input<float3>("Projection Direction"_ustr);
  const bool keep_in = params.extract_input<bool>("Keep Inside"_ustr);
  const GeometrySet gcut = params.extract_input<GeometrySet>("Cutter Surface"_ustr);
  const bool keep_pos = params.extract_input<bool>("Keep Positive Side"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  if (mode == 0 && gc.has_curves()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_trim_by_curve(
                          *gs.get_surface(), gc.get_curves()->geometry.wrap(), proj_dir, keep_in)));
  }
  else if (mode == 1 && gcut.has_surface()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_trim_by_surface(*gs.get_surface(), *gcut.get_surface(), keep_pos)));
  }
  else {
    params.set_output("Surface"_ustr, gs);
  }
}

/* 54. GeometryNodeSurfaceSplitCurve (Merged Split Surface: Curve or Surface cutter!) */
static void dec_split(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface to split");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Multi-face NURBS result containing both split regions").align_with_previous();
  b.add_input<decl::Menu>("Cutter Type"_ustr).static_items(cutter_mode_items).default_value(MenuValue(0)).description("Split using projected curves or an intersecting cutter surface");
  b.add_input<decl::Geometry>("Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Splitting curves")
      .usage_by_menu("Cutter Type"_ustr, 0);
  b.add_input<decl::Vector>("Projection Direction"_ustr)
      .default_value(float3(0, 0, -1))
      .description("Direction along which splitting curves are projected")
      .usage_by_menu("Cutter Type"_ustr, 0);
  b.add_input<decl::Geometry>("Cutter Surface"_ustr)
      .supported_type(GeometryComponent::Type::Surface)
      .description("Intersecting cutter surface")
      .usage_by_menu("Cutter Type"_ustr, 1);
}
static void exec_split(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const int mode = params.extract_input<MenuValue>("Cutter Type"_ustr).value;
  const GeometrySet gc = params.extract_input<GeometrySet>("Curves"_ustr);
  const float3 proj_dir = params.extract_input<float3>("Projection Direction"_ustr);
  const GeometrySet gcut = params.extract_input<GeometrySet>("Cutter Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  if (mode == 0 && gc.has_curves()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_split_by_curve(
                          *gs.get_surface(), gc.get_curves()->geometry.wrap(), proj_dir)));
  }
  else if (mode == 1 && gcut.has_surface()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_split_by_surface(*gs.get_surface(), *gcut.get_surface())));
  }
  else {
    params.set_output("Surface"_ustr, gs);
  }
}

/* 55. GeometryNodeSurfaceSplitIso */
static const EnumPropertyItem split_dir_items[] = {
    {0, "U", 0, N_("U"), "Split along a U isocurve"},
    {1, "V", 0, N_("V"), "Split along a V isocurve"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_split_iso(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Two exact untrimmed subsurfaces").align_with_previous();
  b.add_input<decl::Menu>("Direction"_ustr).static_items(split_dir_items).default_value(MenuValue(0)).description("Parametric split direction (U or V)");
  b.add_input<decl::Float>("Parameter"_ustr).default_value(0.5f).min(0.01f).max(0.99f).description("Normalized parameter where the surface is split");
}
static void exec_split_iso(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const bool is_v = (params.extract_input<MenuValue>("Direction"_ustr).value == 1);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_split_by_isocurve(
                        *gs.get_surface(),
                        is_v,
                        double(params.extract_input<float>("Parameter"_ustr)))));
}

/* 56. GeometryNodeSurfaceUntrim */
static void dec_untrim(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Trimmed NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Restored underlying NURBS surface").align_with_previous();
  b.add_input<decl::Bool>("Keep Outer Loop"_ustr).default_value(false).description("Remove only inner holes while keeping the outer trim boundary");
}
static void exec_untrim(GeoNodeExecParams params)
{
  GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  SurfaceGeometry *srf = gs.get_surface_for_write();
  if (srf) {
    const bool keep_outer = params.extract_input<bool>("Keep Outer Loop"_ustr);
    for (const int f : srf->surfaces_range()) {
      srf->untrim_face(f, keep_outer);
    }
  }
  params.set_output("Surface"_ustr, gs);
}

/* 57. GeometryNodeSurfaceShrinkTrimmed */
static void dec_shrink(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Trimmed NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Trimmed surface with control grid tightened to the active UV trim bounds").align_with_previous();
}
static void exec_shrink(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr, geo_from_srf(shrink_trimmed_surface(*gs.get_surface())));
}

static void register_surface_trim_nodes()
{
  reg_node("GeometryNodeSurfaceTrimCurve", "NURBS Trim Surface",
           "Non-destructively trim a NURBS surface using curves or an intersecting cutter surface", dec_trim, exec_trim);
  reg_node("GeometryNodeSurfaceSplitCurve", "NURBS Split Surface",
           "Split a NURBS surface into separate trimmed faces using curves or a cutter surface", dec_split, exec_split);
  reg_node("GeometryNodeSurfaceSplitIso", "NURBS Split Surface by Isocurve",
           "Split a NURBS surface cleanly along a U or V isoparametric line", dec_split_iso, exec_split_iso);
  reg_node("GeometryNodeSurfaceUntrim", "NURBS Untrim Surface",
           "Remove trimming loops (all or inner holes only) to restore the underlying surface", dec_untrim, exec_untrim);
  reg_node("GeometryNodeSurfaceShrinkTrimmed", "NURBS Shrink Trimmed Surface",
           "Tighten underlying NURBS control grid to the UV bounding box of trim loops", dec_shrink, exec_shrink);
}
NOD_REGISTER_NODE(register_surface_trim_nodes)

}  // namespace blender::nodes::node_geo_surface_trim_cc
