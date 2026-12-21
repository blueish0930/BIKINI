/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 5 Core Class-A Continuity, Bridging & Offset Nodes (Bikini-NURBS -> Edit & Continuity).
 */

#include "BKE_curves.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_continuity_cc {

using namespace blender::geometry::nurbs;
using bke::SurfaceGeometry;

static GeometrySet geo_from_srf(SurfaceGeometry &&srf)
{
  if (srf.is_empty()) {
    return GeometrySet();
  }
  return GeometrySet::from_surface(std::make_unique<SurfaceGeometry>(std::move(srf)));
}

static const EnumPropertyItem side_items[] = {
    {0, "U_MIN", 0, N_("U Min"), "U = 0 edge"},
    {1, "U_MAX", 0, N_("U Max"), "U = 1 edge"},
    {2, "V_MIN", 0, N_("V Min"), "V = 0 edge"},
    {3, "V_MAX", 0, N_("V Max"), "V = 1 edge"},
    {0, nullptr, 0, nullptr, nullptr},
};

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

/* 39. GeometryNodeSurfaceMatch */
static void dec_match(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Surface whose boundary edge will be modified");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Matched NURBS surface").align_with_previous();
  b.add_input<decl::Menu>("Side"_ustr).static_items(side_items).default_value(MenuValue(1)).description("Boundary edge of Surface to match");
  b.add_input<decl::Geometry>("Target"_ustr).supported_type(GeometryComponent::Type::Surface).description("Reference surface to match continuity against");
  b.add_input<decl::Menu>("Target Side"_ustr).static_items(side_items).default_value(MenuValue(0)).description("Boundary edge of Target surface");
  b.add_input<decl::Int>("Continuity"_ustr).default_value(2).min(0).max(3).description("Continuity level (0: G0, 1: G1 Tangent, 2: G2 Curvature, 3: G3)");
  b.add_input<decl::Bool>("Average"_ustr).default_value(false).description("Average the seam midway between both surfaces");
  b.add_input<decl::Bool>("Preserve Other End"_ustr).default_value(true).description("Keep opposite boundary edge fixed");
}
static void exec_match(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const GeometrySet gt = params.extract_input<GeometrySet>("Target"_ustr);
  if (!gs.has_surface() || !gt.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_match(*gs.get_surface(),
                                               params.extract_input<MenuValue>("Side"_ustr).value,
                                               *gt.get_surface(),
                                               params.extract_input<MenuValue>("Target Side"_ustr).value,
                                               params.extract_input<int>("Continuity"_ustr),
                                               params.extract_input<bool>("Average"_ustr),
                                               params.extract_input<bool>("Preserve Other End"_ustr))));
}

/* 40. GeometryNodeSurfaceBlend */
static void dec_blend(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First surface to bridge from");
  b.add_input<decl::Menu>("Side A"_ustr).static_items(side_items).default_value(MenuValue(1)).description("Edge of Surface A");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second surface to bridge to");
  b.add_input<decl::Menu>("Side B"_ustr).static_items(side_items).default_value(MenuValue(0)).description("Edge of Surface B");
  b.add_input<decl::Int>("Continuity A"_ustr).default_value(2).min(0).max(3).description("Continuity level at Surface A (0: G0 .. 3: G3)");
  b.add_input<decl::Int>("Continuity B"_ustr).default_value(2).min(0).max(3).description("Continuity level at Surface B (0: G0 .. 3: G3)");
  b.add_input<decl::Float>("Bulge A"_ustr).default_value(1.0f).min(0.05f).description("Bridge tension factor at Surface A");
  b.add_input<decl::Float>("Bulge B"_ustr).default_value(1.0f).min(0.05f).description("Bridge tension factor at Surface B");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Smooth G0-G3 bridge NURBS surface");
}
static void exec_blend(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_blend(*ga.get_surface(),
                                               params.extract_input<MenuValue>("Side A"_ustr).value,
                                               *gb.get_surface(),
                                               params.extract_input<MenuValue>("Side B"_ustr).value,
                                               params.extract_input<int>("Continuity A"_ustr),
                                               params.extract_input<int>("Continuity B"_ustr),
                                               params.extract_input<float>("Bulge A"_ustr),
                                               params.extract_input<float>("Bulge B"_ustr))));
}

/* 41. GeometryNodeSurfaceMerge */
static void dec_merge(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First adjacent surface");
  b.add_input<decl::Menu>("Side A"_ustr).static_items(side_items).default_value(MenuValue(1)).description("Joining edge of Surface A");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second adjacent surface");
  b.add_input<decl::Menu>("Side B"_ustr).static_items(side_items).default_value(MenuValue(0)).description("Joining edge of Surface B");
  b.add_input<decl::Float>("Smoothness"_ustr).default_value(0.5f).min(0.0f).max(1.0f).description("Seam fairing smoothness factor");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Single merged continuous NURBS surface");
}
static void exec_merge(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_output("Surface"_ustr, ga.has_surface() ? ga : gb);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_merge(*ga.get_surface(),
                                               params.extract_input<MenuValue>("Side A"_ustr).value,
                                               *gb.get_surface(),
                                               params.extract_input<MenuValue>("Side B"_ustr).value,
                                               params.extract_input<float>("Smoothness"_ustr))));
}

/* 42. GeometryNodeSurfaceConnect */
static void dec_connect(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First surface");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second surface");
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.001f).min(1e-5f).description("Intersection and sewing tolerance");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Extended, mutually trimmed, and joined corner B-Rep");
}
static void exec_connect(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_output("Surface"_ustr, ga.has_surface() ? ga : gb);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_connect(*ga.get_surface(),
                                                 *gb.get_surface(),
                                                 params.extract_input<float>("Tolerance"_ustr))));
}

/* 43. GeometryNodeSurfaceOffset */
static void dec_offset(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Offset NURBS surface or thickened solid").align_with_previous();
  b.add_input<decl::Float>("Distance"_ustr).default_value(0.2f).description("Signed offset distance along analytical surface normal");
  b.add_input<decl::Bool>("Solid"_ustr).default_value(false).description("Close side walls between original and offset to create a solid");
  b.add_input<decl::Bool>("Loose"_ustr).default_value(false).description("Offset control points directly without refitting");
}
static void exec_offset(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_offset(*gs.get_surface(),
                                                params.extract_input<float>("Distance"_ustr),
                                                params.extract_input<bool>("Solid"_ustr),
                                                params.extract_input<bool>("Loose"_ustr))));
}

static void register_surface_continuity_nodes()
{
  reg_node("GeometryNodeSurfaceMatch", "NURBS Match Surface",
           "Match a surface edge to a target surface edge with G0-G3 Class-A continuity", dec_match, exec_match);
  reg_node("GeometryNodeSurfaceBlend", "NURBS Bridge Surfaces",
           "Create a G0-G3 smooth bridge surface between two surface edges", dec_blend, exec_blend);
  reg_node("GeometryNodeSurfaceMerge", "NURBS Merge Surfaces",
           "Merge two adjacent surfaces into a single continuous NURBS surface", dec_merge, exec_merge);
  reg_node("GeometryNodeSurfaceConnect", "NURBS Connect Surfaces",
           "Extend, intersect, and trim two surfaces to form a clean corner", dec_connect, exec_connect);
  reg_node("GeometryNodeSurfaceOffset", "NURBS Offset Surface",
           "Offset a NURBS surface along its normal with optional solid thickening", dec_offset, exec_offset);
}
NOD_REGISTER_NODE(register_surface_continuity_nodes)

}  // namespace blender::nodes::node_geo_surface_continuity_cc
