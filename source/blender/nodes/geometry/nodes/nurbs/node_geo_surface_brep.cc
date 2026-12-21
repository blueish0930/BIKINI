/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 9 Core B-Rep Polysurface, Booleans, Fillets & Solid Nodes (Bikini-NURBS -> B-Rep & Solid).
 */

#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_brep_cc {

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

/* 58. GeometryNodeBRepJoin */
static void dec_join(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("NURBS surfaces to sew into a topological B-Rep");
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.001f).min(1e-6f).description("Edge sewing distance tolerance");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Joined B-Rep polysurface or closed solid");
  b.add_output<decl::Bool>("Is Closed Solid"_ustr).description("True if all edges are manifold and form a watertight solid");
}
static void exec_join(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_default_remaining_outputs();
    return;
  }
  SurfaceGeometry res = brep_join(*gs.get_surface(), params.extract_input<float>("Tolerance"_ustr));
  bool closed = false;
  for (const bke::BRepShell &sh : res.shells_) {
    if (sh.is_closed_solid) {
      closed = true;
    }
  }
  params.set_output("B-Rep"_ustr, geo_from_srf(std::move(res)));
  params.set_output("Is Closed Solid"_ustr, closed);
}

/* 59. GeometryNodeBRepCap */
static void dec_cap(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("Open B-Rep polysurface with planar openings");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Capped B-Rep solid").align_with_previous();
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.001f).min(1e-6f).description("Planarity tolerance for detecting open boundary loops");
}
static void exec_cap(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  if (!gs.has_surface()) {
    params.set_output("B-Rep"_ustr, gs);
    return;
  }
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_cap_planar_holes(
                        *gs.get_surface(), params.extract_input<float>("Tolerance"_ustr))));
}

/* 60. GeometryNodeBRepUnifyNormals */
static void dec_unify(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("B-Rep polysurface or solid");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("B-Rep with consistently oriented face normals").align_with_previous();
  b.add_input<decl::Bool>("Flip"_ustr).default_value(false).description("Invert all unified normals inward");
}
static void exec_unify(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  if (!gs.has_surface()) {
    params.set_output("B-Rep"_ustr, gs);
    return;
  }
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_unify_normals(*gs.get_surface(),
                                                    params.extract_input<bool>("Flip"_ustr))));
}

/* 61. GeometryNodeBRepBoolean */
static const EnumPropertyItem bool_items[] = {
    {int(BooleanOp::Union), "UNION", 0, N_("Union"), "Combine B-Rep A and B-Rep B into one solid"},
    {int(BooleanOp::Difference), "DIFFERENCE", 0, N_("Difference"), "Subtract B-Rep B from B-Rep A"},
    {int(BooleanOp::Intersection), "INTERSECTION", 0, N_("Intersection"), "Keep only the overlapping volume"},
    {int(BooleanOp::Split), "SPLIT", 0, N_("Split"), "Split B-Rep A along B-Rep B without discarding parts"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_bool(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Operation"_ustr).static_items(bool_items).default_value(BooleanOp::Difference).description("Boolean operation type");
  b.add_input<decl::Geometry>("B-Rep A"_ustr).supported_type(GeometryComponent::Type::Surface).description("Primary B-Rep solid or surface");
  b.add_input<decl::Geometry>("B-Rep B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Secondary cutter B-Rep solid or surface");
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.001f).min(1e-5f).description("Intersection and sewing tolerance");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Exact trimmed B-Rep boolean result");
}
static void exec_bool(GeoNodeExecParams params)
{
  const auto op = BooleanOp(params.extract_input<MenuValue>("Operation"_ustr).value);
  const GeometrySet ga = params.extract_input<GeometrySet>("B-Rep A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("B-Rep B"_ustr);
  const SurfaceGeometry empty;
  const SurfaceGeometry &sa = ga.has_surface() ? *ga.get_surface() : empty;
  const SurfaceGeometry &sb = gb.has_surface() ? *gb.get_surface() : empty;
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_boolean(sa, sb, op, params.extract_input<float>("Tolerance"_ustr))));
}

/* 62. GeometryNodeSurfaceFillet */
static const EnumPropertyItem fillet_items[] = {
    {int(FilletSectionType::CircularG1), "CIRCULAR", 0, N_("Circular (G1)"), "Exact rational circular arc cross-section"},
    {int(FilletSectionType::BlendG2), "G2_BLEND", 0, N_("Blend (G2)"), "Curvature-continuous G2 fillet cross-section"},
    {int(FilletSectionType::Chordal), "CHORDAL", 0, N_("Chordal"), "Constant chord-width fillet section"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_fillet(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First surface");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second surface");
  b.add_input<decl::Float>("Radius"_ustr).default_value(0.2f).min(1e-4f).description("Rolling-ball fillet radius");
  b.add_input<decl::Menu>("Section"_ustr).static_items(fillet_items).default_value(FilletSectionType::CircularG1).description("Fillet cross-section profile");
  b.add_input<decl::Bool>("Trim Originals"_ustr).default_value(true).description("Trim Surface A and B along the fillet rails");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Fillet transition surface (joined with trimmed originals if enabled)");
}
static void exec_fillet(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  const auto sec = FilletSectionType(params.extract_input<MenuValue>("Section"_ustr).value);
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_fillet(*ga.get_surface(),
                                                *gb.get_surface(),
                                                params.extract_input<float>("Radius"_ustr),
                                                sec,
                                                params.extract_input<bool>("Trim Originals"_ustr))));
}

/* 63. GeometryNodeSurfaceChamfer */
static void dec_chamfer(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First surface");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second surface");
  b.add_input<decl::Float>("Distance A"_ustr).default_value(0.2f).min(1e-4f).description("Chamfer setback distance on Surface A");
  b.add_input<decl::Float>("Distance B"_ustr).default_value(0.2f).min(1e-4f).description("Chamfer setback distance on Surface B");
  b.add_input<decl::Bool>("Trim Originals"_ustr).default_value(true).description("Trim original surfaces along the chamfer rails");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Ruled chamfer transition surface");
}
static void exec_chamfer(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_chamfer(*ga.get_surface(),
                                                 *gb.get_surface(),
                                                 params.extract_input<float>("Distance A"_ustr),
                                                 params.extract_input<float>("Distance B"_ustr),
                                                 params.extract_input<bool>("Trim Originals"_ustr))));
}

/* 64. GeometryNodeBRepEdgeFillet */
static void dec_efillet(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input B-Rep solid or polysurface");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Filleted B-Rep solid").align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr).default_value(true).hide_value().evaluated_geometry_field().description("Edge selection field choosing which B-Rep edges to fillet");
  b.add_input<decl::Float>("Radius"_ustr).default_value(0.15f).min(1e-4f).description("Fillet radius along selected edges");
  b.add_input<decl::Int>("Continuity"_ustr).default_value(1).min(1).max(2).description("Fillet continuity (1: G1 Circular, 2: G2 Curvature)");
}
static void exec_efillet(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  if (!gs.has_surface()) {
    params.set_output("B-Rep"_ustr, gs);
    return;
  }
  const SurfaceGeometry joined = brep_join(*gs.get_surface(), 1e-3f);
  const Field<bool> sel = params.extract_input<Field<bool>>("Selection"_ustr);
  bke::GeometryFieldContext ctx{joined, AttrDomain::Edge};
  fn::FieldEvaluator ev{ctx, joined.edges_num()};
  ev.set_selection(sel);
  ev.evaluate();
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_edge_fillet(joined,
                                                  ev.get_evaluated_selection_as_mask(),
                                                  params.extract_input<float>("Radius"_ustr),
                                                  params.extract_input<int>("Continuity"_ustr))));
}

/* 65. GeometryNodeBRepEdgeChamfer */
static void dec_echamfer(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input B-Rep solid or polysurface");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Chamfered B-Rep solid").align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr).default_value(true).hide_value().evaluated_geometry_field().description("Edge selection field choosing which B-Rep edges to chamfer");
  b.add_input<decl::Float>("Distance"_ustr).default_value(0.15f).min(1e-4f).description("Chamfer setback distance");
}
static void exec_echamfer(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  if (!gs.has_surface()) {
    params.set_output("B-Rep"_ustr, gs);
    return;
  }
  const SurfaceGeometry joined = brep_join(*gs.get_surface(), 1e-3f);
  const Field<bool> sel = params.extract_input<Field<bool>>("Selection"_ustr);
  bke::GeometryFieldContext ctx{joined, AttrDomain::Edge};
  fn::FieldEvaluator ev{ctx, joined.edges_num()};
  ev.set_selection(sel);
  ev.evaluate();
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_edge_chamfer(joined,
                                                   ev.get_evaluated_selection_as_mask(),
                                                   params.extract_input<float>("Distance"_ustr))));
}

/* 66. GeometryNodeBRepShell */
static void dec_shell(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input B-Rep solid or surface");
  b.add_output<decl::Geometry>("B-Rep"_ustr).description("Hollowed or thickened B-Rep solid").align_with_previous();
  b.add_input<decl::Bool>("Open Faces"_ustr).default_value(false).hide_value().evaluated_geometry_field().description("Face selection field for faces removed to create a hollow opening");
  b.add_input<decl::Float>("Thickness"_ustr).default_value(0.1f).description("Wall thickness (negative shells inward)");
}
static void exec_shell(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  if (!gs.has_surface()) {
    params.set_output("B-Rep"_ustr, gs);
    return;
  }
  const SurfaceGeometry &srf = *gs.get_surface();
  const Field<bool> open_f = params.extract_input<Field<bool>>("Open Faces"_ustr);
  bke::GeometryFieldContext ctx{srf, AttrDomain::Face};
  fn::FieldEvaluator ev{ctx, srf.surfaces_num()};
  ev.set_selection(open_f);
  ev.evaluate();
  params.set_output("B-Rep"_ustr,
                    geo_from_srf(brep_shell_thicken(srf,
                                                    ev.get_evaluated_selection_as_mask(),
                                                    params.extract_input<float>("Thickness"_ustr))));
}

static void register_surface_brep_nodes()
{
  reg_node("GeometryNodeBRepJoin", "NURBS Join B-Rep",
           "Sew adjacent NURBS surfaces into a manifold B-Rep polysurface or closed solid", dec_join, exec_join);
  reg_node("GeometryNodeBRepCap", "NURBS Cap B-Rep Holes",
           "Detect planar naked edge loops and cap them into a closed solid", dec_cap, exec_cap);
  reg_node("GeometryNodeBRepUnifyNormals", "NURBS Unify B-Rep Normals",
           "Orient B-Rep face normals consistently outward (or flip)", dec_unify, exec_unify);
  reg_node("GeometryNodeBRepBoolean", "NURBS B-Rep Boolean",
           "Exact B-Rep solid and surface boolean operations (Union, Difference, Intersection, Split)", dec_bool, exec_bool);
  reg_node("GeometryNodeSurfaceFillet", "NURBS Fillet Surface",
           "Create a constant-radius rolling-ball fillet surface (G1 Circular, G2 Blend, Chordal)", dec_fillet, exec_fillet);
  reg_node("GeometryNodeSurfaceChamfer", "NURBS Chamfer Surface",
           "Create an equal or unequal chamfer transition surface between two surfaces", dec_chamfer, exec_chamfer);
  reg_node("GeometryNodeBRepEdgeFillet", "NURBS Fillet B-Rep Edges",
           "Fillet selected B-Rep solid edges with G1/G2 continuity", dec_efillet, exec_efillet);
  reg_node("GeometryNodeBRepEdgeChamfer", "NURBS Chamfer B-Rep Edges",
           "Chamfer selected B-Rep solid edges", dec_echamfer, exec_echamfer);
  reg_node("GeometryNodeBRepShell", "NURBS Shell B-Rep",
           "Hollow or thicken a B-Rep solid with optional open faces", dec_shell, exec_shell);
}
NOD_REGISTER_NODE(register_surface_brep_nodes)

}  // namespace blender::nodes::node_geo_surface_brep_cc
