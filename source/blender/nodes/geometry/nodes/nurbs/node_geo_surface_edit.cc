/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 9 Core Surface Parameterization & Control Editing Nodes (Bikini-NURBS -> Edit & Continuity).
 */

#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_edit_cc {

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

/* 30. GeometryNodeSurfaceRebuild */
static void dec_rebuild(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Rebuilt NURBS surface fitted to original shape").align_with_previous();
  b.add_input<decl::Int>("Count U"_ustr).default_value(8).min(2).max(128).description("Target control point count along U");
  b.add_input<decl::Int>("Count V"_ustr).default_value(8).min(2).max(128).description("Target control point count along V");
  b.add_input<decl::Int>("Order U"_ustr).default_value(4).min(2).max(8).description("Target NURBS order along U");
  b.add_input<decl::Int>("Order V"_ustr).default_value(4).min(2).max(8).description("Target NURBS order along V");
}
static void exec_rebuild(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_default_remaining_outputs();
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(rebuild_surface(*gs.get_surface(),
                                                 params.extract_input<int>("Count U"_ustr),
                                                 params.extract_input<int>("Count V"_ustr),
                                                 params.extract_input<int>("Order U"_ustr),
                                                 params.extract_input<int>("Order V"_ustr),
                                                 nullptr)));
}

/* 31. GeometryNodeSurfaceChangeDegree */
static void dec_deg(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Degree-elevated (exact) or degree-reduced NURBS surface").align_with_previous();
  b.add_input<decl::Int>("Degree U"_ustr).default_value(3).min(1).max(7).description("Target polynomial degree along U (elevating preserves exact shape)");
  b.add_input<decl::Int>("Degree V"_ustr).default_value(3).min(1).max(7).description("Target polynomial degree along V (elevating preserves exact shape)");
}
static void exec_deg(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(change_degree(*gs.get_surface(),
                                               params.extract_input<int>("Degree U"_ustr),
                                               params.extract_input<int>("Degree V"_ustr))));
}

/* 32. GeometryNodeSurfaceInsertKnot (Merged Insert / Remove Surface Knots!) */
static const EnumPropertyItem srf_knot_mode_items[] = {
    {0, "INSERT", 0, N_("Insert"), "Insert an exact knot line at Parameter without changing surface shape (Boehm)"},
    {1, "REMOVE", 0, N_("Remove"), "Remove redundant knot lines within Tolerance (Tiller)"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem uv_dir_items[] = {
    {0, "U", 0, N_("U"), "U parameter direction"},
    {1, "V", 0, N_("V"), "V parameter direction"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_edit_knot(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Surface with updated knot vector and control grid").align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr).static_items(srf_knot_mode_items).default_value(MenuValue(0)).description("Insert a knot line locally or remove redundant knot lines");
  b.add_input<decl::Menu>("Direction"_ustr).static_items(uv_dir_items).default_value(MenuValue(0)).description("Parametric direction (U or V)");
  b.add_input<decl::Float>("Parameter"_ustr).default_value(0.5f).min(0.001f).max(0.999f).description("Normalized parameter where the knot line is inserted").usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Int>("Multiplicity"_ustr).default_value(1).min(1).max(4).description("Number of times to insert the knot").usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(0.001f).min(1e-6f).description("Maximum allowed deviation when removing redundant knots").usage_by_menu("Mode"_ustr, 1);
}
static void exec_edit_knot(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const bool is_remove = (params.extract_input<MenuValue>("Mode"_ustr).value == 1);
  const bool is_v = (params.extract_input<MenuValue>("Direction"_ustr).value == 1);
  const double param_t = double(params.extract_input<float>("Parameter"_ustr));
  const int mult = params.extract_input<int>("Multiplicity"_ustr);
  const double tol = double(params.extract_input<float>("Tolerance"_ustr));
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  if (is_remove) {
    params.set_output("Surface"_ustr, geo_from_srf(remove_knot(*gs.get_surface(), is_v, tol)));
  }
  else {
    params.set_output("Surface"_ustr, geo_from_srf(insert_knot(*gs.get_surface(), is_v, param_t, mult)));
  }
}

/* 33. GeometryNodeSurfaceReparameterize */
static const EnumPropertyItem reparam_mode_items[] = {
    {0, "DOMAIN", 0, N_("Custom Domain"), "Remap U and V knot domains to [Min, Max]"},
    {1, "ARC_LENGTH", 0, N_("Arc Length"), "Normalize U and V domains by physical arc length"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_reparam(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Reparameterized NURBS surface").align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr).static_items(reparam_mode_items).default_value(MenuValue(0)).description("Domain remapping strategy");
  b.add_input<decl::Float>("U Min"_ustr).default_value(0.0f).description("New U domain start").usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("U Max"_ustr).default_value(1.0f).description("New U domain end").usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("V Min"_ustr).default_value(0.0f).description("New V domain start").usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("V Max"_ustr).default_value(1.0f).description("New V domain end").usage_by_menu("Mode"_ustr, 0);
}
static void exec_reparam(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const bool arc_len = (params.extract_input<MenuValue>("Mode"_ustr).value == 1);
  const double u0 = double(params.extract_input<float>("U Min"_ustr));
  const double u1 = double(params.extract_input<float>("U Max"_ustr));
  const double v0 = double(params.extract_input<float>("V Min"_ustr));
  const double v1 = double(params.extract_input<float>("V Max"_ustr));
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(reparameterize(*gs.get_surface(),
                                                arc_len ? 0.0 : u0,
                                                arc_len ? 1.0 : u1,
                                                arc_len ? 0.0 : v0,
                                                arc_len ? 1.0 : v1,
                                                arc_len)));
}

/* 34. GeometryNodeSurfaceFlipUV */
static void dec_flip(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Reoriented NURBS surface").align_with_previous();
  b.add_input<decl::Bool>("Flip U"_ustr).default_value(false).description("Reverse U parameter direction");
  b.add_input<decl::Bool>("Flip V"_ustr).default_value(false).description("Reverse V parameter direction");
  b.add_input<decl::Bool>("Swap UV"_ustr).default_value(false).description("Transpose U and V parameter axes");
  b.add_input<decl::Bool>("Flip Normal"_ustr).default_value(false).description("Invert analytical surface normal orientation");
}
static void exec_flip(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(flip_or_swap_uv(*gs.get_surface(),
                                                 params.extract_input<bool>("Flip U"_ustr),
                                                 params.extract_input<bool>("Flip V"_ustr),
                                                 params.extract_input<bool>("Swap UV"_ustr),
                                                 params.extract_input<bool>("Flip Normal"_ustr))));
}

/* 35. GeometryNodeSurfaceShiftSeam (Includes Periodic U/V toggle!) */
static void dec_seam(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Closed or periodic NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Surface with shifted seam and optional periodic knots").align_with_previous();
  b.add_input<decl::Float>("U Shift"_ustr).default_value(0.25f).description("Normalized seam shift along U");
  b.add_input<decl::Float>("V Shift"_ustr).default_value(0.0f).description("Normalized seam shift along V");
  b.add_input<decl::Bool>("Periodic U"_ustr).default_value(false).description("Convert U direction to smooth periodic knots");
  b.add_input<decl::Bool>("Periodic V"_ustr).default_value(false).description("Convert V direction to smooth periodic knots");
}
static void exec_seam(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  SurfaceGeometry res = *gs.get_surface();
  const bool pu = params.extract_input<bool>("Periodic U"_ustr);
  const bool pv = params.extract_input<bool>("Periodic V"_ustr);
  if (pu || pv) {
    res = make_periodic_or_clamped(res, pu, pv);
  }
  res = shift_seam(res,
                   double(params.extract_input<float>("U Shift"_ustr)),
                   double(params.extract_input<float>("V Shift"_ustr)));
  params.set_output("Surface"_ustr, geo_from_srf(std::move(res)));
}

/* 36. GeometryNodeSurfaceFair */
static void dec_fair(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Curvature-faired NURBS surface").align_with_previous();
  b.add_input<decl::Int>("Iterations"_ustr).default_value(5).min(0).max(100).description("Number of fairing iterations");
  b.add_input<decl::Float>("Strength"_ustr).default_value(0.5f).min(0.0f).max(1.0f).description("Smoothing strength per iteration");
  b.add_input<decl::Int>("Lock Boundary"_ustr).default_value(1).min(0).max(3).description("Boundary rows locked (0: None, 1: G0 Pos, 2: G1 Tangent, 3: G2 Curvature)");
}
static void exec_fair(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(fair_surface(*gs.get_surface(),
                                              params.extract_input<int>("Iterations"_ustr),
                                              params.extract_input<float>("Strength"_ustr),
                                              params.extract_input<int>("Lock Boundary"_ustr))));
}

/* 37. GeometryNodeSurfaceExtend */
static const EnumPropertyItem ext_items[] = {
    {int(ExtendMode::Linear), "LINEAR", 0, N_("Linear"), "Extend straight along boundary tangents"},
    {int(ExtendMode::Smooth), "SMOOTH", 0, N_("Smooth"), "Extend smoothly preserving boundary curvature"},
    {int(ExtendMode::Arc), "ARC", 0, N_("Arc"), "Extend along boundary osculating arcs"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem side_items[] = {
    {0, "U_MIN", 0, N_("U Min"), "U = 0 boundary edge"},
    {1, "U_MAX", 0, N_("U Max"), "U = 1 boundary edge"},
    {2, "V_MIN", 0, N_("V Min"), "V = 0 boundary edge"},
    {3, "V_MAX", 0, N_("V Max"), "V = 1 boundary edge"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_extend(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Extended NURBS surface").align_with_previous();
  b.add_input<decl::Menu>("Side"_ustr).static_items(side_items).default_value(MenuValue(1)).description("Boundary edge to extend");
  b.add_input<decl::Float>("Distance"_ustr).default_value(0.5f).description("Extension distance");
  b.add_input<decl::Menu>("Mode"_ustr).static_items(ext_items).default_value(ExtendMode::Smooth).description("Extension mode (Linear, Smooth, or Arc)");
}
static void exec_extend(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  const int side = params.extract_input<MenuValue>("Side"_ustr).value;
  const auto mode = ExtendMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  params.set_output("Surface"_ustr,
                    geo_from_srf(extend_surface(*gs.get_surface(),
                                                side,
                                                double(params.extract_input<float>("Distance"_ustr)),
                                                mode)));
}

/* 38. GeometryNodeSurfaceSubsurface */
static void dec_sub(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact Boehm-split untrimmed NURBS subsurface").align_with_previous();
  b.add_input<decl::Float>("U Min"_ustr).default_value(0.2f).min(0.0f).max(1.0f).description("Start U parameter");
  b.add_input<decl::Float>("U Max"_ustr).default_value(0.8f).min(0.0f).max(1.0f).description("End U parameter");
  b.add_input<decl::Float>("V Min"_ustr).default_value(0.2f).min(0.0f).max(1.0f).description("Start V parameter");
  b.add_input<decl::Float>("V Max"_ustr).default_value(0.8f).min(0.0f).max(1.0f).description("End V parameter");
}
static void exec_sub(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(extract_subsurface(*gs.get_surface(),
                                                    double(params.extract_input<float>("U Min"_ustr)),
                                                    double(params.extract_input<float>("U Max"_ustr)),
                                                    double(params.extract_input<float>("V Min"_ustr)),
                                                    double(params.extract_input<float>("V Max"_ustr)))));
}

static void register_surface_edit_nodes()
{
  reg_node("GeometryNodeSurfaceRebuild", "NURBS Rebuild Surface",
           "Rebuild a NURBS surface with uniform U/V control counts and orders", dec_rebuild, exec_rebuild);
  reg_node("GeometryNodeSurfaceChangeDegree", "NURBS Surface Degree",
           "Elevate (exact shape-preserving) or reduce NURBS surface U/V degrees", dec_deg, exec_deg);
  reg_node("GeometryNodeSurfaceInsertKnot", "NURBS Edit Surface Knots",
           "Insert (Boehm exact) or remove (Tiller) NURBS surface knot lines", dec_edit_knot, exec_edit_knot);
  reg_node("GeometryNodeSurfaceReparameterize", "NURBS Reparameterize Surface",
           "Remap surface U/V parameter domains or normalize by arc length", dec_reparam, exec_reparam);
  reg_node("GeometryNodeSurfaceFlipUV", "NURBS Flip Surface UV",
           "Flip U, flip V, transpose UV axes, or flip surface normal", dec_flip, exec_flip);
  reg_node("GeometryNodeSurfaceShiftSeam", "NURBS Surface Seam",
           "Shift the seam parameter on closed NURBS surfaces or toggle periodic knots", dec_seam, exec_seam);
  reg_node("GeometryNodeSurfaceFair", "NURBS Fair Surface",
           "Smooth interior control points while locking boundary continuity", dec_fair, exec_fair);
  reg_node("GeometryNodeSurfaceExtend", "NURBS Extend Surface",
           "Extend a surface edge linearly, smoothly, or by arc", dec_extend, exec_extend);
  reg_node("GeometryNodeSurfaceSubsurface", "NURBS Subsurface",
           "Extract an exact untrimmed subsurface over [U Min, U Max] x [V Min, V Max]", dec_sub, exec_sub);
}
NOD_REGISTER_NODE(register_surface_edit_nodes)

}  // namespace blender::nodes::node_geo_surface_edit_cc
