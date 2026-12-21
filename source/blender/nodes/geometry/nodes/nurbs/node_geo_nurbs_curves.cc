/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 11 Core CAD-grade NURBS Curve Geometry Nodes (Bikini-NURBS -> Curves).
 */

#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_nurbs_curves_cc {

using namespace blender::geometry::nurbs;
using bke::CurvesGeometry;

static Curves *curves_id_from_geo(CurvesGeometry &&geo)
{
  if (geo.curves_num() == 0) {
    return nullptr;
  }
  return bke::curves_new_nomain(std::move(geo));
}

static GeometrySet geo_from_curves(CurvesGeometry &&geo)
{
  Curves *cid = curves_id_from_geo(std::move(geo));
  return cid ? GeometrySet::from_curves(cid) : GeometrySet();
}

static Span<float3> extract_points_span(const GeometrySet &geo)
{
  if (const PointCloud *pc = geo.get_pointcloud()) {
    return pc->positions();
  }
  if (const Mesh *m = geo.get_mesh()) {
    return m->vert_positions();
  }
  if (const Curves *c = geo.get_curves()) {
    return c->geometry.wrap().positions();
  }
  return {};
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

/* 1. GeometryNodeCurveInterpolate */
static const EnumPropertyItem param_mode_items[] = {
    {int(CurveParamMode::Uniform), "UNIFORM", 0, N_("Uniform"), "Equal parameter spacing between points"},
    {int(CurveParamMode::Chord), "CHORD", 0, N_("Chord"), "Parameter spacing proportional to chord length"},
    {int(CurveParamMode::Centripetal), "CENTRIPETAL", 0, N_("Centripetal"), "Square-root chord spacing that prevents loops and overshoots"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_interp(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Points"_ustr)
      .description("Input points (Mesh vertices, Point Cloud, or Curve points) to pass through exactly");
  b.add_input<decl::Int>("Order"_ustr)
      .default_value(4)
      .min(2)
      .max(8)
      .description("NURBS curve order (Degree + 1; 4 = standard cubic curve)");
  b.add_input<decl::Menu>("Parameterization"_ustr)
      .static_items(param_mode_items)
      .default_value(CurveParamMode::Centripetal)
      .description("Knot parameterization method controlling curve tension across uneven spans");
  b.add_input<decl::Bool>("Cyclic"_ustr)
      .default_value(false)
      .description("Close the interpolated curve smoothly into a periodic loop");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Exact NURBS curve passing through every input point");
}
static void exec_interp(GeoNodeExecParams params)
{
  const GeometrySet geo = params.extract_input<GeometrySet>("Points"_ustr);
  const int order = params.extract_input<int>("Order"_ustr);
  const auto mode = CurveParamMode(params.extract_input<MenuValue>("Parameterization"_ustr).value);
  const bool cyclic = params.extract_input<bool>("Cyclic"_ustr);
  params.set_output(
      "Curve"_ustr,
      geo_from_curves(curve_interpolate_points(extract_points_span(geo), order, mode, cyclic)));
}

/* 2. GeometryNodeCurveConic */
static const EnumPropertyItem conic_items[] = {
    {int(ConicType::Circle), "CIRCLE", 0, N_("Circle"), "Exact rational NURBS circle or circular arc"},
    {int(ConicType::Arc3Points), "ARC", 0, N_("Conic Arc (3 Pts)"), "Rational conic arc defined by Start, Apex, End, and Rho"},
    {int(ConicType::Ellipse), "ELLIPSE", 0, N_("Ellipse"), "Exact rational NURBS ellipse or elliptical arc"},
    {int(ConicType::Parabola), "PARABOLA", 0, N_("Parabola"), "Exact quadratic parabola passing through Start and End"},
    {int(ConicType::Hyperbola), "HYPERBOLA", 0, N_("Hyperbola"), "Exact rational hyperbola arc controlled by Rho"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_conic(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(conic_items)
      .default_value(ConicType::Circle)
      .description("Conic section type to construct");
  b.add_input<decl::Vector>("Start"_ustr)
      .default_value(float3(-1, 0, 0))
      .description("Start endpoint of the 3-point conic curve")
      .usage_by_menu("Type"_ustr,
                     {int(ConicType::Arc3Points), int(ConicType::Parabola), int(ConicType::Hyperbola)});
  b.add_input<decl::Vector>("Apex"_ustr)
      .default_value(float3(0, 1, 0))
      .description("Tangent intersection / shoulder control point")
      .usage_by_menu("Type"_ustr,
                     {int(ConicType::Arc3Points), int(ConicType::Parabola), int(ConicType::Hyperbola)});
  b.add_input<decl::Vector>("End"_ustr)
      .default_value(float3(1, 0, 0))
      .description("End endpoint of the 3-point conic curve")
      .usage_by_menu("Type"_ustr,
                     {int(ConicType::Arc3Points), int(ConicType::Parabola), int(ConicType::Hyperbola)});
  b.add_input<decl::Float>("Radius X"_ustr)
      .default_value(1.0f)
      .min(1e-4f)
      .description("Circle radius or ellipse X semi-axis")
      .usage_by_menu("Type"_ustr, {int(ConicType::Circle), int(ConicType::Ellipse)});
  b.add_input<decl::Float>("Radius Y"_ustr)
      .default_value(0.6f)
      .min(1e-4f)
      .description("Ellipse Y semi-axis")
      .usage_by_menu("Type"_ustr, int(ConicType::Ellipse));
  b.add_input<decl::Float>("Start Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Starting sweep angle around Z")
      .usage_by_menu("Type"_ustr, {int(ConicType::Circle), int(ConicType::Ellipse)});
  b.add_input<decl::Float>("End Angle"_ustr)
      .default_value(6.2831853f)
      .subtype(PROP_ANGLE)
      .description("Ending sweep angle around Z (2*pi = full closed curve)")
      .usage_by_menu("Type"_ustr, {int(ConicType::Circle), int(ConicType::Ellipse)});
  b.add_input<decl::Float>("Rho"_ustr)
      .default_value(0.5f)
      .min(0.05f)
      .max(0.95f)
      .description("Conic fullness ratio (<0.5 ellipse, 0.5 parabola, >0.5 hyperbola)")
      .usage_by_menu("Type"_ustr, {int(ConicType::Arc3Points), int(ConicType::Hyperbola)});
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Exact rational quadratic NURBS conic curve");
}
static void exec_conic(GeoNodeExecParams params)
{
  const auto type = ConicType(params.extract_input<MenuValue>("Type"_ustr).value);
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_conic_arc(
                        type,
                        params.extract_input<float3>("Start"_ustr),
                        params.extract_input<float3>("Apex"_ustr),
                        params.extract_input<float3>("End"_ustr),
                        params.extract_input<float>("Radius X"_ustr),
                        params.extract_input<float>("Radius Y"_ustr),
                        params.extract_input<float>("Start Angle"_ustr),
                        params.extract_input<float>("End Angle"_ustr),
                        params.extract_input<float>("Rho"_ustr))));
}

/* 3. GeometryNodeCurveBlend */
static void dec_blend(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Curve A"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("First curve to bridge from");
  b.add_input<decl::Bool>("End A"_ustr)
      .default_value(true)
      .description("Connect from the end of Curve A (false = start)");
  b.add_input<decl::Geometry>("Curve B"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Second curve to bridge to");
  b.add_input<decl::Bool>("End B"_ustr)
      .default_value(false)
      .description("Connect to the end of Curve B (false = start)");
  b.add_input<decl::Int>("Continuity"_ustr)
      .default_value(2)
      .min(0)
      .max(3)
      .description("Geometric continuity level (0: Position, 1: Tangent, 2: Curvature, 3: G3)");
  b.add_input<decl::Float>("Bulge A"_ustr)
      .default_value(1.0f)
      .min(0.01f)
      .description("Tangent handle tension factor at Curve A");
  b.add_input<decl::Float>("Bulge B"_ustr)
      .default_value(1.0f)
      .min(0.01f)
      .description("Tangent handle tension factor at Curve B");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Smooth G0-G3 bridge NURBS curve connecting Curve A and Curve B");
}
static void exec_blend(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Curve A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Curve B"_ustr);
  if (!ga.has_curves() || !gb.has_curves()) {
    params.set_output("Curve"_ustr, GeometrySet());
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_blend(ga.get_curves()->geometry.wrap(),
                                                params.extract_input<bool>("End A"_ustr),
                                                gb.get_curves()->geometry.wrap(),
                                                params.extract_input<bool>("End B"_ustr),
                                                params.extract_input<int>("Continuity"_ustr),
                                                params.extract_input<float>("Bulge A"_ustr),
                                                params.extract_input<float>("Bulge B"_ustr))));
}

/* 4. GeometryNodeCurveMatch */
static void dec_match(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Curve whose endpoint will be adjusted");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Adjusted NURBS curve matching Target continuity")
      .align_with_previous();
  b.add_input<decl::Bool>("End"_ustr)
      .default_value(true)
      .description("Match the end of Curve (false = start)");
  b.add_input<decl::Geometry>("Target"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Reference curve to align continuity against");
  b.add_input<decl::Bool>("Target End"_ustr)
      .default_value(false)
      .description("Align to the end of Target (false = start)");
  b.add_input<decl::Int>("Continuity"_ustr)
      .default_value(2)
      .min(0)
      .max(3)
      .description("Continuity level to enforce (0: G0, 1: G1, 2: G2, 3: G3)");
  b.add_input<decl::Bool>("Average"_ustr)
      .default_value(false)
      .description("Meet halfway between the two curve endpoints");
}
static void exec_match(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  const GeometrySet gt = params.extract_input<GeometrySet>("Target"_ustr);
  if (!gs.has_curves() || !gt.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_match(gs.get_curves()->geometry.wrap(),
                                                params.extract_input<bool>("End"_ustr),
                                                gt.get_curves()->geometry.wrap(),
                                                params.extract_input<bool>("Target End"_ustr),
                                                params.extract_input<int>("Continuity"_ustr),
                                                params.extract_input<bool>("Average"_ustr))));
}

/* 5. GeometryNodeCurveChangeDegree */
static void dec_deg(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input NURBS curve");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Degree-elevated (exact) or degree-reduced NURBS curve")
      .align_with_previous();
  b.add_input<decl::Int>("Degree"_ustr)
      .default_value(3)
      .min(1)
      .max(7)
      .description("Target polynomial degree (Order - 1; elevating preserves exact curve shape)");
}
static void exec_deg(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_change_degree(gs.get_curves()->geometry.wrap(),
                                                        params.extract_input<int>("Degree"_ustr))));
}

/* 6. GeometryNodeCurveKnotEdit */
static const EnumPropertyItem knot_edit_mode_items[] = {
    {0, "INSERT", 0, N_("Insert"), "Insert a knot at Parameter without changing curve shape (Boehm)"},
    {1, "REMOVE", 0, N_("Remove"), "Remove redundant knots within Tolerance (Tiller)"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_knot(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input NURBS curve");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("NURBS curve with updated knot vector and control points")
      .align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(knot_edit_mode_items)
      .default_value(MenuValue(0))
      .description("Insert a new knot locally or remove redundant knots");
  b.add_input<decl::Float>("Parameter"_ustr)
      .default_value(0.5f)
      .min(0.001f)
      .max(0.999f)
      .description("Normalized parameter t in (0, 1) where the new knot is inserted")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("Tolerance"_ustr)
      .default_value(0.001f)
      .min(1e-6f)
      .description("Maximum geometric deviation allowed when removing redundant knots")
      .usage_by_menu("Mode"_ustr, 1);
}
static void exec_knot(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  const bool is_remove = (params.extract_input<MenuValue>("Mode"_ustr).value == 1);
  const float param_t = params.extract_input<float>("Parameter"_ustr);
  const float tol = params.extract_input<float>("Tolerance"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_knot_edit(
                        gs.get_curves()->geometry.wrap(), is_remove, param_t, tol)));
}

/* 7. GeometryNodeCurveRebuild */
static void dec_rebuild(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input curve to rebuild cleanly");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Rebuilt NURBS curve fitted to original shape without shrinkage")
      .align_with_previous();
  b.add_input<decl::Int>("Count"_ustr)
      .default_value(12)
      .min(2)
      .max(256)
      .description("Target number of uniformly distributed control points");
  b.add_input<decl::Int>("Order"_ustr)
      .default_value(4)
      .min(2)
      .max(8)
      .description("Target NURBS curve order (Degree + 1)");
}
static void exec_rebuild(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_rebuild(gs.get_curves()->geometry.wrap(),
                                                  params.extract_input<int>("Count"_ustr),
                                                  params.extract_input<int>("Order"_ustr))));
}

/* 8. GeometryNodeCurveFair */
static void dec_fair(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input NURBS curve to smooth");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Curvature-faired NURBS curve preserving endpoints and end tangents")
      .align_with_previous();
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(5)
      .min(0)
      .max(100)
      .description("Number of 4th-order biharmonic curvature fairing passes");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .description("Fairing step strength per iteration");
}
static void exec_fair(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_fair(gs.get_curves()->geometry.wrap(),
                                               params.extract_input<int>("Iterations"_ustr),
                                               params.extract_input<float>("Strength"_ustr))));
}

/* 9. GeometryNodeCurveOffset */
static const EnumPropertyItem offset_mode_items[] = {
    {0, "PLANE", 0, N_("Plane"), "Offset curve in 3D perpendicular to Normal"},
    {1, "ON_SURFACE", 0, N_("On Surface"), "Geodesic offset hugging a target NURBS surface"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_offset(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input curve to offset");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Offset NURBS curve")
      .align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(offset_mode_items)
      .default_value(MenuValue(0))
      .description("Offset in a 3D reference plane or geodesically along a surface");
  b.add_input<decl::Float>("Distance"_ustr)
      .default_value(0.2f)
      .description("Signed offset distance (negative flips side)");
  b.add_input<decl::Vector>("Normal"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Plane normal defining the lateral offset direction (Normal x Tangent)")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Geometry>("On Surface"_ustr)
      .supported_type(GeometryComponent::Type::Surface)
      .description("Target NURBS surface to hug during geodesic curve offsetting")
      .usage_by_menu("Mode"_ustr, 1);
}
static void exec_offset(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  const bool on_srf_mode = (params.extract_input<MenuValue>("Mode"_ustr).value == 1);
  const float dist = params.extract_input<float>("Distance"_ustr);
  const float3 nrm = params.extract_input<float3>("Normal"_ustr);
  const GeometrySet srf = params.extract_input<GeometrySet>("On Surface"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_offset(gs.get_curves()->geometry.wrap(),
                                                 dist,
                                                 nrm,
                                                 on_srf_mode ? srf.get_surface() : nullptr)));
}

/* 10. GeometryNodeCurveExtend */
static const EnumPropertyItem extend_items[] = {
    {int(ExtendMode::Linear), "LINEAR", 0, N_("Linear"), "Extend straight along endpoint tangent"},
    {int(ExtendMode::Smooth), "SMOOTH", 0, N_("Smooth"), "Extend with G2 curvature-continuous bend"},
    {int(ExtendMode::Arc), "ARC", 0, N_("Arc"), "Extend along the endpoint osculating circle arc"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_extend(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input NURBS curve to extend");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Extended NURBS curve")
      .align_with_previous();
  b.add_input<decl::Float>("Start Length"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .description("Extension distance at the curve start");
  b.add_input<decl::Float>("End Length"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .description("Extension distance at the curve end");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(extend_items)
      .default_value(ExtendMode::Smooth)
      .description("Extension trajectory (Linear tangent, Smooth G2 bend, or Osculating Arc)");
}
static void exec_extend(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  const auto mode = ExtendMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_extend(gs.get_curves()->geometry.wrap(),
                                                 params.extract_input<float>("Start Length"_ustr),
                                                 params.extract_input<float>("End Length"_ustr),
                                                 mode)));
}

/* 11. GeometryNodeCurveSubcurve */
static void dec_subcurve(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Input NURBS curve");
  b.add_output<decl::Geometry>("Curve"_ustr)
      .description("Exact Boehm-split NURBS subcurve with zero shape drift")
      .align_with_previous();
  b.add_input<decl::Float>("Start"_ustr)
      .default_value(0.2f)
      .min(0.0f)
      .max(1.0f)
      .description("Normalized start parameter in [0, 1]");
  b.add_input<decl::Float>("End"_ustr)
      .default_value(0.8f)
      .min(0.0f)
      .max(1.0f)
      .description("Normalized end parameter in [0, 1]");
}
static void exec_subcurve(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Curve"_ustr);
  if (!gs.has_curves()) {
    params.set_output("Curve"_ustr, gs);
    return;
  }
  params.set_output("Curve"_ustr,
                    geo_from_curves(curve_subcurve(gs.get_curves()->geometry.wrap(),
                                                   params.extract_input<float>("Start"_ustr),
                                                   params.extract_input<float>("End"_ustr))));
}

static void register_nurbs_curve_nodes()
{
  reg_node("GeometryNodeCurveInterpolate", "NURBS Interpolate Curve",
           "Globally interpolate points with a smooth NURBS curve passing through every point", dec_interp, exec_interp);
  reg_node("GeometryNodeCurveConic", "NURBS Conic Curve",
           "Create an exact rational circle, ellipse, parabola, hyperbola, or 3-point conic arc", dec_conic, exec_conic);
  reg_node("GeometryNodeCurveBlend", "NURBS Connect Curves",
           "Create a G0-G3 continuous bridge curve connecting two curve endpoints", dec_blend, exec_blend);
  reg_node("GeometryNodeCurveMatch", "NURBS Match Curve",
           "Adjust a curve endpoint to match another curve with G0-G3 continuity", dec_match, exec_match);
  reg_node("GeometryNodeCurveChangeDegree", "NURBS Curve Degree",
           "Elevate (exact shape-preserving) or reduce NURBS curve degree", dec_deg, exec_deg);
  reg_node("GeometryNodeCurveKnotEdit", "NURBS Edit Curve Knots",
           "Insert (Boehm exact) or remove (Tiller) NURBS curve knots", dec_knot, exec_knot);
  reg_node("GeometryNodeCurveRebuild", "NURBS Rebuild Curve",
           "Rebuild a curve with uniform control point count and order without shrinkage", dec_rebuild, exec_rebuild);
  reg_node("GeometryNodeCurveFair", "NURBS Fair Curve",
           "4th-order biharmonic curvature fairing preserving endpoints and tangents", dec_fair, exec_fair);
  reg_node("GeometryNodeCurveOffset", "NURBS Offset Curve",
           "Offset a curve in a reference plane or geodesically along a target NURBS surface", dec_offset, exec_offset);
  reg_node("GeometryNodeCurveExtend", "NURBS Extend Curve",
           "Extend a curve linearly, smoothly (G2), or by osculating arc", dec_extend, exec_extend);
  reg_node("GeometryNodeCurveSubcurve", "NURBS Subcurve",
           "Extract an exact NURBS subcurve over [Start, End] via Boehm splitting", dec_subcurve, exec_subcurve);
}
NOD_REGISTER_NODE(register_nurbs_curve_nodes)

}  // namespace blender::nodes::node_geo_nurbs_curves_cc
