/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 11 Core NURBS Surface Creation Nodes (Bikini-NURBS -> Create Surface), including NURBS MultiPipe.
 */

#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_create_cc {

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

/* 19. GeometryNodeSurfaceExtrude */
static const EnumPropertyItem extrude_mode_items[] = {
    {0, "DIRECTION", 0, N_("Direction"), "Extrude along a direction vector with optional draft angle"},
    {1, "TO_POINT", 0, N_("To Point"), "Extrude curve into a tapered cone converging to Apex"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_extrude(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Profile curves to extrude into NURBS surfaces");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(extrude_mode_items)
      .default_value(MenuValue(0))
      .description("Extrude along a vector or converge to an apex point");
  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Extrusion direction vector")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("Distance"_ustr)
      .default_value(1.5f)
      .description("Extrusion length")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Bool>("Both Sides"_ustr)
      .default_value(false)
      .description("Extrude symmetrically in both positive and negative directions")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("Draft Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Mold taper angle applied along the extrusion")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Vector>("Apex"_ustr)
      .default_value(float3(0, 0, 2))
      .description("Convergence point for To Point extrusion")
      .usage_by_menu("Mode"_ustr, 1);
  b.add_input<decl::Bool>("Cap"_ustr)
      .default_value(false)
      .description("Cap closed extruded profiles into a B-Rep solid");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Extruded NURBS surface");
}
static void exec_extrude(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Curve"_ustr);
  const bool to_point = (params.extract_input<MenuValue>("Mode"_ustr).value == 1);
  const float3 dir = params.extract_input<float3>("Direction"_ustr);
  const float dist = params.extract_input<float>("Distance"_ustr);
  const bool both_sides = params.extract_input<bool>("Both Sides"_ustr);
  const float draft = params.extract_input<float>("Draft Angle"_ustr);
  const float3 apex = params.extract_input<float3>("Apex"_ustr);
  const bool cap = params.extract_input<bool>("Cap"_ustr);
  if (!gc.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_extrude(gc.get_curves()->geometry.wrap(),
                                                 to_point ? float3(0, 0, 1) : dir,
                                                 to_point ? 0.0f : dist,
                                                 to_point ? false : both_sides,
                                                 to_point ? 0.0f : draft,
                                                 to_point,
                                                 apex,
                                                 cap)));
}

/* 20. GeometryNodeSurfaceRevolve */
static void dec_revolve(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Profile"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Profile curve to revolve around the axis");
  b.add_input<decl::Vector>("Axis Origin"_ustr)
      .default_value(float3(0, 0, 0))
      .description("Point on the revolution axis");
  b.add_input<decl::Vector>("Axis Direction"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Direction vector of the revolution axis");
  b.add_input<decl::Float>("Start Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Starting revolution angle");
  b.add_input<decl::Float>("End Angle"_ustr)
      .default_value(6.2831853f)
      .subtype(PROP_ANGLE)
      .description("Ending revolution angle (2*pi = full 360 degree revolution)");
  b.add_input<decl::Bool>("Cap"_ustr)
      .default_value(false)
      .description("Close open circular ends with planar caps");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Exact rational revolved NURBS surface");
}
static void exec_revolve(GeoNodeExecParams params)
{
  const GeometrySet gp = params.extract_input<GeometrySet>("Profile"_ustr);
  if (!gp.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_revolve(gp.get_curves()->geometry.wrap(),
                                                 params.extract_input<float3>("Axis Origin"_ustr),
                                                 params.extract_input<float3>("Axis Direction"_ustr),
                                                 params.extract_input<float>("Start Angle"_ustr),
                                                 params.extract_input<float>("End Angle"_ustr),
                                                 params.extract_input<bool>("Cap"_ustr))));
}

/* 21. GeometryNodeSurfaceLoft */
static const EnumPropertyItem loft_items[] = {
    {int(LoftType::Normal), "NORMAL", 0, N_("Normal"), "Smooth cubic interpolation through profiles"},
    {int(LoftType::Loose), "LOOSE", 0, N_("Loose"), "Use profile control points directly as surface control points"},
    {int(LoftType::Tight), "TIGHT", 0, N_("Tight"), "High-tension interpolation closely hugging profiles"},
    {int(LoftType::Straight), "STRAIGHT", 0, N_("Straight Sections"), "Linear ruled sections between profiles"},
    {int(LoftType::Developable), "DEVELOPABLE", 0, N_("Developable"), "Zero-Gaussian-curvature developable loft"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_loft(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Ordered profile curves to loft through");
  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(loft_items)
      .default_value(LoftType::Normal)
      .description("Loft interpolation style");
  b.add_input<decl::Bool>("Closed"_ustr)
      .default_value(false)
      .description("Close the loft periodically from last curve back to first");
  b.add_input<decl::Bool>("Align Seams"_ustr)
      .default_value(true)
      .description("Automatically align closed profile seams to prevent twisting");
  b.add_input<decl::Int>("Order V"_ustr)
      .default_value(4)
      .min(2)
      .max(8)
      .description("NURBS order across the lofted V direction")
      .usage_by_menu("Type"_ustr, {int(LoftType::Normal), int(LoftType::Loose), int(LoftType::Tight)});
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Lofted NURBS surface");
}
static void exec_loft(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Curves"_ustr);
  if (!gc.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  const auto type = LoftType(params.extract_input<MenuValue>("Type"_ustr).value);
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_loft(gc.get_curves()->geometry.wrap(),
                                              type,
                                              params.extract_input<bool>("Closed"_ustr),
                                              params.extract_input<bool>("Align Seams"_ustr),
                                              params.extract_input<int>("Order V"_ustr))));
}

/* 22. GeometryNodeSurfaceSweep1 */
static const EnumPropertyItem frame_items[] = {
    {int(SweepFrameMode::Freeform), "FREEFORM", 0, N_("Freeform (Bishop)"), "Twist-minimizing parallel transport frame"},
    {int(SweepFrameMode::RoadlikeZ), "ROADLIKE_Z", 0, N_("Roadlike Z"), "Keep profile upright relative to world Z"},
    {int(SweepFrameMode::Frenet), "FRENET", 0, N_("Frenet"), "Follow curve Frenet-Serret curvature frame"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_sweep1(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Rail"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Guide rail curve defining the sweep trajectory");
  b.add_input<decl::Geometry>("Profiles"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("One or more cross-section profile curves");
  b.add_input<decl::Menu>("Frame Mode"_ustr)
      .static_items(frame_items)
      .default_value(SweepFrameMode::Freeform)
      .description("Cross-section orientation frame along the rail");
  b.add_input<decl::Bool>("Closed"_ustr)
      .default_value(false)
      .description("Close the sweep periodically for closed rails");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Single-rail swept NURBS surface");
}
static void exec_sweep1(GeoNodeExecParams params)
{
  const GeometrySet gr = params.extract_input<GeometrySet>("Rail"_ustr);
  const GeometrySet gp = params.extract_input<GeometrySet>("Profiles"_ustr);
  if (!gr.has_curves() || !gp.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  const auto mode = SweepFrameMode(params.extract_input<MenuValue>("Frame Mode"_ustr).value);
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_sweep1(gr.get_curves()->geometry.wrap(),
                                                gp.get_curves()->geometry.wrap(),
                                                mode,
                                                params.extract_input<bool>("Closed"_ustr))));
}

/* 23. GeometryNodeSurfaceSweep2 */
static void dec_sweep2(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Rail 1"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("First guide rail curve");
  b.add_input<decl::Geometry>("Rail 2"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Second guide rail curve");
  b.add_input<decl::Geometry>("Profiles"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Cross-section profile curves spanning between Rail 1 and Rail 2");
  b.add_input<decl::Bool>("Maintain Height"_ustr)
      .default_value(false)
      .description("Keep profile height constant instead of scaling uniformly with rail width");
  b.add_input<decl::Bool>("Closed"_ustr)
      .default_value(false)
      .description("Close the sweep periodically along closed rails");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Two-rail swept NURBS surface");
}
static void exec_sweep2(GeoNodeExecParams params)
{
  const GeometrySet r1 = params.extract_input<GeometrySet>("Rail 1"_ustr);
  const GeometrySet r2 = params.extract_input<GeometrySet>("Rail 2"_ustr);
  const GeometrySet gp = params.extract_input<GeometrySet>("Profiles"_ustr);
  if (!r1.has_curves() || !r2.has_curves() || !gp.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_sweep2(r1.get_curves()->geometry.wrap(),
                                                r2.get_curves()->geometry.wrap(),
                                                gp.get_curves()->geometry.wrap(),
                                                params.extract_input<bool>("Maintain Height"_ustr),
                                                params.extract_input<bool>("Closed"_ustr))));
}

/* 24. GeometryNodeSurfaceNetwork */
static void dec_network(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("U Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Family of curves running in the U direction");
  b.add_input<decl::Geometry>("V Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Intersecting family of curves running in the V direction");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Gordon NURBS surface interpolating the U x V curve network");
}
static void exec_network(GeoNodeExecParams params)
{
  const GeometrySet gu = params.extract_input<GeometrySet>("U Curves"_ustr);
  const GeometrySet gv = params.extract_input<GeometrySet>("V Curves"_ustr);
  if (!gu.has_curves() || !gv.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_gordon_network(gu.get_curves()->geometry.wrap(),
                                                        gv.get_curves()->geometry.wrap())));
}

/* 25. GeometryNodeSurfacePatch */
static void dec_patch(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Boundary Curves"_ustr)
      .description("Closed or open boundary curves defining the patch edge");
  b.add_input<decl::Geometry>("Interior Points"_ustr)
      .description("Optional interior guide points (Mesh or Point Cloud) to pull the patch through");
  b.add_input<decl::Int>("Spans U"_ustr).default_value(8).min(4).max(24).description("Surface control point count in U");
  b.add_input<decl::Int>("Spans V"_ustr).default_value(8).min(4).max(24).description("Surface control point count in V");
  b.add_input<decl::Float>("Stiffness"_ustr).default_value(1.0f).min(0.01f).description("Thin-plate bending stiffness regularization");
  b.add_input<decl::Bool>("Auto Trim"_ustr).default_value(true).description("Automatically trim the fitted patch to the closed boundary loop");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Smooth thin-plate spline NURBS patch");
}
static void exec_patch(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Boundary Curves"_ustr);
  const GeometrySet gp = params.extract_input<GeometrySet>("Interior Points"_ustr);
  Span<float3> pts;
  if (const PointCloud *pc = gp.get_pointcloud()) {
    pts = pc->positions();
  }
  else if (const Mesh *m = gp.get_mesh()) {
    pts = m->vert_positions();
  }
  const bke::CurvesGeometry *crv = gc.has_curves() ? &gc.get_curves()->geometry.wrap() : nullptr;
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_patch(crv,
                                               pts,
                                               params.extract_input<int>("Spans U"_ustr),
                                               params.extract_input<int>("Spans V"_ustr),
                                               params.extract_input<float>("Stiffness"_ustr),
                                               params.extract_input<bool>("Auto Trim"_ustr))));
}

/* 26. GeometryNodeSurfacePlanar */
static void dec_planar(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Closed Curves"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Coplanar closed curves (nested inner curves automatically become trimmed holes)");
  b.add_input<decl::Float>("Tolerance"_ustr)
      .default_value(0.001f)
      .min(1e-6f)
      .description("Planarity and loop closure tolerance");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Trimmed planar NURBS surface with automatic hole detection");
}
static void exec_planar(GeoNodeExecParams params)
{
  const GeometrySet gc = params.extract_input<GeometrySet>("Closed Curves"_ustr);
  if (!gc.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_planar(gc.get_curves()->geometry.wrap(),
                                                params.extract_input<float>("Tolerance"_ustr))));
}

/* 27. GeometryNodeSurfacePipe */
static const EnumPropertyItem pipe_cap_items[] = {
    {0, "NONE", 0, N_("None"), "Open pipe ends"},
    {1, "FLAT", 0, N_("Flat"), "Planar disk caps"},
    {2, "ROUND", 0, N_("Round"), "Exact rational hemispherical dome caps"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_pipe(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Rail"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Centerline rail curves");
  b.add_input<decl::Float>("Start Radius"_ustr).default_value(0.15f).min(1e-4f).description("Pipe radius at rail start");
  b.add_input<decl::Float>("End Radius"_ustr).default_value(0.15f).min(1e-4f).description("Pipe radius at rail end");
  b.add_input<decl::Menu>("Cap"_ustr).static_items(pipe_cap_items).default_value(MenuValue(1)).description("End cap style");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact rational tubular NURBS pipe surface");
}
static void exec_pipe(GeoNodeExecParams params)
{
  const GeometrySet gr = params.extract_input<GeometrySet>("Rail"_ustr);
  const float r0 = params.extract_input<float>("Start Radius"_ustr);
  const float r1 = params.extract_input<float>("End Radius"_ustr);
  const int cap_mode = params.extract_input<MenuValue>("Cap"_ustr).value;
  if (!gr.has_curves()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_pipe(gr.get_curves()->geometry.wrap(), r0, r1, cap_mode)));
}

/* 28. GeometryNodeSurfaceMultiPipe (Rhino MultiPipe from Edge Network / Curves!) */
static void dec_multipipe(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Network"_ustr)
      .description("Edge network (Mesh edges or intersecting Curves) to convert into a smooth tubular network");
  b.add_input<decl::Float>("Node Radius"_ustr)
      .default_value(0.16f)
      .min(1e-4f)
      .description("Radius at multi-branch junction hubs");
  b.add_input<decl::Float>("Strut Size"_ustr)
      .default_value(0.75f)
      .min(0.1f)
      .max(2.5f)
      .description("Mid-strut radius ratio relative to Node Radius (<1 creates organic hourglass waist)");
  b.add_input<decl::Float>("Offset"_ustr)
      .default_value(0.25f)
      .min(0.05f)
      .max(1.5f)
      .description("Junction shoulder offset distance multiplier along each strut");
  b.add_input<decl::Float>("Smooth"_ustr)
      .default_value(0.5f)
      .min(0.05f)
      .max(2.0f)
      .description("Corner fillet smoothness at multi-branch junctions (higher = wider, softer organic blend)");
  b.add_input<decl::Menu>("Cap"_ustr)
      .static_items(pipe_cap_items)
      .default_value(MenuValue(2))
      .description("End cap style for open degree-1 branch tips");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Smooth organic MultiPipe NURBS tubular network with flared junctions");
}
static void exec_multipipe(GeoNodeExecParams params)
{
  const GeometrySet geo = params.extract_input<GeometrySet>("Network"_ustr);
  const float node_r = params.extract_input<float>("Node Radius"_ustr);
  const float strut_sz = params.extract_input<float>("Strut Size"_ustr);
  const float off = params.extract_input<float>("Offset"_ustr);
  const float smooth = params.extract_input<float>("Smooth"_ustr);
  const int cap_mode = params.extract_input<MenuValue>("Cap"_ustr).value;

  Vector<float3> verts;
  Vector<int2> edges;
  if (const Mesh *m = geo.get_mesh()) {
    verts.extend(m->vert_positions());
    edges.extend(m->edges());
  }
  if (const Curves *c = geo.get_curves()) {
    const bke::CurvesGeometry &cg = c->geometry.wrap();
    const Span<float3> pos = cg.evaluated_positions();
    const OffsetIndices<int> eval_pts = cg.evaluated_points_by_curve();
    const VArray<bool> cyc = cg.cyclic();
    for (const int ci : cg.curves_range()) {
      const IndexRange pr = eval_pts[ci];
      if (pr.size() < 2) {
        continue;
      }
      const int base = int(verts.size());
      for (int i = 0; i < pr.size(); i++) {
        verts.append(pos[pr[i]]);
      }
      for (int i = 0; i < pr.size() - 1; i++) {
        edges.append(int2(base + i, base + i + 1));
      }
      if (cyc[ci] && pr.size() >= 3) {
        edges.append(int2(base + int(pr.size()) - 1, base));
      }
    }
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_multipipe(verts, edges, node_r, strut_sz, off, cap_mode, smooth)));
}

/* 29. GeometryNodeSurfaceTween */
static const EnumPropertyItem tween_mode_items[] = {
    {0, "TWEEN", 0, N_("Blend Surfaces"), "Morph smoothly between Surface A and Surface B"},
    {1, "RIBBON", 0, N_("Curve Ribbon"), "Extrude a constant-width ribbon surface from a curve"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_tween(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(tween_mode_items)
      .default_value(MenuValue(0))
      .description("Interpolate between two surfaces or extrude a ribbon from a curve");
  b.add_input<decl::Geometry>("Surface A"_ustr)
      .supported_type(GeometryComponent::Type::Surface)
      .description("Starting surface (Factor = 0)")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Geometry>("Surface B"_ustr)
      .supported_type(GeometryComponent::Type::Surface)
      .description("Target surface (Factor = 1)")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Float>("Factor"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .description("Interpolation blend factor between Surface A and Surface B")
      .usage_by_menu("Mode"_ustr, 0);
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Guide curve for ribbon extrusion")
      .usage_by_menu("Mode"_ustr, 1);
  b.add_input<decl::Float>("Width"_ustr)
      .default_value(0.5f)
      .min(1e-4f)
      .description("Ribbon surface width")
      .usage_by_menu("Mode"_ustr, 1);
  b.add_input<decl::Vector>("Normal"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Reference normal perpendicular to the ribbon width direction")
      .usage_by_menu("Mode"_ustr, 1);
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Interpolated or ribbon NURBS surface");
}
static void exec_tween(GeoNodeExecParams params)
{
  const int mode = params.extract_input<MenuValue>("Mode"_ustr).value;
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  const float fac = params.extract_input<float>("Factor"_ustr);
  const GeometrySet gc = params.extract_input<GeometrySet>("Curve"_ustr);
  const float width = params.extract_input<float>("Width"_ustr);
  const float3 nrm = params.extract_input<float3>("Normal"_ustr);
  if (mode == 0 && ga.has_surface() && gb.has_surface()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_tween(*ga.get_surface(), *gb.get_surface(), fac)));
  }
  else if (mode == 1 && gc.has_curves()) {
    params.set_output("Surface"_ustr,
                      geo_from_srf(surface_ribbon(gc.get_curves()->geometry.wrap(), width, nrm)));
  }
  else {
    params.set_output("Surface"_ustr, GeometrySet());
  }
}

static void register_surface_create_nodes()
{
  reg_node("GeometryNodeSurfaceExtrude", "NURBS Surface Extrude",
           "Extrude curves into NURBS surfaces (direction, tapered draft, or to point)", dec_extrude, exec_extrude);
  reg_node("GeometryNodeSurfaceRevolve", "NURBS Surface Revolve",
           "Revolve profile curves around an axis into exact rational NURBS surfaces", dec_revolve, exec_revolve);
  reg_node("GeometryNodeSurfaceLoft", "NURBS Surface Loft",
           "Loft a smooth NURBS surface through ordered profile curves", dec_loft, exec_loft);
  reg_node("GeometryNodeSurfaceSweep1", "NURBS Sweep 1 Rail",
           "Sweep cross-section profiles along a single rail curve", dec_sweep1, exec_sweep1);
  reg_node("GeometryNodeSurfaceSweep2", "NURBS Sweep 2 Rails",
           "Sweep cross-section profiles between two independent rail curves", dec_sweep2, exec_sweep2);
  reg_node("GeometryNodeSurfaceNetwork", "NURBS Curve Network Surface",
           "Create a Gordon NURBS surface interpolating a U x V curve network", dec_network, exec_network);
  reg_node("GeometryNodeSurfacePatch", "NURBS Patch Surface",
           "Fit a thin-plate spline NURBS surface to boundary curves and interior points", dec_patch, exec_patch);
  reg_node("GeometryNodeSurfacePlanar", "NURBS Planar Surface",
           "Create a trimmed planar NURBS surface with automatic hole detection", dec_planar, exec_planar);
  reg_node("GeometryNodeSurfacePipe", "NURBS Surface Pipe",
           "Create a constant or variable-radius rational NURBS pipe along rails", dec_pipe, exec_pipe);
  reg_node("GeometryNodeSurfaceMultiPipe", "NURBS MultiPipe",
           "Create a smooth tubular NURBS network with flared multi-branch junctions from an edge network or curves", dec_multipipe, exec_multipipe);
  reg_node("GeometryNodeSurfaceTween", "NURBS Blend Surface",
           "Blend/morph smoothly between two NURBS surfaces or extrude a ribbon from a curve", dec_tween, exec_tween);
}
NOD_REGISTER_NODE(register_surface_create_nodes)

}  // namespace blender::nodes::node_geo_surface_create_cc
