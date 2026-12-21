/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 7 Exact NURBS Surface Primitive Nodes (Bikini-NURBS -> Primitives).
 */

#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_primitives_cc {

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

/* 12. GeometryNodeSurfaceFromGrid */
static void dec_from_grid(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Points"_ustr)
      .description("Control point grid (Mesh vertices or Point Cloud in row-major U x V order)");
  b.add_input<decl::Int>("Count U"_ustr)
      .default_value(4)
      .min(2)
      .max(128)
      .description("Number of control points along U");
  b.add_input<decl::Int>("Count V"_ustr)
      .default_value(4)
      .min(2)
      .max(128)
      .description("Number of control points along V");
  b.add_input<decl::Int>("Order U"_ustr)
      .default_value(4)
      .min(2)
      .max(8)
      .description("NURBS order in U (Degree + 1)");
  b.add_input<decl::Int>("Order V"_ustr)
      .default_value(4)
      .min(2)
      .max(8)
      .description("NURBS order in V (Degree + 1)");
  b.add_input<decl::Bool>("Cyclic U"_ustr)
      .default_value(false)
      .description("Wrap the surface periodically along U");
  b.add_input<decl::Bool>("Cyclic V"_ustr)
      .default_value(false)
      .description("Wrap the surface periodically along V");
  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Constructed NURBS surface");
}
static void exec_from_grid(GeoNodeExecParams params)
{
  const GeometrySet geo = params.extract_input<GeometrySet>("Points"_ustr);
  const int nu = params.extract_input<int>("Count U"_ustr);
  const int nv = params.extract_input<int>("Count V"_ustr);
  Span<float3> pts;
  if (const Mesh *m = geo.get_mesh()) {
    pts = m->vert_positions();
  }
  else if (const PointCloud *pc = geo.get_pointcloud()) {
    pts = pc->positions();
  }
  if (pts.size() < nu * nv) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  SurfaceGeometry srf;
  srf.add_surface(nu,
                  nv,
                  params.extract_input<int>("Order U"_ustr),
                  params.extract_input<int>("Order V"_ustr),
                  params.extract_input<bool>("Cyclic U"_ustr),
                  params.extract_input<bool>("Cyclic V"_ustr),
                  pts.slice(0, nu * nv));
  params.set_output("Surface"_ustr, geo_from_srf(std::move(srf)));
}

/* 13. GeometryNodeSurfacePlane */
static void dec_plane(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Size X"_ustr).default_value(2.0f).min(1e-4f).description("Plane width along X");
  b.add_input<decl::Float>("Size Y"_ustr).default_value(2.0f).min(1e-4f).description("Plane depth along Y");
  b.add_input<decl::Int>("Count U"_ustr).default_value(4).min(2).max(128).description("Control point count along U");
  b.add_input<decl::Int>("Count V"_ustr).default_value(4).min(2).max(128).description("Control point count along V");
  b.add_input<decl::Int>("Order U"_ustr).default_value(4).min(2).max(8).description("NURBS order in U");
  b.add_input<decl::Int>("Order V"_ustr).default_value(4).min(2).max(8).description("NURBS order in V");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Parametric NURBS plane surface");
}
static void exec_plane(GeoNodeExecParams params)
{
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_plane(params.extract_input<float>("Size X"_ustr),
                                              params.extract_input<float>("Size Y"_ustr),
                                              params.extract_input<int>("Count U"_ustr),
                                              params.extract_input<int>("Count V"_ustr),
                                              params.extract_input<int>("Order U"_ustr),
                                              params.extract_input<int>("Order V"_ustr))));
}

/* 14. GeometryNodeSurfaceSphere */
static void dec_sphere(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Radius"_ustr).default_value(1.0f).min(1e-4f).description("Sphere radius");
  b.add_input<decl::Float>("U Min"_ustr).default_value(0.0f).subtype(PROP_ANGLE).description("Start longitude angle");
  b.add_input<decl::Float>("U Max"_ustr).default_value(6.2831853f).subtype(PROP_ANGLE).description("End longitude angle");
  b.add_input<decl::Float>("V Min"_ustr).default_value(-1.5707963f).subtype(PROP_ANGLE).description("Start latitude angle");
  b.add_input<decl::Float>("V Max"_ustr).default_value(1.5707963f).subtype(PROP_ANGLE).description("End latitude angle");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact rational NURBS sphere");
}
static void exec_sphere(GeoNodeExecParams params)
{
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_sphere(params.extract_input<float>("Radius"_ustr),
                                               params.extract_input<float>("U Min"_ustr),
                                               params.extract_input<float>("U Max"_ustr),
                                               params.extract_input<float>("V Min"_ustr),
                                               params.extract_input<float>("V Max"_ustr))));
}

/* 15. GeometryNodeSurfaceCylinder */
static void dec_cyl(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Radius"_ustr).default_value(1.0f).min(1e-4f).description("Cylinder radius");
  b.add_input<decl::Float>("Height"_ustr).default_value(2.0f).min(1e-4f).description("Cylinder height along Z");
  b.add_input<decl::Float>("Angle"_ustr).default_value(6.2831853f).subtype(PROP_ANGLE).description("Angular sweep (2*pi = full cylinder)");
  b.add_input<decl::Bool>("Cap"_ustr).default_value(true).description("Close top and bottom with planar NURBS caps");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact rational NURBS cylinder");
}
static void exec_cyl(GeoNodeExecParams params)
{
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_cylinder(params.extract_input<float>("Radius"_ustr),
                                                 params.extract_input<float>("Height"_ustr),
                                                 params.extract_input<float>("Angle"_ustr),
                                                 params.extract_input<bool>("Cap"_ustr))));
}

/* 16. GeometryNodeSurfaceCone */
static void dec_cone(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Radius Bottom"_ustr).default_value(1.0f).min(0.0f).description("Bottom circle radius");
  b.add_input<decl::Float>("Radius Top"_ustr).default_value(0.25f).min(0.0f).description("Top circle radius (0 = pointed cone)");
  b.add_input<decl::Float>("Height"_ustr).default_value(2.0f).min(1e-4f).description("Cone height along Z");
  b.add_input<decl::Float>("Angle"_ustr).default_value(6.2831853f).subtype(PROP_ANGLE).description("Angular sweep");
  b.add_input<decl::Bool>("Cap"_ustr).default_value(true).description("Close open circular ends with planar caps");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact rational NURBS cone or frustum");
}
static void exec_cone(GeoNodeExecParams params)
{
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_cone(params.extract_input<float>("Radius Bottom"_ustr),
                                             params.extract_input<float>("Radius Top"_ustr),
                                             params.extract_input<float>("Height"_ustr),
                                             params.extract_input<float>("Angle"_ustr),
                                             params.extract_input<bool>("Cap"_ustr))));
}

/* 17. GeometryNodeSurfaceTorus */
static void dec_torus(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Major Radius"_ustr).default_value(1.0f).min(1e-4f).description("Distance from center to tube centerline");
  b.add_input<decl::Float>("Minor Radius"_ustr).default_value(0.3f).min(1e-4f).description("Tube cross-section radius");
  b.add_input<decl::Float>("U Angle"_ustr).default_value(6.2831853f).subtype(PROP_ANGLE).description("Major sweep angle");
  b.add_input<decl::Float>("V Angle"_ustr).default_value(6.2831853f).subtype(PROP_ANGLE).description("Minor tube cross-section sweep angle");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Exact rational NURBS torus");
}
static void exec_torus(GeoNodeExecParams params)
{
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_torus(params.extract_input<float>("Major Radius"_ustr),
                                              params.extract_input<float>("Minor Radius"_ustr),
                                              params.extract_input<float>("U Angle"_ustr),
                                              params.extract_input<float>("V Angle"_ustr))));
}

/* 18. GeometryNodeSurfaceBox */
static void dec_box(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Vector>("Size"_ustr).default_value(float3(1.5f, 1.5f, 1.5f)).description("Box dimensions along X, Y, Z");
  b.add_input<decl::Int>("Count X"_ustr).default_value(2).min(2).max(64).description("Control point count along X");
  b.add_input<decl::Int>("Count Y"_ustr).default_value(2).min(2).max(64).description("Control point count along Y");
  b.add_input<decl::Int>("Count Z"_ustr).default_value(2).min(2).max(64).description("Control point count along Z");
  b.add_input<decl::Int>("Order"_ustr).default_value(2).min(2).max(8).description("NURBS order per face (clamped to each axis count)");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Closed 6-face B-Rep NURBS box solid");
}
static void exec_box(GeoNodeExecParams params)
{
  const float3 sz = params.extract_input<float3>("Size"_ustr);
  params.set_output("Surface"_ustr,
                    geo_from_srf(create_box_brep(sz.x,
                                                 sz.y,
                                                 sz.z,
                                                 params.extract_input<int>("Count X"_ustr),
                                                 params.extract_input<int>("Count Y"_ustr),
                                                 params.extract_input<int>("Count Z"_ustr),
                                                 params.extract_input<int>("Order"_ustr))));
}

static void register_surface_primitive_nodes()
{
  geometry::nurbs::register_surface_tessellator();

  reg_node("GeometryNodeSurfaceFromGrid", "NURBS Grid Surface",
           "Construct a NURBS surface from a U x V grid of control points", dec_from_grid, exec_from_grid);
  reg_node("GeometryNodeSurfacePlane", "NURBS Surface Plane",
           "Create a parametric NURBS plane", dec_plane, exec_plane);
  reg_node("GeometryNodeSurfaceSphere", "NURBS Surface Sphere",
           "Create an exact rational NURBS sphere", dec_sphere, exec_sphere);
  reg_node("GeometryNodeSurfaceCylinder", "NURBS Surface Cylinder",
           "Create an exact rational NURBS cylinder with optional planar caps", dec_cyl, exec_cyl);
  reg_node("GeometryNodeSurfaceCone", "NURBS Surface Cone",
           "Create an exact rational NURBS cone or frustum", dec_cone, exec_cone);
  reg_node("GeometryNodeSurfaceTorus", "NURBS Surface Torus",
           "Create an exact rational NURBS torus", dec_torus, exec_torus);
  reg_node("GeometryNodeSurfaceBox", "NURBS Surface Box",
           "Create a 6-face closed B-Rep NURBS box solid", dec_box, exec_box);
}
NOD_REGISTER_NODE(register_surface_primitive_nodes)

}  // namespace blender::nodes::node_geo_surface_primitives_cc
