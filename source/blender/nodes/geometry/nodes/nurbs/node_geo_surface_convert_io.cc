/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 6 Core Surface Conversion & CAD File I/O Nodes (Bikini-NURBS -> Convert & CAD I/O).
 */

#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_convert_io_cc {

using namespace blender::geometry::nurbs;
using bke::CurvesGeometry;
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

/* 79. GeometryNodeSurfaceToMesh */
static const EnumPropertyItem tess_items[] = {
    {int(TessellateMode::AdaptiveCAD), "ADAPTIVE", 0, N_("Adaptive CAD"), "Curvature-driven adaptive CAD tessellation"},
    {int(TessellateMode::UniformUV), "UNIFORM", 0, N_("Uniform UV Grid"), "Fixed U x V grid resolution"},
    {int(TessellateMode::QuadDominant), "QUAD", 0, N_("Quad Dominant"), "Clean quad-dominant tessellation"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_to_mesh(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface or B-Rep");
  b.add_input<decl::Menu>("Mode"_ustr).static_items(tess_items).default_value(TessellateMode::AdaptiveCAD).description("Tessellation strategy");
  b.add_input<decl::Float>("Chord Tolerance"_ustr)
      .default_value(0.005f)
      .min(1e-5f)
      .description("Maximum allowed chord height deviation from the analytical surface")
      .usage_by_menu("Mode"_ustr, int(TessellateMode::AdaptiveCAD));
  b.add_input<decl::Float>("Angle Tolerance"_ustr)
      .default_value(15.0f)
      .min(1.0f)
      .max(90.0f)
      .description("Maximum normal angle deviation in degrees between adjacent faces")
      .usage_by_menu("Mode"_ustr, int(TessellateMode::AdaptiveCAD));
  b.add_input<decl::Int>("Resolution U"_ustr)
      .default_value(24)
      .min(2)
      .max(128)
      .description("Uniform grid subdivisions along U")
      .usage_by_menu("Mode"_ustr,
                     {int(TessellateMode::UniformUV), int(TessellateMode::QuadDominant)});
  b.add_input<decl::Int>("Resolution V"_ustr)
      .default_value(24)
      .min(2)
      .max(128)
      .description("Uniform grid subdivisions along V")
      .usage_by_menu("Mode"_ustr,
                     {int(TessellateMode::UniformUV), int(TessellateMode::QuadDominant)});
  b.add_input<decl::Bool>("Mark Sharp Edges"_ustr).default_value(false).description("Disable smooth shading and keep faceted flat normals");
  b.add_output<decl::Geometry>("Mesh"_ustr).description("Watertight tessellated polygon mesh with analytical normals and UVMap");
}
static void exec_to_mesh(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Mesh"_ustr, GeometrySet());
    return;
  }
  const auto mode = TessellateMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  Mesh *m = surface_to_mesh(*gs.get_surface(),
                            mode,
                            params.extract_input<float>("Chord Tolerance"_ustr),
                            params.extract_input<float>("Angle Tolerance"_ustr),
                            params.extract_input<int>("Resolution U"_ustr),
                            params.extract_input<int>("Resolution V"_ustr),
                            params.extract_input<bool>("Mark Sharp Edges"_ustr));
  params.set_output("Mesh"_ustr, m ? GeometrySet::from_mesh(m) : GeometrySet());
}

/* 80. GeometryNodeMeshToSurface */
static void dec_from_mesh(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr).supported_type(GeometryComponent::Type::Mesh).description("Input polygon mesh to reverse-fit");
  b.add_input<decl::Int>("Count U"_ustr).default_value(8).min(4).max(24).description("Fitted surface control point count in U");
  b.add_input<decl::Int>("Count V"_ustr).default_value(8).min(4).max(24).description("Fitted surface control point count in V");
  b.add_input<decl::Int>("Order U"_ustr).default_value(4).min(2).max(8).description("Fitted surface order in U");
  b.add_input<decl::Int>("Order V"_ustr).default_value(4).min(2).max(8).description("Fitted surface order in V");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Smooth thin-plate fitted NURBS surface");
}
static void exec_from_mesh(GeoNodeExecParams params)
{
  const GeometrySet gm = params.extract_input<GeometrySet>("Mesh"_ustr);
  if (!gm.has_mesh()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(mesh_to_surface(*gm.get_mesh(),
                                                 params.extract_input<int>("Count U"_ustr),
                                                 params.extract_input<int>("Count V"_ustr),
                                                 params.extract_input<int>("Order U"_ustr),
                                                 params.extract_input<int>("Order V"_ustr))));
}

/* 81. GeometryNodeSubDToSurface */
static void dec_subd(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr).supported_type(GeometryComponent::Type::Mesh).description("Quad/SubD control cage mesh");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Joined bicubic NURBS B-Rep polysurface");
}
static void exec_subd(GeoNodeExecParams params)
{
  const GeometrySet gm = params.extract_input<GeometrySet>("Mesh"_ustr);
  if (!gm.has_mesh()) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }
  params.set_output("Surface"_ustr, geo_from_srf(subd_to_surface(*gm.get_mesh())));
}

/* 82. GeometryNodeSurfaceToCurves */
static const EnumPropertyItem s2c_items[] = {
    {int(SurfaceToCurvesMode::Isocurves), "ISOCURVES", 0, N_("Isocurves"), "Extract evenly spaced U and V isoparametric curves"},
    {int(SurfaceToCurvesMode::ControlGrid), "CONTROL_GRID", 0, N_("Control Grid"), "Extract the NURBS control polygon cage"},
    {int(SurfaceToCurvesMode::Borders), "BORDERS", 0, N_("Borders"), "Extract outer boundaries and inner trim hole loops"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_to_curves(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_input<decl::Menu>("Mode"_ustr).static_items(s2c_items).default_value(SurfaceToCurvesMode::Isocurves).description("Type of curves to extract");
  b.add_input<decl::Int>("Iso U"_ustr)
      .default_value(6)
      .min(2)
      .max(64)
      .description("Number of U isocurves to extract")
      .usage_by_menu("Mode"_ustr, int(SurfaceToCurvesMode::Isocurves));
  b.add_input<decl::Int>("Iso V"_ustr)
      .default_value(6)
      .min(2)
      .max(64)
      .description("Number of V isocurves to extract")
      .usage_by_menu("Mode"_ustr, int(SurfaceToCurvesMode::Isocurves));
  b.add_output<decl::Geometry>("Curves"_ustr).description("Extracted NURBS curves");
}
static void exec_to_curves(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Curves"_ustr, GeometrySet());
    return;
  }
  const auto mode = SurfaceToCurvesMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  CurvesGeometry crv = surface_to_curves(*gs.get_surface(),
                                         mode,
                                         params.extract_input<int>("Iso U"_ustr),
                                         params.extract_input<int>("Iso V"_ustr));
  params.set_output("Curves"_ustr,
                    crv.curves_num() > 0 ?
                        GeometrySet::from_curves(bke::curves_new_nomain(std::move(crv))) :
                        GeometrySet());
}

/* 83. GeometryNodeImportCAD */
static void dec_import_cad(NodeDeclarationBuilder &b)
{
  b.add_input<decl::String>("File Path"_ustr).subtype(PROP_FILEPATH).description("Path to an industrial STEP (.step/.stp) or IGES (.igs/.iges) CAD file");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Imported exact NURBS surfaces");
}
static void exec_import_cad(GeoNodeExecParams params)
{
  const std::string path = params.extract_input<std::string>("File Path"_ustr);
  params.set_output("Surface"_ustr, geo_from_srf(import_cad_file(path)));
}

/* 84. GeometryNodeExportCAD */
static void dec_export_cad(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("NURBS surfaces or B-Rep to export");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Pass-through NURBS surface").align_with_previous();
  b.add_input<decl::String>("File Path"_ustr).subtype(PROP_FILEPATH).description("Output file path (.step for STEP AP214, .igs for IGES Type 128)");
  b.add_input<decl::Bool>("Write File"_ustr).default_value(false).description("Enable to write the CAD file to disk during evaluation");
  b.add_output<decl::Bool>("Success"_ustr).description("True if the CAD file was written successfully");
}
static void exec_export_cad(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const std::string path = params.extract_input<std::string>("File Path"_ustr);
  const bool do_write = params.extract_input<bool>("Write File"_ustr);
  bool ok = false;
  if (do_write && gs.has_surface() && !path.empty()) {
    ok = export_cad_file(*gs.get_surface(), path);
  }
  params.set_output("Surface"_ustr, gs);
  params.set_output("Success"_ustr, ok);
}

static void register_surface_convert_io_nodes()
{
  reg_node("GeometryNodeSurfaceToMesh", "NURBS Surface to Mesh",
           "Watertight adaptive CAD or uniform UV tessellation from NURBS surfaces to Mesh", dec_to_mesh, exec_to_mesh);
  reg_node("GeometryNodeMeshToSurface", "NURBS Mesh to Surface",
           "Fit a smooth NURBS surface to a mesh via thin-plate spline least squares", dec_from_mesh, exec_from_mesh);
  reg_node("GeometryNodeSubDToSurface", "NURBS SubD to Surface",
           "Convert a quad/SubD control mesh into a joined bicubic NURBS B-Rep polysurface", dec_subd, exec_subd);
  reg_node("GeometryNodeSurfaceToCurves", "NURBS Surface to Curves",
           "Extract isocurves, control point grid lines, or boundary curves from a NURBS surface", dec_to_curves, exec_to_curves);
  reg_node("GeometryNodeImportCAD", "NURBS Import STEP / IGES",
           "Import exact NURBS surfaces directly from STEP (.step/.stp) or IGES (.igs/.iges) files", dec_import_cad, exec_import_cad);
  reg_node("GeometryNodeExportCAD", "NURBS Export CAD",
           "Export exact NURBS surfaces to STEP AP214 or IGES Type 128 files", dec_export_cad, exec_export_cad);
}
NOD_REGISTER_NODE(register_surface_convert_io_nodes)

}  // namespace blender::nodes::node_geo_surface_convert_io_cc
