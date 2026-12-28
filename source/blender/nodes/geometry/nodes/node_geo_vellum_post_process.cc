/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GEO_deformable_solver.hh"
#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_post_process_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Simulated Vellum cloth or tetrahedral softbody cage mesh");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Post-processed deformable surface mesh");

  b.add_input<decl::Bool>("Cage Deform"_ustr)
      .default_value(false)
      .description("Transfer deformation from a simulated softbody cage to a high-res Render Mesh");
  b.add_input<decl::Geometry>("Render Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .usage_by_bool("Cage Deform"_ustr, true)
      .description("High-resolution surface mesh driven by the simulated tetrahedral cage");
  b.add_input<decl::Int>("Detangle Iterations"_ustr)
      .default_value(0)
      .min(0)
      .max(20)
      .description("Normal-direction surface detangle polish iterations removing sharp micro-pokes");
  b.add_input<decl::Int>("Smooth Iterations"_ustr)
      .default_value(0)
      .min(0)
      .max(50)
      .description("Number of volume-preserving Taubin smoothing iterations");
  b.add_input<decl::Float>("Thickness Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Normal-direction thickness offset or shell extrusion thickness");
  b.add_input<decl::Bool>("Solidify Shell"_ustr)
      .default_value(false)
      .description("Extrude Thickness Offset into a double-sided solidified cloth shell");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet sim_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  const GeometrySet render_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Render Mesh"_ustr));

  geometry::DeformablePostProcessOptions opts;
  opts.apply_cage_deform = params.extract_input<bool>("Cage Deform"_ustr);
  opts.detangle_iterations = std::max(params.extract_input<int>("Detangle Iterations"_ustr), 0);
  opts.smooth_iterations = std::max(params.extract_input<int>("Smooth Iterations"_ustr), 0);
  opts.thickness_extrude = params.extract_input<float>("Thickness Offset"_ustr);
  opts.solidify_shell = params.extract_input<bool>("Solidify Shell"_ustr);
  opts.recompute_normals = true;

  params.set_output("Geometry"_ustr, geometry::deformable_post_process(sim_geo, render_geo, opts));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumPostProcess"_ustr);
  ntype.ui_name = "Vellum Post-Process";
  ntype.ui_description =
      "Deform a high-resolution render mesh from a simulated Vellum cage, apply Taubin smoothing, "
      "or offset shell thickness";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_post_process_cc
