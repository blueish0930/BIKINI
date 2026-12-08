/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"

#include "GEO_armature_tools.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rig_doctor_cc {

namespace at = blender::geometry::armature_tools;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to validate and repair");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Fix Duplicate Names"_ustr)
      .default_value(true)
      .description("Ensure all bones have non-empty, unique names");
  b.add_input<decl::Bool>("Fix Cycles & Invalid Parents"_ustr)
      .default_value(true)
      .description("Break parent cycles and reset out-of-range or self-referencing parents");
  b.add_input<decl::Bool>("Fix Degenerate Transforms"_ustr)
      .default_value(true)
      .description("Repair non-finite, zero-length, collinear, or inverted bone transforms");
  b.add_input<decl::Float>("Min Bone Length"_ustr)
      .default_value(0.01f)
      .min(1e-5f)
      .subtype(PROP_DISTANCE)
      .description("Minimum allowed bone length when repairing degenerate transforms");
  b.add_input<decl::Bool>("Orthogonalize"_ustr)
      .default_value(true)
      .description("Re-orthogonalize bone transform axes into clean right-handed frames");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);

  at::RigDoctorParams doctor_params;
  doctor_params.fix_duplicate_names = params.extract_input<bool>("Fix Duplicate Names"_ustr);
  doctor_params.fix_cycles_and_invalid_parents = params.extract_input<bool>(
      "Fix Cycles & Invalid Parents"_ustr);
  doctor_params.fix_degenerate_transforms = params.extract_input<bool>(
      "Fix Degenerate Transforms"_ustr);
  doctor_params.min_bone_length = params.extract_input<float>("Min Bone Length"_ustr);
  doctor_params.orthogonalize = params.extract_input<bool>("Orthogonalize"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    at::rig_doctor(*armature, doctor_params);
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeRigDoctor"_ustr);
  ntype.ui_name = "Rig Doctor";
  ntype.ui_description =
      "Sanitize an armature into a valid, cycle-free, unique-named, orthogonalized skeleton";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rig_doctor_cc
