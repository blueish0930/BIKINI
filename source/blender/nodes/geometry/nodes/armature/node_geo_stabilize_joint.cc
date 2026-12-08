/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field_evaluation.hh"

#include "GEO_armature_tools.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_stabilize_joint_cc {

namespace at = blender::geometry::armature_tools;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry (typically inside a Simulation Zone)");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Bones to stabilize against floor sliding (e.g. foot bones)");
  b.add_input<decl::Float>("Speed Threshold"_ustr)
      .default_value(0.02f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Maximum frame-to-frame motion to engage contact lock");
  b.add_input<decl::Float>("Release Distance"_ustr)
      .default_value(0.15f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Distance the animated bone must drift from its lock point to release");
  b.add_input<decl::Float>("Floor Height"_ustr)
      .default_value(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Floor Z height in armature space");
  b.add_input<decl::Float>("Lock Height Tolerance"_ustr)
      .default_value(0.08f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Vertical tolerance around Floor Height within which contact lock can engage");
  b.add_input<decl::Bool>("Solve Leg IK"_ustr)
      .default_value(true)
      .description("Solve 2-bone analytical IK on the parent leg chain when a joint is locked");
  b.add_input<decl::Bool>("Reset"_ustr)
      .default_value(false)
      .description("Clear stored lock state attributes and reinitialize from the current pose");
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend weight of contact pinning");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);

  at::StabilizeJointParams stab_params;
  stab_params.speed_threshold = params.extract_input<float>("Speed Threshold"_ustr);
  stab_params.release_distance = params.extract_input<float>("Release Distance"_ustr);
  stab_params.floor_height = params.extract_input<float>("Floor Height"_ustr);
  stab_params.lock_height_tolerance = params.extract_input<float>("Lock Height Tolerance"_ustr);
  stab_params.solve_leg_ik = params.extract_input<bool>("Solve Leg IK"_ustr);
  stab_params.reset = params.extract_input<bool>("Reset"_ustr);
  stab_params.influence = params.extract_input<float>("Influence"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      const bke::ArmatureFieldContext context(*armature);
      fn::FieldEvaluator evaluator(context, n);
      evaluator.set_selection(selection_field);
      evaluator.evaluate();
      const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
      at::stabilize_joint(*armature, selection, stab_params);
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeStabilizeJoint"_ustr);
  ntype.ui_name = "Stabilize Joint";
  ntype.ui_description =
      "Lock slow near-floor joints in a Simulation Zone and solve parent leg IK to eliminate foot "
      "sliding";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_stabilize_joint_cc
