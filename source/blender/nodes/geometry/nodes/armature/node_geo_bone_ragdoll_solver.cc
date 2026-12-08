/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_ragdoll_dembones.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_bone_ragdoll_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  const auto &arm_in = b.add_input<decl::Geometry>("Armature"_ustr)
                           .supported_type(bke::GeometryComponent::Type::Armature)
                           .description("Armature state (connect inside a Simulation Zone)");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all({arm_in.index()})
      .align_with_previous()
      .description("Simulated armature with ragdoll state attributes on Bone domain");
  b.add_input<decl::Geometry>("Target Armature"_ustr)
      .supported_type(bke::GeometryComponent::Type::Armature)
      .description("Optional animated pose for pinned bones and active ragdoll drive");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({arm_in.index()})
      .description("Bones simulated by the ragdoll solver");
  b.add_input<decl::Bool>("Pin Selection"_ustr)
      .default_value(false)
      .evaluated_geometry_field({arm_in.index()})
      .description("Pinned bones follow the kinematic Target Armature pose");
  b.add_input<decl::Geometry>("Collider Geometry"_ustr)
      .supported_type(bke::GeometryComponent::Type::Mesh)
      .description("Optional collision mesh in armature space");
  b.add_input<decl::Float>("Floor Height"_ustr)
      .default_value(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Z height of the ground collision plane");
  b.add_input<decl::Bool>("Use Floor"_ustr)
      .default_value(true)
      .description("Collide bone capsules against the horizontal floor plane");
  b.add_input<decl::Float>("Capsule Radius"_ustr)
      .default_value(0.06f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field({arm_in.index()})
      .description("Collision capsule radius around each bone segment");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(1.0f)
      .description("Simulation time step in seconds");
  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(6)
      .min(1)
      .max(64)
      .description("XPBD constraint substeps per simulation frame");
  b.add_input<decl::Vector>("Gravity"_ustr)
      .default_value(float3(0.0f, 0.0f, -9.81f))
      .description("Gravitational acceleration vector in armature space");
  b.add_input<decl::Float>("Linear Damping"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .max(100.0f)
      .description("Linear velocity damping rate");
  b.add_input<decl::Float>("Angular Damping"_ustr)
      .default_value(0.15f)
      .min(0.0f)
      .max(100.0f)
      .description("Angular velocity damping rate");
  b.add_input<decl::Float>("Joint Limit Angle"_ustr)
      .default_value(float(65.0 * M_PI / 180.0))
      .min(0.0f)
      .max(float(M_PI))
      .subtype(PROP_ANGLE)
      .evaluated_geometry_field({arm_in.index()})
      .description("Maximum swing-twist cone angle relative to parent rest orientation");
  b.add_input<decl::Float>("Pose Stiffness"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .evaluated_geometry_field({arm_in.index()})
      .description("Active ragdoll spring stiffness driving bones toward Target Armature");
  b.add_input<decl::Bool>("Reset"_ustr)
      .default_value(false)
      .description("Reset simulation velocities and bone positions to Target/input pose");
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend factor between input pose and simulated ragdoll pose");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet armature_geo = params.extract_input<GeometrySet>("Armature"_ustr);
  const GeometrySet target_geo = params.extract_input<GeometrySet>("Target Armature"_ustr);
  const GeometrySet collider_geo = params.extract_input<GeometrySet>("Collider Geometry"_ustr);

  bke::ArmatureGeometry *armature = armature_geo.get_armature_for_write();
  if (armature == nullptr || armature->is_empty()) {
    params.set_output("Armature"_ustr, std::move(armature_geo));
    return;
  }

  const int bones_num = armature->bones_num();
  const bke::ArmatureFieldContext field_ctx(*armature);
  fn::FieldEvaluator evaluator(field_ctx, bones_num);
  evaluator.add(params.extract_input<Field<bool>>("Selection"_ustr));
  evaluator.add(params.extract_input<Field<bool>>("Pin Selection"_ustr));
  evaluator.add(params.extract_input<Field<float>>("Capsule Radius"_ustr));
  evaluator.add(params.extract_input<Field<float>>("Joint Limit Angle"_ustr));
  evaluator.add(params.extract_input<Field<float>>("Pose Stiffness"_ustr));
  evaluator.evaluate();

  geometry::BoneRagdollParams sim_params;
  sim_params.target_armature = target_geo.get_armature();
  sim_params.collider_mesh = collider_geo.get_mesh();
  sim_params.selection = evaluator.get_evaluated<bool>(0);
  sim_params.pin_selection = evaluator.get_evaluated<bool>(1);
  sim_params.capsule_radius = evaluator.get_evaluated<float>(2);
  sim_params.joint_limit_angle = evaluator.get_evaluated<float>(3);
  sim_params.pose_stiffness = evaluator.get_evaluated<float>(4);
  sim_params.use_floor = params.extract_input<bool>("Use Floor"_ustr);
  sim_params.floor_height = sim_params.use_floor ?
                                params.extract_input<float>("Floor Height"_ustr) :
                                0.0f;
  sim_params.delta_time = params.extract_input<float>("Delta Time"_ustr);
  sim_params.substeps = params.extract_input<int>("Substeps"_ustr);
  sim_params.gravity = params.extract_input<float3>("Gravity"_ustr);
  sim_params.linear_damping = params.extract_input<float>("Linear Damping"_ustr);
  sim_params.angular_damping = params.extract_input<float>("Angular Damping"_ustr);
  sim_params.reset = params.extract_input<bool>("Reset"_ustr);
  sim_params.influence = params.extract_input<float>("Influence"_ustr);

  geometry::solve_bone_ragdoll(*armature, sim_params);

  params.set_output("Armature"_ustr, std::move(armature_geo));
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  const bNodeSocket *use_floor_sock = node->input_by_identifier("Use Floor"_ustr);
  const bool show_floor = (use_floor_sock == nullptr) || (use_floor_sock->link != nullptr) ||
                          (static_cast<const bNodeSocketValueBoolean *>(
                               use_floor_sock->default_value)
                               ->value != 0);
  if (bNodeSocket *s = node->input_by_identifier("Floor Height"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_floor);
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneRagdollSolver"_ustr);
  ntype.ui_name = "Bone Ragdoll Solver";
  ntype.ui_description =
      "Simulate articulated XPBD rigid-body bone dynamics with swing-twist joint limits, active "
      "pose stiffness, floor contact, and BVH mesh capsule collision";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_ragdoll_solver_cc
