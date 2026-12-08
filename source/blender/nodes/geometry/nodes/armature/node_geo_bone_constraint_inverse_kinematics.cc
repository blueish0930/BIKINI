/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_inverse_kinematics_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("World-space IK target transform");
  b.add_input<decl::Int>("Chain Length"_ustr)
      .default_value(2)
      .min(0)
      .description("Number of bones in the IK chain (0 = full chain to root)");
  b.add_input<decl::Int>("Iterations"_ustr).default_value(64).min(1).max(2000)
      .description("Maximum number of solver iterations per evaluation");
  b.add_input<decl::Float>("Tolerance"_ustr).default_value(1e-4f).min(1e-6f)
      .description("Convergence distance threshold at which the solver stops early");
  b.add_input<decl::Bool>("Use Tail"_ustr).default_value(true)
      .description("Target the bone tail position instead of the bone head");
  b.add_input<decl::Bool>("Use Rotation"_ustr).default_value(false)
      .description("Also match the target rotation in addition to position");
  b.add_input<decl::Float>("Position Weight"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Weight controlling how strongly the effector tracks the target position");
  b.add_input<decl::Float>("Rotation Weight"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Weight controlling how strongly the effector tracks the target rotation");
  b.add_input<decl::Bool>("Use Pole Target"_ustr).default_value(false)
      .description("Enable pole target aiming for the IK chain bend plane");
  b.add_input<decl::Vector>("Pole Target"_ustr)
      .subtype(PROP_TRANSLATION)
      .evaluated_geometry_field()
      .description("World-space position controlling the IK chain bend direction");
  b.add_input<decl::Float>("Pole Angle"_ustr).default_value(0.0f).subtype(PROP_ANGLE)
      .description("Roll angle around the chain axis when using a pole target");
  b.add_input<decl::Bool>("Use Stretch"_ustr).default_value(false)
      .description("Allow bones in the IK chain to stretch toward distant targets");
  b.add_input<decl::Float>("Stretch"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Maximum stretch weight allowed for each bone in the IK chain");
  b.add_input<decl::Bool>("Use Limits"_ustr).default_value(false)
      .description("Enforce bone angular limits during IK solving");
  b.add_input<decl::Vector>("Limit Min"_ustr)
      .default_value(float3(-3.14159265f))
      .subtype(PROP_EULER)
      .description("Minimum angular limit for each axis");
  b.add_input<decl::Vector>("Limit Max"_ustr)
      .default_value(float3(3.14159265f))
      .subtype(PROP_EULER)
      .description("Maximum angular limit for each axis");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> target_field = params.extract_input<Field<float4x4>>("Target"_ustr);
  const Field<float3> pole_field = params.extract_input<Field<float3>>("Pole Target"_ustr);

  ac::InverseKinematicsParams p;
  p.chain_length = params.extract_input<int>("Chain Length"_ustr);
  p.iterations = params.extract_input<int>("Iterations"_ustr);
  p.tolerance = params.extract_input<float>("Tolerance"_ustr);
  p.use_tail = params.extract_input<bool>("Use Tail"_ustr);
  p.use_rotation = params.extract_input<bool>("Use Rotation"_ustr);
  p.weight_position = params.extract_input<float>("Position Weight"_ustr);
  p.weight_rotation = params.extract_input<float>("Rotation Weight"_ustr);
  p.use_pole = params.extract_input<bool>("Use Pole Target"_ustr);
  p.pole_angle = params.extract_input<float>("Pole Angle"_ustr);
  p.use_stretch = params.extract_input<bool>("Use Stretch"_ustr);
  p.stretch_factor = params.extract_input<float>("Stretch"_ustr);
  p.use_limits = params.extract_input<bool>("Use Limits"_ustr);
  p.limit_min = params.extract_input<float3>("Limit Min"_ustr);
  p.limit_max = params.extract_input<float3>("Limit Max"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<bool> selection(n);
      Array<float> influence(n);
      Array<float4x4> targets(n);
      Array<float3> poles(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(selection_field, selection.as_mutable_span());
        ev.add_with_destination(influence_field, influence.as_mutable_span());
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.add_with_destination(pole_field, poles.as_mutable_span());
        ev.evaluate();
      }

      const Span<int> topo = armature->topological_order();
      for (const int tip_i : topo) {
        if (!selection[tip_i] || influence[tip_i] <= 0.0f) {
          continue;
        }
        const Vector<int> chain = anu::collect_bone_chain(*armature, tip_i, p.chain_length);
        if (chain.is_empty()) {
          continue;
        }

        const int cn = int(chain.size());
        Array<float4x4> old_world(cn);
        Array<float4x4> cur_world(cn);
        Array<float4x4> cur_rest(cn);
        const Span<float4x4> worlds = armature->world_transforms();
        const Span<float4x4> rests = armature->rest_transforms();
        for (int i = 0; i < cn; i++) {
          old_world[i] = worlds[chain[i]];
          cur_world[i] = worlds[chain[i]];
          cur_rest[i] = rests[chain[i]];
        }

        ac::InverseKinematicsParams bp = p;
        bp.influence = influence[tip_i];
        bp.pole_target = poles[tip_i];
        ac::eval_inverse_kinematics_chain(
            cur_world.as_mutable_span(), cur_rest.as_span(), targets[tip_i], bp);

        anu::apply_solved_chain_to_armature(
            *armature, chain.as_span(), old_world.as_span(), cur_world.as_span(), propagate);
      }
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintInverseKinematics"_ustr);
  ntype.ui_name = "Inverse Kinematics Constraint";
  ntype.ui_description = "Solve Inverse Kinematics (IK) for selected tip bones and their chains";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_inverse_kinematics_cc
