/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_child_of_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Virtual parent transform matrix");
  b.add_input<decl::Matrix>("Inverse Matrix"_ustr)
      .evaluated_geometry_field()
      .description("Offset inverse matrix (usually invert of target rest transform)");
  b.add_input<decl::Bool>("Location X"_ustr).default_value(true)
      .description("Inherit X axis translation from the parent target");
  b.add_input<decl::Bool>("Location Y"_ustr).default_value(true)
      .description("Inherit Y axis translation from the parent target");
  b.add_input<decl::Bool>("Location Z"_ustr).default_value(true)
      .description("Inherit Z axis translation from the parent target");
  b.add_input<decl::Bool>("Rotation X"_ustr).default_value(true)
      .description("Inherit X axis rotation from the parent target");
  b.add_input<decl::Bool>("Rotation Y"_ustr).default_value(true)
      .description("Inherit Y axis rotation from the parent target");
  b.add_input<decl::Bool>("Rotation Z"_ustr).default_value(true)
      .description("Inherit Z axis rotation from the parent target");
  b.add_input<decl::Bool>("Scale X"_ustr).default_value(true)
      .description("Inherit X axis scale from the parent target");
  b.add_input<decl::Bool>("Scale Y"_ustr).default_value(true)
      .description("Inherit Y axis scale from the parent target");
  b.add_input<decl::Bool>("Scale Z"_ustr).default_value(true)
      .description("Inherit Z axis scale from the parent target");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> target_field = params.extract_input<Field<float4x4>>("Target"_ustr);
  const Field<float4x4> inv_field = params.extract_input<Field<float4x4>>("Inverse Matrix"_ustr);

  ac::ChildOfParams p;
  p.use_loc_x = params.extract_input<bool>("Location X"_ustr);
  p.use_loc_y = params.extract_input<bool>("Location Y"_ustr);
  p.use_loc_z = params.extract_input<bool>("Location Z"_ustr);
  p.use_rot_x = params.extract_input<bool>("Rotation X"_ustr);
  p.use_rot_y = params.extract_input<bool>("Rotation Y"_ustr);
  p.use_rot_z = params.extract_input<bool>("Rotation Z"_ustr);
  p.use_scale_x = params.extract_input<bool>("Scale X"_ustr);
  p.use_scale_y = params.extract_input<bool>("Scale Y"_ustr);
  p.use_scale_z = params.extract_input<bool>("Scale Z"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float4x4> targets(n);
      Array<float4x4> inverses(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.add_with_destination(inv_field, inverses.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          nullptr,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::ChildOfParams bp = p;
            bp.inverse_matrix = inverses[bone_i];
            bp.influence = inf;
            return ac::eval_child_of(owner, targets[bone_i], bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintChildOf"_ustr);
  ntype.ui_name = "Child Of Constraint";
  ntype.ui_description = "Parent selected bones dynamically to a target transform";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_child_of_cc
