/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_track_to_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform whose location is tracked");
  b.add_input<decl::Menu>("Track Axis"_ustr)
      .static_items(anu::constraint_axis_items)
      .default_value(MenuValue(int(ac::ConstraintAxis::PosY)))
      .description("Local bone axis pointed toward the target");
  b.add_input<decl::Menu>("Up Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(int(ac::ConstraintAxis3::Z)))
      .description("Local bone axis aligned with the world or target up direction");
  b.add_input<decl::Bool>("Target Z"_ustr)
      .default_value(false)
      .description("Use target's Z axis as up vector instead of world Z");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> target_field = params.extract_input<Field<float4x4>>("Target"_ustr);

  ac::TrackToParams p;
  p.track_axis = ac::ConstraintAxis(params.extract_input<MenuValue>("Track Axis"_ustr).value);
  p.up_axis = ac::ConstraintAxis3(params.extract_input<MenuValue>("Up Axis"_ustr).value);
  p.use_target_z = params.extract_input<bool>("Target Z"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float4x4> targets(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          nullptr,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::TrackToParams bp = p;
            bp.influence = inf;
            return ac::eval_track_to(owner, targets[bone_i], bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintTrackTo"_ustr);
  ntype.ui_name = "Track To Constraint";
  ntype.ui_description = "Aim a bone axis at a target while keeping an up axis upright";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_track_to_cc
