/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_locked_track_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Vector>("Target"_ustr)
      .subtype(PROP_TRANSLATION)
      .evaluated_geometry_field()
      .description("World-space target position to track");
  b.add_input<decl::Menu>("Track Axis"_ustr)
      .static_items(anu::constraint_axis_items)
      .default_value(MenuValue(int(ac::ConstraintAxis::PosY)))
      .description("Local bone axis pointed toward the target");
  b.add_input<decl::Menu>("Lock Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(int(ac::ConstraintAxis3::Z)))
      .description("Local bone axis kept fixed during Locked Track rotation");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float3> target_field = params.extract_input<Field<float3>>("Target"_ustr);

  ac::LockedTrackParams p;
  p.track_axis = ac::ConstraintAxis(params.extract_input<MenuValue>("Track Axis"_ustr).value);
  p.lock_axis = ac::ConstraintAxis3(params.extract_input<MenuValue>("Lock Axis"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float3> targets(n);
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
            ac::LockedTrackParams bp = p;
            bp.influence = inf;
            return ac::eval_locked_track(owner, targets[bone_i], bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintLockedTrack"_ustr);
  ntype.ui_name = "Locked Track Constraint";
  ntype.ui_description = "Rotate bones around a single locked axis to aim toward a target";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_locked_track_cc
