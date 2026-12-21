/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_limit_distance_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem clamp_mode_items[] = {
    {int(ac::LimitDistanceMode::Inside),
     "INSIDE",
     0,
     N_("Inside"),
     N_("Keep the bone within the specified distance from the target")},
    {int(ac::LimitDistanceMode::Outside),
     "OUTSIDE",
     0,
     N_("Outside"),
     N_("Keep the bone outside the specified distance from the target")},
    {int(ac::LimitDistanceMode::OnSurface),
     "ONSURFACE",
     0,
     N_("On Surface"),
     N_("Constrain the bone to lie exactly on the surface of the distance sphere")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform whose position defines the distance sphere center");
  b.add_input<decl::Float>("Distance"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field()
      .description("Target distance limit or surface offset");
  b.add_input<decl::Menu>("Clamp Region"_ustr)
      .static_items(clamp_mode_items)
      .default_value(MenuValue(int(ac::LimitDistanceMode::Inside)))
      .description("Whether to keep the bone inside, outside, or exactly on the target sphere");
  anu::add_owner_space_sockets(b);
  anu::add_target_space_sockets(b);
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> target_field = params.extract_input<Field<float4x4>>("Target"_ustr);
  const Field<float> distance_field = params.extract_input<Field<float>>("Distance"_ustr);
  const Field<float4x4> owner_custom_field = params.extract_input<Field<float4x4>>(
      "Owner Custom Space"_ustr);
  const Field<float4x4> target_custom_field = params.extract_input<Field<float4x4>>(
      "Target Custom Space"_ustr);

  ac::LimitDistanceParams p;
  p.clamp_mode = ac::LimitDistanceMode(params.extract_input<MenuValue>("Clamp Region"_ustr).value);
  p.owner_space = ac::ConstraintSpace(params.extract_input<MenuValue>("Owner Space"_ustr).value);
  p.target_space = ac::ConstraintSpace(params.extract_input<MenuValue>("Target Space"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float4x4> targets(n);
      Array<float4x4> target_customs(n);
      Array<float> distances(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.add_with_destination(target_custom_field, target_customs.as_mutable_span());
        ev.add_with_destination(distance_field, distances.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          &owner_custom_field,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::LimitDistanceParams bp = p;
            bp.distance = distances[bone_i];
            bp.influence = inf;
            const ac::TargetEvalContext tctx = anu::build_target_eval_context(
                targets[bone_i], target_customs[bone_i]);
            return ac::eval_limit_distance(owner, tctx, bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintLimitDistance"_ustr);
  ntype.ui_name = "Limit Distance Constraint";
  ntype.ui_description = "Constrain bone distance relative to a target position";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_limit_distance_cc
