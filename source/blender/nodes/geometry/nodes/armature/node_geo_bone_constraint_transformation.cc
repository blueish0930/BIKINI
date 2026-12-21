/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_transformation_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem channel_items[] = {
    {int(ac::TransformChannel::Location),
     "LOCATION",
     0,
     N_("Location"),
     N_("Map translation values")},
    {int(ac::TransformChannel::Rotation),
     "ROTATION",
     0,
     N_("Rotation"),
     N_("Map Euler rotation values")},
    {int(ac::TransformChannel::Scale),
     "SCALE",
     0,
     N_("Scale"),
     N_("Map scale values")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem mix_items[] = {
    {int(ac::TransformMixMode::Replace),
     "REPLACE",
     0,
     N_("Replace"),
     N_("Replace the destination channel with the mapped transform values")},
    {int(ac::TransformMixMode::Add),
     "ADD",
     0,
     N_("Add"),
     N_("Add the mapped values to the bone's original transform channel")},
    {int(ac::TransformMixMode::Multiply),
     "MULTIPLY",
     0,
     N_("Multiply"),
     N_("Multiply the bone's original transform channel by the mapped values")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform whose channels drive the bone transform");
  b.add_input<decl::Menu>("Map From"_ustr)
      .static_items(channel_items)
      .default_value(MenuValue(int(ac::TransformChannel::Location)))
      .description("Source transform channel (Location, Rotation, or Scale) read from the target");
  b.add_input<decl::Vector>("From Min"_ustr).default_value(float3(0.0f))
      .description("Lower bound of the source channel range");
  b.add_input<decl::Vector>("From Max"_ustr).default_value(float3(1.0f))
      .description("Upper bound of the source channel range");
  b.add_input<decl::Menu>("Map To"_ustr)
      .static_items(channel_items)
      .default_value(MenuValue(int(ac::TransformChannel::Location)))
      .description("Destination transform channel written onto the constrained bone");
  b.add_input<decl::Vector>("To Min"_ustr).default_value(float3(0.0f))
      .description("Lower bound of the destination channel range");
  b.add_input<decl::Vector>("To Max"_ustr).default_value(float3(1.0f))
      .description("Upper bound of the destination channel range");
  b.add_input<decl::Menu>("X Source Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(0))
      .description("Source channel axis mapped to the destination X axis");
  b.add_input<decl::Menu>("Y Source Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(1))
      .description("Source channel axis mapped to the destination Y axis");
  b.add_input<decl::Menu>("Z Source Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(2))
      .description("Source channel axis mapped to the destination Z axis");
  b.add_input<decl::Bool>("Extrapolate"_ustr).default_value(false)
      .description("Allow values outside [From Min, From Max] to continue linearly");
  b.add_input<decl::Menu>("Mix"_ustr)
      .static_items(mix_items)
      .default_value(MenuValue(int(ac::TransformMixMode::Add)))
      .description("How the constrained transform is combined with the bone's original transform");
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
  const Field<float4x4> owner_custom_field = params.extract_input<Field<float4x4>>(
      "Owner Custom Space"_ustr);
  const Field<float4x4> target_custom_field = params.extract_input<Field<float4x4>>(
      "Target Custom Space"_ustr);

  ac::TransformationParams p;
  p.map_from = ac::TransformChannel(params.extract_input<MenuValue>("Map From"_ustr).value);
  p.from_min = params.extract_input<float3>("From Min"_ustr);
  p.from_max = params.extract_input<float3>("From Max"_ustr);
  p.map_to = ac::TransformChannel(params.extract_input<MenuValue>("Map To"_ustr).value);
  p.to_min = params.extract_input<float3>("To Min"_ustr);
  p.to_max = params.extract_input<float3>("To Max"_ustr);
  p.map_to_x_from = params.extract_input<MenuValue>("X Source Axis"_ustr).value;
  p.map_to_y_from = params.extract_input<MenuValue>("Y Source Axis"_ustr).value;
  p.map_to_z_from = params.extract_input<MenuValue>("Z Source Axis"_ustr).value;
  p.extrapolate = params.extract_input<bool>("Extrapolate"_ustr);
  p.mix_mode = ac::TransformMixMode(params.extract_input<MenuValue>("Mix"_ustr).value);
  p.owner_space = ac::ConstraintSpace(params.extract_input<MenuValue>("Owner Space"_ustr).value);
  p.target_space = ac::ConstraintSpace(params.extract_input<MenuValue>("Target Space"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float4x4> targets(n);
      Array<float4x4> target_customs(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.add_with_destination(target_custom_field, target_customs.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          &owner_custom_field,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::TransformationParams bp = p;
            bp.influence = inf;
            const ac::TargetEvalContext tctx = anu::build_target_eval_context(
                targets[bone_i], target_customs[bone_i]);
            return ac::eval_transformation(owner, tctx, bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintTransformation"_ustr);
  ntype.ui_name = "Transformation Constraint";
  ntype.ui_description = "Map one transform channel range of a target onto another bone channel";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_transformation_cc
