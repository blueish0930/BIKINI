/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_copy_transforms_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem mix_items[] = {
    {int(ac::CopyTransformsMixMode::Replace),
     "REPLACE",
     0,
     N_("Replace"),
     N_("Replace the bone's original transform with the target transform")},
    {int(ac::CopyTransformsMixMode::BeforeFull),
     "BEFORE_FULL",
     0,
     N_("Before Original (Full)"),
     N_("Apply copied transform before original using full matrix multiplication")},
    {int(ac::CopyTransformsMixMode::AfterFull),
     "AFTER_FULL",
     0,
     N_("After Original (Full)"),
     N_("Apply copied transform after original using full matrix multiplication")},
    {int(ac::CopyTransformsMixMode::BeforeSplit),
     "BEFORE_SPLIT",
     0,
     N_("Before Original (Split Channels)"),
     N_("Apply location, rotation, and scale separately before the original transform")},
    {int(ac::CopyTransformsMixMode::AfterSplit),
     "AFTER_SPLIT",
     0,
     N_("After Original (Split Channels)"),
     N_("Apply location, rotation, and scale separately after the original transform")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform matrix to copy");
  b.add_input<decl::Menu>("Mix"_ustr)
      .static_items(mix_items)
      .default_value(MenuValue(int(ac::CopyTransformsMixMode::Replace)))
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

  ac::CopyTransformsParams p;
  p.mix_mode = ac::CopyTransformsMixMode(params.extract_input<MenuValue>("Mix"_ustr).value);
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
            ac::CopyTransformsParams bp = p;
            bp.influence = inf;
            const ac::TargetEvalContext tctx = anu::build_target_eval_context(
                targets[bone_i], target_customs[bone_i]);
            return ac::eval_copy_transforms(owner, tctx, bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintCopyTransforms"_ustr);
  ntype.ui_name = "Copy Transforms Constraint";
  ntype.ui_description = "Copy full transform from a target matrix to selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_copy_transforms_cc
