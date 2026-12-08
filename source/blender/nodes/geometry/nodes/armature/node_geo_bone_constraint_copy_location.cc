/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_copy_location_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform matrix to copy location from");
  b.add_input<decl::Bool>("X"_ustr).default_value(true)
      .description("Apply constraint along the X axis");
  b.add_input<decl::Bool>("Y"_ustr).default_value(true)
      .description("Apply constraint along the Y axis");
  b.add_input<decl::Bool>("Z"_ustr).default_value(true)
      .description("Apply constraint along the Z axis");
  b.add_input<decl::Bool>("Invert X"_ustr).default_value(false)
      .description("Invert the X axis contribution");
  b.add_input<decl::Bool>("Invert Y"_ustr).default_value(false)
      .description("Invert the Y axis contribution");
  b.add_input<decl::Bool>("Invert Z"_ustr).default_value(false)
      .description("Invert the Z axis contribution");
  b.add_input<decl::Bool>("Offset"_ustr).default_value(false)
      .description("Add the constrained transform as an offset onto the bone's existing transform");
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

  ac::CopyLocationParams p;
  p.use_x = params.extract_input<bool>("X"_ustr);
  p.use_y = params.extract_input<bool>("Y"_ustr);
  p.use_z = params.extract_input<bool>("Z"_ustr);
  p.invert_x = params.extract_input<bool>("Invert X"_ustr);
  p.invert_y = params.extract_input<bool>("Invert Y"_ustr);
  p.invert_z = params.extract_input<bool>("Invert Z"_ustr);
  p.use_offset = params.extract_input<bool>("Offset"_ustr);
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
            ac::CopyLocationParams bp = p;
            bp.influence = inf;
            const ac::TargetEvalContext tctx = anu::build_target_eval_context(
                targets[bone_i], target_customs[bone_i]);
            return ac::eval_copy_location(owner, tctx, bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintCopyLocation"_ustr);
  ntype.ui_name = "Copy Location Constraint";
  ntype.ui_description = "Copy location from a target transform to selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_copy_location_cc
