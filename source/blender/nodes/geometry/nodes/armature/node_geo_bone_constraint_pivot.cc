/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_pivot_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem rotation_range_items[] = {
    {int(ac::PivotRotationRange::Always),
     "ALWAYS_ACTIVE",
     0,
     N_("Always"),
     N_("Use the pivot point in every rotation")},
    {int(ac::PivotRotationRange::NegX),
     "NX",
     0,
     N_("-X Rotation"),
     N_("Use the pivot point in the negative rotation range around the X axis")},
    {int(ac::PivotRotationRange::NegY),
     "NY",
     0,
     N_("-Y Rotation"),
     N_("Use the pivot point in the negative rotation range around the Y axis")},
    {int(ac::PivotRotationRange::NegZ),
     "NZ",
     0,
     N_("-Z Rotation"),
     N_("Use the pivot point in the negative rotation range around the Z axis")},
    {int(ac::PivotRotationRange::PosX),
     "X",
     0,
     N_("X Rotation"),
     N_("Use the pivot point in the positive rotation range around the X axis")},
    {int(ac::PivotRotationRange::PosY),
     "Y",
     0,
     N_("Y Rotation"),
     N_("Use the pivot point in the positive rotation range around the Y axis")},
    {int(ac::PivotRotationRange::PosZ),
     "Z",
     0,
     N_("Z Rotation"),
     N_("Use the pivot point in the positive rotation range around the Z axis")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Matrix>("Target"_ustr)
      .evaluated_geometry_field()
      .description("Target transform defining the pivot point");
  b.add_input<decl::Vector>("Pivot Offset"_ustr)
      .subtype(PROP_TRANSLATION)
      .evaluated_geometry_field()
      .description("Offset of the rotation pivot relative to the target transform");
  b.add_input<decl::Menu>("Rotation Range"_ustr)
      .static_items(rotation_range_items)
      .default_value(MenuValue(int(ac::PivotRotationRange::Always)))
      .description("Angular condition controlling when the pivot constraint is active");
  b.add_input<decl::Bool>("Relative Location"_ustr).default_value(true)
      .description("Evaluate Pivot Offset relative to the bone's own location");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> target_field = params.extract_input<Field<float4x4>>("Target"_ustr);
  const Field<float3> offset_field = params.extract_input<Field<float3>>("Pivot Offset"_ustr);

  ac::PivotParams p;
  p.rotation_range = ac::PivotRotationRange(
      params.extract_input<MenuValue>("Rotation Range"_ustr).value);
  p.use_relative_location = params.extract_input<bool>("Relative Location"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float4x4> targets(n);
      Array<float3> offsets(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(target_field, targets.as_mutable_span());
        ev.add_with_destination(offset_field, offsets.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          nullptr,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::PivotParams bp = p;
            bp.offset = offsets[bone_i];
            bp.influence = inf;
            return ac::eval_pivot(owner, targets[bone_i], bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintPivot"_ustr);
  ntype.ui_name = "Pivot Constraint";
  ntype.ui_description = "Rotate bone locations around a target pivot point";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_pivot_cc
