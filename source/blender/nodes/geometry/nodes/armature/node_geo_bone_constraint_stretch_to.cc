/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_stretch_to_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem volume_items[] = {
    {int(ac::StretchVolumeMode::XZ),
     "XZ",
     0,
     N_("XZ"),
     N_("Preserve volume by scaling both the X and Z axes")},
    {int(ac::StretchVolumeMode::X),
     "X",
     0,
     N_("X"),
     N_("Preserve volume by scaling only the X axis")},
    {int(ac::StretchVolumeMode::Z),
     "Z",
     0,
     N_("Z"),
     N_("Preserve volume by scaling only the Z axis")},
    {int(ac::StretchVolumeMode::None),
     "NONE",
     0,
     N_("None"),
     N_("Do not preserve volume when stretching")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem rotation_items[] = {
    {int(ac::StretchRotationMode::XZ),
     "XZ",
     0,
     N_("XZ"),
     N_("Rotate to align the Y axis using standard XZ axis tracking")},
    {int(ac::StretchRotationMode::Swing),
     "SWING",
     0,
     N_("Swing"),
     N_("Rotate using minimal-twist swing rotation toward the target")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Vector>("Target"_ustr)
      .subtype(PROP_TRANSLATION)
      .evaluated_geometry_field()
      .description("World-space target position to stretch toward");
  b.add_input<decl::Float>("Rest Length"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Original rest length (0 uses automatic bone rest length)");
  b.add_input<decl::Float>("Volume Variation"_ustr).default_value(1.0f).min(0.0f)
      .description("Strength of squash-and-stretch volume preservation");
  b.add_input<decl::Bool>("Use Volume Min"_ustr).default_value(false)
      .description("Clamp minimum squash/stretch cross-section scale");
  b.add_input<decl::Float>("Volume Min"_ustr).default_value(0.0f).min(0.0f)
      .description("Minimum cross-section scale multiplier");
  b.add_input<decl::Bool>("Use Volume Max"_ustr).default_value(false)
      .description("Clamp maximum squash/stretch cross-section scale");
  b.add_input<decl::Float>("Volume Max"_ustr).default_value(100.0f).min(0.0f)
      .description("Maximum cross-section scale multiplier");
  b.add_input<decl::Menu>("Maintain Volume"_ustr)
      .static_items(volume_items)
      .default_value(MenuValue(int(ac::StretchVolumeMode::XZ)))
      .description("Volume preservation axis mode during Stretch To");
  b.add_input<decl::Menu>("Rotation"_ustr)
      .static_items(rotation_items)
      .default_value(MenuValue(int(ac::StretchRotationMode::XZ)))
      .description("Rotation method used to aim the stretched bone toward the target");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float3> target_field = params.extract_input<Field<float3>>("Target"_ustr);

  ac::StretchToParams p;
  p.rest_length = params.extract_input<float>("Rest Length"_ustr);
  p.bulge = params.extract_input<float>("Volume Variation"_ustr);
  p.use_bulge_min = params.extract_input<bool>("Use Volume Min"_ustr);
  p.bulge_min = params.extract_input<float>("Volume Min"_ustr);
  p.use_bulge_max = params.extract_input<bool>("Use Volume Max"_ustr);
  p.bulge_max = params.extract_input<float>("Volume Max"_ustr);
  p.volume_mode = ac::StretchVolumeMode(
      params.extract_input<MenuValue>("Maintain Volume"_ustr).value);
  p.rotation_mode = ac::StretchRotationMode(
      params.extract_input<MenuValue>("Rotation"_ustr).value);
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
            ac::StretchToParams bp = p;
            bp.influence = inf;
            return ac::eval_stretch_to(owner, targets[bone_i], bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintStretchTo"_ustr);
  ntype.ui_name = "Stretch To Constraint";
  ntype.ui_description = "Aim and stretch bones toward a target position with volume preservation";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_stretch_to_cc
