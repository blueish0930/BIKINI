/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_maintain_volume_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem mode_items[] = {
    {int(ac::MaintainVolumeMode::Strict),
     "STRICT",
     0,
     N_("Strict"),
     N_("Strictly preserve volume, overriding non-free axis scaling")},
    {int(ac::MaintainVolumeMode::Uniform),
     "UNIFORM",
     0,
     N_("Uniform"),
     N_("Preserve volume relative to uniform scale, passing through non-free axis deviations")},
    {int(ac::MaintainVolumeMode::SingleAxis),
     "SINGLE_AXIS",
     0,
     N_("Single Axis"),
     N_("Preserve volume when scaled only on the free axis, passing through non-free scaling")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Menu>("Free Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(int(ac::ConstraintAxis3::Y)))
      .description("Primary scaling axis whose change is compensated by the other two axes");
  b.add_input<decl::Float>("Volume"_ustr).default_value(1.0f).min(0.001f)
      .description("Target volume factor preserved during scaling");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(int(ac::MaintainVolumeMode::Strict)))
      .description("Operating mode for this node");
  anu::add_owner_space_sockets(b, ac::ConstraintSpace::Local);
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> owner_custom_field = params.extract_input<Field<float4x4>>(
      "Owner Custom Space"_ustr);

  ac::MaintainVolumeParams p;
  p.free_axis = ac::ConstraintAxis3(params.extract_input<MenuValue>("Free Axis"_ustr).value);
  p.volume = params.extract_input<float>("Volume"_ustr);
  p.mode = ac::MaintainVolumeMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  p.owner_space = ac::ConstraintSpace(params.extract_input<MenuValue>("Owner Space"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    anu::apply_per_bone_constraint(
        *armature,
        selection_field,
        influence_field,
        &owner_custom_field,
        propagate,
        [&](const int /*bone_i*/, const ac::BoneEvalContext &owner, const float inf) {
          ac::MaintainVolumeParams bp = p;
          bp.influence = inf;
          return ac::eval_maintain_volume(owner, bp);
        });
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintMaintainVolume"_ustr);
  ntype.ui_name = "Maintain Volume Constraint";
  ntype.ui_description = "Maintain constant bone volume by compensating non-free scale axes";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_maintain_volume_cc
