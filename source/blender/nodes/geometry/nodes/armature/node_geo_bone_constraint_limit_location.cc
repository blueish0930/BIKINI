/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_limit_location_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Bool>("Use Min X"_ustr).default_value(false)
      .description("Enable lower bound clamping on the X axis");
  b.add_input<decl::Bool>("Use Min Y"_ustr).default_value(false)
      .description("Enable lower bound clamping on the Y axis");
  b.add_input<decl::Bool>("Use Min Z"_ustr).default_value(false)
      .description("Enable lower bound clamping on the Z axis");
  b.add_input<decl::Bool>("Use Max X"_ustr).default_value(false)
      .description("Enable upper bound clamping on the X axis");
  b.add_input<decl::Bool>("Use Max Y"_ustr).default_value(false)
      .description("Enable upper bound clamping on the Y axis");
  b.add_input<decl::Bool>("Use Max Z"_ustr).default_value(false)
      .description("Enable upper bound clamping on the Z axis");
  b.add_input<decl::Vector>("Min"_ustr).subtype(PROP_TRANSLATION)
      .description("Minimum allowed value for each axis");
  b.add_input<decl::Vector>("Max"_ustr).subtype(PROP_TRANSLATION)
      .description("Maximum allowed value for each axis");
  anu::add_owner_space_sockets(b);
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float4x4> owner_custom_field = params.extract_input<Field<float4x4>>(
      "Owner Custom Space"_ustr);

  ac::LimitLocationParams p;
  p.use_min_x = params.extract_input<bool>("Use Min X"_ustr);
  p.use_min_y = params.extract_input<bool>("Use Min Y"_ustr);
  p.use_min_z = params.extract_input<bool>("Use Min Z"_ustr);
  p.use_max_x = params.extract_input<bool>("Use Max X"_ustr);
  p.use_max_y = params.extract_input<bool>("Use Max Y"_ustr);
  p.use_max_z = params.extract_input<bool>("Use Max Z"_ustr);
  p.min_loc = params.extract_input<float3>("Min"_ustr);
  p.max_loc = params.extract_input<float3>("Max"_ustr);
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
          ac::LimitLocationParams bp = p;
          bp.influence = inf;
          return ac::eval_limit_location(owner, bp);
        });
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintLimitLocation"_ustr);
  ntype.ui_name = "Limit Location Constraint";
  ntype.ui_description = "Clamp bone locations within min/max bounds";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_limit_location_cc
