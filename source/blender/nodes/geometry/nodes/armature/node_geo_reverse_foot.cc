/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <string>

#include "BLI_math_constants.hh"

#include "BKE_armature_geometry.hh"

#include "GEO_armature_tools.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_reverse_foot_cc {

namespace at = blender::geometry::armature_tools;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to apply reverse-foot roll control to");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::String>("Foot Bone"_ustr)
      .description("Name of the foot bone driven by the reverse-foot hierarchy");
  b.add_input<decl::String>("Toe Bone"_ustr)
      .description("Optional name of the toe bone (defaults to first child of Foot Bone)");
  b.add_input<decl::Vector>("Heel Pivot"_ustr)
      .default_value(float3(0.0f, -0.05f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("Heel roll pivot offset in local foot space from the foot head");
  b.add_input<decl::Vector>("Toe Pivot"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("Toe tip roll pivot offset in local foot space from the toe tail");
  b.add_input<decl::Float>("Foot Roll"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Foot roll angle (negative = heel roll, positive = ball/toe roll)");
  b.add_input<decl::Float>("Toe Break Angle"_ustr)
      .default_value(float(30.0 * M_PI / 180.0))
      .min(0.0f)
      .subtype(PROP_ANGLE)
      .description("Positive roll angle at which weight transfers from ball to toe tip");
  b.add_input<decl::Float>("Foot Bank"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Left/right banking tilt around the foot forward axis");
  b.add_input<decl::Float>("Toe Raise"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .description("Independent toe lift angle around the ball pivot");
  b.add_input<decl::Bool>("Solve Leg IK"_ustr)
      .default_value(true)
      .description("Automatically solve 2-bone analytical IK on the parent leg chain");
  b.add_input<decl::Vector>("Pole Target"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .description("Knee pole target position in armature space when Use Pole Target is enabled");
  b.add_input<decl::Bool>("Use Pole Target"_ustr)
      .default_value(false)
      .description("Use Pole Target to control the leg IK bend plane");
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend weight of the reverse-foot rig");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);

  at::ReverseFootParams rf_params;
  rf_params.foot_bone = params.extract_input<std::string>("Foot Bone"_ustr);
  rf_params.toe_bone = params.extract_input<std::string>("Toe Bone"_ustr);
  rf_params.heel_pivot = params.extract_input<float3>("Heel Pivot"_ustr);
  rf_params.toe_pivot = params.extract_input<float3>("Toe Pivot"_ustr);
  rf_params.foot_roll = params.extract_input<float>("Foot Roll"_ustr);
  rf_params.toe_break_angle = params.extract_input<float>("Toe Break Angle"_ustr);
  rf_params.foot_bank = params.extract_input<float>("Foot Bank"_ustr);
  rf_params.toe_raise = params.extract_input<float>("Toe Raise"_ustr);
  rf_params.solve_leg_ik = params.extract_input<bool>("Solve Leg IK"_ustr);
  rf_params.pole_target = params.extract_input<float3>("Pole Target"_ustr);
  rf_params.use_pole_target = params.extract_input<bool>("Use Pole Target"_ustr);
  rf_params.influence = params.extract_input<float>("Influence"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    if (!at::reverse_foot(*armature, rf_params) && !rf_params.foot_bone.empty()) {
      params.error_message_add(NodeWarningType::Info, TIP_("Foot bone not found in armature"));
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeReverseFoot"_ustr);
  ntype.ui_name = "Reverse Foot";
  ntype.ui_description =
      "Evaluate a classic reverse-foot roll hierarchy with optional 2-bone leg IK";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_reverse_foot_cc
