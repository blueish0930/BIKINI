/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_matrix.hh"

#include "BKE_armature_geometry.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_create_bone_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::String>("Name"_ustr)
      .default_value("Bone")
      .description("Name of the created bone");
  b.add_input<decl::Matrix>("Transform"_ustr)
      .description("Initial rest and world transform of the bone");
  b.add_input<decl::Float>("Length"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Length encoded into the bone transform axes");
  b.add_input<decl::Int>("Parent Index"_ustr)
      .default_value(-1)
      .min(-1)
      .description("Parent bone index (-1 for root)");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .description("Armature geometry containing the created bone");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  std::string name = params.extract_input<std::string>("Name"_ustr);
  const float4x4 transform = params.extract_input<float4x4>("Transform"_ustr);
  const float length = std::max(params.extract_input<float>("Length"_ustr), 1e-6f);
  const int parent_index = params.extract_input<int>("Parent Index"_ustr);

  const float4x4 bone_mat = transform * math::from_scale<float4x4>(float3(length));

  auto armature = std::make_unique<bke::ArmatureGeometry>();
  armature->add_bone(std::move(name), parent_index, bone_mat, bone_mat);

  params.set_output("Armature"_ustr, GeometrySet::from_armature(armature.release()));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeCreateBone"_ustr);
  ntype.ui_name = "Create Bone";
  ntype.ui_description = "Create a single-bone armature geometry";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_create_bone_cc
