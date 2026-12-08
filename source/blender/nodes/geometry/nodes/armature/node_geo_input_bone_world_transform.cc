/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_input_bone_world_transform_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Matrix>("World Transform"_ustr).structure_type(StructureType::Field)
      .description("Current posed 4x4 transform matrix of each bone in armature space");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  Field<float4x4> field{AttributeFieldInput::get_field<float4x4, "world_transform">()};
  params.set_output("World Transform"_ustr, std::move(field));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeInputBoneWorldTransform"_ustr);
  ntype.ui_name = "Bone World Transform";
  ntype.ui_description = "Retrieve the posed world transform of each bone in armature space";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_input_bone_world_transform_cc
