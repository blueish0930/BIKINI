/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_input_bone_parent_index_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Int>("Parent Index"_ustr).structure_type(StructureType::Field)
      .description("Index of each bone's parent (-1 for root bones)");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  Field<int> field{AttributeFieldInput::get_field<int, "parent_index">()};
  params.set_output("Parent Index"_ustr, std::move(field));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeInputBoneParentIndex"_ustr);
  ntype.ui_name = "Bone Parent Index";
  ntype.ui_description = "Retrieve the parent bone index (-1 for root bones)";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_input_bone_parent_index_cc
