/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_util.hh"
namespace blender::nodes::node_task_convert_object_cc {
static const EnumPropertyItem targets[] = {
  {0, "MESH", 0, "MESH", "Convert to mesh"},
  {1, "CURVE", 0, "CURVE", "Convert to curve"},
  {2, "POINTCLOUD", 0, "POINTCLOUD", "Convert to point cloud"},
  {0, nullptr, 0, nullptr, nullptr},
};
static void declare(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Object>("Objects"_ustr).structure_type(StructureType::List).description("Converted objects, which may have new object identities");
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr).structure_type(StructureType::List).optional_label().description("Objects to explicitly convert to another geometry type");
  b.add_input<decl::Menu>("Type"_ustr).static_items(targets).default_value(MenuValue(0)).description("Required geometry type after conversion");
}
static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeConvertObject"_ustr);
  ntype.ui_name = "Convert Object";
  ntype.ui_description = "Explicitly convert object geometry type using Blender's conversion operation";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node)
}
