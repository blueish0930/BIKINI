/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_set_parent_cc {

static const EnumPropertyItem mode_items[] = {
    {0, "SET", 0, "SET", "Parent Children to Parent"},
    {1, "CLEAR", 0, "CLEAR", "Clear parenting on Children"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Children"_ustr)
      .structure_type(StructureType::List)
      .description("Child objects whose parent relationship will be updated");
  b.add_input<decl::Object>("Parent"_ustr)
      .description("Target parent object when Mode is Set");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(0))
      .description("Choose whether to assign Parent or clear parenting");
  b.add_input<decl::Bool>("Keep Transform"_ustr)
      .default_value(true)
      .description("Preserve each child object's world-space transform");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSetParent"_ustr);
  ntype.ui_name = "Set Parent";
  ntype.ui_description = "Set or clear parent-child relationships on objects";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_set_parent_cc
