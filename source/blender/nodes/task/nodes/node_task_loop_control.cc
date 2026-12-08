/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_loop_control_cc {

static const EnumPropertyItem action_items[] = {
    {0, "BREAK", 0, "BREAK", "Exit the innermost enclosing loop zone immediately"},
    {1, "CONTINUE", 0, "CONTINUE", "Skip the rest of this iteration and advance to the next"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Action"_ustr)
      .static_items(action_items)
      .default_value(MenuValue(0))
      .description("Loop control jump to perform when Condition is true (Break or Continue)");
  b.add_input<decl::Bool>("Condition"_ustr)
      .default_value(true)
      .description("Trigger Break or Continue when true, or fall through to Then when false");

  add_exec_output(b, "Then"_ustr)
      .description("Execution flow taken only when Condition is false");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeLoopControl"_ustr);
  ntype.ui_name = "Loop Control";
  ntype.ui_description = "Conditionally break out of or continue the innermost enclosing loop zone";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_loop_control_cc
