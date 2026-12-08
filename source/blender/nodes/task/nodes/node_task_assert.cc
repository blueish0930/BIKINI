/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_assert_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Bool>("Condition"_ustr)
      .default_value(true)
      .description("Boolean condition that must evaluate to true for execution to continue");
  b.add_input<decl::String>("Message"_ustr)
      .default_value("Assertion failed")
      .description("Error message reported when Condition is false");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeAssert"_ustr);
  ntype.ui_name = "Assert";
  ntype.ui_description = "Fail task execution with Message if Condition is false";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_assert_cc
