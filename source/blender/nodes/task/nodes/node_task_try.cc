/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_try_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  add_exec_output(b, "Body"_ustr)
      .description("Protected execution flow evaluated inside the Try block");
  add_exec_output(b, "Then"_ustr)
      .description("Execution flow continued when Body completes without error");
  add_exec_output(b, "On Error"_ustr)
      .description("Recovery execution flow taken when Body raises an error");
  b.add_output<decl::String>("Error"_ustr)
      .description("Error message captured when Body fails");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeTry"_ustr);
  ntype.ui_name = "Try / On Error";
  ntype.ui_description = "Run Body subgraph and catch failures into On Error and Error message";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_try_cc
