/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_while_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  add_exec_output(b, "Loop Body"_ustr)
      .description("Execution flow repeated until Break executes or Max Iterations is reached");
  add_exec_output(b, "Completed"_ustr)
      .description("Execution flow run once after the While loop terminates");

  b.add_output<decl::Int>("Iteration"_ustr)
      .description("Zero-based index of the current iteration, or total iterations run on Completed");

  add_exec_input(b, "Exec"_ustr);
  add_exec_input(b, "Break"_ustr).description("Stop this active While loop and execute Completed");
  b.add_input<decl::Int>("Max Iterations"_ustr)
      .default_value(100)
      .min(0)
      .description("Safety cap limiting the maximum number of iterations");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeWhile"_ustr);
  ntype.ui_name = "While";
  ntype.ui_description = "Repeat Loop Body until the Break execution input is triggered, then continue via Completed";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_while_cc
