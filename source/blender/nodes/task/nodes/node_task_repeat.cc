/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_repeat_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  add_exec_output(b, "Loop Body"_ustr)
      .description("Execution flow run once for each iteration");
  add_exec_output(b, "Completed"_ustr)
      .description("Execution flow run once after all iterations finish");

  b.add_output<decl::Int>("Index"_ustr).description("Zero-based index of the current iteration");

  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(3)
      .min(0)
      .description("Number of times to execute Loop Body");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeRepeat"_ustr);
  ntype.ui_name = "Repeat";
  ntype.ui_description = "Execute Loop Body a fixed number of iterations, then continue via Completed";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_repeat_cc
