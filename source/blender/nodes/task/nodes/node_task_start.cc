/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_start_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Then"_ustr).description("Initial execution flow output starting the pipeline");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeStart"_ustr);
  ntype.ui_name = "Task Begin";
  ntype.ui_description = "Entry point for explicit Task Editor execution";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_start_cc
