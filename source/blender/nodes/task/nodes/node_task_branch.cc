/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_branch_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Bool>("Condition"_ustr)
      .default_value(true)
      .description("Boolean condition selecting between the True and False execution branches");
  add_exec_output(b, "True"_ustr).description("Execution flow taken when Condition is true");
  add_exec_output(b, "False"_ustr).description("Execution flow taken when Condition is false");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeBranch"_ustr);
  ntype.ui_name = "Branch";
  ntype.ui_description = "Route execution to True or False based on Condition";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_branch_cc
