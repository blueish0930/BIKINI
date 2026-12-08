/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_log_cc {

static const EnumPropertyItem level_items[] = {
    {0, "INFO", 0, "INFO", "Informational message"},
    {1, "WARNING", 0, "WARNING", "Warning message"},
    {2, "ERROR", 0, "ERROR", "Error message"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Level"_ustr)
      .static_items(level_items)
      .default_value(MenuValue(0))
      .description("Severity level of the log entry (Info, Warning, or Error)");
  b.add_input<decl::String>("Message"_ustr)
      .default_value("")
      .description("Text message recorded to the Task Editor log");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeLog"_ustr);
  ntype.ui_name = "Log Message";
  ntype.ui_description = "Emit a structured message to the Task Editor log";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_log_cc
