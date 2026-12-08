/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_shell_command_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("Command"_ustr)
      .default_value("")
      .description("Executable name, path, or full command line to invoke");
  b.add_input<decl::String>("Arguments"_ustr)
      .default_value("")
      .description("Additional command-line arguments passed to the executable");
  b.add_input<decl::String>("Working Directory"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description("Working directory for the subprocess (uses current directory if empty)");
  b.add_input<decl::Bool>("Use Shell"_ustr)
      .default_value(false)
      .description("Execute the command through the operating system shell");
  b.add_input<decl::Float>("Timeout"_ustr)
      .default_value(300.0f)
      .min(0.0f)
      .description("Maximum execution time in seconds before terminating the process (0 disables timeout)");
  b.add_input<decl::Bool>("Fail On Non-Zero"_ustr)
      .default_value(true)
      .description("Raise a task error if the command returns a non-zero exit code");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Int>("Exit Code"_ustr).description("Numeric exit status returned by the process");
  b.add_output<decl::String>("Stdout"_ustr).description("Captured standard output text");
  b.add_output<decl::String>("Stderr"_ustr).description("Captured standard error text");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeShellCommand"_ustr);
  ntype.ui_name = "Shell Command";
  ntype.ui_description = "Run an external CLI command asynchronously with stdout/stderr capture";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_shell_command_cc
