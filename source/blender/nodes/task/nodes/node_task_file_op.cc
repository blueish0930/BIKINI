/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_file_op_cc {

static const EnumPropertyItem operation_items[] = {
    {0, "COPY", 0, "COPY", "Copy file or directory"},
    {1, "MOVE", 0, "MOVE", "Move file or directory"},
    {2, "RENAME", 0, "RENAME", "Rename file or directory"},
    {3, "DELETE", 0, "DELETE", "Delete file or directory"},
    {4, "MKDIR", 0, "MKDIR", "Create directory (including parents)"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Operation"_ustr)
      .static_items(operation_items)
      .default_value(MenuValue(0))
      .description("Filesystem operation to perform");
  b.add_input<decl::String>("Source Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .usage_by_menu("Operation"_ustr, {0, 1, 2, 3})
      .description("Existing source file or directory path");
  b.add_input<decl::String>("Destination Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .usage_by_menu("Operation"_ustr, {0, 1, 2, 4})
      .description("Target file or directory path");
  b.add_input<decl::Bool>("Overwrite"_ustr)
      .default_value(true)
      .description("Overwrite existing files or directories at Destination Path");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("Result Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved destination path created or updated by the operation");
  b.add_output<decl::Bool>("Exists"_ustr)
      .description("Whether the resulting path exists on disk after the operation");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeFileOp"_ustr);
  ntype.ui_name = "File Operations";
  ntype.ui_description = "Copy, move, rename, delete files, or create directories";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_file_op_cc
