/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_save_blend_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description("Destination .blend file path (empty saves to the current file path)");
  b.add_input<decl::Bool>("Save Copy"_ustr)
      .default_value(true)
      .description("Write a copy without changing the currently open .blend file path");
  b.add_input<decl::Bool>("Compress"_ustr)
      .default_value(false)
      .description("Compress the saved .blend file using Zstandard compression");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved path of the saved .blend file");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSaveBlend"_ustr);
  ntype.ui_name = "Save Blend";
  ntype.ui_description = "Save the current .blend file or write a copy to disk";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_save_blend_cc
