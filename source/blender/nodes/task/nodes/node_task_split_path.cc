/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_split_path_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::String>("Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description("Input file or directory path (supports Blender // relative paths)");

  b.add_output<decl::String>("Absolute Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Normalized absolute filesystem path");
  b.add_output<decl::String>("Directory"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Parent directory portion of the path");
  b.add_output<decl::String>("Filename"_ustr)
      .description("Final filename including its extension");
  b.add_output<decl::String>("Stem"_ustr)
      .description("Filename without the final extension");
  b.add_output<decl::String>("Extension"_ustr)
      .description("File extension including the leading dot");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSplitPath"_ustr);
  ntype.ui_name = "Split Path";
  ntype.ui_description =
      "Resolve a Blender relative or absolute file path into Directory, Filename, Stem, and "
      "Extension";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_split_path_cc
