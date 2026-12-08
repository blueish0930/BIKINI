/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_find_files_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::String>("Directory"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("//")
      .description("Root directory path to search (supports Blender // relative paths)");
  b.add_input<decl::String>("Pattern"_ustr)
      .default_value("*")
      .description("Glob wildcard filename pattern such as *.obj or *.png");
  b.add_input<decl::Bool>("Recursive"_ustr)
      .default_value(true)
      .description("Search subdirectories recursively");
  b.add_input<decl::Bool>("Sort"_ustr)
      .default_value(true)
      .description("Sort matched file paths alphabetically");

  b.add_output<decl::String>("Paths"_ustr)
      .subtype(PROP_FILEPATH)
      .structure_type(StructureType::List)
      .description("List of matching file paths");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeFindFiles"_ustr);
  ntype.ui_name = "Find Files";
  ntype.ui_description = "Scan a directory with glob pattern and output matching file paths";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_find_files_cc
