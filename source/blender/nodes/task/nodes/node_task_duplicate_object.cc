/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_duplicate_object_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Scene objects to duplicate");
  b.add_input<decl::Bool>("Linked"_ustr)
      .default_value(false)
      .description("Share object data datablocks instead of creating independent copies");
  b.add_input<decl::Collection>("Collection"_ustr)
      .description("Optional target collection for duplicated objects (defaults to source collections)");
  b.add_input<decl::String>("Name Suffix"_ustr)
      .default_value("_copy")
      .description("Suffix appended to each duplicated object name when non-empty");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("List of newly duplicated scene objects");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeDuplicateObject"_ustr);
  ntype.ui_name = "Duplicate Object";
  ntype.ui_description = "Duplicate one or more scene objects with optional linked data and suffix";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_duplicate_object_cc
