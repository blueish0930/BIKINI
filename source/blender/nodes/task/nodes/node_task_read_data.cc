/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_read_data_cc {

static const EnumPropertyItem source_items[] = {
    {0, "FILE", 0, "FILE", "Read JSON or CSV content from a file on disk"},
    {1, "INLINE", 0, "INLINE", "Parse JSON or CSV directly from Inline Text"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem format_items[] = {
    {0, "AUTO", 0, "AUTO", "Detect JSON or CSV from extension or content"},
    {1, "JSON", 0, "JSON", "Parse as JSON"},
    {2, "CSV", 0, "CSV", "Parse as CSV table"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Source"_ustr)
      .static_items(source_items)
      .default_value(MenuValue(0))
      .description("Choose whether to read data from a file path or inline text");
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description("Path to the JSON or CSV file to read");
  b.add_input<decl::Menu>("Format"_ustr)
      .static_items(format_items)
      .default_value(MenuValue(0))
      .description("Data format used to parse the input");
  b.add_input<decl::String>("Inline Text"_ustr)
      .default_value("")
      .description("Raw JSON or CSV text to parse when Source is Inline");

  b.add_output<decl::Bundle>("Bundles"_ustr)
      .structure_type(StructureType::List)
      .description("List of parsed records as Bundles (JSON array items or CSV rows)");
  b.add_output<decl::Bundle>("Root Bundle"_ustr)
      .description("Top-level parsed JSON object as a Bundle");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeReadData"_ustr);
  ntype.ui_name = "Read JSON / CSV";
  ntype.ui_description = "Read a JSON or CSV file (or inline text) into a list of Bundles";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_read_data_cc
