/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_write_data_cc {

static const EnumPropertyItem format_items[] = {
    {0, "JSON", 0, "JSON", "Serialize a Bundle or Rows list as UTF-8 JSON"},
    {1, "CSV", 0, "CSV", "Write a list of Bundles as a delimited CSV table"},
    {2, "TEXT", 0, "TEXT", "Write raw UTF-8 text to disk"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("//output/data.json")
      .description("Destination file path (supports Blender // relative paths)");
  b.add_input<decl::Menu>("Format"_ustr)
      .static_items(format_items)
      .default_value(MenuValue(0))
      .description("Output file serialization format (JSON, CSV, or Text)");
  b.add_input<decl::Bundle>("Bundle"_ustr)
      .description("Root Bundle serialized as a JSON object");
  b.add_input<decl::Bundle>("Rows"_ustr)
      .structure_type(StructureType::List)
      .description("List of record Bundles written as a JSON array or CSV rows");
  b.add_input<decl::String>("Text"_ustr)
      .default_value("")
      .description("Plain text content written when Format is Text");
  b.add_input<decl::Int>("Indent"_ustr)
      .default_value(2)
      .min(0)
      .max(8)
      .description("Number of indentation spaces for formatted JSON output (0 writes compact JSON)");
  b.add_input<decl::String>("Delimiter"_ustr)
      .default_value(",")
      .description("Single-character column delimiter for CSV output");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved filesystem path written to disk");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeWriteData"_ustr);
  ntype.ui_name = "Write Data";
  ntype.ui_description = "Write JSON, CSV, or plain text reports and manifests to disk";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_write_data_cc
