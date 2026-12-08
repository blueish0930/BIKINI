/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_range_cc {

static const EnumPropertyItem data_type_items[] = {
    {0, "INT", 0, "INT", "Generate integer sequence"},
    {1, "FLOAT", 0, "FLOAT", "Generate floating-point sequence"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Data Type"_ustr)
      .static_items(data_type_items)
      .default_value(MenuValue(0))
      .description("Choose whether to generate an integer or floating-point sequence");
  b.add_input<decl::Int>("Start"_ustr, "Start Int"_ustr)
      .default_value(0)
      .description("First integer value of the generated range");
  b.add_input<decl::Int>("Stop"_ustr, "Stop Int"_ustr)
      .default_value(10)
      .description("Integer upper or lower bound where the sequence stops");
  b.add_input<decl::Int>("Step"_ustr, "Step Int"_ustr)
      .default_value(1)
      .description("Integer increment between consecutive values");
  b.add_input<decl::Float>("Start"_ustr, "Start Float"_ustr)
      .default_value(0.0f)
      .description("First floating-point value of the generated range");
  b.add_input<decl::Float>("Stop"_ustr, "Stop Float"_ustr)
      .default_value(10.0f)
      .description("Floating-point upper or lower bound where the sequence stops");
  b.add_input<decl::Float>("Step"_ustr, "Step Float"_ustr)
      .default_value(1.0f)
      .description("Floating-point increment between consecutive values");
  b.add_input<decl::Bool>("Inclusive"_ustr)
      .default_value(false)
      .description("Include the Stop value when it falls on a step boundary");

  b.add_output<decl::Int>("Ints"_ustr)
      .structure_type(StructureType::List)
      .description("Generated list of integer values");
  b.add_output<decl::Float>("Floats"_ustr)
      .structure_type(StructureType::List)
      .description("Generated list of floating-point values");
  b.add_output<decl::Int>("Count"_ustr)
      .description("Total number of generated values");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeRange"_ustr);
  ntype.ui_name = "Range";
  ntype.ui_description = "Generate a numeric sequence of integers and floats";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_range_cc
