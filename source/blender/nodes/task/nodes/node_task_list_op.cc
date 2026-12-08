/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_list_op_cc {

NODE_STORAGE_FUNCS(NodeTaskListOp)

static const EnumPropertyItem operation_items[] = {
    {0, "LENGTH", 0, "LENGTH", "Return list length"},
    {1, "GET_ELEMENT", 0, "GET_ELEMENT", "Get element at Index"},
    {2, "SLICE", 0, "SLICE", "Slice list from Start to End"},
    {3, "CONCAT", 0, "CONCAT", "Concatenate List and List B"},
    {4, "UNIQUE", 0, "UNIQUE", "Remove duplicate items preserving order"},
    {5, "FILTER_PATTERN", 0, "FILTER_PATTERN", "Filter items using type-appropriate criteria"},
    {6, "REVERSE", 0, "REVERSE", "Reverse list order"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  eNodeSocketDatatype item_type = SOCK_STRING;
  if (const bNode *node = b.node_or_null()) {
    if (node->storage != nullptr) {
      const auto &storage = node_storage(*node);
      if (socket_type_supported_in_task_script(eNodeSocketDatatype(storage.item_socket_type))) {
        item_type = eNodeSocketDatatype(storage.item_socket_type);
      }
    }
  }

  b.add_input<decl::Menu>("Operation"_ustr)
      .static_items(operation_items)
      .default_value(MenuValue(0))
      .description("List operation to apply to the input list");
  b.add_input(item_type, "List"_ustr)
      .structure_type(StructureType::List)
      .description("Primary input list to inspect or transform");
  b.add_input(item_type, "List B"_ustr)
      .structure_type(StructureType::List)
      .usage_by_menu("Operation"_ustr, 3)
      .description("Second list appended to List when Operation is Concat");
  b.add_input<decl::Int>("Index"_ustr)
      .default_value(0)
      .usage_by_menu("Operation"_ustr, 1)
      .description("Zero-based element index (supports negative indexing)");
  b.add_input<decl::Int>("Start"_ustr)
      .default_value(0)
      .usage_by_menu("Operation"_ustr, 2)
      .description("Start index for list slicing");
  b.add_input<decl::Int>("End"_ustr)
      .default_value(-1)
      .usage_by_menu("Operation"_ustr, 2)
      .description("Exclusive end index for slicing (-1 selects through the end)");
  b.add_input<decl::String>("Pattern"_ustr)
      .default_value("*")
      .description("Glob wildcard pattern matched against strings or datablock names");
  b.add_input<decl::Int>("Min"_ustr, "Min Int"_ustr)
      .default_value(0)
      .description("Minimum inclusive integer value kept by Filter");
  b.add_input<decl::Int>("Max"_ustr, "Max Int"_ustr)
      .default_value(100)
      .description("Maximum inclusive integer value kept by Filter");
  b.add_input<decl::Float>("Min"_ustr, "Min Float"_ustr)
      .default_value(0.0f)
      .description("Minimum inclusive floating-point value kept by Filter");
  b.add_input<decl::Float>("Max"_ustr, "Max Float"_ustr)
      .default_value(1.0f)
      .description("Maximum inclusive floating-point value kept by Filter");
  b.add_input<decl::Bool>("Match Value"_ustr)
      .default_value(true)
      .description("Boolean value that items must equal to be kept by Filter");
  b.add_input<decl::Float>("Min Length"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .description("Minimum inclusive vector or color Euclidean length kept by Filter");
  b.add_input<decl::Float>("Max Length"_ustr)
      .default_value(1000.0f)
      .min(0.0f)
      .description("Maximum inclusive vector or color Euclidean length kept by Filter");
  b.add_input<decl::String>("Key Name"_ustr)
      .default_value("")
      .description("Required Bundle key name (empty keeps all non-empty Bundles)");

  b.add_output(item_type, "List"_ustr)
      .structure_type(StructureType::List)
      .description("Resulting transformed list");
  b.add_output(item_type, "Element"_ustr)
      .description("Single item retrieved at Index");
  b.add_output<decl::Int>("Length"_ustr)
      .description("Number of elements in the input list");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskListOp>(__func__);
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "item_type", UI_ITEM_NONE, IFACE_("Type"), ICON_NONE);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeListOp"_ustr);
  ntype.ui_name = "List Operations";
  ntype.ui_description = "Measure, index, slice, concatenate, deduplicate, filter, or reverse lists";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons = node_layout;
  bke::node_type_storage(ntype,
                         "NodeTaskListOp",
                         node_free_standard_storage<NodeTaskListOp>,
                         node_copy_standard_storage<NodeTaskListOp>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_list_op_cc
