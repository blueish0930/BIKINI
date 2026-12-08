/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_foreach_cc {

NODE_STORAGE_FUNCS(NodeTaskForEachInput)

static const EnumPropertyItem execution_mode_items[] = {
    {0, "SEQUENTIAL", 0, "SEQUENTIAL", "Run work items sequentially in this process"},
    {1,
     "PARALLEL_SUBPROCESS",
     0,
     "PARALLEL_SUBPROCESS",
     "Snapshot the .blend and run work items across background Blender subprocesses"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem error_policy_items[] = {
    {0,
     "CONTINUE",
     0,
     "CONTINUE",
     "Mark failed work items red and continue processing remaining items"},
    {1, "ABORT", 0, "ABORT", "Abort the loop immediately when any work item fails"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem cache_mode_items[] = {
    {0, "OFF", 0, "OFF", "Always execute every work item"},
    {1,
     "HASH_OUTPUT",
     0,
     "HASH_OUTPUT",
     "Skip work items whose input hash and disk output match the cache"},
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

  b.use_custom_socket_order();
  b.allow_any_socket_order();

  add_exec_output(b, "Loop Body"_ustr)
      .description("Execution flow run once for each work item in List");
  add_exec_output(b, "Completed"_ustr)
      .description("Execution flow run once after all work items finish");

  b.add_output(item_type, "Element"_ustr).description("Current work item for this iteration");
  b.add_output<decl::Int>("Index"_ustr).description("Zero-based index of the current work item");
  b.add_output<decl::Int>("Failed"_ustr).description("Number of work items that failed");

  b.add_default_layout();

  add_exec_input(b, "Exec"_ustr);
  b.add_input(item_type, "List"_ustr)
      .structure_type(StructureType::List)
      .description("List of work items to iterate over");
  b.add_input<decl::Menu>("Execution Mode"_ustr)
      .static_items(execution_mode_items)
      .default_value(MenuValue(0))
      .description("Execute work items sequentially in-process or across background subprocesses");
  b.add_input<decl::Int>("Max Workers"_ustr)
      .default_value(4)
      .min(1)
      .max(64)
      .description("Maximum number of concurrent background Blender worker processes");
  b.add_input<decl::Menu>("Error Policy"_ustr)
      .static_items(error_policy_items)
      .default_value(MenuValue(0))
      .description("Whether to continue processing remaining items or abort on failure");
  b.add_input<decl::Menu>("Cache Mode"_ustr)
      .static_items(cache_mode_items)
      .default_value(MenuValue(0))
      .description("Optional disk hash caching to skip unchanged work items");
  b.add_input<decl::String>("Cache Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description(
          "Per-item result file path or {index}/{item}/{stem}/{name} template used to validate a "
          "hash-cache hit");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskForEachInput>(__func__);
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
  task_node_type_base(&ntype, "TaskNodeForEach"_ustr);
  ntype.ui_name = "For Each";
  ntype.ui_description = "Iterate over a list of work items sequentially or in parallel";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons = node_layout;
  bke::node_type_storage(ntype,
                         "NodeTaskForEachInput",
                         node_free_standard_storage<NodeTaskForEachInput>,
                         node_copy_standard_storage<NodeTaskForEachInput>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_foreach_cc
