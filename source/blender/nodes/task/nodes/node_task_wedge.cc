/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLO_read_write.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"
#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"

#include "node_task_util.hh"

namespace blender {

namespace nodes {

StructRNA **TaskWedgeItemsAccessor::item_srna = &RNA_NodeTaskWedgeItem;
int TaskWedgeItemsAccessor::node_type = NODE_CUSTOM;

void TaskWedgeItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
  writer->write_string(item.values_spec);
}

void TaskWedgeItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
  BLO_read_string(reader, &item.values_spec);
}

namespace node_task_wedge_cc {

NODE_STORAGE_FUNCS(NodeTaskWedgeInput)

static const EnumPropertyItem execution_mode_items[] = {
    {0, "SEQUENTIAL", 0, "SEQUENTIAL", "Run wedge combinations sequentially in this process"},
    {1,
     "PARALLEL_SUBPROCESS",
     0,
     "PARALLEL_SUBPROCESS",
     "Snapshot the .blend and run wedge combinations across background Blender subprocesses"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem error_policy_items[] = {
    {0,
     "CONTINUE",
     0,
     "CONTINUE",
     "Mark failed wedge combinations red and continue processing remaining combinations"},
    {1, "ABORT", 0, "ABORT", "Abort the loop immediately when any wedge combination fails"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem cache_mode_items[] = {
    {0, "OFF", 0, "OFF", "Always execute every wedge combination"},
    {1,
     "HASH_OUTPUT",
     0,
     "HASH_OUTPUT",
     "Skip wedge combinations whose input hash and disk output match the cache"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  add_exec_output(b, "Loop Body"_ustr)
      .description("Execution flow run once for each parameter combination");
  add_exec_output(b, "Completed"_ustr)
      .description("Execution flow run once after all wedge combinations finish");

  b.add_output<decl::Int>("Index"_ustr)
      .description("Zero-based index of the current wedge combination");
  b.add_output<decl::Int>("Failed"_ustr).description("Number of wedge iterations that failed");

  const bNode *node = b.node_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &storage = node_storage(*node);
    for (const int i : IndexRange(storage.wedge_items.items_num)) {
      const NodeTaskWedgeItem &item = storage.wedge_items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const UString name(item.name ? item.name : "");
      const UString id(TaskWedgeItemsAccessor::socket_identifier_for_item(item));
      b.add_output(socket_type, name, id)
          .description("Current parameter value for this wedge dimension")
          .custom_draw([i](CustomSocketDrawParams &params) {
            socket_items::ui::draw_item_socket_with_remove<TaskWedgeItemsAccessor>(
                params, i, std::nullopt, socket_items::ui::ItemRemoveButtonSide::Left);
          });
    }
  }

  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Execution Mode"_ustr)
      .static_items(execution_mode_items)
      .default_value(MenuValue(0))
      .description(
          "Execute wedge combinations sequentially in-process or across background subprocesses");
  b.add_input<decl::Int>("Max Workers"_ustr)
      .default_value(4)
      .min(1)
      .max(64)
      .description("Maximum number of concurrent background Blender worker processes");
  b.add_input<decl::Menu>("Error Policy"_ustr)
      .static_items(error_policy_items)
      .default_value(MenuValue(0))
      .description("Whether to continue processing remaining combinations or abort on failure");
  b.add_input<decl::Menu>("Cache Mode"_ustr)
      .static_items(cache_mode_items)
      .default_value(MenuValue(0))
      .description("Optional disk hash caching to skip unchanged wedge combinations");
  b.add_input<decl::String>("Cache Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .description(
          "Per-combination result file path or {index}/{<dim_name>} template used to validate a "
          "hash-cache hit");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskWedgeInput>(__func__);
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskWedgeInput &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskWedgeInput>(__func__, dna::shallow_copy(src_storage));
  socket_items::copy_array<TaskWedgeItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskWedgeItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskWedgeInput *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskWedgeItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  socket_items::blend_read_data<TaskWedgeItemsAccessor>(&reader, node);
}

static void node_layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNodeTree &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = *static_cast<bNode *>(ptr->data);

  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);

  if (ui::Layout *panel = layout.panel(C, "wedge_items", false, IFACE_("Wedge Dimensions"))) {
    socket_items::ui::draw_items_list_with_operators<TaskWedgeItemsAccessor>(C, panel, tree, node);
    socket_items::ui::draw_active_item_props<TaskWedgeItemsAccessor>(
        tree, node, [&](PointerRNA *item_ptr) {
          const auto *item = static_cast<const NodeTaskWedgeItem *>(item_ptr->data);
          panel->use_property_split_set(true);
          panel->use_property_decorate_set(false);
          panel->prop(item_ptr, "socket_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          panel->prop(item_ptr, "mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          if (item && item->mode == 1) {
            if (item->socket_type == SOCK_INT) {
              panel->prop(item_ptr, "range_start_int", UI_ITEM_NONE, std::nullopt, ICON_NONE);
              panel->prop(item_ptr, "range_stop_int", UI_ITEM_NONE, std::nullopt, ICON_NONE);
            }
            else {
              panel->prop(item_ptr, "range_start", UI_ITEM_NONE, std::nullopt, ICON_NONE);
              panel->prop(item_ptr, "range_stop", UI_ITEM_NONE, std::nullopt, ICON_NONE);
            }
            panel->prop(item_ptr, "range_steps", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          }
          else {
            panel->prop(item_ptr, "values_spec", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          }
        });
  }
}

static void node_operators()
{
  socket_items::ops::make_common_operators<TaskWedgeItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeWedge"_ustr);
  ntype.ui_name = "Wedge";
  ntype.ui_description = "Sweep Cartesian product of parameter dimensions sequentially or in parallel";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.register_operators = node_operators;
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_type_storage(ntype, "NodeTaskWedgeInput", node_free_storage, node_copy_storage);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace node_task_wedge_cc

}  // namespace nodes

}  // namespace blender
