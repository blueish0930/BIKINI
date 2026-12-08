/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLO_read_write.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"

#include "node_task_util.hh"

namespace blender {

namespace nodes {

StructRNA **TaskBreakBundleItemsAccessor::item_srna = &RNA_NodeTaskBreakBundleItem;
int TaskBreakBundleItemsAccessor::node_type = NODE_CUSTOM;

void TaskBreakBundleItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskBreakBundleItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

namespace node_task_break_bundle_cc {

NODE_STORAGE_FUNCS(NodeTaskBundleItems)

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bundle>("Bundle"_ustr).description("Task Bundle to unpack into keyed output values");

  const bNode *node = b.node_or_null();
  const bNodeTree *tree = b.tree_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &storage = node_storage(*node);
    for (const int i : IndexRange(storage.items.items_num)) {
      const NodeTaskScriptItem &item = storage.items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const UString identifier(TaskBreakBundleItemsAccessor::socket_identifier_for_item(item));
      const UString name(item.name ? item.name : "");
      auto &decl = b.add_output(socket_type, name, identifier)
                       .structure_type(item.structure_type ? StructureType::List : StructureType::Single)
                       .description("Value unpacked from the matching key in the input Bundle");
      if (tree != nullptr) {
        decl.socket_name_ptr(&tree->id, *TaskBreakBundleItemsAccessor::item_srna, &item, "name");
      }
      decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<TaskBreakBundleItemsAccessor>(
            params, i, std::nullopt, socket_items::ui::ItemRemoveButtonSide::Left);
      });
    }
    b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
        .description("Drag a link here to separate an additional key from the Bundle")
        .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskBreakBundleItemsAccessor>());
  }
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskBundleItems>(__func__);
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskBundleItems &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskBundleItems>(__func__, dna::shallow_copy(src_storage));
  socket_items::copy_array<TaskBreakBundleItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskBreakBundleItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskBundleItems *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskBreakBundleItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  socket_items::blend_read_data<TaskBreakBundleItemsAccessor>(&reader, node);
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.fromnode == &params.node) {
    return socket_items::try_add_item_via_any_extend_socket<TaskBreakBundleItemsAccessor>(
        params.ntree, params.node, params.node, params.link);
  }
  return true;
}

static void node_layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNodeTree &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = *static_cast<bNode *>(ptr->data);

  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);

  if (ui::Layout *panel = layout.panel(C, "bundle_items", false, IFACE_("Bundle Items"))) {
    socket_items::ui::draw_items_list_with_operators<TaskBreakBundleItemsAccessor>(
        C, panel, tree, node);
    socket_items::ui::draw_active_item_props<TaskBreakBundleItemsAccessor>(
        tree, node, [&](PointerRNA *item_ptr) {
          panel->use_property_split_set(true);
          panel->use_property_decorate_set(false);
          panel->prop(item_ptr, "socket_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          panel->prop(item_ptr, "structure_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        });
  }
}

static void node_operators()
{
  socket_items::ops::make_common_operators<TaskBreakBundleItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeBreakBundle"_ustr);
  ntype.ui_name = "Separate Bundle";
  ntype.ui_description = "Separate keyed fields from a Task Bundle";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.insert_link = node_insert_link;
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.register_operators = node_operators;
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_type_storage(ntype, "NodeTaskBundleItems", node_free_storage, node_copy_storage);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace node_task_break_bundle_cc

}  // namespace nodes

}  // namespace blender
