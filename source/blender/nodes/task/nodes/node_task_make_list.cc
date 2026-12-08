/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLO_read_write.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_prototypes.hh"
#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"

#include "node_task_util.hh"

namespace blender {

namespace nodes {

StructRNA **TaskMakeListItemsAccessor::item_srna = &RNA_NodeTaskMakeListItem;
int TaskMakeListItemsAccessor::node_type = NODE_CUSTOM;

void TaskMakeListItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskMakeListItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

namespace node_task_make_list_cc {

NODE_STORAGE_FUNCS(NodeTaskBundleItems)

static void node_declare(NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  const bNodeTree *tree = b.tree_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &storage = node_storage(*node);
    for (const int i : IndexRange(storage.items.items_num)) {
      const NodeTaskScriptItem &item = storage.items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(node->custom1);
      const UString identifier(TaskMakeListItemsAccessor::socket_identifier_for_item(item));
      const UString name(item.name ? item.name : "");
      auto &decl = b.add_input(socket_type, name, identifier)
                       .description("Value appended to the list in input order");
      if (tree != nullptr) {
        decl.socket_name_ptr(&tree->id, *TaskMakeListItemsAccessor::item_srna, &item, "name");
      }
      decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<TaskMakeListItemsAccessor>(params, i);
      });
    }
    b.add_input<decl::Extend>(""_ustr, "__extend__"_ustr)
        .description("Drag here to add another list item")
        .custom_draw([](CustomSocketDrawParams &params) {
          params.layout.emboss_set(ui::EmbossType::None);
          PointerRNA props = params.layout.op("NODE_OT_task_make_list_item_add", "", ICON_ADD);
          RNA_boolean_set(&props, "init_from_active", false);
          RNA_enum_set(&props, "socket_type", params.node.custom1);
          RNA_string_set(&props, "item_name", "Item");
        });
  }

  eNodeSocketDatatype item_type = node ? eNodeSocketDatatype(node->custom1) : SOCK_STRING;
  b.add_output(item_type, "List"_ustr).structure_type(StructureType::List)
      .description("Ordered list containing the connected and local item values");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskBundleItems>(__func__);
  node->custom1 = SOCK_STRING;
  auto &items = static_cast<NodeTaskBundleItems *>(node->storage)->items;
  items.items = MEM_new_array<NodeTaskScriptItem>(2, __func__);
  items.items_num = items.next_identifier = 2;
  for (int i = 0; i < 2; i++) {
    items.items[i].identifier = i;
    items.items[i].socket_type = SOCK_STRING;
    items.items[i].name = BLI_strdup(("Item " + std::to_string(i)).c_str());
  }
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskBundleItems &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskBundleItems>(__func__, dna::shallow_copy(src_storage));
  socket_items::copy_array<TaskMakeListItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskMakeListItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskBundleItems *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskMakeListItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  socket_items::blend_read_data<TaskMakeListItemsAccessor>(&reader, node);
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.tonode == &params.node) {
    return socket_items::try_add_item_via_any_extend_socket<TaskMakeListItemsAccessor>(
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

  if (ui::Layout *panel = layout.panel(C, "list_items", false, IFACE_("List Items"))) {
    socket_items::ui::draw_items_list_with_operators<TaskMakeListItemsAccessor>(
        C, panel, tree, node);

  }
}

static void node_operators()
{
  socket_items::ops::make_common_operators<TaskMakeListItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeMakeList"_ustr);
  ntype.ui_name = "Make List";
  ntype.ui_description = "Combine dynamic inputs of one item type into an ordered list";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.insert_link = node_insert_link;
  ntype.draw_buttons = [](ui::Layout &layout, bContext *, PointerRNA *ptr) {
    layout.prop(ptr, "item_type", UI_ITEM_NONE, "", ICON_NONE);
  };
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.register_operators = node_operators;
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_type_storage(ntype, "NodeTaskBundleItems", node_free_storage, node_copy_storage);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace node_task_make_list_cc

}  // namespace nodes

}  // namespace blender
