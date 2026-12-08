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

StructRNA **TaskSequenceItemsAccessor::item_srna = &RNA_NodeTaskSequenceItem;
int TaskSequenceItemsAccessor::node_type = NODE_CUSTOM;

void TaskSequenceItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskSequenceItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

}  // namespace nodes

static void task_sequence_init_items(bNode &node, const int count)
{
  auto *storage = MEM_new<NodeTaskBundleItems>(__func__);
  node.storage = storage;
  storage->items.items = MEM_new_array<NodeTaskScriptItem>(count, __func__);
  storage->items.items_num = count;
  storage->items.next_identifier = count;
  for (int i = 0; i < count; i++) {
    const std::string name = "Then " + std::to_string(i);
    storage->items.items[i].identifier = i;
    storage->items.items[i].socket_type = SOCK_CUSTOM;
    storage->items.items[i].name = BLI_strdup(name.c_str());
  }
}

void task_sequence_ensure_storage(bNode &node)
{
  if (node.storage != nullptr) {
    return;
  }
  /* Legacy TaskNodeSequence nodes without storage had 4 fixed outputs (Then 0..3). */
  task_sequence_init_items(node, 4);
}

namespace nodes::node_task_sequence_cc {

NODE_STORAGE_FUNCS(NodeTaskBundleItems)

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);

  const bNode *node = b.node_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &items = node_storage(*node).items;
    for (int i = 0; i < items.items_num; i++) {
      const NodeTaskScriptItem &item = items.items[i];
      const UString name("Then " + std::to_string(i));
      const UString id(TaskSequenceItemsAccessor::socket_identifier_for_item(item));
      add_exec_output(b, name, id)
          .description("Sequential execution branch run in top-to-bottom order")
          .custom_draw([i](CustomSocketDrawParams &params) {
            socket_items::ui::draw_item_socket_with_remove<TaskSequenceItemsAccessor>(
                params, i, std::nullopt, socket_items::ui::ItemRemoveButtonSide::Left);
          });
    }
  }
  else {
    for (int i = 0; i < 2; i++) {
      const UString name("Then " + std::to_string(i));
      add_exec_output(b, name, name)
          .description("Sequential execution branch run in top-to-bottom order");
    }
  }

  b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
      .description("Click or drag an Exec link here to add another sequential branch")
      .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskSequenceItemsAccessor>());
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  task_sequence_init_items(*node, 2);
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskBundleItems &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskBundleItems>(__func__, dna::shallow_copy(src_storage));
  socket_items::copy_array<TaskSequenceItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskSequenceItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskBundleItems *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskSequenceItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  if (node.storage != nullptr) {
    socket_items::blend_read_data<TaskSequenceItemsAccessor>(&reader, node);
  }
  else {
    task_sequence_ensure_storage(node);
  }
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.fromnode == &params.node &&
      STREQ(params.link.fromsock->idname, "NodeSocketVirtual"))
  {
    if (params.link.tosock == nullptr || !STREQ(params.link.tosock->idname, "NodeSocketTaskExec"))
    {
      return false;
    }
    return socket_items::try_add_item_via_any_extend_socket<TaskSequenceItemsAccessor>(
        params.ntree, params.node, params.node, params.link);
  }
  return true;
}

static void node_layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  auto &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  auto &node = *ptr->data_as<bNode>();
  socket_items::ui::draw_items_list_with_operators<TaskSequenceItemsAccessor>(
      C, &layout, tree, node);
}

static void node_operators()
{
  socket_items::ops::make_common_operators<TaskSequenceItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSequence"_ustr);
  ntype.ui_name = "Sequence";
  ntype.ui_description = "Execute connected branches sequentially from top to bottom";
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

}  // namespace nodes::node_task_sequence_cc

}  // namespace blender
