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

StructRNA **TaskSwitchItemsAccessor::item_srna = &RNA_NodeTaskSwitchItem;
int TaskSwitchItemsAccessor::node_type = NODE_CUSTOM;

void TaskSwitchItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskSwitchItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

}  // namespace nodes

static void task_switch_init_items(bNode &node, const int count)
{
  auto *storage = MEM_new<NodeTaskBundleItems>(__func__);
  node.storage = storage;
  storage->items.items = MEM_new_array<NodeTaskScriptItem>(count, __func__);
  storage->items.items_num = count;
  storage->items.next_identifier = count;
  for (int i = 0; i < count; i++) {
    const std::string name = "Case " + std::to_string(i);
    storage->items.items[i].identifier = i;
    storage->items.items[i].socket_type = SOCK_CUSTOM;
    storage->items.items[i].name = BLI_strdup(name.c_str());
  }
}

void task_switch_ensure_storage(bNode &node)
{
  if (node.storage != nullptr) {
    return;
  }
  /* Legacy TaskNodeSwitch nodes without storage had 4 fixed branches (Case 0..3). */
  task_switch_init_items(node, 4);
}

namespace nodes::node_task_switch_cc {

NODE_STORAGE_FUNCS(NodeTaskBundleItems)

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Int>("Index"_ustr)
      .default_value(0)
      .description("Zero-based integer branch index selecting which Case output executes");

  const bNode *node = b.node_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &items = node_storage(*node).items;
    for (int i = 0; i < items.items_num; i++) {
      const NodeTaskScriptItem &item = items.items[i];
      const UString name("Case " + std::to_string(i));
      const UString id(TaskSwitchItemsAccessor::socket_identifier_for_item(item));
      add_exec_output(b, name, id)
          .description("Execution flow taken when Index matches this case")
          .custom_draw([i](CustomSocketDrawParams &params) {
            socket_items::ui::draw_item_socket_with_remove<TaskSwitchItemsAccessor>(
                params, i, std::nullopt, socket_items::ui::ItemRemoveButtonSide::Left);
          });
    }
  }
  else {
    for (int i = 0; i < 2; i++) {
      const UString name("Case " + std::to_string(i));
      add_exec_output(b, name, name)
          .description("Execution flow taken when Index matches this case");
    }
  }

  add_exec_output(b, "Default"_ustr)
      .description("Fallback execution flow taken when Index is out of range");
  b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
      .description("Click or drag an Exec link here to add another switch case")
      .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskSwitchItemsAccessor>());
}

static void init(bNodeTree * /*tree*/, bNode *node)
{
  task_switch_init_items(*node, 2);
}

static void copy(bNodeTree * /*tree*/, bNode *dst, const bNode *src)
{
  dst->storage = MEM_new<NodeTaskBundleItems>(__func__, dna::shallow_copy(node_storage(*src)));
  socket_items::copy_array<TaskSwitchItemsAccessor>(*src, *dst);
}

static void free(bNode *node)
{
  socket_items::destruct_array<TaskSwitchItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskBundleItems *>(node->storage));
}

static void write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskSwitchItemsAccessor>(&writer, node);
}

static void read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  if (node.storage != nullptr) {
    socket_items::blend_read_data<TaskSwitchItemsAccessor>(&reader, node);
  }
  else {
    task_switch_ensure_storage(node);
  }
}

static bool insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.fromnode == &params.node &&
      STREQ(params.link.fromsock->idname, "NodeSocketVirtual"))
  {
    if (params.link.tosock == nullptr || !STREQ(params.link.tosock->idname, "NodeSocketTaskExec"))
    {
      return false;
    }
    return socket_items::try_add_item_via_any_extend_socket<TaskSwitchItemsAccessor>(
        params.ntree, params.node, params.node, params.link);
  }
  return true;
}

static void layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  auto &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  auto &node = *ptr->data_as<bNode>();
  socket_items::ui::draw_items_list_with_operators<TaskSwitchItemsAccessor>(
      C, &layout, tree, node);
}

static void operators()
{
  socket_items::ops::make_common_operators<TaskSwitchItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSwitch"_ustr);
  ntype.ui_name = "Switch";
  ntype.ui_description = "Route execution by integer Index to a matching Case or Default output";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = init;
  ntype.insert_link = insert_link;
  ntype.draw_buttons_ex = layout_ex;
  ntype.register_operators = operators;
  ntype.blend_write_storage_content = write;
  ntype.blend_data_read_storage_content = read;
  bke::node_type_storage(ntype, "NodeTaskBundleItems", free, copy);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace nodes::node_task_switch_cc

}  // namespace blender
