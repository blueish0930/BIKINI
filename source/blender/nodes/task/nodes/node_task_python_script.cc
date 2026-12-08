/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLO_read_write.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "BKE_node_runtime.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"

#include "node_task_util.hh"

namespace blender {

namespace nodes {

StructRNA **TaskScriptInputItemsAccessor::item_srna = &RNA_NodeTaskScriptInputItem;
int TaskScriptInputItemsAccessor::node_type = NODE_CUSTOM;

void TaskScriptInputItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskScriptInputItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

StructRNA **TaskScriptOutputItemsAccessor::item_srna = &RNA_NodeTaskScriptOutputItem;
int TaskScriptOutputItemsAccessor::node_type = NODE_CUSTOM;

void TaskScriptOutputItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskScriptOutputItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

namespace node_task_python_script_cc {

NODE_STORAGE_FUNCS(NodeTaskPythonScript)

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Text>("Script"_ustr)
      .description("Blender Text datablock containing the Python script to execute");

  add_exec_output(b, "Then"_ustr);

  const bNode *node = b.node_or_null();
  const bNodeTree *tree = b.tree_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &storage = node_storage(*node);
    for (const int i : IndexRange(storage.input_items.items_num)) {
      const NodeTaskScriptItem &item = storage.input_items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const UString identifier(TaskScriptInputItemsAccessor::socket_identifier_for_item(item));
      const UString name(item.name ? item.name : "");
      auto &decl = b.add_input(socket_type, name, identifier)
                       .structure_type(item.structure_type ? StructureType::List : StructureType::Single)
                       .description("Dynamic input passed into the Python script inputs dictionary");
      if (tree != nullptr) {
        decl.socket_name_ptr(
            &tree->id, *TaskScriptInputItemsAccessor::item_srna, &item, "name");
      }
      decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<TaskScriptInputItemsAccessor>(params, i);
      });
    }
    b.add_input<decl::Extend>(""_ustr, "__extend__"_ustr)
        .description("Drag a link here to add a new dynamic input socket")
        .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskScriptInputItemsAccessor>());

    for (const int i : IndexRange(storage.output_items.items_num)) {
      const NodeTaskScriptItem &item = storage.output_items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const UString identifier(TaskScriptOutputItemsAccessor::socket_identifier_for_item(item));
      const UString name(item.name ? item.name : "");
      auto &decl = b.add_output(socket_type, name, identifier)
                       .structure_type(item.structure_type ? StructureType::List : StructureType::Single)
                       .description(
                           "Dynamic output returned from the Python script outputs dictionary");
      if (tree != nullptr) {
        decl.socket_name_ptr(
            &tree->id, *TaskScriptOutputItemsAccessor::item_srna, &item, "name");
      }
      decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<TaskScriptOutputItemsAccessor>(
            params, i, std::nullopt, socket_items::ui::ItemRemoveButtonSide::Left);
      });
    }
    b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
        .description("Drag a link here to add a new dynamic output socket")
        .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskScriptOutputItemsAccessor>());
  }
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskPythonScript>(__func__);
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskPythonScript &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskPythonScript>(__func__, dna::shallow_copy(src_storage));

  socket_items::copy_array<TaskScriptInputItemsAccessor>(*src_node, *dst_node);
  socket_items::copy_array<TaskScriptOutputItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskScriptInputItemsAccessor>(*node);
  socket_items::destruct_array<TaskScriptOutputItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskPythonScript *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskScriptInputItemsAccessor>(&writer, node);
  socket_items::blend_write<TaskScriptOutputItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  socket_items::blend_read_data<TaskScriptInputItemsAccessor>(&reader, node);
  socket_items::blend_read_data<TaskScriptOutputItemsAccessor>(&reader, node);
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.tonode == &params.node) {
    return socket_items::try_add_item_via_any_extend_socket<TaskScriptInputItemsAccessor>(
        params.ntree, params.node, params.node, params.link);
  }
  return socket_items::try_add_item_via_any_extend_socket<TaskScriptOutputItemsAccessor>(
      params.ntree, params.node, params.node, params.link);
}

static void draw_new_script_button(ui::Layout &layout, PointerRNA *ptr)
{
  bNode &node = *static_cast<bNode *>(ptr->data);
  const bNodeSocket *script_sock = bke::node_find_socket(node, SOCK_IN, "Script"_ustr);
  if (script_sock != nullptr && !script_sock->is_directly_linked() &&
      script_sock->default_value != nullptr &&
      script_sock->default_value_typed<bNodeSocketValueText>()->value == nullptr)
  {
    PointerRNA op = layout.op("node.task_new_script", IFACE_("New Script"), ICON_FILE_NEW);
    RNA_string_set(&op, "node_name", node.name);
    RNA_string_set(
        &op, "tree_name", reinterpret_cast<const bNodeTree *>(ptr->owner_id)->id.name + 2);
  }
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  draw_new_script_button(layout, ptr);
}

static void node_layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNodeTree &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = *static_cast<bNode *>(ptr->data);

  draw_new_script_button(layout, ptr);

  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);

  if (ui::Layout *panel = layout.panel(C, "input_items", false, IFACE_("Input Items"))) {
    socket_items::ui::draw_items_list_with_operators<TaskScriptInputItemsAccessor>(
        C, panel, tree, node);
    socket_items::ui::draw_active_item_props<TaskScriptInputItemsAccessor>(
        tree, node, [&](PointerRNA *item_ptr) {
          panel->use_property_split_set(true);
          panel->use_property_decorate_set(false);
          panel->prop(item_ptr, "socket_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
          panel->prop(item_ptr, "structure_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        });
  }
  if (ui::Layout *panel = layout.panel(C, "output_items", false, IFACE_("Output Items"))) {
    socket_items::ui::draw_items_list_with_operators<TaskScriptOutputItemsAccessor>(
        C, panel, tree, node);
    socket_items::ui::draw_active_item_props<TaskScriptOutputItemsAccessor>(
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
  socket_items::ops::make_common_operators<TaskScriptInputItemsAccessor>();
  socket_items::ops::make_common_operators<TaskScriptOutputItemsAccessor>();
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodePythonScript"_ustr);
  ntype.ui_name = "Python Script";
  ntype.ui_description = "Execute a Python Text datablock with dynamic input and output sockets";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.insert_link = node_insert_link;
  ntype.draw_buttons = node_layout;
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.register_operators = node_operators;
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_type_storage(
      ntype, "NodeTaskPythonScript", node_free_storage, node_copy_storage);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace node_task_python_script_cc

}  // namespace nodes

}  // namespace blender
