/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_listbase.hh"
#include "BLI_string.hh"

#include "BLO_read_write.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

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

StructRNA **TaskCustomEventItemsAccessor::item_srna = &RNA_NodeTaskCustomEventItem;
int TaskCustomEventItemsAccessor::node_type = NODE_CUSTOM;

void TaskCustomEventItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void TaskCustomEventItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

namespace node_task_custom_event_cc {

NODE_STORAGE_FUNCS(NodeTaskCustomEvent)

namespace custom_event {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Exec"_ustr)
      .description("Execution flow triggered when this Custom Event is called");

  const bNode *node = b.node_or_null();
  const bNodeTree *tree = b.tree_or_null();
  if (node != nullptr && node->storage != nullptr) {
    const auto &storage = node_storage(*node);
    for (const int i : IndexRange(storage.items.items_num)) {
      const NodeTaskScriptItem &item = storage.items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const UString identifier(TaskCustomEventItemsAccessor::socket_identifier_for_item(item));
      const UString name(item.name ? item.name : "");
      auto &decl = b.add_output(socket_type, name, identifier)
                       .description("Payload value passed into this Custom Event");
      if (tree != nullptr) {
        decl.socket_name_ptr(&tree->id, *TaskCustomEventItemsAccessor::item_srna, &item, "name");
      }
      decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<TaskCustomEventItemsAccessor>(params, i);
      });
    }
    b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
        .description("Drag a link here to add a typed payload output to this Custom Event")
        .custom_draw(socket_items::ui::draw_extend_socket_fn<TaskCustomEventItemsAccessor>());
  }
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskCustomEvent>(__func__);
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeTaskCustomEvent &src_storage = node_storage(*src_node);
  dst_node->storage = MEM_new<NodeTaskCustomEvent>(__func__, dna::shallow_copy(src_storage));
  socket_items::copy_array<TaskCustomEventItemsAccessor>(*src_node, *dst_node);
}

static void node_free_storage(bNode *node)
{
  socket_items::destruct_array<TaskCustomEventItemsAccessor>(*node);
  MEM_delete(static_cast<NodeTaskCustomEvent *>(node->storage));
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  socket_items::blend_write<TaskCustomEventItemsAccessor>(&writer, node);
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  socket_items::blend_read_data<TaskCustomEventItemsAccessor>(&reader, node);
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  if (params.link.fromnode == &params.node) {
    return socket_items::try_add_item_via_any_extend_socket<TaskCustomEventItemsAccessor>(
        params.ntree, params.node, params.node, params.link);
  }
  return true;
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "event_name", UI_ITEM_NONE, "", ICON_NONE);
}

static void node_layout_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNodeTree &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = *static_cast<bNode *>(ptr->data);

  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "event_name", UI_ITEM_NONE, IFACE_("Event Name"), ICON_NONE);

  if (ui::Layout *panel = layout.panel(C, "event_items", false, IFACE_("Event Payload"))) {
    socket_items::ui::draw_items_list_with_operators<TaskCustomEventItemsAccessor>(
        C, panel, tree, node);
    socket_items::ui::draw_active_item_props<TaskCustomEventItemsAccessor>(
        tree, node, [&](PointerRNA *item_ptr) {
          panel->use_property_split_set(true);
          panel->use_property_decorate_set(false);
          panel->prop(item_ptr, "socket_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        });
  }
}

static void node_operators()
{
  socket_items::ops::make_common_operators<TaskCustomEventItemsAccessor>();
}

static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeCustomEvent"_ustr);
  ntype.ui_name = "Custom Event";
  ntype.ui_description = "Define a named reusable event entry point callable by Call Event nodes";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.insert_link = node_insert_link;
  ntype.draw_buttons = node_layout;
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.register_operators = node_operators;
  bke::node_type_storage(ntype, "NodeTaskCustomEvent", node_free_storage, node_copy_storage);
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_register_type(ntype);
}

}  // namespace custom_event

namespace call_event {

static const bNode *find_target_custom_event(const bNodeTree *tree, const bNode *call_node)
{
  if (tree == nullptr || call_node == nullptr) {
    return nullptr;
  }
  const bNodeSocket *ev_sock = bke::node_find_socket(*call_node, SOCK_IN, "Event Name"_ustr);
  if (ev_sock == nullptr || ev_sock->type != SOCK_STRING || ev_sock->default_value == nullptr) {
    return nullptr;
  }
  const char *target_name =
      static_cast<const bNodeSocketValueString *>(ev_sock->default_value)->value;
  if (target_name == nullptr || target_name[0] == '\0') {
    return nullptr;
  }
  for (const bNode &candidate : tree->nodes) {
    if (STREQ(candidate.idname, "TaskNodeCustomEvent") && candidate.storage != nullptr) {
      const auto &ev_storage = *static_cast<const NodeTaskCustomEvent *>(candidate.storage);
      if (STREQ(ev_storage.event_name, target_name)) {
        return &candidate;
      }
    }
  }
  return nullptr;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  add_exec_input(b, "Exec"_ustr);
  add_exec_output(b, "Then"_ustr)
      .align_with_previous()
      .description("Execution flow continued after the called Custom Event finishes");

  b.add_input<decl::String>("Event Name"_ustr)
      .default_value("CustomEvent")
      .optional_label()
      .description("Name of the Custom Event node in this tree to invoke")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (params.socket.is_directly_linked()) {
          params.layout.label(IFACE_("Event Name"), ICON_NONE);
        }
        else {
          params.layout.prop(&params.socket_ptr,
                             RNA_struct_find_property(&params.socket_ptr, "task_event_name"),
                             -1,
                             0,
                             UI_ITEM_NONE,
                             "",
                             ICON_NONE,
                             IFACE_("Event Name"));
        }
      });

  const bNode *target_event = find_target_custom_event(b.tree_or_null(), b.node_or_null());
  if (target_event != nullptr && target_event->storage != nullptr) {
    const auto &ev_storage = *static_cast<const NodeTaskCustomEvent *>(target_event->storage);
    for (const int i : IndexRange(ev_storage.items.items_num)) {
      const NodeTaskScriptItem &item = ev_storage.items.items[i];
      const eNodeSocketDatatype socket_type = eNodeSocketDatatype(item.socket_type);
      const std::string ident = "in_" + std::to_string(item.identifier);
      const UString name(item.name ? item.name : "");
      b.add_input(socket_type, name, UString(ident))
          .description("Payload value passed to the called Custom Event");
    }
  }
}

static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeCallEvent"_ustr);
  ntype.ui_name = "Call Event";
  ntype.ui_description = "Invoke a named Custom Event in this tree with optional payload values";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}

}  // namespace call_event

static void node_register()
{
  custom_event::register_node();
  call_event::register_node();
}
NOD_REGISTER_NODE(node_register)

}  // namespace node_task_custom_event_cc
}  // namespace nodes
}  // namespace blender
