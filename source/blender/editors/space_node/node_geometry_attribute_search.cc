/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 */

#include "BLI_map.hh"
#include "BLT_translation.hh"
#include <map>
#include "RNA_prototypes.hh"
#include "BLI_set.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"

#include "DNA_node_types.h"
#include "DNA_space_types.h"

#include "BKE_attribute_legacy_convert.hh"
#include "BKE_context.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_node_tree_zones.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"

#include "ED_node.hh"
#include "ED_screen.hh"
#include "ED_undo.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_eval_log.hh"
#include "NOD_socket.hh"

#include "node_intern.hh"

namespace blender {

using nodes::eval_log::GeometryAttributeInfo;

namespace ed::space_node {

struct AttributeSearchData {
  int32_t node_id;
  char socket_identifier[MAX_NAME];
};

static Vector<const GeometryAttributeInfo *> get_attribute_info_from_context(
    const bContext &C, AttributeSearchData &data)
{
  using namespace nodes::eval_log;

  SpaceNode *snode = CTX_wm_space_node(&C);
  if (!snode) {
    BLI_assert_unreachable();
    return {};
  }
  bNodeTree *node_tree = snode->edittree;
  if (node_tree == nullptr) {
    BLI_assert_unreachable();
    return {};
  }
  const bNode *node = node_tree->node_by_id(data.node_id);
  if (node == nullptr) {
    BLI_assert_unreachable();
    return {};
  }
  const bke::bNodeTreeZones *tree_zones = node_tree->zones();
  if (!tree_zones) {
    return {};
  }
  const ContextualNodeTreeLogs tree_logs = NodesEvalLog::get_contextual_tree_logs(C);

  Set<StringRef> names;

  /* For the attribute input node, collect attribute information from all nodes in the group. */
  if (node->type_legacy == GEO_NODE_INPUT_NAMED_ATTRIBUTE) {
    Vector<const GeometryAttributeInfo *> attributes;
    tree_logs.foreach_tree_log([&](NodeTreeLog &tree_log) {
      tree_log.ensure_socket_values();
      tree_log.ensure_existing_attributes();
      for (const GeometryAttributeInfo *attribute : tree_log.existing_attributes) {
        if (!names.add(attribute->name)) {
          continue;
        }
        if (!bke::allow_procedural_attribute_access(attribute->name)) {
          continue;
        }
        attributes.append(attribute);
      }
    });
    return attributes;
  }
  NodeTreeLog *tree_log = tree_logs.get_main_tree_log(*node);
  if (!tree_log) {
    return {};
  }
  tree_log->ensure_socket_values();
  NodeLog *node_log = tree_log->find_node_log(node->identifier);
  if (node_log == nullptr) {
    return {};
  }

  Vector<const GeometryAttributeInfo *> attributes;
  for (const bNodeSocket *input_socket : node->input_sockets()) {
    if (input_socket->type != SOCK_GEOMETRY) {
      continue;
    }
    const ValueLog *value_log = tree_log->find_socket_value_log(*input_socket);
    if (value_log == nullptr) {
      continue;
    }
    if (const GeometryInfoLog *geo_log = dynamic_cast<const GeometryInfoLog *>(value_log)) {
      for (const GeometryAttributeInfo &attribute : geo_log->attributes) {
        if (bke::allow_procedural_attribute_access(attribute.name)) {
          if (names.add(attribute.name)) {
            attributes.append(&attribute);
          }
        }
      }
    }
  }
  return attributes;
}

static void attribute_search_update_fn(
    const bContext *C, void *arg, const char *str, ui::SearchItems *items, const bool is_first)
{
  if (ED_screen_animation_playing(CTX_wm_manager(C))) {
    return;
  }

  AttributeSearchData *data = static_cast<AttributeSearchData *>(arg);

  Vector<const GeometryAttributeInfo *> infos = get_attribute_info_from_context(*C, *data);

  ui::attribute_search_add_items(str, true, infos, items, is_first);
}

/**
 * Some custom data types don't correspond to node types and therefore can't be
 * used by the named attribute input node. Find the best option or fall back to float.
 */
static eCustomDataType data_type_in_attribute_input_node(const eCustomDataType type)
{
  switch (type) {
    case CD_PROP_FLOAT:
    case CD_PROP_INT32:
    case CD_PROP_FLOAT3:
    case CD_PROP_COLOR:
    case CD_PROP_BOOL:
    case CD_PROP_QUATERNION:
    case CD_PROP_FLOAT4X4:
    case CD_PROP_STRING:
      return type;
    case CD_PROP_BYTE_COLOR:
      return CD_PROP_COLOR;
    case CD_PROP_FLOAT2:
    case CD_PROP_FLOAT4:
    case CD_PROP_INT16_2D:
    case CD_PROP_INT32_2D:
      /* No 2D vector sockets currently. */
      return CD_PROP_FLOAT3;
    case CD_PROP_INT8:
      return CD_PROP_INT32;
    default:
      return CD_PROP_FLOAT;
  }
}

/**
 * Data type to use in the store named attribute node for an attribute of the given type. A few
 * custom data types have no matching entry in the node, so use the closest one that exists.
 */
static eCustomDataType data_type_in_store_named_attribute_node(const eCustomDataType type)
{
  switch (type) {
    case CD_PROP_FLOAT:
    case CD_PROP_FLOAT2:
    case CD_PROP_FLOAT3:
    case CD_PROP_COLOR:
    case CD_PROP_BOOL:
    case CD_PROP_INT32:
    case CD_PROP_BYTE_COLOR:
    case CD_PROP_QUATERNION:
    case CD_PROP_FLOAT4X4:
    case CD_PROP_STRING:
      return type;
    case CD_PROP_INT8:
      return CD_PROP_INT32;
    case CD_PROP_INT16_2D:
    case CD_PROP_INT32_2D:
      return CD_PROP_FLOAT2;
    case CD_PROP_FLOAT4:
      return CD_PROP_FLOAT3;
    default:
      return CD_PROP_FLOAT;
  }
}

static void attribute_search_exec_fn(bContext *C, void *data_v, void *item_v)
{
  if (ED_screen_animation_playing(CTX_wm_manager(C))) {
    return;
  }
  GeometryAttributeInfo *item = static_cast<GeometryAttributeInfo *>(item_v);
  if (item == nullptr) {
    return;
  }
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode) {
    BLI_assert_unreachable();
    return;
  }
  bNodeTree *node_tree = snode->edittree;
  if (node_tree == nullptr) {
    BLI_assert_unreachable();
    return;
  }
  AttributeSearchData *data = static_cast<AttributeSearchData *>(data_v);
  bNode *node = node_tree->node_by_id(data->node_id);
  if (node == nullptr) {
    BLI_assert_unreachable();
    return;
  }

  /* For the attribute input node, also adjust the type and links connected to the output. */
  if (node->type_legacy == GEO_NODE_INPUT_NAMED_ATTRIBUTE && item->data_type.has_value()) {
    NodeGeometryInputNamedAttribute &storage = *static_cast<NodeGeometryInputNamedAttribute *>(
        node->storage);
    const eCustomDataType new_type = data_type_in_attribute_input_node(
        bke::attr_type_to_custom_data_type(*item->data_type).value_or(CD_PROP_FLOAT));
    if (new_type != storage.data_type) {
      storage.data_type = new_type;
      /* Make the output socket with the new type on the attribute input node active. */
      nodes::update_node_declaration_and_sockets(*node_tree, *node);
      BKE_ntree_update_tag_node_property(node_tree, node);
      BKE_main_ensure_invariants(*CTX_data_main(C), node_tree->id);
    }
  }

  /* Picking an existing attribute for the store node adopts its domain and data type too, so the
   * stored value matches the attribute that is already there. A newly typed name (no data type
   * and domain in the search item) leaves the current settings alone. */
  if (node->type_legacy == GEO_NODE_STORE_NAMED_ATTRIBUTE && item->data_type.has_value() &&
      item->domain.has_value())
  {
    NodeGeometryStoreNamedAttribute &storage = *static_cast<NodeGeometryStoreNamedAttribute *>(
        node->storage);
    const eCustomDataType new_type = data_type_in_store_named_attribute_node(
        bke::attr_type_to_custom_data_type(*item->data_type).value_or(CD_PROP_FLOAT));
    const int8_t new_domain = int8_t(*item->domain);
    if (new_type != storage.data_type || new_domain != storage.domain) {
      storage.data_type = new_type;
      storage.domain = new_domain;
      /* The type of the "Value" socket follows the data type. */
      nodes::update_node_declaration_and_sockets(*node_tree, *node);
      BKE_ntree_update_tag_node_property(node_tree, node);
      BKE_main_ensure_invariants(*CTX_data_main(C), node_tree->id);
    }
  }

  bNodeSocket *socket = bke::node_find_enabled_input_socket(*node, data->socket_identifier);
  if (socket == nullptr) {
    BLI_assert_unreachable();
    return;
  }
  BLI_assert(socket->type == SOCK_STRING);

  bNodeSocketValueString *value = static_cast<bNodeSocketValueString *>(socket->default_value);
  BLI_strncpy_utf8(value->value, item->name.c_str(), MAX_NAME);

  ED_undo_push(C, "Assign Attribute Name");
}

void node_geometry_add_attribute_search_button(const bContext & /*C*/,
                                               const bNode &node,
                                               PointerRNA &socket_ptr,
                                               ui::Layout &layout,
                                               const StringRef placeholder)
{
  ui::Block *block = layout.block();
  ui::Button *but = uiDefIconTextButR(block,
                                      ui::ButtonType::SearchMenu,
                                      ICON_NONE,
                                      "",
                                      0,
                                      0,
                                      10 * UI_UNIT_X, /* Dummy value, replaced by layout system. */
                                      UI_UNIT_Y,
                                      &socket_ptr,
                                      "default_value",
                                      0,
                                      "");
  button_placeholder_set(but, placeholder);

  const bNodeSocket &socket = *static_cast<const bNodeSocket *>(socket_ptr.data);
  AttributeSearchData *data = MEM_new_zeroed<AttributeSearchData>(__func__);
  data->node_id = node.identifier;
  STRNCPY_UTF8(data->socket_identifier, socket.identifier);

  button_func_search_set_results_are_suggestions(but, true);
  button_func_search_set_sep_string(but, UI_MENU_ARROW_SEP);
  button_func_search_set(
      but, nullptr, attribute_search_update_fn, data, attribute_search_exec_fn, nullptr);
}

/* Editable RNA path search follows the Geometry Nodes attribute field interaction. */
static void task_property_search_update(const bContext *C, void *arg, const char *str,
                                       ui::SearchItems *items, const bool is_first)
{
  auto &data = *static_cast<AttributeSearchData *>(arg);
  SpaceNode *space = CTX_wm_space_node(C);
  bNodeTree *tree = space ? space->edittree : nullptr;
  bNode *node = tree ? tree->node_by_id(data.node_id) : nullptr;
  bNodeSocket *socket = node ? bke::node_find_socket(*node, SOCK_IN, UString(data.socket_identifier)) : nullptr;
  if (!socket) return;
  PointerRNA ptr = RNA_pointer_create_discrete(&tree->id, RNA_NodeSocket, socket);
  PropertyRNA *prop = RNA_struct_find_property(&ptr, "task_property_path");
  if (!prop) return;
  static std::map<std::string, std::string> paths;
  const char *query = is_first ? "" : str;
  if (!is_first && str[0]) {
    auto [it, added] = paths.try_emplace(str, str);
    ui::search_item_add(items, str, &it->second, ICON_NONE, 0, 0);
  }
  RNA_property_string_search(C, &ptr, prop, query, [&](StringPropertySearchVisitParams candidate) {
    if (query[0] && !BLI_strcasestr(candidate.text.c_str(), query) &&
        (!candidate.info || !BLI_strcasestr(candidate.info->c_str(), query))) return;
    auto [it, added] = paths.try_emplace(candidate.text, candidate.text);
    const std::string label = candidate.text + UI_SEP_CHAR_S + candidate.info.value_or("");
    ui::search_item_add(items, label, &it->second, ICON_NONE, ui::BUT_HAS_SEP_CHAR, 0);
  });
}
static void task_property_search_exec(bContext *C, void *arg, void *selected)
{
  if (!selected) return;
  auto &data = *static_cast<AttributeSearchData *>(arg);
  SpaceNode *space = CTX_wm_space_node(C);
  bNodeTree *tree = space ? space->edittree : nullptr;
  bNode *node = tree ? tree->node_by_id(data.node_id) : nullptr;
  bNodeSocket *socket = node ? bke::node_find_socket(*node, SOCK_IN, UString(data.socket_identifier)) : nullptr;
  if (!socket) return;
  PointerRNA ptr = RNA_pointer_create_discrete(&tree->id, RNA_NodeSocket, socket);
  PropertyRNA *prop = RNA_struct_find_property(&ptr, "default_value");
  RNA_property_string_set(&ptr, prop, static_cast<std::string *>(selected)->c_str());
  RNA_property_update(C, &ptr, prop);
  ED_undo_push(C, "Set Property Data Path");
}
void node_task_add_property_search_button(const bNode &node, PointerRNA &socket_ptr, ui::Layout &layout)
{
  const char *tooltip = node_socket_get_description(socket_ptr.data_as<bNodeSocket>());
  ui::Button *button = uiDefIconTextButR(layout.block(), ui::ButtonType::SearchMenu,
      ICON_NONE, "", 0, 0, 10 * UI_UNIT_X, UI_UNIT_Y, &socket_ptr, "default_value", 0, tooltip);
  ui::button_placeholder_set(button, IFACE_("Data Path"));
  auto *data = MEM_new_zeroed<AttributeSearchData>(__func__);
  data->node_id = node.identifier;
  STRNCPY_UTF8(data->socket_identifier, socket_ptr.data_as<bNodeSocket>()->identifier);
  ui::button_func_search_set_results_are_suggestions(button, true);
  ui::button_func_search_set(button, nullptr, task_property_search_update, data, task_property_search_exec, nullptr);
}

/* Explicit editable search callbacks also support node properties. RNA's implicit
 * string suggestions rebuild Settings declarations while editing, losing popup selection. */
struct TaskStringSearchData {
  int node_id;
  char socket_id[64];
  char value_property[64];
  char search_property[64];
};
static PointerRNA task_string_search_pointer(const bContext *C, const TaskStringSearchData &data)
{
  SpaceNode *space = CTX_wm_space_node(C);
  bNodeTree *tree = space ? space->edittree : nullptr;
  bNode *node = tree ? tree->node_by_id(data.node_id) : nullptr;
  if (!node) return PointerRNA{};
  if (!data.socket_id[0]) return RNA_pointer_create_discrete(&tree->id, RNA_Node, node);
  bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, UString(data.socket_id));
  return socket ? RNA_pointer_create_discrete(&tree->id, RNA_NodeSocket, socket) : PointerRNA{};
}
static void task_string_search_update(const bContext *C, void *arg, const char *str,
                                     ui::SearchItems *items, const bool is_first)
{
  auto &data = *static_cast<TaskStringSearchData *>(arg);
  PointerRNA ptr = task_string_search_pointer(C, data);
  if (!ptr.data) return;
  PropertyRNA *prop = RNA_struct_find_property(&ptr, data.search_property);
  if (!prop) return;
  static std::map<std::string, std::string> values;
  const char *query = is_first ? "" : str;
  if (query[0]) {
    auto [it, inserted] = values.try_emplace(query, query);
    ui::search_item_add(items, query, &it->second, ICON_NONE, 0, 0);
  }
  RNA_property_string_search(C, &ptr, prop, query, [&](StringPropertySearchVisitParams candidate) {
    if (query[0] && !BLI_strcasestr(candidate.text.c_str(), query) &&
        (!candidate.info || !BLI_strcasestr(candidate.info->c_str(), query))) return;
    auto [it, inserted] = values.try_emplace(candidate.text, candidate.text);
    const std::string label = candidate.text + UI_SEP_CHAR_S + candidate.info.value_or("");
    ui::search_item_add(items, label, &it->second, ICON_NONE, ui::BUT_HAS_SEP_CHAR, 0);
  });
}
static void task_string_search_exec(bContext *C, void *arg, void *selected)
{
  if (!selected) return;
  auto &data = *static_cast<TaskStringSearchData *>(arg);
  PointerRNA ptr = task_string_search_pointer(C, data);
  if (!ptr.data) return;
  PropertyRNA *prop = RNA_struct_find_property(&ptr, data.value_property);
  if (!prop) return;
  RNA_property_string_set(&ptr, prop, static_cast<std::string *>(selected)->c_str());
  RNA_property_update(C, &ptr, prop);
  ED_undo_push(C, "Set Task Search Value");
}
void node_task_add_string_search_button(const bNode &node, PointerRNA &ptr,
                                       const char *value_property, const char *search_property,
                                       ui::Layout &layout, const char *placeholder)
{
  const bNodeSocket *socket = RNA_struct_is_a(ptr.type, RNA_NodeSocket) ?
                                  ptr.data_as<bNodeSocket>() :
                                  nullptr;
  const char *tooltip = socket ? node_socket_get_description(socket) : nullptr;
  ui::Button *button = uiDefIconTextButR(layout.block(), ui::ButtonType::SearchMenu,
      ICON_NONE, "", 0, 0, 10 * UI_UNIT_X, UI_UNIT_Y, &ptr, value_property, 0, tooltip);
  ui::button_placeholder_set(button, placeholder);
  auto *data = MEM_new_zeroed<TaskStringSearchData>(__func__);
  data->node_id = node.identifier;
  if (RNA_struct_is_a(ptr.type, RNA_NodeSocket)) {
    STRNCPY_UTF8(data->socket_id, ptr.data_as<bNodeSocket>()->identifier);
  }
  STRNCPY_UTF8(data->value_property, value_property);
  STRNCPY_UTF8(data->search_property, search_property);
  ui::button_func_search_set_results_are_suggestions(button, true);
  ui::button_func_search_set(button, nullptr, task_string_search_update, data, task_string_search_exec, nullptr);
}

}  // namespace ed::space_node

}  // namespace blender
