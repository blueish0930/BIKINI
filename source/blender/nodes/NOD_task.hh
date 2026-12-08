/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <string>

#include "BLI_string.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"

#include "NOD_socket_items.hh"

struct BlendDataReader;
struct BlendWriter;
struct StructRNA;
struct bContext;
struct bNodeTree;

namespace blender {

extern bke::bNodeTreeType *ntreeType_Task;

void register_node_tree_type_task();
void task_sequence_ensure_storage(bNode &node);
void task_switch_ensure_storage(bNode &node);
void task_modifier_settings_ensure(Main &bmain, bNode &node);
void task_settings_bind(Main &bmain, bNode &settings, const bNode &action);
void task_modifier_settings_draw(ui::Layout &layout, bContext *C, PointerRNA *ptr);
bool task_modifier_settings_copy_to(Main &bmain, bNode &node, Object &target, const char *name);
void register_task_nodes();
bool task_production_update_visibility(bNode &node);
void task_constraint_settings_ensure(Main &bmain, bNode &node);
ID *task_geometry_read(bContext &C, Object &object, int component, bool evaluated);
ID *task_geometry_join(Main &bmain, ID &first, ID &second);
bool task_geometry_assign(Main &bmain, Object &object, ID &data);
void register_node_type_task_custom_group(bke::bNodeType *ntype);

/** Seed a new empty TaskNodeTree with Start -> Log Message ("Hello Task Editor"). */
void node_tree_task_default_init(const bContext *C, bNodeTree *ntree);

/**
 * Evaluate a single MultiFunction-capable pure node inside a TaskNodeTree using JSON inputs.
 * Writes serialized outputs JSON (or error string on failure) into
 * `ntree.runtime->task_mf_result_json`.
 */
bool evaluate_task_multi_function_node(bNodeTree &ntree,
                                       StringRef node_name,
                                       StringRef inputs_json);

namespace nodes {

inline bool socket_type_supported_in_task_script(const eNodeSocketDatatype socket_type)
{
  return ELEM(socket_type,
              SOCK_FLOAT,
              SOCK_INT,
              SOCK_BOOLEAN,
              SOCK_VECTOR,
              SOCK_RGBA,
              SOCK_STRING,
              SOCK_OBJECT,
              SOCK_COLLECTION,
              SOCK_MATERIAL,
              SOCK_IMAGE,
              SOCK_BUNDLE);
}

inline bool socket_type_supported_in_task_wedge(const eNodeSocketDatatype socket_type)
{
  return ELEM(socket_type, SOCK_INT, SOCK_FLOAT, SOCK_STRING, SOCK_BOOLEAN);
}

struct TaskScriptInputItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodePythonScript";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_script_input_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_script_input_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_script_input_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_script_input_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "input_items";
    static constexpr StringRefNull active_index = "active_input_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskPythonScript *>(node.storage);
    return {&storage->input_items.items,
            &storage->input_items.items_num,
            &storage->input_items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskPythonScript *>(node.storage);
    item.socket_type = short(socket_type);
    item.identifier = storage->input_items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskScriptInputItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "in_" + std::to_string(item.identifier);
  }
};

struct TaskScriptOutputItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodePythonScript";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_script_output_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_script_output_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_script_output_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_script_output_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "output_items";
    static constexpr StringRefNull active_index = "active_output_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskPythonScript *>(node.storage);
    return {&storage->output_items.items,
            &storage->output_items.items_num,
            &storage->output_items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskPythonScript *>(node.storage);
    item.socket_type = short(socket_type);
    item.identifier = storage->output_items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskScriptOutputItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "out_" + std::to_string(item.identifier);
  }
};

struct TaskWedgeItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskWedgeItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeWedge";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_wedge_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_wedge_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_wedge_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_wedge_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "wedge_items";
    static constexpr StringRefNull active_index = "active_wedge_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskWedgeInput *>(node.storage);
    return {&storage->wedge_items.items,
            &storage->wedge_items.items_num,
            &storage->wedge_items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
    dst.values_spec = BLI_strdup_null(dst.values_spec);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
    MEM_SAFE_DELETE(item->values_spec);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_wedge(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskWedgeInput *>(node.storage);
    item.socket_type = short(socket_type);
    item.mode = 0;
    item.identifier = storage->wedge_items.next_identifier++;
    item.range_start = 0.0f;
    item.range_stop = 1.0f;
    item.range_steps = 3;
    MEM_SAFE_DELETE(item.values_spec);
    item.values_spec = BLI_strdup("1, 2, 3");
    socket_items::set_item_name_and_make_unique<TaskWedgeItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "out_" + std::to_string(item.identifier);
  }
};

struct TaskMakeBundleItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeMakeBundle";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_make_bundle_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_make_bundle_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_make_bundle_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_make_bundle_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "bundle_items";
    static constexpr StringRefNull active_index = "active_bundle_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    item.socket_type = short(socket_type);
    item.identifier = storage->items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskMakeBundleItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "in_" + std::to_string(item.identifier);
  }
};

struct TaskMakeListItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeMakeList";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_make_list_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_make_list_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_make_list_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_make_list_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "list_items";
    static constexpr StringRefNull active_index = "active_list_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type) ||
        ELEM(socket_type, SOCK_INT_VECTOR, SOCK_ROTATION, SOCK_MATRIX, SOCK_TEXT_ID);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    item.socket_type = short(node.custom1);
    item.identifier = storage->items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskMakeListItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "in_" + std::to_string(item.identifier);
  }
};


inline std::string task_next_indexed_item_name(const NodeTaskBundleItems &storage,
                                               const NodeTaskScriptItem &self_item,
                                               const char *prefix)
{
  for (int k = 0;; k++) {
    std::string candidate = std::string(prefix) + std::to_string(k);
    bool exists = false;
    for (int i = 0; i < storage.items.items_num; i++) {
      const NodeTaskScriptItem &other = storage.items.items[i];
      if (&other != &self_item && other.name != nullptr && STREQ(other.name, candidate.c_str())) {
        exists = true;
        break;
      }
    }
    if (!exists) {
      return candidate;
    }
  }
}

struct TaskSequenceItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeSequence";
  static constexpr bool has_type = false;
  static constexpr bool has_name = false;
  static constexpr int min_items_num = 2;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_sequence_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_sequence_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_sequence_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_sequence_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "sequence_items";
    static constexpr StringRefNull active_index = "active_sequence_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static void init(bNode &node, ItemT &item)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    item.socket_type = SOCK_CUSTOM;
    item.identifier = storage->items.next_identifier++;
    const std::string name = task_next_indexed_item_name(*storage, item, "Then ");
    item.name = BLI_strdup(name.c_str());
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "Then " + std::to_string(item.identifier);
  }
};

struct TaskSwitchItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeSwitch";
  static constexpr bool has_type = false;
  static constexpr bool has_name = false;
  static constexpr int min_items_num = 2;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_switch_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_switch_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_switch_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_switch_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "case_items";
    static constexpr StringRefNull active_index = "active_case_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static void init(bNode &node, ItemT &item)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    item.socket_type = SOCK_CUSTOM;
    item.identifier = storage->items.next_identifier++;
    const std::string name = task_next_indexed_item_name(*storage, item, "Case ");
    item.name = BLI_strdup(name.c_str());
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "Case " + std::to_string(item.identifier);
  }
};

struct TaskBreakBundleItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeBreakBundle";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_break_bundle_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_break_bundle_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_break_bundle_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_break_bundle_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "bundle_items";
    static constexpr StringRefNull active_index = "active_bundle_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskBundleItems *>(node.storage);
    item.socket_type = short(socket_type);
    item.identifier = storage->items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskBreakBundleItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "out_" + std::to_string(item.identifier);
  }
};

struct TaskCustomEventItemsAccessor : public socket_items::SocketItemsAccessorDefaults {
  using ItemT = NodeTaskScriptItem;
  static StructRNA **item_srna;
  static int node_type;
  static constexpr StringRefNull node_idname = "TaskNodeCustomEvent";
  static constexpr bool has_type = true;
  static constexpr bool has_name = true;
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_task_custom_event_item_add";
    static constexpr StringRefNull remove_item = "NODE_OT_task_custom_event_item_remove";
    static constexpr StringRefNull move_item = "NODE_OT_task_custom_event_item_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_task_custom_event_items";
  };
  struct rna_names {
    static constexpr StringRefNull items = "event_items";
    static constexpr StringRefNull active_index = "active_event_index";
  };

  static socket_items::SocketItemsRef<ItemT> get_items_from_node(bNode &node)
  {
    auto *storage = static_cast<NodeTaskCustomEvent *>(node.storage);
    return {&storage->items.items, &storage->items.items_num, &storage->items.active_index};
  }

  static void copy_item(const ItemT &src, ItemT &dst)
  {
    dst = src;
    dst.name = BLI_strdup_null(dst.name);
  }

  static void destruct_item(ItemT *item)
  {
    MEM_SAFE_DELETE(item->name);
  }

  static void blend_write_item(BlendWriter *writer, const ItemT &item);
  static void blend_read_data_item(BlendDataReader *reader, ItemT &item);

  static eNodeSocketDatatype get_socket_type(const ItemT &item)
  {
    return eNodeSocketDatatype(item.socket_type);
  }

  static char **get_name(ItemT &item)
  {
    return &item.name;
  }

  static bool supports_socket_type(const eNodeSocketDatatype socket_type, const int /*ntree_type*/)
  {
    return socket_type_supported_in_task_script(socket_type);
  }

  static void init_with_socket_type_and_name(bNode &node,
                                             ItemT &item,
                                             const eNodeSocketDatatype socket_type,
                                             const char *name)
  {
    auto *storage = static_cast<NodeTaskCustomEvent *>(node.storage);
    item.socket_type = short(socket_type);
    item.identifier = storage->items.next_identifier++;
    socket_items::set_item_name_and_make_unique<TaskCustomEventItemsAccessor>(node, item, name);
  }

  static std::string socket_identifier_for_item(const ItemT &item)
  {
    return "out_" + std::to_string(item.identifier);
  }
};

}  // namespace nodes

}  // namespace blender
