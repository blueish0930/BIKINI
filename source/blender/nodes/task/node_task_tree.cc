/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_string.hh"
#include "BLI_listbase.hh"
#include <algorithm>

#include "BLT_translation.hh"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"
#include "DNA_space_types.h"

#include "BKE_context.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_common.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "NOD_task.hh"
#include "node_task_util.hh"

namespace blender {

bke::bNodeTreeType *ntreeType_Task = nullptr;

static void task_exec_socket_draw(bContext * /*C*/,
                                  ui::Layout *layout,
                                  PointerRNA * /*ptr*/,
                                  PointerRNA * /*node_ptr*/,
                                  const StringRef text)
{
  if (!text.is_empty()) {
    layout->label(text, ICON_NONE);
  }
}

static void task_exec_socket_draw_color(bContext * /*C*/,
                                        PointerRNA * /*ptr*/,
                                        PointerRNA * /*node_ptr*/,
                                        float *r_color)
{
  r_color[0] = 1.0f;
  r_color[1] = 1.0f;
  r_color[2] = 1.0f;
  r_color[3] = 1.0f;
}

static void task_exec_socket_draw_color_simple(const bke::bNodeSocketType * /*socket_type*/,
                                               float *r_color)
{
  r_color[0] = 1.0f;
  r_color[1] = 1.0f;
  r_color[2] = 1.0f;
  r_color[3] = 1.0f;
}

static void register_task_exec_socket_type()
{
  bke::bNodeSocketType *stype = MEM_new<bke::bNodeSocketType>(__func__);
  stype->free_self = [](bke::bNodeSocketType *type) { MEM_delete(type); };
  stype->idname = "NodeSocketTaskExec"_ustr;
  stype->label = N_("Exec");
  stype->type = SOCK_CUSTOM;
  stype->subtype = PROP_NONE;

  StructRNA *srna = stype->ext_socket.srna = RNA_struct_find("NodeSocketTaskExec");
  BLI_assert(srna != nullptr);
  RNA_struct_blender_type_set(srna, stype);

  stype->draw = task_exec_socket_draw;
  stype->draw_color = task_exec_socket_draw_color;
  stype->draw_color_simple = task_exec_socket_draw_color_simple;

  stype->use_link_limits_of_type = true;
  stype->input_link_limit = 0xFFF;
  stype->output_link_limit = 1;

  bke::node_register_socket_type(*stype);
}

static void register_task_settings_socket_type()
{
  bke::bNodeSocketType *type = MEM_new<bke::bNodeSocketType>(__func__);
  type->free_self = [](bke::bNodeSocketType *value) { MEM_delete(value); };
  type->idname = "NodeSocketTaskSettings"_ustr;
  type->label = N_("Settings");
  type->type = SOCK_CUSTOM;
  type->subtype = PROP_NONE;
  StructRNA *srna = type->ext_socket.srna = RNA_struct_find("NodeSocketTaskSettings");
  RNA_struct_blender_type_set(srna, type);
  type->draw = task_exec_socket_draw;
  type->draw_color = [](bContext *, PointerRNA *, PointerRNA *, float *color) {
    color[0] = 0.18f; color[1] = 0.74f; color[2] = 0.82f; color[3] = 1.0f;
  };
  type->draw_color_simple = [](const bke::bNodeSocketType *, float *color) {
    color[0] = 0.18f; color[1] = 0.74f; color[2] = 0.82f; color[3] = 1.0f;
  };
  type->use_link_limits_of_type = true;
  type->input_link_limit = 1;
  type->output_link_limit = 0xFFF;
  bke::node_register_socket_type(*type);
}

static void task_get_from_context(const bContext *C,
                                  bke::bNodeTreeType * /*treetype*/,
                                  bNodeTree **r_ntree,
                                  ID **r_id,
                                  ID **r_from)
{
  Scene *scene = CTX_data_scene(C);
  ID *scene_id = scene ? &scene->id : nullptr;

  const SpaceNode *snode = CTX_wm_space_node(C);
  if (snode && snode->selected_node_group && snode->selected_node_group->type == NTREE_TASK) {
    *r_ntree = snode->selected_node_group;
    *r_id = scene_id;
    *r_from = nullptr;
    return;
  }

  if (snode && snode->nodetree && snode->nodetree->type == NTREE_TASK &&
      snode->selected_node_group == snode->nodetree)
  {
    *r_ntree = snode->nodetree;
    *r_id = scene_id;
    *r_from = nullptr;
    return;
  }

  *r_ntree = nullptr;
  *r_id = nullptr;
  *r_from = nullptr;
}

static void foreach_nodeclass(void *calldata, bke::bNodeClassCallback func)
{
  func(calldata, NODE_CLASS_INPUT, N_("Query"));
  func(calldata, NODE_CLASS_CONVERTER, N_("Flow"));
  func(calldata, NODE_CLASS_GEOMETRY, N_("Object"));
  func(calldata, NODE_CLASS_SCRIPT, N_("Bridge"));
  func(calldata, NODE_CLASS_OUTPUT, N_("Debug"));
  func(calldata, NODE_CLASS_GROUP, N_("Group"));
  func(calldata, NODE_CLASS_LAYOUT, N_("Layout"));
}

/* Menu sockets are runtime values, so a connected menu must keep all alternatives visible.
 * Keep the socket data and links when switching a local menu, just as native nodes do. */
static bool menu_matches(const bNodeTree &tree,
                         bNode &node,
                         const char *name,
                         std::initializer_list<int> values)
{
  const bNodeSocket *socket = bke::node_find_socket(node, SOCK_IN, UString(name));
  if (!socket) {
    return false;
  }
  for (const bNodeLink &link : tree.links) {
    if (link.tosock == socket && !link.is_muted()) {
      return true;
    }
  }
  const int value = socket->default_value_typed<bNodeSocketValueMenu>()->value;
  return std::find(values.begin(), values.end(), value) != values.end();
}

static void update_socket_visibility(bNodeTree &tree, bNode &node)
{
  if (task_production_update_visibility(node)) return;
  auto show = [&](const char *name, const bool available) {
    if (bNodeSocket *socket = bke::node_find_socket(node, SOCK_IN, UString(name))) {
      bke::node_set_socket_availability(tree, *socket, available);
    }
  };
  auto show_out = [&](const char *name, const bool available) {
    if (bNodeSocket *socket = bke::node_find_socket(node, SOCK_OUT, UString(name))) {
      bke::node_set_socket_availability(tree, *socket, available);
    }
  };
  auto mode = [&](const char *name, std::initializer_list<int> values) {
    return menu_matches(tree, node, name, values);
  };
  auto bool_active = [&](const char *name) {
    const bNodeSocket *socket = bke::node_find_socket(node, SOCK_IN, UString(name));
    if (!socket) {
      return false;
    }
    for (const bNodeLink &link : tree.links) {
      if (link.tosock == socket && !link.is_muted()) {
        return true;
      }
    }
    return socket->default_value != nullptr &&
           socket->default_value_typed<bNodeSocketValueBoolean>()->value != 0;
  };
  const bool settings_consumer = ELEM(StringRef(node.idname),
                                      "TaskNodeModifyModifiers",
                                      "TaskNodeRunOperator",
                                      "TaskNodeImportAsset",
                                      "TaskNodeExportAsset",
                                      "TaskNodeRender",
                                      "TaskNodeBakeTexture");
  const bNode *unified_source = nullptr;
  if (settings_consumer) {
    if (STREQ(node.idname, "TaskNodeImportAsset")) show("Format", true);
    if (STREQ(node.idname, "TaskNodeRender")) {
      show("Engine", true); show("Resolution X", true); show("Resolution Y", true);
    }
    if (STREQ(node.idname, "TaskNodeBakeTexture")) {
      show("Bake Type", true);
      show("Selected To Active", true);
      show("Margin", true);
    }
    for (const bNodeLink &link : tree.links) {
      if (link.tonode == &node && STREQ(link.tosock->identifier, "Settings Bundle") &&
          STREQ(link.fromnode->idname, "TaskNodeSettings") && !link.is_muted()) unified_source = link.fromnode;
    }
  }
  if (STREQ(node.idname, "TaskNodeCreatePrimitive")) {
    const bool mesh = node.custom1 == 0, curve = node.custom1 == 1, points = node.custom1 == 2;
    show("Size", (mesh && mode("Primitive", {0, 1, 8})) || (points && mode("Primitive", {0, 2})));
    show("Radius", (mesh && mode("Primitive", {2, 3, 4, 5, 6})) ||
                   (curve && mode("Primitive", {1, 3, 4})) || (points && mode("Primitive", {1})));
    show("Top Radius", mesh && mode("Primitive", {5}));
    show("Minor Radius", mesh && mode("Primitive", {6}));
    show("Depth", mesh && mode("Primitive", {4, 5}));
    show("Segments", mesh && mode("Primitive", {2, 4, 5, 6}));
    show("Rings", mesh && mode("Primitive", {2, 6}));
    show("Subdivisions", mesh && mode("Primitive", {3}));
    show("Vertices X", mesh && mode("Primitive", {8}));
    show("Vertices Y", mesh && mode("Primitive", {8}));
    show("Length", curve && mode("Primitive", {0}));
    show("Resolution", curve && mode("Primitive", {1, 2, 3, 4}));
    show("Turns", curve && mode("Primitive", {4}));
    show("Height", curve && mode("Primitive", {4}));
    show("Start Angle", curve && mode("Primitive", {3}));
    show("Sweep Angle", curve && mode("Primitive", {3}));
    for (const char *name : {"Start", "End", "Start Handle", "End Handle"}) {
      show(name, curve && mode("Primitive", {2}));
    }
    show("Count", points);
    show("Seed", points && mode("Primitive", {2}));
    show("Point Radius", points);
  }
  else if (STREQ(node.idname, "TaskNodeMeshOps")) {
    show("Cuts", mode("Operation", {2}));
    show("Smoothness", mode("Operation", {2}));
    show("Distance", mode("Operation", {5}));
    show("Inside", mode("Operation", {6}));
    show("Sides", mode("Operation", {8}));
    show_out("Objects", mode("Operation", {10, 11}));
  }
  else if (STREQ(node.idname, "TaskNodeUVOps")) {
    show("Angle Limit", mode("Operation", {0}));
    show("Island Margin", mode("Operation", {0}));
    show("Margin", mode("Operation", {4}));
    show("Rotate", mode("Operation", {4}));
    show("UV Name", mode("Operation", {7, 8}));
  }
  else if (STREQ(node.idname, "TaskNodeSceneCleanup")) {
    show("Data Type", mode("Operation", {0}));
    show("Objects", mode("Operation", {1}));
    show("Object Data", mode("Operation", {1}));
    show("Materials", mode("Operation", {1}));
  }
  else if (STREQ(node.idname, "TaskNodeInputObject")) {
    show("Object", !(node.custom1 & 1));
  }
  else if (STREQ(node.idname, "TaskNodeModifyModifiers")) {
    const bool settings = mode("Operation", {0, 1});
    show("Settings Bundle", settings);
    show("Show Viewport", settings);
    show("Show Render", settings);
  }
  else if (STREQ(node.idname, "TaskNodeSettings")) {
    if (bke::node_find_socket(node, SOCK_IN, "width_pct"_ustr)) {
      show("width", !mode("offset_type", {3}));
      show("width_pct", mode("offset_type", {3}));
    }
  }
  else if (STREQ(node.idname, "TaskNodeRunOperator")) {
    const bool uses_objects = mode("Context Mode", {1, 2});
    show("Objects", uses_objects);
    show_out("Objects", uses_objects);
  }
  else if (STREQ(node.idname, "TaskNodeSetParent")) {
    show("Parent", mode("Mode", {0}));
  }
  else if (STREQ(node.idname, "TaskNodeFileOp")) {
    show("Source Path", mode("Operation", {0, 1, 2, 3}));
    show("Destination Path", mode("Operation", {0, 1, 2, 4}));
    show("Overwrite", mode("Operation", {0, 1, 2}));
    show_out("Result Path", mode("Operation", {0, 1, 2, 4}));
  }
  else if (STREQ(node.idname, "TaskNodeGetProperty")) {
    show("Object", mode("Target Type", {0}));
    show("Material", mode("Target Type", {2}));
    show("Collection", mode("Target Type", {3}));
    show("Image", mode("Target Type", {4}));
    show_out("Float", mode("Value Type", {0}));
    show_out("Int", mode("Value Type", {1}));
    show_out("Bool", mode("Value Type", {2}));
    show_out("String", mode("Value Type", {3}));
    show_out("Vector", mode("Value Type", {4}));
    show_out("Object", mode("Value Type", {5}));
  }
  else if (STREQ(node.idname, "TaskNodeSetProperty")) {
    const bool target_objects = mode("Target Type", {0});
    show("Objects", target_objects);
    show("Material", mode("Target Type", {2}));
    show("Collection", mode("Target Type", {3}));
    show("Image", mode("Target Type", {4}));
    show("Float", mode("Value Type", {0}));
    show("Int", mode("Value Type", {1}));
    show("Bool", mode("Value Type", {2}));
    show("String", mode("Value Type", {3, 6}));
    show("Vector", mode("Value Type", {4}));
    show("Value Object", mode("Value Type", {5}));
    show_out("Objects", target_objects);
  }
  else if (STREQ(node.idname, "TaskNodeListOp")) {
    eNodeSocketDatatype item_type = SOCK_STRING;
    if (node.storage != nullptr) {
      const auto &storage = *static_cast<const NodeTaskListOp *>(node.storage);
      if (nodes::socket_type_supported_in_task_script(
              eNodeSocketDatatype(storage.item_socket_type)))
      {
        item_type = eNodeSocketDatatype(storage.item_socket_type);
      }
    }
    const bool filter_op = mode("Operation", {5});
    const bool filter_text = filter_op && ELEM(item_type,
                                               SOCK_STRING,
                                               SOCK_OBJECT,
                                               SOCK_COLLECTION,
                                               SOCK_MATERIAL,
                                               SOCK_IMAGE);
    const bool filter_int = filter_op && item_type == SOCK_INT;
    const bool filter_float = filter_op && item_type == SOCK_FLOAT;
    const bool filter_bool = filter_op && item_type == SOCK_BOOLEAN;
    const bool filter_vec = filter_op && ELEM(item_type, SOCK_VECTOR, SOCK_RGBA);
    const bool filter_bundle = filter_op && item_type == SOCK_BUNDLE;

    show("Index", mode("Operation", {1}));
    show("Start", mode("Operation", {2}));
    show("End", mode("Operation", {2}));
    show("List B", mode("Operation", {3}));
    show("Pattern", filter_text);
    show("Min Int", filter_int);
    show("Max Int", filter_int);
    show("Min Float", filter_float);
    show("Max Float", filter_float);
    show("Match Value", filter_bool);
    show("Min Length", filter_vec);
    show("Max Length", filter_vec);
    show("Key Name", filter_bundle);
    show_out("Length", mode("Operation", {0}));
    show_out("Element", mode("Operation", {1}));
    show_out("List", mode("Operation", {2, 3, 4, 5, 6}));
  }
  else if (STREQ(node.idname, "TaskNodeRange")) {
    const bool is_int = mode("Data Type", {0});
    const bool is_float = mode("Data Type", {1});
    show("Start Int", is_int);
    show("Stop Int", is_int);
    show("Step Int", is_int);
    show("Start Float", is_float);
    show("Stop Float", is_float);
    show("Step Float", is_float);
    show_out("Ints", is_int);
    show_out("Floats", is_float);
  }
  else if (STREQ(node.idname, "TaskNodeReadData")) {
    show("File Path", mode("Source", {0}));
    show("Inline Text", mode("Source", {1}));
    show_out("Root Bundle", mode("Format", {0, 1}));
  }
  else if (STREQ(node.idname, "TaskNodeRender")) {
    const bool use_overrides = mode("Mode", {0, 1, 2});
    show("Output Path", use_overrides);
    show("Camera", use_overrides);
    show("Resolution X", use_overrides);
    show("Resolution Y", use_overrides);
    show("Settings Bundle", use_overrides);
    show("Engine", mode("Mode", {0, 1}));
    show("Frame", mode("Mode", {0, 2}));
    show_out("Image", mode("Mode", {0, 2, 3}));
  }
  else if (STREQ(node.idname, "TaskNodeImportAsset")) {
    show("Settings", mode("Format", {0, 1, 2, 3, 4, 5, 6, 7}));
  }
  else if (STREQ(node.idname, "TaskNodeExportSettings")) {
    show("GLTF Format", mode("Format", {0}));
    show("Apply Modifiers", mode("Format", {0, 1, 2, 5, 6}));
    show("Export Materials", mode("Format", {0, 2, 3}));
    show("Export UVs", mode("Format", {0, 2, 3, 4, 6}));
    show("Export Normals", mode("Format", {0, 2, 3, 4, 6}));
    show("Export Animations", mode("Format", {0, 1, 3}));
    show("Triangulate", mode("Format", {2}));
    show("ASCII Format", mode("Format", {5, 6}));
    show("Global Scale", mode("Format", {1, 2, 4, 5, 6}));
    show("Forward Axis", mode("Format", {1, 2, 5, 6}));
    show("Up Axis", mode("Format", {1, 2, 5, 6}));
    show("Frame Start", mode("Format", {4}));
    show("Frame End", mode("Format", {4}));
  }
  else if (STREQ(node.idname, "TaskNodeExportAsset")) {
    bool from_export_settings = false;
    for (const bNodeLink &link : tree.links) {
      if (link.tonode == &node && STREQ(link.tosock->identifier, "Settings Bundle") &&
          (STREQ(link.fromnode->idname, "TaskNodeExportSettings") ||
           (STREQ(link.fromnode->idname, "TaskNodeSettings") &&
            static_cast<const NodeTaskSettings *>(link.fromnode->storage)->target == 2)) &&
          !link.is_muted())
      {
        from_export_settings = true;
      }
    }
    show("Format", !from_export_settings);
  }
  else if (STREQ(node.idname, "TaskNodeTransformObject")) {
    const bool set_or_delta = mode("Mode", {0, 1});
    const bool apply_mode = mode("Mode", {2});
    show("Location", set_or_delta);
    show("Rotation", set_or_delta);
    show("Scale", set_or_delta);
    show("Apply Location", apply_mode);
    show("Apply Rotation", apply_mode);
    show("Apply Scale", apply_mode);
  }
  else if (STREQ(node.idname, "TaskNodeAssignMaterial")) {
    show("Material", mode("Operation", {0, 1}));
    show("Target Material", mode("Operation", {1}));
    show("Slot Index", mode("Operation", {0}));
  }
  else if (STREQ(node.idname, "TaskNodeManageCollection")) {
    show("Collection", mode("Operation", {1, 2, 3, 4}));
    show("Collection Name", mode("Operation", {0}));
    show("Parent Collection", mode("Operation", {0}));
    show("Objects", mode("Operation", {1, 2, 3}));
    show("Hide Viewport", mode("Operation", {4}));
    show("Hide Render", mode("Operation", {4}));
  }
  else if (STREQ(node.idname, "TaskNodeWriteData")) {
    show("Bundle", mode("Format", {0}));
    show("Rows", mode("Format", {0, 1}));
    show("Text", mode("Format", {2}));
    show("Indent", mode("Format", {0}));
    show("Delimiter", mode("Format", {1}));
  }
  else if (STREQ(node.idname, "TaskNodeBakeTexture")) {
    const bool sel_to_active = bool_active("Selected To Active");
    const bool from_bake_settings = unified_source &&
                                    static_cast<const NodeTaskSettings *>(unified_source->storage)->target == 5;
    show("Bake Type", !from_bake_settings);
    show("Selected To Active", !from_bake_settings);
    show("Margin", !from_bake_settings);
    show("High Poly Objects", sel_to_active || from_bake_settings);
    show("Extrusion", !from_bake_settings && sel_to_active);
  }
  else if (STREQ(node.idname, "TaskNodeHttpRequest")) {
    const bool has_body_verb = mode("Method", {1, 2});
    show("Body Mode", has_body_verb);
    show("Body Text", has_body_verb && mode("Body Mode", {1}));
    show("Body Bundle", has_body_verb && mode("Body Mode", {2}));
  }
  else if (STREQ(node.idname, "TaskNodePartition")) {
    show("Pattern", mode("Mode", {0, 1}));
    show("Key Name", mode("Mode", {2}));
  }
  else if (ELEM(StringRef(node.idname), "TaskNodeForEach", "TaskNodeWedge")) {
    show("Max Workers", mode("Execution Mode", {1}));
    show("Cache Output Path", mode("Cache Mode", {1}));
  }
  if (unified_source) {
    const int target = static_cast<const NodeTaskSettings *>(unified_source->storage)->target;
    if ((STREQ(node.idname, "TaskNodeExportAsset") && target == 2) ||
        (STREQ(node.idname, "TaskNodeImportAsset") && target == 3)) show("Format", false);
    if (STREQ(node.idname, "TaskNodeRender") && target == 4) {
      show("Engine", false);
      show("Resolution X", false);
      show("Resolution Y", false);
    }
  }
}

static void update(bNodeTree *ntree)
{
  /* Task trees are NEVER auto-evaluated on tree update, file load, or depsgraph flush. */
  bke::node_tree_set_output(*ntree);
  ntree_update_reroute_nodes(ntree);
  for (bNode &node : ntree->nodes) {
    if (STREQ(node.idname, "TaskNodeSequence")) {
      task_sequence_ensure_storage(node);
    }
    else if (STREQ(node.idname, "TaskNodeSwitch")) {
      task_switch_ensure_storage(node);
    }
    if (STREQ(node.idname, "TaskNodeMakeList") && node.storage) {
      auto &items = static_cast<NodeTaskBundleItems *>(node.storage)->items;
      for (int i = 0; i < items.items_num; i++) items.items[i].socket_type = node.custom1;
    }
    update_socket_visibility(*ntree, node);
  }
}

static bool task_node_tree_socket_type_valid(bke::bNodeTreeType * /*ntreetype*/,
                                             const bke::bNodeSocketType *socket_type)
{
  if (socket_type->type == SOCK_CUSTOM) {
    return ELEM(socket_type->idname, "NodeSocketTaskExec"_ustr, "NodeSocketTaskSettings"_ustr);
  }
  return bke::node_is_static_socket_type(*socket_type) &&
         (ELEM(socket_type->type,
               SOCK_FLOAT,
               SOCK_INT,
               SOCK_BOOLEAN,
               SOCK_VECTOR,
               SOCK_INT_VECTOR,
               SOCK_RGBA,
               SOCK_ROTATION,
               SOCK_MATRIX,
               SOCK_STRING) ||
          ELEM(socket_type->type,
               SOCK_OBJECT,
               SOCK_COLLECTION,
               SOCK_MATERIAL,
               SOCK_IMAGE,
               SOCK_TEXT_ID,
               SOCK_MENU,
               SOCK_BUNDLE,
               SOCK_COLOR_RAMP,
               SOCK_CURVE,
               SOCK_GEOMETRY));
}

static bool task_validate_link(const eNodeSocketDatatype from_type,
                               const eNodeSocketDatatype to_type)
{
  if (from_type == SOCK_CUSTOM || to_type == SOCK_CUSTOM) {
    /* Further refined by socket idname in node_tree_update.cc so Exec only links to Exec while
     * NodeSocketVirtual extend sockets still accept data links. */
    return true;
  }
  if (ELEM(from_type, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_INT_VECTOR, SOCK_RGBA) &&
      ELEM(to_type, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_INT_VECTOR, SOCK_RGBA))
  {
    return true;
  }
  if (ELEM(from_type, SOCK_FLOAT, SOCK_VECTOR) && to_type == SOCK_ROTATION) {
    return true;
  }
  if (from_type == SOCK_ROTATION && to_type == SOCK_VECTOR) {
    return true;
  }
  if ((from_type == SOCK_MATRIX && to_type == SOCK_ROTATION) ||
      (from_type == SOCK_ROTATION && to_type == SOCK_MATRIX))
  {
    return true;
  }
  return from_type == to_type;
}

void register_node_tree_type_task()
{
  register_task_exec_socket_type();
  register_task_settings_socket_type();

  bke::bNodeTreeType *tt = ntreeType_Task = MEM_new<bke::bNodeTreeType>(__func__);

  tt->type = NTREE_TASK;
  tt->idname = "TaskNodeTree"_ustr;
  tt->group_idname = "TaskNodeGroup"_ustr;
  tt->ui_name = N_("Task Editor");
  tt->ui_icon = ICON_SEQUENCE;
  tt->ui_description = N_("Explicit-run automation pipelines, scene operations, and batch tasks");
  tt->asset_catalog_path_prefix = "Task Editor";

  tt->foreach_nodeclass = foreach_nodeclass;
  tt->update = update;
  tt->get_from_context = task_get_from_context;
  tt->validate_link = task_validate_link;
  tt->valid_socket_type = task_node_tree_socket_type_valid;

  tt->rna_ext.srna = RNA_TaskNodeTree;

  bke::node_tree_type_add(*tt);
}

void node_tree_task_default_init(const bContext *C, bNodeTree *ntree)
{
  BLI_assert(ntree != nullptr && ntree->type == NTREE_TASK);
  BLI_assert(ntree->nodes.count() == 0);

  ntree->tree_interface.add_socket(
      "Exec",
      "Execution flow entering this Task tree",
      "NodeSocketTaskExec",
      NODE_INTERFACE_SOCKET_INPUT,
      nullptr);
  ntree->tree_interface.add_socket(
      "Then",
      "Execution flow leaving this Task tree",
      "NodeSocketTaskExec",
      NODE_INTERFACE_SOCKET_OUTPUT,
      nullptr);

  bNode *group_in = bke::node_add_node(C, *ntree, "NodeGroupInput"_ustr);
  bNode *group_out = bke::node_add_node(C, *ntree, "NodeGroupOutput"_ustr);

  group_in->location[0] = -220.0f;
  group_in->location[1] = 80.0f;
  group_out->location[0] = 220.0f;
  group_out->location[1] = 80.0f;

  ntree->tree_interface.tag_items_changed();
  BKE_ntree_update_tag_all(ntree);
  if (Main *bmain = C ? CTX_data_main(C) : nullptr) {
    BKE_main_ensure_invariants(*bmain, ntree->id);
  }

  bNodeSocket *from_sock = nullptr;
  for (bNodeSocket &sock : group_in->outputs) {
    if (STREQ(sock.idname, "NodeSocketTaskExec")) {
      from_sock = &sock;
      break;
    }
  }
  bNodeSocket *to_sock = nullptr;
  for (bNodeSocket &sock : group_out->inputs) {
    if (STREQ(sock.idname, "NodeSocketTaskExec")) {
      to_sock = &sock;
      break;
    }
  }
  if (from_sock && to_sock) {
    bke::node_add_link(*ntree, *group_in, *from_sock, *group_out, *to_sock);
  }

  bke::node_set_active(*ntree, *group_in);
}

}  // namespace blender
