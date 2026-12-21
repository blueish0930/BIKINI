/* SPDX-FileCopyrightText: 2008 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 */

#include "AS_asset_representation.hh"

#include <cstring>
#include <limits>
#include <ostream>

#include "BKE_node_socket_value.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"
#include "BLI_vector_set.hh"

#include "DNA_ID.h"
#include "DNA_gpencil_legacy_types.h"
#include "DNA_material_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_windowmanager_types.h"

#include "MEM_guardedalloc.h"

#include "BKE_anim_data.hh"
#include "BKE_annotations.h"
#include "BKE_asset.hh"
#include "BKE_attribute.hh"
#include "BKE_camera.h"
#include "BKE_collection.hh"
#include "BKE_compositor.hh"
#include "BKE_compute_context_cache.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_idprop.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_lib_query.hh"
#include "BKE_lib_remap.hh"
#include "BKE_main.hh"
#include "BKE_material.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_object.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_node_tree_zones.hh"
#include "BKE_scene.hh"
#include "BKE_screen.hh"
#include "BKE_world.h"

#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_matrix.hh"

#include "DNA_camera_types.h"
#include "DNA_layer_types.h"
#include "DNA_light_types.h"
#include "DNA_material_types.h"
#include "DNA_mesh_types.h"
#include "DNA_scene_types.h"
#include "DNA_view3d_types.h"
#include "DNA_world_types.h"

#include "BLI_vector.hh"

#include "DRW_engine.hh"

#include "BLT_translation.hh"

#include "ED_asset_shelf.hh"
#include "ED_image.hh"
#include "ED_node.hh"
#include "ED_node_preview.hh"
#include "ED_screen.hh"
#include "ED_space_api.hh"
#include "ED_view3d_offscreen.hh"

#include "GEO_mesh_primitive_grid.hh"

#include "RE_pipeline.h"

#include "UI_view2d.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"
#include "DEG_depsgraph_query.hh"

#include "BLO_read_write.hh"

#include "DNA_object_enums.h"
#include "DNA_view3d_enums.h"

#include "GPU_framebuffer.hh"
#include "GPU_texture.hh"
#include "GPU_viewport.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "RNA_access.hh"
#include "RNA_define.hh"
#include "RNA_enum_types.hh"
#include "RNA_prototypes.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "NOD_image.hh"
#include "NOD_trace_values.hh"

#include "COM_undefined_node_operation.hh"

#include "io_utils.hh"

#include "node_intern.hh" /* own include */

namespace blender {

/* Session memory: last node-editor tree type and last Image Process / Task Editor group. */
static char g_last_node_tree_idname[64] = "";
static int g_last_image_node_group_session_uid = 0;
static int g_last_task_node_group_session_uid = 0;

static void remember_node_editor_tree(const SpaceNode &snode)
{
  if (snode.tree_idname[0]) {
    STRNCPY_UTF8(g_last_node_tree_idname, snode.tree_idname);
  }
  /* Prefer explicit Image Process picks / roots even when currently nested in Geometry (Import
   * Points) or about to switch tree type away. */
  if (snode.selected_node_group && snode.selected_node_group->type == NTREE_IMAGE) {
    g_last_image_node_group_session_uid = int(snode.selected_node_group->id.session_uid);
  }
  else if (snode.nodetree && snode.nodetree->type == NTREE_IMAGE) {
    g_last_image_node_group_session_uid = int(snode.nodetree->id.session_uid);
  }
  else if (snode.edittree && snode.edittree->type == NTREE_IMAGE) {
    g_last_image_node_group_session_uid = int(snode.edittree->id.session_uid);
  }
  else if (STREQ(snode.tree_idname, "ImageNodeTree")) {
    /* User unlinked the active Image group (header X). Clear session memory so redraw
     * does not re-stick the previous tree via ED_node_image_process_group_restore. */
    g_last_image_node_group_session_uid = 0;
  }

  if (snode.selected_node_group && snode.selected_node_group->type == NTREE_TASK) {
    g_last_task_node_group_session_uid = int(snode.selected_node_group->id.session_uid);
  }
  else if (snode.nodetree && snode.nodetree->type == NTREE_TASK) {
    g_last_task_node_group_session_uid = int(snode.nodetree->id.session_uid);
  }
  else if (snode.edittree && snode.edittree->type == NTREE_TASK) {
    g_last_task_node_group_session_uid = int(snode.edittree->id.session_uid);
  }
  else if (STREQ(snode.tree_idname, "TaskNodeTree")) {
    /* User unlinked the active Task group (header X). Clear session memory so redraw
     * does not re-stick the previous tree via ED_node_task_group_restore. */
    g_last_task_node_group_session_uid = 0;
  }
}

void ED_node_image_process_group_remember(const SpaceNode *snode)
{
  if (snode) {
    remember_node_editor_tree(*snode);
  }
}

void ED_node_task_group_remember(const SpaceNode *snode)
{
  if (snode) {
    remember_node_editor_tree(*snode);
  }
}

static bNodeTree *find_image_node_group_by_session_uid(Main *bmain, const int session_uid)
{
  if (!bmain || session_uid == 0) {
    return nullptr;
  }
  for (bNodeTree &ntree : bmain->nodetrees) {
    if (ntree.type == NTREE_IMAGE && int(ntree.id.session_uid) == session_uid) {
      return &ntree;
    }
  }
  return nullptr;
}

static bNodeTree *find_task_node_group_by_session_uid(Main *bmain, const int session_uid)
{
  if (!bmain || session_uid == 0) {
    return nullptr;
  }
  for (bNodeTree &ntree : bmain->nodetrees) {
    if (ntree.type == NTREE_TASK && int(ntree.id.session_uid) == session_uid) {
      return &ntree;
    }
  }
  return nullptr;
}

bNodeTree *ED_node_image_process_group_restore(Main *bmain)
{
  return find_image_node_group_by_session_uid(bmain, g_last_image_node_group_session_uid);
}

bNodeTree *ED_node_task_group_restore(Main *bmain)
{
  return find_task_node_group_by_session_uid(bmain, g_last_task_node_group_session_uid);
}

/* ******************** tree path ********************* */

static void tag_guide_geometry_eval(SpaceNode & /*snode*/)
{
  /* Entering/exiting a node group only changes the editor path. Do not recook the modifier. */
}

void ED_node_tree_start(ARegion *region, SpaceNode *snode, bNodeTree *ntree, ID *id, ID *from)
{
  for (bNodeTreePath &path : snode->treepath.items_mutable()) {
    MEM_delete(&path);
  }
  snode->treepath.clear_no_delete();

  if (ntree) {
    bNodeTreePath *path = MEM_new<bNodeTreePath>("node tree path");
    path->nodetree = ntree;
    path->parent_key = bke::NODE_INSTANCE_KEY_BASE;

    /* Set initial view center from node tree. */
    copy_v2_v2(path->view_center, ntree->view_center);
    path->view_width = ntree->view_width;

    if (region) {
      /* Leave the zoom level unchanged if it hasn't been set before. */
      if (ntree->view_width != 0.0f) {
        ui::view2d_size_x_set(&region->v2d, ntree->view_width);
      }
      ui::view2d_center_set(&region->v2d, ntree->view_center[0], ntree->view_center[1]);
    }

    if (id) {
      STRNCPY_UTF8(path->display_name, id->name + 2);
    }

    BLI_addtail(&snode->treepath, path);

    if (ntree->type != NTREE_GEOMETRY) {
      /* This can probably be removed for all node tree types. It mainly exists because it was not
       * possible to store id references in custom properties. Also see #36024. I don't want to
       * remove it for all tree types in bcon3 though. */
      id_us_ensure_real(&ntree->id);
    }
  }

  /* update current tree */
  snode->nodetree = snode->edittree = ntree;
  snode->id = id;
  snode->from = from;

  if (ntree && ELEM(ntree->type, NTREE_IMAGE, NTREE_TASK)) {
    snode->selected_node_group = ntree;
    if (ntree->type == NTREE_IMAGE && snode->runtime) {
      snode->runtime->image_eval_dirty = true;
      snode->runtime->image_eval_frame = std::numeric_limits<int>::min();
    }
  }
  else if (STREQ(snode->tree_idname, "ImageNodeTree") || STREQ(snode->tree_idname, "TaskNodeTree"))
  {
    /* Explicit clear (unlink / empty start): drop group pointer so template_ID X sticks. */
    snode->selected_node_group = nullptr;
  }

  remember_node_editor_tree(*snode);

  ED_node_set_active_viewer_key(snode);
  snode->runtime->node_can_sync_states.clear();

  tag_guide_geometry_eval(*snode);

  WM_main_add_notifier(NC_SCENE | ND_NODES, nullptr);
}

void ED_node_tree_push(ARegion *region, SpaceNode *snode, bNodeTree *ntree, bNode *gnode)
{
  bNodeTreePath *path = MEM_new<bNodeTreePath>("node tree path");
  bNodeTreePath *prev_path = snode->treepath.last();
  path->nodetree = ntree;
  if (gnode) {
    if (prev_path) {
      path->parent_key = bke::node_instance_key(prev_path->parent_key, prev_path->nodetree, gnode);
    }
    else {
      path->parent_key = bke::NODE_INSTANCE_KEY_BASE;
    }

    STRNCPY_UTF8(path->node_name, gnode->name);
    STRNCPY_UTF8(path->display_name, gnode->name);
  }
  else {
    path->parent_key = bke::NODE_INSTANCE_KEY_BASE;
  }

  /* Set initial view center from node tree. */
  copy_v2_v2(path->view_center, ntree->view_center);
  path->view_width = ntree->view_width;
  if (region) {
    if (ntree->view_width != 0.0f) {
      ui::view2d_size_x_set(&region->v2d, ntree->view_width);
    }
    ui::view2d_center_set(&region->v2d, ntree->view_center[0], ntree->view_center[1]);
  }

  BLI_addtail(&snode->treepath, path);

  id_us_ensure_real(&ntree->id);

  /* update current tree
   * NOTE: Do NOT change snode->tree_idname here. Import Points nests a GeometryNodeTree under
   * Image Process — the editor must stay Image Process; only edittree/path change. Menus use
   * edit_tree.bl_idname when nested (see node_add menus). */
  snode->edittree = ntree;

  /* Force Image Process editor type when nesting Geometry under an Image root (switching must not
   * flip to Geometry Nodes / object modifier UI). */
  if (snode->nodetree && snode->nodetree->type == NTREE_IMAGE && ntree &&
      ntree->type == NTREE_GEOMETRY && ntreeType_Image)
  {
    STRNCPY_UTF8(snode->tree_idname, ntreeType_Image->idname.c_str());
  }

  ED_node_set_active_viewer_key(snode);
  snode->runtime->node_can_sync_states.clear();

  tag_guide_geometry_eval(*snode);

  WM_main_add_notifier(NC_SCENE | ND_NODES, nullptr);
}

void ED_node_tree_pop(ARegion *region, SpaceNode *snode)
{
  bNodeTreePath *path = snode->treepath.last();

  /* don't remove root */
  if (path == snode->treepath.first_) {
    return;
  }

  BLI_remlink(&snode->treepath, path);
  MEM_delete(path);

  /* update current tree */
  path = snode->treepath.last();
  snode->edittree = path->nodetree;

  /* Set view center and zoom from node tree path. */
  if (region) {
    if (path->view_width != 0.0f) {
      ui::view2d_size_x_set(&region->v2d, path->view_width);
    }
    ui::view2d_center_set(&region->v2d, path->view_center[0], path->view_center[1]);
  }

  ED_node_set_active_viewer_key(snode);
  snode->runtime->node_can_sync_states.clear();

  tag_guide_geometry_eval(*snode);

  WM_main_add_notifier(NC_SCENE | ND_NODES, nullptr);
}

int ED_node_tree_depth(SpaceNode *snode)
{
  return snode->treepath.count();
}

bNodeTree *ED_node_tree_get(SpaceNode *snode, int level)
{
  bNodeTreePath *path;
  int i;
  for (path = snode->treepath.last(), i = 0; path; path = path->prev, i++) {
    if (i == level) {
      return path->nodetree;
    }
  }
  return nullptr;
}

int ED_node_tree_path_length(SpaceNode *snode)
{
  int length = 0;

  for (const auto [i, path] : snode->treepath.enumerate()) {
    length += strlen(path.display_name);
    if (i > 0) {
      length += 1; /* for separator char */
    }
  }
  return length;
}

void ED_node_tree_path_get(SpaceNode *snode, char *value)
{

#ifndef NDEBUG
  const char *value_orig = value;
#endif
  /* Note that the caller ensures there is enough space available. */
  for (const auto [i, path] : snode->treepath.enumerate()) {
    const int len = strlen(path.display_name);
    if (i != 0) {
      *value++ = '/';
    }
    memcpy(value, path.display_name, len);
    value += len;
  }
  *value = '\0';
  BLI_assert(ptrdiff_t(ED_node_tree_path_length(snode)) == ptrdiff_t(value - value_orig));
}

void ED_node_set_active_viewer_key(SpaceNode *snode)
{
  bNodeTreePath *path = snode->treepath.last();
  /* Image Process changes the Viewer instance only on explicit activation. */
  if (ED_node_is_image(snode)) {
    return;
  }
  if (snode->nodetree && path) {
    /* A change in active viewer may result in the change of the output node used by the
     * compositor, so we need to get notified about such changes. */
    if (snode->nodetree->active_viewer_key.value != path->parent_key.value &&
        snode->nodetree->type == NTREE_COMPOSIT)
    {
      DEG_id_tag_update(&snode->nodetree->id, ID_RECALC_NTREE_OUTPUT);
      WM_main_add_notifier(NC_NODE, nullptr);
    }
    snode->nodetree->active_viewer_key = path->parent_key;
  }
}

void ED_node_cursor_location_get(const SpaceNode *snode, float value[2])
{
  copy_v2_v2(value, snode->runtime->cursor);
}

void ED_node_cursor_location_set(SpaceNode *snode, const float value[2])
{
  copy_v2_v2(snode->runtime->cursor, value);
}

namespace ed::space_node {

float2 space_node_group_offset(const SpaceNode &snode)
{
  const bNodeTreePath *path = snode.treepath.last();

  if (path && path->prev) {
    return float2(path->view_center) - float2(path->prev->view_center);
  }
  return float2(0);
}

std::optional<nodes::FoundNestedNodeID> find_nested_node_id_in_root(const SpaceNode &snode,
                                                                    const bNode &query_node)
{
  BLI_assert(snode.edittree->runtime->nodes_by_id.contains(const_cast<bNode *>(&query_node)));
  bke::ComputeContextCache compute_context_cache;
  const ComputeContext *compute_context = compute_context_for_edittree_node(
      snode, compute_context_cache, query_node);
  if (!compute_context) {
    return {};
  }
  return find_nested_node_id_in_root(*snode.nodetree, compute_context, query_node.identifier);
}

std::optional<nodes::FoundNestedNodeID> find_nested_node_id_in_root(
    const bNodeTree &root_tree, const ComputeContext *compute_context, const int node_id)
{
  nodes::FoundNestedNodeID found;
  Vector<int> node_ids;
  for (const ComputeContext *context = compute_context; context != nullptr;
       context = context->parent())
  {
    if (const auto *node_context = dynamic_cast<const bke::GroupNodeComputeContext *>(context)) {
      node_ids.append(node_context->node_id());
    }
    else if (dynamic_cast<const bke::RepeatZoneComputeContext *>(context) != nullptr) {
      found.is_in_loop = true;
    }
    else if (dynamic_cast<const bke::SimulationZoneComputeContext *>(context) != nullptr) {
      found.is_in_simulation = true;
    }
    else if (dynamic_cast<const bke::ForeachGeometryElementZoneComputeContext *>(context) !=
             nullptr)
    {
      found.is_in_loop = true;
    }
    else if (dynamic_cast<const bke::EvaluateClosureComputeContext *>(context) != nullptr) {
      found.is_in_closure = true;
    }
  }
  std::reverse(node_ids.begin(), node_ids.end());
  node_ids.append(node_id);
  const bNestedNodeRef *nested_node_ref = root_tree.nested_node_ref_from_node_id_path(node_ids);
  if (nested_node_ref == nullptr) {
    return std::nullopt;
  }
  found.id = nested_node_ref->id;
  return found;
}

static bool node_group_matches_tree(const bNodeTree *group, const bNodeTree *tree)
{
  if (!group || !tree) {
    return false;
  }
  if (group == tree) {
    return true;
  }
  /* Modifier eval / pin can hold CoW tree vs editor original — always compare originals. */
  return DEG_get_original(group) == DEG_get_original(tree);
}

static const NodesModifierData *find_nodes_modifier_on_object(const Object &object,
                                                             const bNodeTree *tree)
{
  if (!tree) {
    return nullptr;
  }
  const NodesModifierData *matching_any = nullptr;
  const NodesModifierData *matching_active = nullptr;
  for (const ModifierData &md : object.modifiers) {
    if (md.type != eModifierType_Nodes) {
      continue;
    }
    const NodesModifierData *nmd = reinterpret_cast<const NodesModifierData *>(&md);
    if (!node_group_matches_tree(nmd->node_group, tree)) {
      continue;
    }
    if (!matching_any) {
      matching_any = nmd;
    }
    if (md.flag & eModifierFlag_Active) {
      matching_active = nmd;
    }
  }
  return matching_active ? matching_active : matching_any;
}

Object *get_space_editor_object(const bContext *C)
{
  SpaceNode *snode = CTX_wm_space_node(C);

  if (snode && snode->from) {
    if (snode->from->id_type() == ID_OB) {
      return id_cast<Object *>(snode->from);
    }
  }

  return static_cast<Object *>(CTX_data_pointer_get(C, "object").data);
}

std::optional<ObjectAndModifier> get_geometry_nodes_modifier_for_node_editor(
    const SpaceNode &snode)
{
  if (snode.node_tree_sub_type != SNODE_GEOMETRY_MODIFIER) {
    return std::nullopt;
  }
  if (snode.id == nullptr) {
    return std::nullopt;
  }
  if (GS(snode.id->name) != ID_OB) {
    return std::nullopt;
  }
  const Object *object = reinterpret_cast<Object *>(snode.id);
  const NodesModifierData *used_modifier = find_nodes_modifier_on_object(*object, snode.nodetree);
  if (used_modifier == nullptr) {
    return std::nullopt;
  }
  return ObjectAndModifier{object, used_modifier};
}

std::optional<ObjectAndModifier> find_object_and_nodes_modifier_for_geometry_edit(
    const bContext *C, const SpaceNode &snode)
{
  /* 1) Normal node-editor modifier context (pinned / active object + subtype). */
  if (std::optional<ObjectAndModifier> om = get_geometry_nodes_modifier_for_node_editor(snode)) {
    return om;
  }

  const bNodeTree *tree = snode.nodetree ? snode.nodetree : snode.edittree;
  if (!tree || tree->type != NTREE_GEOMETRY) {
    return std::nullopt;
  }

  auto try_object = [&](const Object *object) -> std::optional<ObjectAndModifier> {
    if (!object) {
      return std::nullopt;
    }
    if (const NodesModifierData *nmd = find_nodes_modifier_on_object(*object, tree)) {
      return ObjectAndModifier{object, nmd};
    }
    return std::nullopt;
  };

  /* 2) Object stored on the space (even if subtype is wrong after pin/temp-object). */
  if (snode.id && GS(snode.id->name) == ID_OB) {
    if (std::optional<ObjectAndModifier> om = try_object(
            reinterpret_cast<const Object *>(snode.id)))
    {
      return om;
    }
  }

  if (!C) {
    return std::nullopt;
  }

  /* 3) Active object. */
  if (std::optional<ObjectAndModifier> om = try_object(CTX_data_active_object(C))) {
    return om;
  }

  /* 4) Selected objects. */
  {
    CTX_DATA_BEGIN (C, Object *, object, selected_objects) {
      if (std::optional<ObjectAndModifier> om = try_object(object)) {
        return om;
      }
    }
    CTX_DATA_END;
  }

  /* 5) Any object in the view layer that uses this node group. */
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  if (bmain && scene && view_layer) {
    BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
    for (Base &base : *BKE_view_layer_object_bases_get(view_layer)) {
      if (std::optional<ObjectAndModifier> om = try_object(base.object)) {
        return om;
      }
    }
  }

  return std::nullopt;
}

bool node_editor_is_for_geometry_nodes_modifier(const SpaceNode &snode,
                                                const Object &object,
                                                const NodesModifierData &nmd)
{
  const std::optional<ObjectAndModifier> object_and_modifier =
      get_geometry_nodes_modifier_for_node_editor(snode);
  if (!object_and_modifier) {
    return false;
  }
  const Object *object_orig = DEG_is_original(&object) ? &object : DEG_get_original(&object);
  if (object_and_modifier->object != object_orig) {
    return false;
  }
  return object_and_modifier->nmd->modifier.persistent_uid == nmd.modifier.persistent_uid;
}

struct SceneAndCompositorEffect {
  const Scene *scene = nullptr;
  const SceneCompositorEffect *effect = nullptr;
};

static std::optional<SceneAndCompositorEffect> get_scene_compositor_effect_for_node_editor(
    const SpaceNode &space_node)
{
  if (space_node.node_tree_sub_type != SNODE_COMPOSITOR_SCENE) {
    return std::nullopt;
  }

  if (!space_node.id) {
    return std::nullopt;
  }

  if (GS(space_node.id->name) != ID_SCE) {
    return std::nullopt;
  }

  const Scene *scene = id_cast<Scene *>(space_node.id);
  if (space_node.flag & SNODE_PIN) {
    for (const SceneCompositorEffect &effect : scene->compositor_effects) {
      if (effect.node_group == space_node.nodetree) {
        return SceneAndCompositorEffect(scene, &effect);
      }
    }
    return std::nullopt;
  }

  const SceneCompositorEffect *active_effect = bke::compositor::get_active_effect(*scene);
  if (!active_effect) {
    return std::nullopt;
  }
  return SceneAndCompositorEffect(scene, active_effect);
}

const ComputeContext *compute_context_for_zone(const bke::bNodeTreeZone &zone,
                                               bke::ComputeContextCache &compute_context_cache,
                                               const ComputeContext *parent_compute_context)
{
  const bNode *output_node_ptr = zone.output_node();
  if (!output_node_ptr) {
    return nullptr;
  }
  const bNode &output_node = *output_node_ptr;
  switch (output_node.type_legacy) {
    case GEO_NODE_SIMULATION_OUTPUT: {
      return &compute_context_cache.for_simulation_zone(parent_compute_context, output_node);
    }
    case GEO_NODE_REPEAT_OUTPUT: {
      const auto &storage = *static_cast<const NodeGeometryRepeatOutput *>(output_node.storage);
      return &compute_context_cache.for_repeat_zone(
          parent_compute_context, output_node, storage.inspection_index);
    }
    case GEO_NODE_FOREACH_GEOMETRY_ELEMENT_OUTPUT: {
      const auto &storage = *static_cast<const NodeGeometryForeachGeometryElementOutput *>(
          output_node.storage);
      return &compute_context_cache.for_foreach_geometry_element_zone(
          parent_compute_context, output_node, storage.inspection_index);
    }
    case NODE_CLOSURE_OUTPUT: {
      nodes::ClosureSourceLocation source_location{};
      const bNodeTree &tree = output_node.owner_tree();
      source_location.tree = &tree;
      source_location.closure_output_node_id = output_node.identifier;
      source_location.compute_context_hash = parent_compute_context ?
                                                 parent_compute_context->hash() :
                                                 ComputeContextHash{};
      source_location.compute_context = parent_compute_context;
      return compute_context_for_closure_evaluation(parent_compute_context,
                                                    output_node.output_socket(0),
                                                    compute_context_cache,
                                                    source_location);
    }
  }
  return nullptr;
}

const ComputeContext *compute_context_for_zones(const Span<const bke::bNodeTreeZone *> zones,
                                                bke::ComputeContextCache &compute_context_cache,
                                                const ComputeContext *parent_compute_context)
{
  const ComputeContext *current = parent_compute_context;
  for (const bke::bNodeTreeZone *zone : zones) {
    current = compute_context_for_zone(*zone, compute_context_cache, current);
    if (!current) {
      return nullptr;
    }
  }
  return current;
}

static std::optional<const ComputeContext *> compute_context_for_tree_path(
    const SpaceNode &snode,
    bke::ComputeContextCache &compute_context_cache,
    const ComputeContext *parent_compute_context)
{
  const ComputeContext *current = parent_compute_context;
  Vector<const bNodeTreePath *> tree_path;
  for (const bNodeTreePath &item : snode.treepath) {
    tree_path.append(&item);
  }
  if (tree_path.is_empty()) {
    return current;
  }

  for (const int i : tree_path.index_range().drop_back(1)) {
    bNodeTree *tree = tree_path[i]->nodetree;
    if (tree == nullptr) {
      return std::nullopt;
    }
    const char *group_node_name = tree_path[i + 1]->node_name;
    const bNode *group_node = bke::node_find_node_by_name(*tree, group_node_name);
    if (group_node == nullptr) {
      return std::nullopt;
    }
    const bke::bNodeTreeZones *tree_zones = tree->zones();
    if (tree_zones == nullptr) {
      return std::nullopt;
    }
    const Vector<const bke::bNodeTreeZone *> zone_stack = tree_zones->get_zones_to_enter_from_root(
        tree_zones->get_zone_by_node(group_node->identifier));
    current = compute_context_for_zones(zone_stack, compute_context_cache, current);
    if (!current) {
      return std::nullopt;
    }
    current = &compute_context_cache.for_group_node(current, group_node->identifier, tree);
  }
  return current;
}

static const ComputeContext *get_node_editor_root_compute_context(
    const SpaceNode &snode, bke::ComputeContextCache &compute_context_cache)
{
  if (snode.nodetree->type == NTREE_GEOMETRY) {
    switch (SpaceNodeGeometryNodesType(snode.node_tree_sub_type)) {
      case SNODE_GEOMETRY_MODIFIER: {
        std::optional<ed::space_node::ObjectAndModifier> object_and_modifier =
            ed::space_node::get_geometry_nodes_modifier_for_node_editor(snode);
        if (!object_and_modifier) {
          return nullptr;
        }
        const bke::DataBlockComputeContext &object_context = compute_context_cache.for_data_block(
            nullptr, object_and_modifier->object->id);
        return &compute_context_cache.for_geometry_nodes_modifier(&object_context,
                                                                  *object_and_modifier->nmd);
      }
      case SNODE_GEOMETRY_TOOL: {
        return &compute_context_cache.for_operator(nullptr);
      }
    }
    return nullptr;
  }
  if (snode.nodetree->type == NTREE_COMPOSIT) {
    switch (SpaceNodeCompositorNodesType(snode.node_tree_sub_type)) {
      case SNODE_COMPOSITOR_SCENE: {
        std::optional<SceneAndCompositorEffect> scene_and_effect =
            ed::space_node::get_scene_compositor_effect_for_node_editor(snode);
        if (!scene_and_effect) {
          return nullptr;
        }
        const bke::DataBlockComputeContext &scene_context = compute_context_cache.for_data_block(
            nullptr, scene_and_effect->scene->id);
        return &compute_context_cache.for_scene_compositor_effect(&scene_context,
                                                                  *scene_and_effect->effect);
      }
      case SNODE_COMPOSITOR_SEQUENCER: {
        return nullptr;
      }
    }
    return nullptr;
  }
  if (snode.nodetree->type == NTREE_SHADER) {
    return &compute_context_cache.for_shader(nullptr, snode.nodetree);
  }
  /* Image Process: evaluation logs under Scene (ImageNodesContext uses scene.id), same as
   * Compositor. Nested Import Points Geometry keeps its own datablock context. */
  if (snode.nodetree->type == NTREE_IMAGE) {
    if (snode.edittree && snode.edittree->type == NTREE_GEOMETRY) {
      return &compute_context_cache.for_data_block(nullptr, snode.edittree->id);
    }
    if (snode.id && GS(snode.id->name) == ID_SCE) {
      return &compute_context_cache.for_data_block(nullptr, *snode.id);
    }
    /* Fallback when SpaceNode has no scene yet. */
    return &compute_context_cache.for_data_block(nullptr, snode.nodetree->id);
  }
  return nullptr;
}

class RecursiveInspectionComputeContext : public ComputeContext {
  ComputeContextHash hash_;

 public:
  RecursiveInspectionComputeContext(const ComputeContext *parent, const ComputeContextHash hash)
      : ComputeContext(parent), hash_(hash)
  {
  }

 private:
  ComputeContextHash compute_hash() const override
  {
    return hash_;
  }

  void print_current_in_line(std::ostream &stream) const override
  {
    stream << "Recursive inspection";
  }
};

[[nodiscard]] const ComputeContext *compute_context_for_edittree_base(
    const SpaceNode &snode, bke::ComputeContextCache &compute_context_cache)
{
  if (!snode.edittree) {
    return nullptr;
  }
  if (!ELEM(snode.edittree->type, NTREE_GEOMETRY, NTREE_SHADER, NTREE_COMPOSIT, NTREE_IMAGE)) {
    return nullptr;
  }
  /* Import Points nest under Image Process: compute context is the Geometry datablock directly
   * (see get_node_editor_root_compute_context) — do not walk Image→ImportPoints as a group path. */
  if (snode.nodetree && snode.nodetree->type == NTREE_IMAGE &&
      snode.edittree->type == NTREE_GEOMETRY)
  {
    return get_node_editor_root_compute_context(snode, compute_context_cache);
  }
  const ComputeContext *root_context = get_node_editor_root_compute_context(snode,
                                                                            compute_context_cache);
  if (!root_context) {
    return nullptr;
  }
  const ComputeContext *edittree_context =
      compute_context_for_tree_path(snode, compute_context_cache, root_context).value_or(nullptr);
  return edittree_context;
}

/** Finds a node without the topology cache, this may run on depsgraph worker threads. */
static const bNode *find_node_by_identifier(const bNodeTree &tree, const int32_t identifier)
{
  for (const bNode &node : tree.nodes) {
    if (node.identifier == identifier) {
      return &node;
    }
  }
  return nullptr;
}

const ComputeContext *compute_context_for_recursive_inspection_path(
    const bNodeTree &tree,
    const Span<RecursiveInspectionStep> path,
    bke::ComputeContextCache &compute_context_cache,
    const ComputeContext *base)
{
  if (path.is_empty()) {
    return nullptr;
  }
  const bNodeTree *current_tree = &tree;
  const ComputeContext *context = base;
  for (const RecursiveInspectionStep &step : path) {
    switch (step.type) {
      case RecursiveInspectionStep::Type::GroupNode: {
        const bNode *node = find_node_by_identifier(*current_tree, step.node_id);
        if (node == nullptr || !node->is_group() || node->id == nullptr ||
            GS(node->id->name) != ID_NT)
        {
          return nullptr;
        }
        context = &compute_context_cache.for_group_node(context, step.node_id, current_tree);
        current_tree = reinterpret_cast<const bNodeTree *>(node->id);
        break;
      }
      case RecursiveInspectionStep::Type::SimulationZone:
        context = &compute_context_cache.for_simulation_zone(context, step.node_id);
        break;
      case RecursiveInspectionStep::Type::RepeatZone:
        context = &compute_context_cache.for_repeat_zone(context, step.node_id, step.index);
        break;
      case RecursiveInspectionStep::Type::ForeachZone:
        context = &compute_context_cache.for_foreach_geometry_element_zone(
            context, step.node_id, step.index);
        break;
    }
  }
  return context;
}

[[nodiscard]] const ComputeContext *compute_context_for_edittree(
    const SpaceNode &snode, bke::ComputeContextCache &compute_context_cache)
{
  const ComputeContext *base = compute_context_for_edittree_base(snode, compute_context_cache);
  if (base == nullptr || snode.runtime == nullptr || snode.edittree == nullptr) {
    return base;
  }
  if (snode.edittree->type != NTREE_GEOMETRY ||
      (snode.edittree->flag & NTREE_GEOMETRY_RECURSIVE) == 0)
  {
    return base;
  }
  if (!snode.runtime->recursive_inspection_hash.has_value()) {
    return base;
  }
  if (snode.runtime->recursive_inspection_tree_uid != snode.edittree->id.session_uid) {
    return base;
  }
  if (*snode.runtime->recursive_inspection_hash == base->hash()) {
    return base;
  }
  if (const ComputeContext *context = compute_context_for_recursive_inspection_path(
          *snode.edittree, snode.runtime->recursive_inspection_path, compute_context_cache, base))
  {
    if (context->hash() == *snode.runtime->recursive_inspection_hash) {
      return context;
    }
  }
  /* Values can still be looked up by hash, but viewer paths cannot be built from this. */
  return &compute_context_cache.for_any_uncached<RecursiveInspectionComputeContext>(
      base, *snode.runtime->recursive_inspection_hash);
}

const ComputeContext *compute_context_for_edittree_socket(
    const SpaceNode &snode,
    bke::ComputeContextCache &compute_context_cache,
    const bNodeSocket &socket)
{
  const ComputeContext *context = compute_context_for_edittree(snode, compute_context_cache);
  if (!context) {
    return nullptr;
  }
  const bke::bNodeTreeZones *zones = snode.edittree->zones();
  if (!zones) {
    return nullptr;
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_socket(socket);
  const Vector<const bke::bNodeTreeZone *> zone_stack = zones->get_zones_to_enter_from_root(zone);
  return compute_context_for_zones(zone_stack, compute_context_cache, context);
}

const ComputeContext *compute_context_for_edittree_node(
    const SpaceNode &snode, bke::ComputeContextCache &compute_context_cache, const bNode &node)
{
  const ComputeContext *context = compute_context_for_edittree(snode, compute_context_cache);
  if (!context) {
    return nullptr;
  }
  const bke::bNodeTreeZones *zones = snode.edittree->zones();
  if (!zones) {
    return nullptr;
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
  const Vector<const bke::bNodeTreeZone *> zone_stack = zones->get_zones_to_enter_from_root(zone);
  return compute_context_for_zones(zone_stack, compute_context_cache, context);
}

/* ******************** default callbacks for node space ***************** */

static SpaceLink *node_create(const ScrArea * /*area*/, const Scene * /*scene*/)
{
  SpaceNode *snode = MEM_new<SpaceNode>(__func__);
  snode->runtime = MEM_new<SpaceNode_Runtime>(__func__);
  snode->spacetype = SPACE_NODE;

  snode->flag = SNODE_SHOW_GPENCIL | SNODE_USE_ALPHA;
  snode->overlay.flag = (SN_OVERLAY_SHOW_OVERLAYS | SN_OVERLAY_SHOW_WIRE_COLORS |
                         SN_OVERLAY_SHOW_PATH | SN_OVERLAY_SHOW_PREVIEWS |
                         SN_OVERLAY_SHOW_RENDER_REGION | SN_OVERLAY_SHOW_ORIGINAL_LABELS);
  snode->overlay.link_style = SN_OVERLAY_LINK_BEZIER;

  /* backdrop */
  snode->zoom = 1.0f;
  snode->overlay.passepartout_alpha = 0.5f;
  snode->overlay.coordinate_alpha = 0.5f;
  /* Image Process texture resolution default. */
  snode->image_resolution[0] = 512;
  snode->image_resolution[1] = 512;

  /* Inherit last used tree type / Image Process group when opening a new node editor. */
  if (g_last_node_tree_idname[0] && bke::node_tree_type_find(g_last_node_tree_idname)) {
    STRNCPY_UTF8(snode->tree_idname, g_last_node_tree_idname);
  }
  else {
    /* select the first tree type for valid type */
    for (const bke::bNodeTreeType *treetype : bke::node_tree_types_get()) {
      STRNCPY_UTF8(snode->tree_idname, treetype->idname.c_str());
      break;
    }
  }
  if (STREQ(snode->tree_idname, "ImageNodeTree")) {
    snode->flag |= SNODE_BACKDRAW;
  }

  /* header */
  ARegion *region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_HEADER;
  region->alignment = (U.uiflag & USER_HEADER_BOTTOM) ? RGN_ALIGN_BOTTOM : RGN_ALIGN_TOP;

  /* asset shelf */
  region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_ASSET_SHELF;
  region->alignment = RGN_ALIGN_BOTTOM;
  region->flag |= RGN_FLAG_HIDDEN;

  /* asset shelf header */
  region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_ASSET_SHELF_HEADER;
  region->alignment = RGN_ALIGN_BOTTOM | RGN_ALIGN_HIDE_WITH_PREV;

  /* buttons/list view */
  region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_UI;
  region->alignment = RGN_ALIGN_RIGHT;

  /* toolbar */
  region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_TOOLS;
  region->alignment = RGN_ALIGN_LEFT;

  region->flag = RGN_FLAG_HIDDEN;

  /* main region */
  region = BKE_area_region_new();

  BLI_addtail(&snode->regionbase, region);
  region->regiontype = RGN_TYPE_WINDOW;

  region->v2d.tot.xmin = -12.8f * U.widget_unit;
  region->v2d.tot.ymin = -12.8f * U.widget_unit;
  region->v2d.tot.xmax = 38.4f * U.widget_unit;
  region->v2d.tot.ymax = 38.4f * U.widget_unit;

  region->v2d.cur = region->v2d.tot;

  region->v2d.min[0] = 1.0f;
  region->v2d.min[1] = 1.0f;

  region->v2d.max[0] = 32000.0f;
  region->v2d.max[1] = 32000.0f;

  region->v2d.minzoom = 0.05f;
  region->v2d.maxzoom = 2.31f;

  region->v2d.scroll = (V2D_SCROLL_RIGHT | V2D_SCROLL_BOTTOM);
  region->v2d.keepzoom = V2D_LIMITZOOM | V2D_KEEPASPECT;
  region->v2d.keeptot = eView2D_KeepTot{};

  return reinterpret_cast<SpaceLink *>(snode);
}

static void node_free(SpaceLink *sl)
{
  SpaceNode *snode = reinterpret_cast<SpaceNode *>(sl);
  snode->treepath.free_no_destruct();
  MEM_delete(snode->runtime);
}

/* spacetype; init callback */
static void node_init(wmWindowManager * /*wm*/, ScrArea * /*area*/) {}

static bool node_task_dock_poll(const RegionPollParams *params)
{
  const SpaceNode *space = params->area->spacedata.first_as<SpaceNode>();
  /* Old files can retain the former variable/debugger split regions. Keep their types
   * registered for file compatibility, but give the entire column to the stacked panels. */
  return STREQ(space->tree_idname, "TaskNodeTree") &&
         params->region->regiontype == RGN_TYPE_CHANNELS;
}

static void node_exit(wmWindowManager *wm, ScrArea *area)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  free_previews(*wm, *snode);
}

static bool any_node_uses_id(const bNodeTree *ntree, const ID *id)
{
  if (ELEM(nullptr, ntree, id)) {
    return false;
  }
  for (const bNode *node : ntree->all_nodes()) {
    if (node->id == id) {
      return true;
    }
  }
  return false;
}

/**
 * Tag the space to recalculate the current tree.
 *
 * This will do `snode_set_context()` which takes care of setting an active tree. This will be done
 * in the area refresh callback.
 *
 * IMPORTANT: for Image Process / GPU Texture Editor this must NOT set #image_eval_dirty.
 * Generic notifiers (NC_SCENE, NC_SPACE, compositor ND_NODES with nullptr, material updates from
 * Image Output, etc.) used to thrash dirty every frame while the editor was open — one multipass
 * cook freezes the whole app, while closing the editor (no cook) looked "realtime" with the last
 * Image Output. Real graph edits call #node_area_tag_image_process_dirty instead.
 */
static void node_area_tag_tree_recalc(SpaceNode *snode, ScrArea *area)
{
  ED_area_tag_refresh(area);
}

/** Mark GPU Texture Editor tree dirty and schedule a recook on next area refresh. */
static void node_area_tag_image_process_dirty(SpaceNode *snode, ScrArea *area)
{
  if (snode && snode->runtime) {
    snode->runtime->image_eval_dirty = true;
  }
  ED_area_tag_refresh(area);
}

static bool image_node_is_viewer_type(const bNode &node)
{
  return node.is_type("ImageNodeViewer"_ustr) || node.is_type("CompositorNodeViewer"_ustr);
}

static bool image_node_is_file_output_type(const bNode &node)
{
  return node.is_type("ImageNodeFileOutput"_ustr) ||
         node.is_type("CompositorNodeOutputFile"_ustr);
}

static bool image_node_is_demand_terminal(const bNode &node)
{
  if (node.is_muted()) {
    return false;
  }
  if (!(image_node_is_viewer_type(node) || image_node_is_file_output_type(node) ||
        node.is_type("ImageNodeBakeImage"_ustr)))
  {
    return false;
  }
  /* Active Viewer or any ImageNodeViewer with on-node preview enabled. */
  if (image_node_is_viewer_type(node) && (node.flag & NODE_DO_OUTPUT) == 0 &&
      (!node.is_type("ImageNodeViewer"_ustr) || (node.flag & NODE_PREVIEW) == 0))
  {
    return false;
  }
  return true;
}

/** True when walking backward from `terminal` hits any of `dirty_ids`. */
static bool image_terminal_demand_contains_dirty(const bNodeTree &ntree,
                                                const bNode &terminal,
                                                const Span<int32_t> dirty_ids)
{
  if (dirty_ids.is_empty()) {
    return false;
  }
  Set<int32_t> dirty;
  dirty.reserve(dirty_ids.size());
  for (const int32_t id : dirty_ids) {
    dirty.add(id);
  }
  if (dirty.contains(terminal.identifier)) {
    return true;
  }

  ntree.ensure_topology_cache();
  Stack<const bNode *> stack;
  Set<const bNode *> visited;
  stack.push(&terminal);

  while (!stack.is_empty()) {
    const bNode *node = stack.pop();
    if (!visited.add(node)) {
      continue;
    }
    /* Walk through muted relays so mute / unmute still demand-reaches terminals. */
    if (dirty.contains(node->identifier)) {
      return true;
    }
    for (const bNodeSocket *input : node->input_sockets()) {
      /* Prefer logical links even when the input is usage-hidden (mode menus): a dirty
       * upstream must still invalidate the terminal that reads it when available. */
      for (const bNodeSocket *from : input->logically_linked_sockets()) {
        stack.push(&from->owner_node());
      }
    }
    /* Zone borders / stale topology cache: also walk DNA links. */
    for (const bNodeLink &link : ntree.links) {
      if (link.tonode == node && link.fromnode) {
        stack.push(link.fromnode);
      }
    }
  }
  return false;
}

/**
 * Forward search: from dirty nodes, walk output links to find demand terminals.
 * This matches the user expectation "only re-evaluate nodes linked forward from the edit".
 */
static Vector<int> image_tree_dirty_cook_terminals_forward(const bNodeTree &ntree,
                                                          const Span<int32_t> dirty_ids)
{
  Vector<int> ids;
  if (dirty_ids.is_empty()) {
    return ids;
  }

  ntree.ensure_topology_cache();
  Set<int32_t> dirty;
  dirty.reserve(dirty_ids.size());
  for (const int32_t id : dirty_ids) {
    dirty.add(id);
  }

  Stack<const bNode *> stack;
  Set<const bNode *> visited;
  for (const bNode *node : ntree.all_nodes()) {
    if (dirty.contains(node->identifier)) {
      stack.push(node);
    }
  }

  VectorSet<int> terminal_ids;
  while (!stack.is_empty()) {
    const bNode *node = stack.pop();
    if (!visited.add(node)) {
      continue;
    }
    if (image_node_is_demand_terminal(*node)) {
      terminal_ids.add(node->identifier);
    }
    /* Always walk outputs even when muted: mute changes what flows to
     * downstream terminals (M toggle must recook Viewer / Image Output). */
    for (const bNodeSocket *output : node->output_sockets()) {
      for (const bNodeSocket *to : output->logically_linked_sockets()) {
        stack.push(&to->owner_node());
      }
    }
    for (const bNodeLink &link : ntree.links) {
      if (link.fromnode == node && link.tonode) {
        stack.push(link.tonode);
      }
    }
  }

  for (const int id : terminal_ids) {
    ids.append(id);
  }
  return ids;
}

/**
 * Terminals whose demand graph includes any of the dirty node identifiers.
 * Used so editing one independent Image Output branch does not re-run Repeat/Sim multipass
 * on another branch. Combines forward (from dirty) and backward (from terminals) search.
 */
static Vector<int> image_tree_dirty_cook_terminals(const bNodeTree &ntree,
                                                  const Span<int32_t> dirty_ids)
{
  /* Prefer forward isolation from the edited node(s). */
  Vector<int> ids = image_tree_dirty_cook_terminals_forward(ntree, dirty_ids);
  if (!ids.is_empty()) {
    return ids;
  }

  /* Backward fallback (same graph, different walk). */
  ntree.ensure_topology_cache();
  for (const bNode *node : ntree.all_nodes()) {
    if (!image_node_is_demand_terminal(*node)) {
      continue;
    }
    if (image_terminal_demand_contains_dirty(ntree, *node, dirty_ids)) {
      ids.append(node->identifier);
    }
  }
  return ids;
}

/** Active Viewer terminals only — never schedules independent Image Output / Repeat. */
static Vector<int> image_tree_active_viewer_terminals(const bNodeTree &ntree)
{
  ntree.ensure_topology_cache();
  Vector<int> ids;
  for (const bNode *node : ntree.all_nodes()) {
    if (!image_node_is_viewer_type(*node) || node->is_muted()) {
      continue;
    }
    if ((node->flag & NODE_DO_OUTPUT) == 0 &&
        (!node->is_type("ImageNodeViewer"_ustr) || (node->flag & NODE_PREVIEW) == 0))
    {
      continue;
    }
    ids.append(node->identifier);
  }
  return ids;
}

/** Ensure File Outputs that demand-reach dirty nodes are scheduled (dedupe). */
static void image_tree_merge_dirty_file_outputs(const bNodeTree &ntree,
                                               const Span<int32_t> dirty_ids,
                                               Vector<int> &cook_terminals)
{
  VectorSet<int> set;
  for (const int id : cook_terminals) {
    set.add(id);
  }
  ntree.ensure_topology_cache();
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_muted()) {
      continue;
    }
    if (!image_node_is_file_output_type(*node)) {
      continue;
    }
    if (set.contains(node->identifier)) {
      continue;
    }
    /* Dirty Image Output itself must recook even with no remaining input links
     * (disconnect should clear the Image datablock, not keep the last pixels). */
    bool include = false;
    for (const int32_t id : dirty_ids) {
      if (id == node->identifier) {
        include = true;
        break;
      }
    }
    if (!include) {
      include = dirty_ids.is_empty() ||
                image_terminal_demand_contains_dirty(ntree, *node, dirty_ids);
    }
    if (include) {
      set.add(node->identifier);
    }
  }
  cook_terminals.clear();
  for (const int id : set) {
    cook_terminals.append(id);
  }
}

/** True when any demand terminal needs the scene frame. */
static bool image_tree_demand_needs_frame(const bNodeTree &ntree)
{
  return !ntreeImageNodesFrameCookTerminals(ntree).is_empty() ||
         BKE_animdata_id_is_animated(&ntree.id);
}

static bool node_tree_references_id_recursive(const bNodeTree &ntree,
                                              const ID *ref,
                                              Set<const bNodeTree *> &visited)
{
  if (!visited.add(&ntree)) {
    return false;
  }
  if (&ntree.id == ref) {
    return true;
  }
  for (const bNode &node : ntree.nodes) {
    if (node.id && GS(node.id->name) == ID_NT) {
      if (node.id == ref) {
        return true;
      }
      const bNodeTree &child = *reinterpret_cast<const bNodeTree *>(node.id);
      if (node_tree_references_id_recursive(child, ref, visited)) {
        return true;
      }
    }
  }
  return false;
}

/** True when a notifier reference is this Image Process root / edit / selected / referenced tree. */
static bool image_process_notifier_targets_tree(const SpaceNode *snode, const void *reference)
{
  if (!snode || !reference) {
    return false;
  }
  const ID *ref = static_cast<const ID *>(reference);
  if (GS(ref->name) != ID_NT) {
    return false;
  }
  if (snode->nodetree && ref == &snode->nodetree->id) {
    return true;
  }
  if (snode->edittree && ref == &snode->edittree->id) {
    return true;
  }
  if (snode->selected_node_group && ref == &snode->selected_node_group->id) {
    return true;
  }
  if (snode->nodetree) {
    Set<const bNodeTree *> visited;
    if (node_tree_references_id_recursive(*snode->nodetree, ref, visited)) {
      return true;
    }
  }
  return false;
}

static void node_area_listener(const wmSpaceTypeListenerParams *params)
{
  ScrArea *area = params->area;
  const wmNotifier *wmn = params->notifier;

  /* NOTE: #ED_area_tag_refresh will re-execute compositor. */
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  /* shaderfrom is only used for new shading nodes, otherwise all shaders are from objects */
  short shader_type = snode->shaderfrom;

  /* preview renders */
  switch (wmn->category) {
    case NC_SCENE:
      switch (wmn->data) {
        case ND_NODES: {
          /* Image Process: only when the notifier targets our tree (not compositor nullptr). */
          if (ED_node_is_image(snode)) {
            if (image_process_notifier_targets_tree(snode, wmn->reference)) {
              node_area_tag_image_process_dirty(snode, area);
            }
          }
          else {
            node_area_tag_tree_recalc(snode, area);
          }
          break;
        }
        case ND_FRAME:
          /* Frame cooks are owned by the scene callback. Refresh context and overlays
           * without dirtying or advancing the simulation again. */
          if (ED_node_is_image(snode)) {
            if (snode->nodetree && image_tree_demand_needs_frame(*snode->nodetree)) {
              ED_area_tag_refresh(area);
              ED_region_tag_redraw(BKE_area_find_region_type(area, RGN_TYPE_WINDOW));
            }
          }
          else {
            node_area_tag_tree_recalc(snode, area);
          }
          break;
        case ND_COMPO_RESULT: {
          ED_area_tag_redraw(area);
          /* Backdrop image offset is calculated during compositing so gizmos need to be updated
           * afterwards. */
          const ARegion *region = BKE_area_find_region_type(area, RGN_TYPE_WINDOW);
          WM_gizmomap_tag_refresh(region->runtime->gizmo_map);
          break;
        }
      }
      break;

    /* future: add ID checks? */
    case NC_MATERIAL:
      if (ED_node_is_shader(snode)) {
        if (wmn->data == ND_SHADING) {
          node_area_tag_tree_recalc(snode, area);
        }
        else if (wmn->data == ND_SHADING_DRAW) {
          node_area_tag_tree_recalc(snode, area);
        }
        else if (wmn->data == ND_SHADING_LINKS) {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      break;
    case NC_TEXTURE:
      if (ED_node_is_shader(snode) || ED_node_is_texture(snode)) {
        if (wmn->data == ND_NODES) {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      break;
    case NC_WORLD:
      if (ED_node_is_shader(snode) && shader_type == SNODE_SHADER_WORLD) {
        node_area_tag_tree_recalc(snode, area);
      }
      break;
    case NC_OBJECT:
      if (ED_node_is_shader(snode)) {
        if (wmn->data == ND_OB_SHADING) {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      else if (ED_node_is_geometry(snode) || ED_node_is_task(snode)) {
        if (wmn->data == ND_MODIFIER) {
          /* Rather strict check: only redraw when the reference matches current editor's ID, */
          if (ED_node_is_geometry(snode) &&
              (wmn->reference == snode->id || snode->id == nullptr))
          {
            node_area_tag_tree_recalc(snode, area);
          }
          /* Redraw context path or modifier dependent information. */
          ED_area_tag_redraw(area);
        }
      }
      else if (ED_node_is_image(snode)) {
        if (ELEM(wmn->data, ND_MODIFIER, ND_TRANSFORM, ND_DRAW) && snode->nodetree) {
          snode->nodetree->ensure_topology_cache();
          /* Route scene updates from the imports, independent of which node is selected. */
          ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(
              snode->nodetree->id.session_uid);
          bool found = false;
          for (const bNode *node : snode->nodetree->all_nodes()) {
            if (node->is_muted()) {
              continue;
            }
            if (node->is_type("ImageNodeImportGeo"_ustr) ||
                node->is_type("ImageNodeImportPoints"_ustr) ||
                node->is_type("ImageNodeCameraView"_ustr))
            {
              dirty.dirty_node_ids.add(node->identifier);
              found = true;
            }
          }
          if (found) {
            dirty.viewer_preview_only = false;
            node_area_tag_image_process_dirty(snode, area);
          }
        }
      }
      break;
    case NC_SPACE:
      if (wmn->data == ND_SPACE_NODE) {
        /* Space settings / path: refresh context, but do not force Image/Task recook. */
        if (ED_node_is_image(snode) || ED_node_is_task(snode)) {
          ED_area_tag_refresh(area);
          ED_area_tag_redraw(area);
        }
        else {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      else if (wmn->data == ND_SPACE_NODE_VIEW) {
        ED_area_tag_redraw(area);
      }
      break;
    case NC_NODE:
      if (wmn->action == NA_EDITED) {
        if (ED_node_is_image(snode)) {
          /* Match the edited node-tree id only. snode->id is the Scene for Image Process — matching
           * it (or nullptr) re-dirtied on every unrelated NC_NODE and recooked multipass forever
           * while the editor stayed open. Socket/node RNA updates pass the tree id via
           * BKE_main_ensure_invariants. */
          if (image_process_notifier_targets_tree(snode, wmn->reference)) {
            node_area_tag_image_process_dirty(snode, area);
          }
          else {
            ED_area_tag_redraw(area);
          }
        }
        else if (ELEM(wmn->reference, snode->nodetree, snode->id, nullptr) ||
                 snode->id == nullptr)
        {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      else if (wmn->action == NA_SELECTED || wmn->data == ND_DISPLAY) {
        ED_area_tag_redraw(area);
      }
      break;
    case NC_SCREEN:
      switch (wmn->data) {
        case ND_ANIMPLAY:
        case ND_ANIMATION_PLAYBACK:
          /* Same as ND_FRAME: refresh after the scene-owned frame cook. */
          if (ED_node_is_image(snode)) {
            if (snode->nodetree && image_tree_demand_needs_frame(*snode->nodetree)) {
              ED_area_tag_refresh(area);
              ED_region_tag_redraw(BKE_area_find_region_type(area, RGN_TYPE_WINDOW));
            }
          }
          else {
            node_area_tag_tree_recalc(snode, area);
          }
          break;
      }
      break;
    case NC_MASK:
      if (wmn->action == NA_EDITED) {
        if (snode->nodetree && snode->nodetree->type == NTREE_COMPOSIT) {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      break;

    case NC_IMAGE:
      if (wmn->action == NA_EDITED) {
        if (ED_node_is_compositor(snode)) {
          /* Without this check drawing on an image could become very slow when the compositor is
           * open. */
          if (any_node_uses_id(snode->nodetree, static_cast<ID *>(wmn->reference))) {
            node_area_tag_tree_recalc(snode, area);
          }
        }
        else if (ED_node_is_image(snode)) {
          /* Image Output writes during cook send NC_IMAGE — redraw only, never recook (that
           * was a feedback loop: cook → write → dirty → cook…). */
          ED_area_tag_redraw(area);
        }
        else {
          ED_area_tag_redraw(area);
        }
      }
      break;

    case NC_MOVIECLIP:
      if (wmn->action == NA_EDITED) {
        if (ED_node_is_compositor(snode)) {
          if (any_node_uses_id(snode->nodetree, static_cast<ID *>(wmn->reference))) {
            node_area_tag_tree_recalc(snode, area);
          }
        }
      }
      break;

    case NC_LINESTYLE:
      if (ED_node_is_shader(snode) && shader_type == SNODE_SHADER_LINESTYLE) {
        node_area_tag_tree_recalc(snode, area);
      }
      break;
    case NC_WM:
      if (wmn->data == ND_UNDO) {
        if (ED_node_is_image(snode)) {
          node_area_tag_image_process_dirty(snode, area);
        }
        else {
          node_area_tag_tree_recalc(snode, area);
        }
      }
      break;
    case NC_GPENCIL:
      if (ELEM(wmn->action, NA_EDITED, NA_SELECTED)) {
        ED_area_tag_redraw(area);
      }
      break;
  }
}

static bool image_tree_needs_evaluation(const bNodeTree &ntree)
{
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_type("ImageNodeViewer"_ustr) || node->is_type("ImageNodeBakeImage"_ustr) ||
        node->is_type("ImageNodeFileOutput"_ustr))
    {
      return true;
    }
  }
  return false;
}

static void node_area_refresh(const bContext *C, ScrArea *area)
{
  snode_set_context(*C);

  /* Image Process editor: evaluate so Viewer backdrop updates
   * (same role as the compositor job for CompositorNodeTree). Always run when the tree has
   * Viewer/Bake nodes — not only when backdrop is enabled. */
  SpaceNode *snode = CTX_wm_space_node(C);
  if (snode && ED_node_is_image(snode) && snode->nodetree && snode->runtime) {
    const bool nested_viewer = snode->edittree && snode->edittree != snode->nodetree &&
                               !image_tree_active_viewer_terminals(*snode->edittree).is_empty();
    if ((snode->flag & SNODE_BACKDRAW) || nested_viewer ||
        image_tree_needs_evaluation(*snode->nodetree))
    {
      Main *bmain = CTX_data_main(C);
      Scene *scene = CTX_data_scene(C);
      if (bmain && scene) {
        const int cfra = scene->r.cfra;
        const bool frame_changed = snode->runtime->image_eval_frame != cfra;
        const bool full_dirty = snode->runtime->image_eval_dirty;
        bNodeTree &ntree = *snode->nodetree;

        /* Demand isolation (Houdini-style):
         * - Viewer preview (Ctrl-Shift / activate Viewer) → active Viewer only.
         *   Image Output is never scheduled (pixels unchanged; GPU\to CPU is expensive).
         * - Property edit → only terminals that demand-reach the dirty node(s).
         *   Independent Repeat→Image Output is NOT scheduled.
         * - Link/topology change or first cook → all demand terminals (or partial when ids known).
         * - Frame-only → already evaluated by the scene frame-change callback. */
        Vector<int> cook_terminals;
        bool use_terminal_filter = false;
        bool viewer_only = false;

        if (full_dirty) {
          const uint edit_uid = snode->edittree ? snode->edittree->id.session_uid : ntree.id.session_uid;
          /* Add the edit-tree entry before holding a reference into the dirty-state map. */
          if (edit_uid != ntree.id.session_uid) {
            image_process_tree_dirty_state(edit_uid);
          }
          ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree.id.session_uid);
          /* Merge edit-tree dirty (nested group property edits). */
          if (edit_uid != ntree.id.session_uid) {
            const ImageProcessTreeDirtyState &edit_dirty = image_process_tree_dirty_state(edit_uid);
            if (edit_dirty.topology_dirty) {
              dirty.topology_dirty = true;
            }
            if (edit_dirty.viewer_preview_only) {
              dirty.viewer_preview_only = true;
            }
            for (const int32_t id : edit_dirty.dirty_node_ids) {
              dirty.dirty_node_ids.add(id);
            }
          }

          const bool topology = dirty.topology_dirty;
          const bool first_cook = snode->runtime->image_eval_frame ==
                                  std::numeric_limits<int>::min();

          /* Drop ids of nodes that no longer exist (deleted). Partial cook from a ghost
           * id finds no terminals and used to fall back to Viewer-only, leaving Image
           * Output stale. Topology with no live ids → full cook. */
          VectorSet<int32_t> live_dirty_ids;
          {
            ntree.ensure_topology_cache();
            Set<int32_t> existing;
            existing.reserve(ntree.all_nodes().size());
            for (const bNode *node : ntree.all_nodes()) {
              existing.add(node->identifier);
            }
            for (const int32_t id : dirty.dirty_node_ids) {
              if (existing.contains(id)) {
                live_dirty_ids.add(id);
              }
            }
            /* Nested group property edits store ids from edittree. Map those to the
             * group node in the root tree so Image Output on the root still recooks. */
            if (snode->edittree && snode->edittree != &ntree) {
              for (const bNode *node : ntree.all_nodes()) {
                if (node->is_group() && node->id == &snode->edittree->id) {
                  live_dirty_ids.add(node->identifier);
                }
              }
            }
          }
          Span<int32_t> dirty_ids = live_dirty_ids.as_span();

          /* Ctrl-Shift preview / activate Viewer: only the active Viewer terminal.
           * Even when the previewed node also feeds Image Output, do not re-write Image
           * datablocks — that path downloads full textures and freezes the UI. */
          if (!first_cook && dirty.viewer_preview_only) {
            viewer_only = true;
          }
          /* Known dirty nodes → partial cook of only demand-reaching terminals.
           * Applies to property edits AND structural edits on a known node (e.g. Rasterize
           * attribute socket rebuild). Never re-run an independent Repeat→Image Output
           * branch when the dirty node is only upstream of Viewer. */
          else {
            VectorSet<int32_t> fallback_ids;
            if (!first_cook && dirty_ids.is_empty() && !topology) {
              /* Tag path missed owner_node: fall back to active node only. */
              if (const bNode *active = bke::node_get_active(
                      snode->edittree ? *snode->edittree : ntree))
              {
                fallback_ids.add(active->identifier);
                dirty_ids = fallback_ids.as_span();
              }
            }
            if (!first_cook && !dirty_ids.is_empty()) {
              cook_terminals = image_tree_dirty_cook_terminals(ntree, dirty_ids);
              /* Include remaining File Output terminals (e.g. Compositor Output File) that
               * demand the dirty nodes. Do not fall back to the active Viewer when the
               * dirty nodes are unused: Ctrl+G of an unconnected branch would recook. */
              image_tree_merge_dirty_file_outputs(ntree, dirty_ids, cook_terminals);
              if (cook_terminals.is_empty() && !nested_viewer) {
                /* No Viewer / Bake / File Output depends on the dirty nodes — nothing to show. */
                image_process_tree_dirty_state_clear(ntree.id.session_uid);
                if (snode->edittree) {
                  image_process_tree_dirty_state_clear(snode->edittree->id.session_uid);
                }
                snode->runtime->image_eval_dirty = false;
                if (frame_changed) {
                  snode->runtime->image_eval_frame = cfra;
                }
                return;
              }
              /* Parameter edits feed the next simulation step. Keep the committed frame
               * instead of replaying history on every slider event. */
              if (topology) {
                ntreeImageNodesInvalidateDirtySimZones(ntree, dirty_ids);
              }
              use_terminal_filter = !cook_terminals.is_empty();
            }
            /* else: first cook, or topology with unknown scope (no dirty ids) → full cook. */
          }
        }
        else {
          if (!frame_changed) {
            return;
          }
          /* Scene frame-change evaluation owns time-dependent cooks, including when this
           * editor is closed. Refreshing an editor must not advance simulation twice,
           * but we must still redraw the window so the updated Viewer backdrop & previews show. */
          snode->runtime->image_eval_frame = cfra;
          ED_region_tag_redraw(BKE_area_find_region_type(area, RGN_TYPE_WINDOW));
          return;
        }

        const int2 resolution = (ntree.image_resolution[0] > 0 && ntree.image_resolution[1] > 0) ?
                                    int2(ntree.image_resolution[0], ntree.image_resolution[1]) :
                                    int2(math::max(1, snode->image_resolution[0]),
                                         math::max(1, snode->image_resolution[1]));
        bool used_gpu = false;

        if (use_terminal_filter) {
          compositor::image_process_set_terminal_filter(cook_terminals);
        }
        else {
          compositor::image_process_clear_terminal_filter();
        }

        const bool profile = (snode->overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) &&
                             (snode->overlay.flag & SN_OVERLAY_SHOW_TIMINGS);
        ntreeImageNodesEvaluate(*bmain, *scene, ntree, &used_gpu, resolution, profile, viewer_only);
        compositor::image_process_clear_terminal_filter();

        image_process_tree_dirty_state_clear(ntree.id.session_uid);
        if (snode->edittree && snode->edittree != &ntree) {
          image_process_tree_dirty_state_clear(snode->edittree->id.session_uid);
        }

        snode->runtime->image_eval_frame = cfra;
        /* ALWAYS clear dirty after a cook attempt (no multipass GPU-miss thrash). */
        snode->runtime->image_eval_dirty = false;
        snode->runtime->image_eval_gpu_misses = used_gpu ?
                                                    0 :
                                                    (snode->runtime->image_eval_gpu_misses + 1);
        /* Do not tag full area redraw or NC_IMAGE here — write_viewer already marks the
         * Viewer ImBuf dirty; extra notifiers cause a free/redraw flash loop. */
        ED_region_tag_redraw(BKE_area_find_region_type(area, RGN_TYPE_WINDOW));
      }
    }
  }
}

static SpaceLink *node_duplicate(SpaceLink *sl)
{
  SpaceNode *snode = reinterpret_cast<SpaceNode *>(sl);
  SpaceNode *snoden = MEM_dupalloc(snode);

  BLI_duplicatelist(&snoden->treepath, &snode->treepath);

  snoden->runtime = MEM_new<SpaceNode_Runtime>(__func__);

  /* NOTE: no need to set node tree user counts,
   * the editor only keeps at least 1 (id_us_ensure_real),
   * which is already done by the original SpaceNode.
   */

  return reinterpret_cast<SpaceLink *>(snoden);
}

/* add handlers, stuff you only do once or on area/region changes */
static void node_buttons_region_init(wmWindowManager *wm, ARegion *region)
{
  wmKeyMap *keymap;

  ED_region_panels_init(wm, region);

  keymap = WM_keymap_ensure(wm->runtime->defaultconf, "Node Generic", SPACE_NODE, RGN_TYPE_WINDOW);
  WM_event_add_keymap_handler(&region->runtime->handlers, keymap);
}

static void node_task_variable_dropboxes_ensure();

static void node_buttons_region_draw(const bContext *C, ARegion *region)
{
  node_task_variable_dropboxes_ensure();
  ED_region_panels(C, region);
}

/* add handlers, stuff you only do once or on area/region changes */
static void node_toolbar_region_init(wmWindowManager *wm, ARegion *region)
{
  wmKeyMap *keymap;

  ED_region_panels_init(wm, region);

  keymap = WM_keymap_ensure(wm->runtime->defaultconf, "Node Generic", SPACE_NODE, RGN_TYPE_WINDOW);
  WM_event_add_keymap_handler(&region->runtime->handlers, keymap);
}

static void node_toolbar_region_draw(const bContext *C, ARegion *region)
{
  ED_region_panels(C, region);
}

static void node_cursor(wmWindow *win, ScrArea *area, ARegion *region)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();

  /* convert mouse coordinates to v2d space */
  ui::view2d_region_to_view(&region->v2d,
                            win->runtime->eventstate->xy[0] - region->winrct.xmin,
                            win->runtime->eventstate->xy[1] - region->winrct.ymin,
                            &snode->runtime->cursor[0],
                            &snode->runtime->cursor[1]);

  /* here snode->runtime->cursor is used to detect the node edge for sizing */
  node_set_cursor(*win, *region, *snode, snode->runtime->cursor);

  /* XXX snode->runtime->cursor is in placing new nodes space */
  snode->runtime->cursor[0] /= UI_SCALE_FAC;
  snode->runtime->cursor[1] /= UI_SCALE_FAC;
}

static bool node_region_is_recursion_tree(const wmWindowManager *wm, const ARegion *region)
{
  if (wm == nullptr || region == nullptr) {
    return false;
  }
  for (const wmWindow &win : wm->windows) {
    const bScreen *screen = WM_window_get_active_screen(&win);
    if (screen == nullptr) {
      continue;
    }
    for (const ScrArea &area : screen->areabase) {
      if (area.spacetype != SPACE_NODE) {
        continue;
      }
      for (const ARegion &reg : area.regionbase) {
        if (&reg != region) {
          continue;
        }
        const SpaceNode *snode = area.spacedata.first_as<SpaceNode>();
        return snode->runtime && snode->runtime->recursion_tree_window;
      }
    }
  }
  return false;
}

/* Initialize main region, setting handlers. */
static void node_main_region_init(wmWindowManager *wm, ARegion *region)
{
  wmKeyMap *keymap;
  ListBaseT<wmDropBox> *lb;

  view2d_region_reinit(&region->v2d, ui::V2D_COMMONVIEW_CUSTOM, region->winx, region->winy);

  if (node_region_is_recursion_tree(wm, region)) {
    return;
  }

  /* Keep type-menu Shift+CLICK ahead of node.select (CLICK strips pass-through). */
  node_socket_type_menu_ensure_keymap_priority(wm);
  node_minimap_ensure_keymap_priority(wm);

  /* own keymaps */
  keymap = WM_keymap_ensure(wm->runtime->defaultconf, "Node Generic", SPACE_NODE, RGN_TYPE_WINDOW);
  WM_event_add_keymap_handler(&region->runtime->handlers, keymap);

  keymap = WM_keymap_ensure(wm->runtime->defaultconf, "Node Editor", SPACE_NODE, RGN_TYPE_WINDOW);
  WM_event_add_keymap_handler_v2d_mask(&region->runtime->handlers, keymap);

  WM_event_remove_ui_handler(
      &region->runtime->handlers, node_minimap_ui_handler, nullptr, nullptr, false);
  WM_event_add_ui_handler(nullptr,
                          &region->runtime->handlers,
                          node_minimap_ui_handler,
                          nullptr,
                          nullptr,
                          eWM_EventHandlerFlag(0));

  /* add drop boxes */
  lb = WM_dropboxmap_find("Node Editor", SPACE_NODE, RGN_TYPE_WINDOW);

  WM_event_add_dropbox_handler(&region->runtime->handlers, lb);

  /* The backdrop image gizmo needs to change together with the view. So always refresh gizmos on
   * region size changes. */
  WM_gizmomap_tag_refresh(region->runtime->gizmo_map);
}

static void node_main_region_draw(const bContext *C, ARegion *region)
{
  const SpaceNode *snode = CTX_wm_space_node(C);
  if (snode && snode->runtime && snode->runtime->recursion_tree_window) {
    node_recursive_tree_draw(*C, *region);
    return;
  }
  node_draw_space(*C, *region);
}

/* ************* dropboxes ************* */

static bool node_group_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  SpaceNode *snode = CTX_wm_space_node(C);

  if (snode == nullptr) {
    return false;
  }

  if (snode->edittree == nullptr) {
    return false;
  }

  if (!WM_drag_is_ID_type(drag, ID_NT)) {
    return false;
  }

  if (drag->type == WM_DRAG_ID) {
    const bNodeTree *node_tree = reinterpret_cast<const bNodeTree *>(
        WM_drag_get_local_ID(drag, ID_NT));
    if (!node_tree) {
      return false;
    }
    return node_tree->type == snode->edittree->type;
  }

  if (drag->type == WM_DRAG_ASSET) {
    const wmDragAsset *asset_data = WM_drag_get_asset_data(drag, ID_NT);
    if (!asset_data) {
      return false;
    }
    const AssetMetaData *metadata = &asset_data->asset->get_metadata();
    const IDProperty *tree_type = BKE_asset_metadata_idprop_find(metadata, "type");
    if (!tree_type || IDP_int_get(tree_type) != snode->edittree->type) {
      return false;
    }
  }

  return true;
}

static bool node_object_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  return WM_drag_is_ID_type(drag, ID_OB) && !ui::button_active_drop_name(C);
}

static bool node_collection_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  return WM_drag_is_ID_type(drag, ID_GR) && !ui::button_active_drop_name(C);
}

static bool node_id_im_drop_poll(bContext * /*C*/, wmDrag *drag, const wmEvent * /*event*/)
{
  return WM_drag_is_ID_type(drag, ID_IM);
}

static bool node_mask_drop_poll(bContext * /*C*/, wmDrag *drag, const wmEvent * /*event*/)
{
  return WM_drag_is_ID_type(drag, ID_MSK);
}

static bool node_material_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  return WM_drag_is_ID_type(drag, ID_MA) && !ui::button_active_drop_name(C);
}

static bool node_color_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  return (drag->type == WM_DRAG_COLOR) && !ui::button_active_drop_color(C);
}

static bool node_import_file_drop_poll(bContext *C, wmDrag *drag, const wmEvent * /*event*/)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode) {
    return false;
  }
  if (!snode->edittree) {
    return false;
  }
  if (!ELEM(snode->edittree->type, NTREE_GEOMETRY, NTREE_COMPOSIT)) {
    return false;
  }
  if (drag->type != WM_DRAG_PATH) {
    return false;
  }
  const bool is_geometry_tree = snode->edittree->type == NTREE_GEOMETRY;
  const Span<std::string> paths = WM_drag_get_paths(drag);
  for (const StringRef path : paths) {
    if (path.endswith(".txt")) {
      return true;
    }
    if (is_geometry_tree &&
        (path.endswith(".csv") || path.endswith(".obj") || path.endswith(".ply") ||
         path.endswith(".stl") || path.endswith(".vdb") || path.endswith(".spz")))
    {
      return true;
    }
  }
  return false;
}

static bool node_interface_item_drop_poll_base(bContext *C,
                                               wmDrag *drag,
                                               const wmEvent * /*event*/)
{
  if (drag->type != WM_DRAG_NODE_TREE_INTERFACE) {
    return false;
  }
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree) {
    return false;
  }
  const bNodeTree *target_ntree = snode->edittree;

  auto *drag_data = static_cast<bke::node_interface::bNodeTreeInterfaceItemReference *>(
      drag->poin);

  /* Drag only onto node editors of the same node tree. */
  const bNodeTree *source_ntree = drag_data->tree;
  if (target_ntree != source_ntree) {
    return false;
  }

  return true;
}

static bool node_interface_item_drop_poll_single(bContext *C, wmDrag *drag, const wmEvent *event)
{
  return !(event->modifier & KM_CTRL) && node_interface_item_drop_poll_base(C, drag, event);
}

static bool node_interface_item_drop_poll_all(bContext *C, wmDrag *drag, const wmEvent *event)
{
  return event->modifier & KM_CTRL && node_interface_item_drop_poll_base(C, drag, event);
}

static void node_group_drop_copy(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  ID *id = WM_drag_get_local_ID_or_import_from_asset(C, drag, 0);
  if (id) {
    RNA_int_set(drop->ptr, "session_uid", int(id->session_uid));
  }

  RNA_boolean_set(drop->ptr, "show_datablock_in_node", (drag->type != WM_DRAG_ASSET));
}

static void node_id_drop_copy(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  ID *id = WM_drag_get_local_ID_or_import_from_asset(C, drag, 0);
  if (id) {
    RNA_int_set(drop->ptr, "session_uid", int(id->session_uid));
  }
}

static void node_id_im_drop_copy(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  ID *id = WM_drag_get_local_ID_or_import_from_asset(C, drag, 0);
  if (id) {
    RNA_int_set(drop->ptr, "session_uid", int(id->session_uid));
    RNA_struct_property_unset(drop->ptr, "filepath");
    return;
  }
}

static void node_import_file_drop_copy(bContext * /*C*/, wmDrag *drag, wmDropBox *drop)
{
  io::paths_to_operator_properties(drop->ptr, WM_drag_get_paths(drag));
}

static void node_interface_item_drop_copy_single(bContext * /*C*/,
                                                 wmDrag * /*drag*/,
                                                 wmDropBox *drop)
{
  RNA_boolean_set(drop->ptr, "only_selected_sockets", true);
  RNA_boolean_set(drop->ptr, "all_panel_contents", false);
}

static void node_interface_item_drop_copy_all(bContext * /*C*/, wmDrag * /*drag*/, wmDropBox *drop)
{
  RNA_boolean_set(drop->ptr, "only_selected_sockets", true);
  RNA_boolean_set(drop->ptr, "all_panel_contents", true);
}

static std::string node_interface_item_drop_tooltip_single(bContext * /*C*/,
                                                           wmDrag *drag,
                                                           const int /*xy*/[2],
                                                           wmDropBox * /*drop*/)
{
  auto *drag_data = static_cast<bke::node_interface::bNodeTreeInterfaceItemReference *>(
      drag->poin);
  bool has_selected_header_toggle = false;

  for (int i = 0; i < drag_data->items_count; i++) {
    const bNodeTreeInterfaceItem *item = drag_data->items[i];
    if (const auto *panel = bke::node_interface::get_item_as<bNodeTreeInterfacePanel>(item)) {
      if (panel->header_toggle_socket()) {
        has_selected_header_toggle = true;
        break;
      }
    }
  }

  if (has_selected_header_toggle) {
    return TIP_("Add Group Input (hold Ctrl to include sockets under panel toggle)");
  }
  return TIP_("Add Group Input");
}

static std::string node_interface_item_drop_tooltip_all(bContext * /*C*/,
                                                        wmDrag * /*drag*/,
                                                        const int /*xy*/[2],
                                                        wmDropBox * /*drop*/)
{
  return TIP_("Add Group Input");
}

static bool node_task_variable_drop_poll_base(bContext *C, wmDrag *drag)
{
  if (drag->type != WM_DRAG_RNA || !drag->poin) {
    return false;
  }
  const PointerRNA &ptr = *static_cast<PointerRNA *>(drag->poin);
  const SpaceNode *space = CTX_wm_space_node(C);
  if (!RNA_struct_is_a(ptr.type, RNA_NodeTaskVariable) || !space || !space->edittree ||
      space->edittree->type != NTREE_TASK || ptr.owner_id != &space->edittree->id ||
      !ID_IS_EDITABLE(ptr.owner_id)) {
    return false;
  }
  /* Reject stale collection items, e.g. after a variable was removed during a drag. */
  for (int i = 0; i < space->edittree->task_variables_num; i++) {
    if (&space->edittree->task_variables[i] == ptr.data) {
      return true;
    }
  }
  return false;
}

static bool node_task_variable_drop_poll_get(bContext *C, wmDrag *drag, const wmEvent *event)
{
  return (event->modifier & KM_CTRL) && !(event->modifier & KM_ALT) &&
         node_task_variable_drop_poll_base(C, drag);
}

static bool node_task_variable_drop_poll_set(bContext *C, wmDrag *drag, const wmEvent *event)
{
  return (event->modifier & KM_ALT) && node_task_variable_drop_poll_base(C, drag);
}

static bool node_task_variable_drop_poll_choose(bContext *C, wmDrag *drag, const wmEvent *event)
{
  return !(event->modifier & (KM_CTRL | KM_ALT)) &&
         node_task_variable_drop_poll_base(C, drag);
}

static void node_task_variable_drop_copy(bContext *C, wmDrag *drag, wmDropBox *drop, int action)
{
  const PointerRNA &ptr = *static_cast<PointerRNA *>(drag->poin);
  const NodeTaskVariable *variable = static_cast<NodeTaskVariable *>(ptr.data);
  const SpaceNode *space = CTX_wm_space_node(C);
  RNA_string_set(drop->ptr, "variable_name", variable->name);
  RNA_string_set(drop->ptr, "tree_name", space->edittree->id.name + 2);
  RNA_enum_set(drop->ptr, "action", action);
}

static void node_task_variable_drop_copy_choose(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  node_task_variable_drop_copy(C, drag, drop, 0);
}
static void node_task_variable_drop_copy_get(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  node_task_variable_drop_copy(C, drag, drop, 1);
}
static void node_task_variable_drop_copy_set(bContext *C, wmDrag *drag, wmDropBox *drop)
{
  node_task_variable_drop_copy(C, drag, drop, 2);
}

/* Built-in Python operators are registered after the initial space drop-box pass.
 * Register this bridge on first UI draw, when its operator type is available. */
static void node_task_variable_dropboxes_ensure()
{
  static bool registered = false;
  if (registered || !WM_operatortype_find("NODE_OT_task_variable_drop", true)) return;
  ListBaseT<wmDropBox> *lb = WM_dropboxmap_find("Node Editor", SPACE_NODE, RGN_TYPE_WINDOW);

  WM_dropbox_add(lb, "NODE_OT_task_variable_drop", node_task_variable_drop_poll_choose,
                node_task_variable_drop_copy_choose, nullptr, nullptr);
  WM_dropbox_add(lb, "NODE_OT_task_variable_drop", node_task_variable_drop_poll_get,
                node_task_variable_drop_copy_get, nullptr, nullptr);
  WM_dropbox_add(lb, "NODE_OT_task_variable_drop", node_task_variable_drop_poll_set,
                node_task_variable_drop_copy_set, nullptr, nullptr);
  registered = true;
}

/* this region dropbox definition */
static void node_dropboxes()
{
  ListBaseT<wmDropBox> *lb = WM_dropboxmap_find("Node Editor", SPACE_NODE, RGN_TYPE_WINDOW);

  WM_dropbox_add(lb,
                 "NODE_OT_add_object",
                 node_object_drop_poll,
                 node_id_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_collection",
                 node_collection_drop_poll,
                 node_id_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_group",
                 node_group_drop_poll,
                 node_group_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_image",
                 node_id_im_drop_poll,
                 node_id_im_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_mask",
                 node_mask_drop_poll,
                 node_id_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_material",
                 node_material_drop_poll,
                 node_id_drop_copy,
                 WM_drag_free_imported_drag_ID,
                 nullptr);
  WM_dropbox_add(
      lb, "NODE_OT_add_color", node_color_drop_poll, ui::drop_color_copy, nullptr, nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_import_node",
                 node_import_file_drop_poll,
                 node_import_file_drop_copy,
                 nullptr,
                 nullptr);
  WM_dropbox_add(lb,
                 "NODE_OT_add_group_input_node",
                 node_interface_item_drop_poll_single,
                 node_interface_item_drop_copy_single,
                 nullptr,
                 node_interface_item_drop_tooltip_single);
  WM_dropbox_add(lb,
                 "NODE_OT_add_group_input_node",
                 node_interface_item_drop_poll_all,
                 node_interface_item_drop_copy_all,
                 nullptr,
                 node_interface_item_drop_tooltip_all);
}

/* ************* end drop *********** */

/* add handlers, stuff you only do once or on area/region changes */
static void node_header_region_init(wmWindowManager * /*wm*/, ARegion *region)
{
  ED_region_header_init(region);
}

static void node_header_region_draw(const bContext *C, ARegion *region)
{
  /* find and set the context */
  snode_set_context(*C);

  ED_region_header(C, region);
}

/* used for header + main region */
static void node_region_listener(const wmRegionListenerParams *params)
{
  ARegion *region = params->region;
  const wmNotifier *wmn = params->notifier;
  wmGizmoMap *gzmap = region->runtime->gizmo_map;

  /* context changes */
  switch (wmn->category) {
    case NC_SPACE:
      switch (wmn->data) {
        case ND_SPACE_NODE:
          ED_region_tag_redraw(region);
          break;
        case ND_SPACE_NODE_VIEW:
          WM_gizmomap_tag_refresh(gzmap);
          break;
      }
      break;
    case NC_ANIMATION:
      if (wmn->data == ND_NLA_ACTCHANGE) {
        ED_region_tag_redraw(region);
      }
      break;
    case NC_SCREEN:
      if (wmn->data == ND_LAYOUTSET || wmn->action == NA_EDITED) {
        WM_gizmomap_tag_refresh(gzmap);
      }
      /* If a new workspace was chosen, execute the compositor if its viewer result is visible. */
      if (wmn->data == ND_LAYOUTSET &&
          bke::compositor::is_compositor_viewer_visible(*params->area))
      {
        Scene *scene = WM_window_get_active_scene(params->window);
        ViewLayer *view_layer = WM_window_get_active_view_layer(params->window);
        Depsgraph *depsgraph = BKE_scene_get_depsgraph(scene, view_layer);
        if (depsgraph) {
          DEG_id_tag_update_for_side_effect_request(depsgraph, &scene->id, ID_RECALC_COMPOSITOR);
        }
      }
      switch (wmn->data) {
        case ND_ANIMPLAY:
        case ND_LAYER:
          ED_region_tag_redraw(region);
          break;
      }
      break;
    case NC_WM:
      if (wmn->data == ND_JOB) {
        ED_region_tag_redraw(region);
      }
      break;
    case NC_SCENE:
      ED_region_tag_redraw(region);
      if (wmn->data == ND_RENDER_RESULT) {
        WM_gizmomap_tag_refresh(gzmap);
      }
      break;
    case NC_NODE:
      ED_region_tag_redraw(region);
      if (ELEM(wmn->action, NA_EDITED, NA_SELECTED)) {
        WM_gizmomap_tag_refresh(gzmap);
      }
      break;
    case NC_MATERIAL:
    case NC_TEXTURE:
    case NC_WORLD:
    case NC_LINESTYLE:
      ED_region_tag_redraw(region);
      break;
    case NC_OBJECT:
      if (ELEM(wmn->data, ND_OB_SHADING, ND_TRANSFORM, ND_MODIFIER)) {
        ED_region_tag_redraw(region);
      }
      break;
    case NC_ID:
      if (ELEM(wmn->action, NA_RENAME, NA_EDITED)) {
        ED_region_tag_redraw(region);
      }
      break;
    case NC_GPENCIL:
      if (wmn->action == NA_EDITED) {
        ED_region_tag_redraw(region);
      }
      else if (wmn->data & ND_GPENCIL_EDITMODE) {
        ED_region_tag_redraw(region);
      }
      break;
    case NC_VIEWER_PATH:
      ED_region_tag_redraw(region);
      break;
  }
}

}  // namespace ed::space_node

/* Outside of blender namespace to avoid Python documentation build error with `ctypes`. */
extern "C" {
const char *node_context_dir[] = {
    "selected_nodes", "active_node", "light", "material", "world", nullptr};
};

namespace ed::space_node {

static int /*eContextResult*/ node_context(const bContext *C,
                                           const char *member,
                                           bContextDataResult *result)
{
  SpaceNode *snode = CTX_wm_space_node(C);

  if (CTX_data_dir(member)) {
    CTX_data_dir_set(result, node_context_dir);
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "selected_nodes")) {
    if (snode->edittree) {
      for (bNode *node : snode->edittree->all_nodes()) {
        if (node->is_selected()) {
          PointerRNA ptr = RNA_pointer_create_id_subdata(snode->edittree->id, RNA_Node, node);
          CTX_data_list_add_ptr(result, &ptr);
        }
      }
    }
    CTX_data_type_set(result, ContextDataType::Collection);
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "active_node")) {
    if (snode->edittree) {
      bNode *node = bke::node_get_active(*snode->edittree);
      PointerRNA ptr = RNA_pointer_create_id_subdata(snode->edittree->id, RNA_Node, node);
      CTX_data_pointer_set_ptr(result, &ptr);
    }

    CTX_data_type_set(result, ContextDataType::Pointer);
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "material")) {
    if (snode->id && GS(snode->id->name) == ID_MA) {
      CTX_data_id_pointer_set(result, snode->id);
    }
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "light")) {
    if (snode->id && GS(snode->id->name) == ID_LA) {
      CTX_data_id_pointer_set(result, snode->id);
    }
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "world")) {
    if (snode->id && GS(snode->id->name) == ID_WO) {
      CTX_data_id_pointer_set(result, snode->id);
    }
    return CTX_RESULT_OK;
  }
  if (CTX_data_equals(member, "edit_image")) {
    if (snode->edittree != nullptr) {
      if (bNode *node = bke::node_get_active(*snode->edittree)) {
        if (ELEM(node->type_legacy, SH_NODE_TEX_IMAGE, SH_NODE_TEX_ENVIRONMENT)) {
          Image *image = id_cast<Image *>(node->id);
          if (!image && node->type_legacy == SH_NODE_TEX_IMAGE) {
            if (const bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, "Image"_ustr)) {
              if (const auto *val = sock->default_value_typed<bNodeSocketValueImage>()) {
                image = val->value;
              }
            }
          }
          if (image) {
            CTX_data_id_pointer_set(result, &image->id);
          }
          return CTX_RESULT_OK;
        }
      }
    }
  }
  return CTX_RESULT_MEMBER_NOT_FOUND;
}

static void node_widgets()
{
  /* Create the widget-map for the area here. */
  wmGizmoMapType_Params params{SPACE_NODE, RGN_TYPE_WINDOW};
  wmGizmoMapType *gzmap_type = WM_gizmomaptype_ensure(&params);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_transform);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_crop);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_glare);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_corner_pin);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_box_mask);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_ellipse_mask);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_backdrop_split);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_compositor_translate);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_compositor_transform);
  WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_compositor_scale);
  // WM_gizmogrouptype_append_and_link(gzmap_type, NODE_GGT_compositor_rotate);
}

static void node_id_remap(ID *old_id, ID *new_id, SpaceNode *snode)
{
  if (snode->id == old_id) {
    /* nasty DNA logic for SpaceNode:
     * ideally should be handled by editor code, but would be bad level call
     */
    snode->treepath.free_no_destruct();

    /* XXX Untested in case new_id != nullptr... */
    snode->id = new_id;
    snode->from = nullptr;
    snode->nodetree = nullptr;
    snode->edittree = nullptr;
  }
  else if (GS(old_id->name) == ID_OB) {
    if (snode->from == old_id) {
      if (new_id == nullptr) {
        snode->flag &= ~SNODE_PIN;
      }
      snode->from = new_id;
    }
  }
  else if (GS(old_id->name) == ID_GD_LEGACY) {
    if (id_cast<ID *>(snode->gpd) == old_id) {
      snode->gpd = id_cast<bGPdata *>(new_id);
      id_us_min(old_id);
      id_us_plus(new_id);
    }
  }
  else if (GS(old_id->name) == ID_NT) {

    if (snode->selected_node_group) {
      if (&snode->selected_node_group->id == old_id) {
        snode->selected_node_group = reinterpret_cast<bNodeTree *>(new_id);
      }
    }

    bNodeTreePath *path, *path_next;

    for (path = snode->treepath.first(); path; path = path->next) {
      if (id_cast<ID *>(path->nodetree) == old_id) {
        path->nodetree = id_cast<bNodeTree *>(new_id);
        id_us_ensure_real(new_id);
      }
      if (path == snode->treepath.first_) {
        /* first nodetree in path is same as snode->nodetree */
        snode->nodetree = path->nodetree;
      }
      if (path->nodetree == nullptr) {
        break;
      }
    }

    /* remaining path entries are invalid, remove */
    for (; path; path = path_next) {
      path_next = path->next;

      BLI_remlink(&snode->treepath, path);
      MEM_delete(path);
    }

    /* edittree is just the last in the path,
     * set this directly since the path may have been shortened above */
    if (snode->treepath.last()) {
      path = snode->treepath.last();
      snode->edittree = path->nodetree;
      ED_node_set_active_viewer_key(snode);
    }
    else {
      snode->edittree = nullptr;
    }
  }
}

static void node_id_remap(ScrArea * /*area*/,
                          SpaceLink *slink,
                          const bke::id::IDRemapper &mappings)
{
  /* Although we should be able to perform all the mappings in a single go this lead to issues when
   * running the python test cases. Somehow the nodetree/edittree weren't updated to the new
   * pointers that generated a SEGFAULT.
   *
   * To move forward we should perhaps remove snode->edittree and snode->nodetree as they are just
   * copies of pointers. All usages should be calling a function that will receive the appropriate
   * instance.
   *
   * We could also move a remap address at a time to use the IDRemapper as that should get closer
   * to cleaner code. See {D13615} for more information about this topic.
   */
  mappings.iter([&](ID *old_id, ID *new_id) {
    node_id_remap(old_id, new_id, reinterpret_cast<SpaceNode *>(slink));
  });
}

static void node_foreach_id(SpaceLink *space_link, LibraryForeachIDData *data)
{
  SpaceNode *snode = reinterpret_cast<SpaceNode *>(space_link);
  const int data_flags = BKE_lib_query_foreachid_process_flags_get(data);
  const bool is_readonly = (data_flags & IDWALK_READONLY) != 0;
  const bool allow_pointer_access = (data_flags & IDWALK_NO_ORIG_POINTERS_ACCESS) == 0;
  bool is_embedded_nodetree = snode->id != nullptr && allow_pointer_access &&
                              bke::node_tree_from_id(snode->id) == snode->nodetree;

  BKE_LIB_FOREACHID_PROCESS_ID(data, snode->id, IDWALK_CB_DIRECT_WEAK_LINK);
  BKE_LIB_FOREACHID_PROCESS_ID(data, snode->from, IDWALK_CB_DIRECT_WEAK_LINK);

  bNodeTreePath *path = snode->treepath.first();
  BLI_assert(path == nullptr || path->nodetree == snode->nodetree);

  if (is_embedded_nodetree) {
    BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, snode->nodetree, IDWALK_CB_EMBEDDED_NOT_OWNING);
    if (path != nullptr) {
      BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, path->nodetree, IDWALK_CB_EMBEDDED_NOT_OWNING);
    }

    /* Embedded ID pointers are not remapped (besides exceptions), ensure it still matches
     * actual data. Note that `snode->id` was already processed (and therefore potentially
     * remapped) above. */
    if (!is_readonly) {
      snode->nodetree = (snode->id == nullptr) ? nullptr : bke::node_tree_from_id(snode->id);
      if (path != nullptr) {
        path->nodetree = snode->nodetree;
      }
    }
  }
  else {
    BKE_LIB_FOREACHID_PROCESS_IDSUPER(
        data, snode->nodetree, IDWALK_CB_USER_ONE | IDWALK_CB_DIRECT_WEAK_LINK);
    if (path != nullptr) {
      BKE_LIB_FOREACHID_PROCESS_IDSUPER(
          data, path->nodetree, IDWALK_CB_USER_ONE | IDWALK_CB_DIRECT_WEAK_LINK);
    }
  }

  BKE_LIB_FOREACHID_PROCESS_IDSUPER(
      data, snode->selected_node_group, IDWALK_CB_USER_ONE | IDWALK_CB_DIRECT_WEAK_LINK);

  /* Both `snode->id` and `snode->nodetree` have been remapped now, so their data can be
   * accessed. */
  BLI_assert(snode->id == nullptr || snode->nodetree == nullptr ||
             (snode->nodetree->id.flag & ID_FLAG_EMBEDDED_DATA) == 0 ||
             snode->nodetree == bke::node_tree_from_id(snode->id));

  /* This is mainly here for readfile case ('lib_link' process), as in such case there is no access
   * to original data allowed, so no way to know whether the SpaceNode nodetree pointer is an
   * embedded one or not. */
  if (!is_readonly && snode->id && !snode->nodetree) {
    /* LuxCore materials store an independent tree on Material.luxcore_nodetree.
     * node_tree_from_id(material) is the Cycles shader tree — stuffing that into
     * this editor crashes as soon as the user clicks the material ID. */
    if (!STREQ(snode->tree_idname, "LuxCoreMaterialNodeTree")) {
      is_embedded_nodetree = true;
      snode->nodetree = bke::node_tree_from_id(snode->id);
      if (path != nullptr) {
        path->nodetree = snode->nodetree;
      }
    }
  }

  if (path != nullptr && path->nodetree == nullptr) {
    if (!is_readonly) {
      for (bNodeTreePath *path_next; path; path = path_next) {
        path_next = path->next;
        BLI_remlink(&snode->treepath, path);
        MEM_delete(path);
      }
    }
    path = nullptr;
  }

  if (path != nullptr) {
    for (path = path->next; path != nullptr; path = path->next) {
      BLI_assert(path->nodetree != nullptr);
      if (allow_pointer_access) {
        BLI_assert((path->nodetree->id.flag & ID_FLAG_EMBEDDED_DATA) == 0);
      }

      BKE_LIB_FOREACHID_PROCESS_IDSUPER(
          data, path->nodetree, IDWALK_CB_USER_ONE | IDWALK_CB_DIRECT_WEAK_LINK);

      if (path->nodetree == nullptr) {
        BLI_assert(!is_readonly);
        /* Remaining path entries are invalid, remove them. */
        for (bNodeTreePath *path_next; path; path = path_next) {
          path_next = path->next;
          BLI_remlink(&snode->treepath, path);
          MEM_delete(path);
        }
        break;
      }
    }
  }
  BLI_assert(path == nullptr);

  if (!is_readonly) {
    /* `edittree` is just the last in the path, set this directly since the path may have
     * been shortened above. */
    if (snode->treepath.last() != nullptr) {
      path = snode->treepath.last();
      snode->edittree = path->nodetree;
    }
    else {
      snode->edittree = nullptr;
    }
  }
  else {
    /* Only process this pointer in readonly case, otherwise could lead to a bad
     * double-remapping e.g. */
    if (is_embedded_nodetree && snode->edittree == snode->nodetree) {
      BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, snode->edittree, IDWALK_CB_EMBEDDED_NOT_OWNING);
    }
    else {
      BKE_LIB_FOREACHID_PROCESS_IDSUPER(data, snode->edittree, IDWALK_CB_DIRECT_WEAK_LINK);
    }
  }
}

static int node_space_subtype_get(ScrArea *area)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  return rna_node_tree_idname_to_enum(snode->tree_idname);
}

static void node_space_subtype_set(ScrArea *area, int value)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  ED_node_set_tree_type(snode, rna_node_tree_type_from_enum(value));
}

static void node_space_subtype_item_extend(bContext *C, EnumPropertyItem **item, int *totitem)
{
  bool free;
  const EnumPropertyItem *item_src = RNA_enum_node_tree_types_itemf_impl(C, &free);
  RNA_enum_items_add(item, totitem, item_src);
  if (free) {
    MEM_delete(item_src);
  }
}

static StringRefNull node_space_name_get(const ScrArea *area)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  bke::bNodeTreeType *tree_type = bke::node_tree_type_find(snode->tree_idname);
  if (tree_type == nullptr) {
    return IFACE_("Node Editor");
  }
  return tree_type->ui_name;
}

static int node_space_icon_get(const ScrArea *area)
{
  SpaceNode *snode = area->spacedata.first_as<SpaceNode>();
  bke::bNodeTreeType *tree_type = bke::node_tree_type_find(snode->tree_idname);
  if (tree_type == nullptr) {
    return ICON_NODETREE;
  }
  return tree_type->ui_icon;
}

static void node_space_blend_read_data(BlendDataReader *reader, SpaceLink *sl)
{
  SpaceNode *snode = reinterpret_cast<SpaceNode *>(sl);

  if (snode->gpd) {
    BLO_read_struct(reader, bGPdata, &snode->gpd);
    BKE_annotations_blend_read_data(reader, snode->gpd);
  }

  BLO_read_struct_list(reader, bNodeTreePath, &snode->treepath);
  snode->edittree = nullptr;
  snode->runtime = MEM_new<SpaceNode_Runtime>(__func__);
  /* Restoring an editor should not start a simulation just to populate the backdrop. */
  snode->runtime->image_eval_dirty = false;
}

static void node_space_blend_write(ScreenBlendWriteData &screen_writer, SpaceLink *sl)
{
  BlendWriter *writer = screen_writer.writer;
  SpaceNode *snode = reinterpret_cast<SpaceNode *>(sl);
  writer->write_struct_cast<SpaceNode>(snode, [](BlendStructWriter<SpaceNode> &struct_writer) {
    struct_writer.shallow_data.runtime = nullptr;
  });

  for (bNodeTreePath &path : snode->treepath) {
    writer->write_struct(&path);
  }
}

static void node_asset_shelf_region_init(wmWindowManager *wm, ARegion *region)
{
  using namespace blender::ed;
  wmKeyMap *keymap = WM_keymap_ensure(
      wm->runtime->defaultconf, "Node Generic", SPACE_NODE, RGN_TYPE_WINDOW);
  WM_event_add_keymap_handler(&region->runtime->handlers, keymap);

  asset::shelf::region_init(wm, region);
}

/** Persistent offscreen and viewport for Camera View. Released during GPU session cleanup. */
struct ImageProcessCameraViewCache {
  GPUOffScreen *ofs = nullptr;
  GPUViewport *viewport = nullptr;
  int width = 0;
  int height = 0;

  void free_gpu_runtime()
  {
    /* Resize and session cleanup both run with a GPU context. */
    if (viewport) {
      GPU_viewport_free(viewport);
      viewport = nullptr;
    }
    if (ofs) {
      GPU_offscreen_free(ofs);
      ofs = nullptr;
    }
    width = height = 0;
  }

  bool ensure(const int w, const int h, char err_out[256])
  {
    if (ofs && viewport && width == w && height == h) {
      return true;
    }
    free_gpu_runtime();
    /* Match ImBuf float path / Full precision Color (avoids half↔float reinterpret noise). */
    ofs = GPU_offscreen_create(w,
                               h,
                               true,
                               gpu::TextureFormat::SFLOAT_32_32_32_32,
                               GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_HOST_READ,
                               false,
                               err_out);
    if (!ofs) {
      return false;
    }
    viewport = GPU_viewport_create();
    if (!viewport) {
      GPU_offscreen_free(ofs);
      ofs = nullptr;
      if (err_out) {
        BLI_strncpy(err_out, "Camera View: failed to create GPU viewport", 256);
      }
      return false;
    }
    width = w;
    height = h;
    return true;
  }
};

static ImageProcessCameraViewCache &image_process_camera_view_cache()
{
  static ImageProcessCameraViewCache cache;
  return cache;
}

/** Cached wrapper around #ED_view3d_draw_offscreen_imbuf_simple (same pixels, reused GPU objs). */
static ImBuf *image_process_camera_view_draw_cached(Depsgraph *depsgraph,
                                                    Scene *scene,
                                                    View3DShading *shading_override,
                                                    eDrawType drawtype,
                                                    Object *camera,
                                                    int width,
                                                    int height,
                                                    ImBufFlags imbuf_flags,
                                                    eV3DOffscreenDrawFlag draw_flags,
                                                    int alpha_mode,
                                                    const char *viewname,
                                                    GPUOffScreen * /*ofs_unused*/,
                                                    GPUViewport * /*viewport_unused*/,
                                                    char err_out[256])
{
  ImageProcessCameraViewCache &cache = image_process_camera_view_cache();
  if (!cache.ensure(width, height, err_out)) {
    return nullptr;
  }
  return ED_view3d_draw_offscreen_imbuf_simple(depsgraph,
                                               scene,
                                               shading_override,
                                               drawtype,
                                               camera,
                                               width,
                                               height,
                                               imbuf_flags,
                                               draw_flags,
                                               alpha_mode,
                                               viewname,
                                               cache.ofs,
                                               cache.viewport,
                                               err_out);
}

static bool image_process_camera_view_draw_gpu(Depsgraph *depsgraph,
                                               Scene *scene,
                                               eDrawType draw_type,
                                               Object *camera,
                                               int width,
                                               int height,
                                               eV3DOffscreenDrawFlag draw_flags,
                                               int alpha_mode,
                                               ImageProcessCameraViewGPUOut *r_out,
                                               char err_out[256])
{
  ImageProcessCameraViewCache &cache = image_process_camera_view_cache();
  if (!cache.ensure(width, height, err_out) ||
      !ED_view3d_draw_camera_to_offscreen(depsgraph,
                                         scene,
                                         draw_type,
                                         camera,
                                         draw_flags,
                                         alpha_mode,
                                         *cache.ofs,
                                         *cache.viewport,
                                         err_out))
  {
    return false;
  }
  r_out->color = GPU_offscreen_color_texture(cache.ofs);
  r_out->size = int2(width, height);
  return r_out->color != nullptr;
}

}  // namespace ed::space_node

void ED_spacetype_node()
{
  using namespace blender::ed;
  using namespace blender::ed::space_node;

  /* Image Process Camera View: same viewport offscreen API, with resource reuse. */
  image_process_view3d_fn = image_process_camera_view_draw_cached;
  image_process_camera_view_render_gpu_fn = image_process_camera_view_draw_gpu;
  image_process_offscreen_free_fn = [] {
    image_process_camera_view_cache().free_gpu_runtime();
  };

  std::unique_ptr<SpaceType> st = std::make_unique<SpaceType>();
  ARegionType *art;

  st->spaceid = SPACE_NODE;
  STRNCPY_UTF8(st->name, "Node");
  st->struct_size = sizeof(SpaceNode);

  st->create = node_create;
  st->free = node_free;
  st->init = node_init;
  st->exit = node_exit;
  st->duplicate = node_duplicate;
  st->operatortypes = node_operatortypes;
  st->keymap = node_keymap;
  st->listener = node_area_listener;
  st->refresh = node_area_refresh;
  st->context = node_context;
  st->dropboxes = node_dropboxes;
  st->gizmos = node_widgets;
  st->id_remap = node_id_remap;
  st->foreach_id = node_foreach_id;
  st->space_subtype_item_extend = node_space_subtype_item_extend;
  st->space_subtype_get = node_space_subtype_get;
  st->space_subtype_set = node_space_subtype_set;
  st->space_name_get = node_space_name_get;
  st->space_icon_get = node_space_icon_get;
  st->blend_read_data = node_space_blend_read_data;
  st->blend_read_after_liblink = nullptr;
  st->blend_write = node_space_blend_write;

  /* regions: main window */
  art = MEM_new_zeroed<ARegionType>("spacetype node region");
  art->regionid = RGN_TYPE_WINDOW;
  art->init = node_main_region_init;
  art->draw = node_main_region_draw;
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_GIZMO | ED_KEYMAP_TOOL | ED_KEYMAP_VIEW2D |
                    ED_KEYMAP_FRAMES | ED_KEYMAP_GPENCIL;
  art->listener = node_region_listener;
  art->cursor = node_cursor;
  art->event_cursor = true;
  art->clip_gizmo_events_by_ui = true;
  art->lock = REGION_DRAW_LOCK_ALL;

  BLI_addhead(&st->regiontypes, art);

  /* regions: header */
  art = MEM_new_zeroed<ARegionType>("spacetype node region");
  art->regionid = RGN_TYPE_HEADER;
  art->prefsizey = HEADERY;
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_VIEW2D | ED_KEYMAP_FRAMES | ED_KEYMAP_HEADER;
  art->listener = node_region_listener;
  art->init = node_header_region_init;
  art->draw = node_header_region_draw;

  BLI_addhead(&st->regiontypes, art);

  /* regions: asset shelf */
  art = MEM_new_zeroed<ARegionType>("spacetype node asset shelf region");
  art->regionid = RGN_TYPE_ASSET_SHELF;
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_ASSET_SHELF | ED_KEYMAP_FRAMES;
  art->duplicate = asset::shelf::region_duplicate;
  art->free = asset::shelf::region_free;
  art->on_poll_success = asset::shelf::region_on_poll_success;
  art->listener = asset::shelf::region_listen;
  art->message_subscribe = asset::shelf::region_message_subscribe;
  art->poll = asset::shelf::regions_poll;
  art->snap_size = asset::shelf::region_snap;
  art->on_user_resize = asset::shelf::region_on_user_resize;
  art->context = asset::shelf::context;
  art->init = node_asset_shelf_region_init;
  art->layout = asset::shelf::region_layout;
  art->draw = asset::shelf::region_draw;
  BLI_addhead(&st->regiontypes, art);

  /* regions: asset shelf header */
  art = MEM_new_zeroed<ARegionType>("spacetype node asset shelf header region");
  art->regionid = RGN_TYPE_ASSET_SHELF_HEADER;
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_ASSET_SHELF | ED_KEYMAP_VIEW2D | ED_KEYMAP_FOOTER;
  art->init = asset::shelf::header_region_init;
  art->poll = asset::shelf::regions_poll;
  art->draw = asset::shelf::header_region;
  art->listener = asset::shelf::header_region_listen;
  art->context = asset::shelf::context;
  BLI_addhead(&st->regiontypes, art);
  asset::shelf::types_register(art, SPACE_NODE);

  /* regions: list-view/buttons */
  art = MEM_new_zeroed<ARegionType>("spacetype node region");
  art->regionid = RGN_TYPE_UI;
  art->flag = ARegionTypeFlag::UsePanelCategoriesSearch;
  art->prefsizex = UI_SIDEBAR_PANEL_WIDTH;
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_FRAMES;
  art->listener = node_region_listener;
  art->message_subscribe = ED_area_do_mgs_subscribe_for_tool_ui;
  art->init = node_buttons_region_init;
  art->snap_size = ED_region_generic_panel_region_snap_size;
  art->draw = node_buttons_region_draw;
  BLI_addhead(&st->regiontypes, art);

  node_tree_interface_panel_register(art);
  node_modal_keymap_panel_register(art);

  /* One scrolling Task column, plus hidden legacy split-region types for saved layouts. */
  for (const int type : {RGN_TYPE_CHANNELS, RGN_TYPE_TOOL_PROPS, RGN_TYPE_EXECUTE}) {
    art = MEM_new_zeroed<ARegionType>("Task blueprint pane");
    art->regionid = type;
    art->prefsizex = 320;
    art->prefsizey = type == RGN_TYPE_TOOL_PROPS ? 500 : 180;
    art->keymapflag = ED_KEYMAP_UI;
    art->poll = node_task_dock_poll;
    art->listener = node_region_listener;
    art->init = node_buttons_region_init;
    art->draw = node_buttons_region_draw;
    BLI_addhead(&st->regiontypes, art);
  }

  /* regions: toolbar */
  art = MEM_new_zeroed<ARegionType>("spacetype view3d tools region");
  art->regionid = RGN_TYPE_TOOLS;
  art->prefsizex = int(UI_TOOLBAR_WIDTH);
  art->prefsizey = 50; /* XXX */
  art->keymapflag = ED_KEYMAP_UI | ED_KEYMAP_FRAMES;
  art->listener = node_region_listener;
  art->message_subscribe = ED_region_generic_tools_region_message_subscribe;
  art->snap_size = ED_region_generic_tools_region_snap_size;
  art->init = node_toolbar_region_init;
  art->draw = node_toolbar_region_draw;
  BLI_addhead(&st->regiontypes, art);

  WM_menutype_add(MEM_new<MenuType>(__func__, catalog_assets_menu_type()));
  WM_menutype_add(MEM_new<MenuType>(__func__, unassigned_assets_menu_type()));
  WM_menutype_add(MEM_new<MenuType>(__func__, add_root_catalogs_menu_type()));
  WM_menutype_add(MEM_new<MenuType>(__func__, swap_root_catalogs_menu_type()));

  BKE_spacetype_register(std::move(st));
}

}  // namespace blender
