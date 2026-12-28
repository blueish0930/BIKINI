/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include <fmt/format.h>

#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_multi_value_map.hh"
#include "BLI_noise.hh"
#include "BLI_rand.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8_symbols.hh"
#include "BLI_vector_set.hh"

#include "DNA_anim_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_sequence_types.h"

#include "BKE_anim_data.hh"
#include "BKE_colorband.hh"
#include "BKE_colortools.hh"
#include "BKE_compositor.hh"
#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_interface.hh"
#include "BKE_node_tree_reference_lifetimes.hh"
#include "BKE_node_tree_update.hh"

#include "MOD_nodes.hh"

#include "NOD_compositor_nodes_srna.hh"
#include "NOD_dependencies.hh"
#include "NOD_geo_viewer.hh"
#include "NOD_geo_wrangle.hh"
#include "NOD_shader_wrangle.hh"
#include "NOD_geometry_nodes_gizmos.hh"
#include "NOD_fn_format_string.hh"
#include "NOD_geometry_nodes_lazy_function.hh"
#include "NOD_geometry_nodes_modal_events.hh"
#include "NOD_geometry_nodes_output_cache.hh"
#include "NOD_geometry_nodes_srna.hh"
#include "NOD_node_declaration.hh"
#include "NOD_scene_compositor_effect_inputs_srna.hh"
#include "NOD_shader.h"
#include "NOD_socket.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_sync_sockets.hh"
#include "NOD_texture.h"

#include "DEG_depsgraph_build.hh"
#include "DEG_depsgraph_query.hh"

#include "BLT_translation.hh"

#include "RNA_access.hh"
#include "RNA_define.hh"

#include "SEQ_effects.hh"
#include "SEQ_iterator.hh"
#include "SEQ_modifier.hh"
#include "SEQ_sequencer.hh"

#include "PRF_profile.hh"

namespace blender {

using namespace blender::nodes;

struct SimulationInputSerialState {
  uint32_t topology_hash = 0;
  uint64_t serial = 0;
};

static Mutex &simulation_input_serial_mutex()
{
  static Mutex mutex;
  return mutex;
}

static Map<uint32_t, SimulationInputSerialState> &simulation_input_serial_map()
{
  static Map<uint32_t, SimulationInputSerialState> map;
  return map;
}

static uint32_t simulation_input_serial_tree_uid(const bNodeTree &tree)
{
  const ID *id = &tree.id;
  if (!DEG_is_original(id)) {
    id = DEG_get_original_id(id);
  }
  return id->session_uid;
}

static SimulationInputSerialState &simulation_input_serial_state_for(const bNodeTree &tree)
{
  return simulation_input_serial_map().lookup_or_add(simulation_input_serial_tree_uid(tree), {});
}

uint64_t BKE_ntree_simulation_input_serial(const bNodeTree &ntree)
{
  std::lock_guard lock{simulation_input_serial_mutex()};
  return simulation_input_serial_state_for(ntree).serial;
}

/**
 * These flags are used by the `changed_flag` field in #bNodeTree, #bNode and #bNodeSocket.
 * This enum is not part of the public API. It should be used through the `BKE_ntree_update_tag_*`
 * API.
 */
enum eNodeTreeChangedFlag {
  NTREE_CHANGED_NOTHING = 0,
  NTREE_CHANGED_ANY = (1 << 1),
  NTREE_CHANGED_NODE_PROPERTY = (1 << 2),
  NTREE_CHANGED_NODE_OUTPUT = (1 << 3),
  NTREE_CHANGED_LINK = (1 << 4),
  NTREE_CHANGED_REMOVED_NODE = (1 << 5),
  NTREE_CHANGED_REMOVED_SOCKET = (1 << 6),
  NTREE_CHANGED_SOCKET_PROPERTY = (1 << 7),
  NTREE_CHANGED_INTERNAL_LINK = (1 << 8),
  NTREE_CHANGED_PARENT = (1 << 9),
  /** The default modal keymap of a node tool changed. See #GeometryNodeAssetTraits. */
  NTREE_CHANGED_MODAL_KEYMAP = (1 << 10),
  NTREE_CHANGED_ALL = -1,
};

static void add_tree_tag(bNodeTree *ntree, const eNodeTreeChangedFlag flag)
{
  ntree->runtime->changed_flag |= flag;
  ntree->runtime->topology_cache_mutex.tag_dirty();
  ntree->runtime->tree_zones_cache_mutex.tag_dirty();
  ntree->runtime->inferenced_input_socket_usage_mutex.tag_dirty();
}

/** Image Process: record which node changed so demand-cook can skip unrelated Repeat branches. */
static void image_process_mark_node_dirty(bNodeTree *ntree, const bNode *node)
{
  if (ntree == nullptr || ntree->type != NTREE_IMAGE || node == nullptr) {
    return;
  }
  ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree->id.session_uid);
  /* Always record the node id — even when topology is also dirty. Socket rebuilds on the
   * edited node used to clear ids via topology_dirty and force a full multipass of every
   * Image Output (including unrelated Repeat zones). Partial cook needs the id. */
  dirty.dirty_node_ids.add(node->identifier);
  /* Real data edit: cancel any pending viewer-preview-only cook so Image Output can update
   * when the dirty node is on its demand path. */
  dirty.viewer_preview_only = false;
}

static void image_process_mark_topology_dirty(bNodeTree *ntree)
{
  if (ntree == nullptr || ntree->type != NTREE_IMAGE) {
    return;
  }
  ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree->id.session_uid);
  dirty.topology_dirty = true;
  dirty.viewer_preview_only = false;
  /* Do NOT clear dirty_node_ids. Structural change on a known node still only affects
   * terminals that demand-reach that node (forward isolation). Full cook only when the
   * scope of change is unknown (ids empty). */
}

/**
 * Node deletion unlinks first, so the deleted id is gone from the graph. Partial cook from that
 * ghost id finds no terminals and falls back to Viewer-only — Image Output stays stale.
 * Record remaining neighbors (especially downstream Image Output / Viewer) while they still
 * exist so demand-cook can reach them.
 */
static void image_process_mark_removed_node_neighbors(bNodeTree *ntree, const bNode &node)
{
  if (ntree == nullptr || ntree->type != NTREE_IMAGE) {
    return;
  }
  ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree->id.session_uid);
  dirty.topology_dirty = true;
  dirty.viewer_preview_only = false;
  for (const bNodeLink &link : ntree->links) {
    if (link.fromnode == &node && link.tonode && link.tonode != &node) {
      dirty.dirty_node_ids.add(link.tonode->identifier);
    }
    if (link.tonode == &node && link.fromnode && link.fromnode != &node) {
      dirty.dirty_node_ids.add(link.fromnode->identifier);
    }
  }
}

/** Record link endpoints for partial demand cook. */
static void image_process_mark_link_endpoints(bNodeTree *ntree, const bNodeLink *link)
{
  if (ntree == nullptr || ntree->type != NTREE_IMAGE || link == nullptr) {
    return;
  }
  ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree->id.session_uid);
  if (link->fromnode) {
    dirty.dirty_node_ids.add(link->fromnode->identifier);
  }
  if (link->tonode) {
    dirty.dirty_node_ids.add(link->tonode->identifier);
  }
  /* Viewer preview rewires keep viewer_preview_only (set later by finalize_viewer_link).
   * Any other link is a real graph edit — Image Output must be allowed to recook. */
  const bool to_viewer = link->tonode && (link->tonode->is_type("ImageNodeViewer"_ustr) ||
                                          link->tonode->is_type("CompositorNodeViewer"_ustr));
  if (!to_viewer) {
    dirty.viewer_preview_only = false;
  }
}

static void add_node_tag(bNodeTree *ntree, bNode *node, const eNodeTreeChangedFlag flag)
{
  add_tree_tag(ntree, flag);
  if (node == nullptr || node->runtime == nullptr) {
    return;
  }
  node->runtime->changed_flag |= flag;
  if (flag == NTREE_CHANGED_NODE_PROPERTY || flag == NTREE_CHANGED_INTERNAL_LINK) {
    if (flag == NTREE_CHANGED_INTERNAL_LINK) {
      image_process_mark_topology_dirty(ntree);
    }
    else {
      image_process_mark_node_dirty(ntree, node);
    }
  }
  if (flag == NTREE_CHANGED_NODE_PROPERTY || flag == NTREE_CHANGED_NODE_OUTPUT) {
    geometry_nodes_output_cache_tag_node(ntree, node);
  }
}

static void add_socket_tag(bNodeTree *ntree, bNodeSocket *socket, const eNodeTreeChangedFlag flag)
{
  add_tree_tag(ntree, flag);
  socket->runtime->changed_flag |= flag;
  /* Prefer owner_node when topology already resolved (normal UI path). */
  if (flag == NTREE_CHANGED_SOCKET_PROPERTY && ntree && socket) {
    bNode *owner = (socket->runtime && socket->runtime->owner_node) ?
                       socket->runtime->owner_node :
                       bke::node_find_node_try(*ntree, *socket);
    if (owner) {
      image_process_mark_node_dirty(ntree, owner);
      geometry_nodes_output_cache_tag_node(ntree, owner);
    }
  }
}

namespace bke {

/**
 * Common datatype priorities, works for compositor, shader and texture nodes alike
 * defines priority of datatype connection based on output type (to):
 * `<  0`: never connect these types.
 * `>= 0`: priority of connection (higher values chosen first).
 */
static int get_internal_link_type_priority(const bNodeSocketType *from, const bNodeSocketType *to)
{
  switch (to->type) {
    case SOCK_RGBA:
      switch (from->type) {
        case SOCK_RGBA:
          return 4;
        case SOCK_FLOAT:
          return 3;
        case SOCK_INT:
          return 2;
        case SOCK_BOOLEAN:
          return 1;
        default:
          return -1;
      }
    case SOCK_VECTOR:
      switch (from->type) {
        case SOCK_VECTOR:
          return 4;
        case SOCK_FLOAT:
          return 3;
        case SOCK_INT:
          return 2;
        case SOCK_BOOLEAN:
          return 1;
        default:
          return -1;
      }
    case SOCK_FLOAT:
      switch (from->type) {
        case SOCK_FLOAT:
          return 5;
        case SOCK_INT:
          return 4;
        case SOCK_BOOLEAN:
          return 3;
        case SOCK_RGBA:
          return 2;
        case SOCK_VECTOR:
          return 1;
        default:
          return -1;
      }
    case SOCK_INT:
      switch (from->type) {
        case SOCK_INT:
          return 5;
        case SOCK_FLOAT:
          return 4;
        case SOCK_BOOLEAN:
          return 3;
        case SOCK_RGBA:
          return 2;
        case SOCK_VECTOR:
          return 1;
        default:
          return -1;
      }
    case SOCK_BOOLEAN:
      switch (from->type) {
        case SOCK_BOOLEAN:
          return 5;
        case SOCK_INT:
          return 4;
        case SOCK_FLOAT:
          return 3;
        case SOCK_RGBA:
          return 2;
        case SOCK_VECTOR:
          return 1;
        default:
          return -1;
      }
    case SOCK_ROTATION:
      switch (from->type) {
        case SOCK_ROTATION:
          return 3;
        case SOCK_VECTOR:
          return 2;
        case SOCK_FLOAT:
          return 1;
        default:
          return -1;
      }
    default:
      break;
  }

  /* The rest of the socket types only allow an internal link if both the input and output socket
   * have the same type. If the sockets are custom, we check the idname instead. */
  if (to->type == from->type && (to->type != SOCK_CUSTOM || to->idname == from->idname)) {
    return 1;
  }

  return -1;
}

/* Check both the tree's own tags and the interface tags. */
static bool is_tree_changed(const bNodeTree &tree)
{
  return tree.runtime->changed_flag != NTREE_CHANGED_NOTHING ||
         tree.tree_interface.requires_dependent_tree_updates();
}

using TreeNodePair = std::pair<bNodeTree *, bNode *>;
using ObjectModifierPair = std::pair<Object *, ModifierData *>;
using NodeSocketPair = std::pair<bNode *, bNodeSocket *>;
using StripModifierPair = std::pair<Scene *, StripModifierData *>;
using StripEffectPair = std::pair<Scene *, Strip *>;
using SceneCompositorEffectPair = std::pair<Scene *, SceneCompositorEffect *>;

/**
 * Cache common data about node trees from the #Main database that is expensive to retrieve on
 * demand every time.
 */
struct NodeTreeRelations {
 private:
  Main *bmain_;
  std::optional<Vector<bNodeTree *>> all_trees_;
  std::optional<MultiValueMap<bNodeTree *, TreeNodePair>> group_node_users_;
  std::optional<MultiValueMap<bNodeTree *, ObjectModifierPair>> modifiers_users_;
  std::optional<MultiValueMap<bNodeTree *, StripModifierPair>> strip_modifier_users_;
  std::optional<MultiValueMap<bNodeTree *, StripEffectPair>> strip_effect_users_;
  std::optional<MultiValueMap<bNodeTree *, SceneCompositorEffectPair>>
      scene_compositor_effects_users_;

 public:
  NodeTreeRelations(Main *bmain) : bmain_(bmain) {}

  void ensure_all_trees()
  {
    if (all_trees_.has_value()) {
      return;
    }
    all_trees_.emplace();
    if (bmain_ == nullptr) {
      return;
    }

    FOREACH_NODETREE_BEGIN (bmain_, ntree, id) {
      all_trees_->append(ntree);
    }
    FOREACH_NODETREE_END;
  }

  void ensure_group_node_users()
  {
    if (group_node_users_.has_value()) {
      return;
    }
    group_node_users_.emplace();
    if (bmain_ == nullptr) {
      return;
    }

    this->ensure_all_trees();

    for (bNodeTree *ntree : *all_trees_) {
      for (bNode *node : ntree->all_nodes()) {
        if (node->id == nullptr) {
          continue;
        }
        ID *id = node->id;
        if (GS(id->name) == ID_NT) {
          bNodeTree *group = id_cast<bNodeTree *>(id);
          group_node_users_->add(group, {ntree, node});
        }
      }
    }
  }

  void ensure_modifier_users()
  {
    if (modifiers_users_.has_value()) {
      return;
    }
    modifiers_users_.emplace();
    if (bmain_ == nullptr) {
      return;
    }

    for (Object &object : bmain_->objects) {
      for (ModifierData &md : object.modifiers) {
        if (md.type == eModifierType_Nodes) {
          NodesModifierData *nmd = reinterpret_cast<NodesModifierData *>(&md);
          if (nmd->node_group && !ID_MISSING(nmd->node_group)) {
            modifiers_users_->add(nmd->node_group, {&object, &md});
          }
        }
      }
    }
  }

  void ensure_strip_users()
  {
    if (strip_modifier_users_.has_value() || strip_effect_users_.has_value()) {
      return;
    }
    strip_modifier_users_.emplace();
    strip_effect_users_.emplace();
    if (bmain_ == nullptr) {
      return;
    }

    for (Scene &scene : bmain_->scenes) {
      Editing *ed = seq::editing_get(&scene);
      if (!ed) {
        continue;
      }
      for (Strip *strip : seq::query_all_strips_recursive(&ed->seqbase)) {
        /* Compositor effects. */
        if (strip->type == STRIP_TYPE_COMPOSITOR && strip->effectdata != nullptr) {
          const auto *comp = static_cast<const CompositorEffectVars *>(strip->effectdata);
          if (comp->node_group != nullptr && !ID_MISSING(comp->node_group)) {
            strip_effect_users_->add(comp->node_group, {&scene, strip});
          }
        }

        /* Compositor modifiers. */
        for (StripModifierData &modifier : strip->modifiers) {
          if (modifier.type != eSeqModifierType_Compositor) {
            continue;
          }
          const SequencerCompositorModifierData *modifier_data =
              reinterpret_cast<SequencerCompositorModifierData *>(&modifier);
          if (modifier_data->node_group != nullptr && !ID_MISSING(modifier_data->node_group)) {
            strip_modifier_users_->add(modifier_data->node_group, {&scene, &modifier});
          }
        }
      }
    }
  }

  void ensure_scene_compositor_effects_users()
  {
    if (scene_compositor_effects_users_.has_value()) {
      return;
    }
    scene_compositor_effects_users_.emplace();
    if (bmain_ == nullptr) {
      return;
    }

    for (Scene &scene : bmain_->scenes) {
      for (SceneCompositorEffect &effect : scene.compositor_effects) {
        if (effect.node_group && !ID_MISSING(effect.node_group)) {
          scene_compositor_effects_users_->add(effect.node_group, {&scene, &effect});
        }
      }
    }
  }

  Span<ObjectModifierPair> get_modifier_users(bNodeTree *ntree)
  {
    BLI_assert(modifiers_users_.has_value());
    return modifiers_users_->lookup(ntree);
  }

  Span<StripModifierPair> get_strip_modifier_users(bNodeTree *ntree)
  {
    BLI_assert(strip_modifier_users_.has_value());
    return strip_modifier_users_->lookup(ntree);
  }

  Span<StripEffectPair> get_compositor_effect_users(bNodeTree *ntree)
  {
    BLI_assert(strip_effect_users_.has_value());
    return strip_effect_users_->lookup(ntree);
  }

  Span<SceneCompositorEffectPair> get_scene_compositor_effects_users(bNodeTree *ntree)
  {
    BLI_assert(scene_compositor_effects_users_.has_value());
    return scene_compositor_effects_users_->lookup(ntree);
  }

  Span<TreeNodePair> get_group_node_users(bNodeTree *ntree)
  {
    BLI_assert(group_node_users_.has_value());
    return group_node_users_->lookup(ntree);
  }

  Span<bNodeTree *> get_all_trees()
  {
    this->ensure_all_trees();
    return *all_trees_;
  }
};

/** What can be reached from a socket, resets at Light Accumulation. */
enum class ShaderNodeAncestorFlags {
  None = 0u,
  ShaderMaterialOutput = 1u << 0,
  AOVOutput = 1u << 1,
  /** Any other output node socket (Volume, Displacement...). */
  OtherOutput = 1u << 2,
  ShaderToRGB = 1u << 3,
  LightAccumulationColor = 1u << 4,
};
ENUM_OPERATORS(ShaderNodeAncestorFlags);

struct TreeUpdateResult {
  bool interface_changed = false;
  bool output_changed = false;
  /** Viewer-path-only change: recook the modifier for preview, but do not dirty parent groups. */
  bool viewer_eval = false;
  /** Rebuild the geometry-nodes lazy-function graph without treating the tree output as changed. */
  bool rebuild_lf_graph = false;
};

struct OutputChangeInfo {
  bool group_output = false;
  bool viewer = false;
};

static const bNode *find_store_named_portal(const bNodeTree &tree, const StringRef name)
{
  return node_find_unique_store_named_portal(tree, name);
}

class NodeTreeMainUpdater {
 private:
  Main *bmain_;
  const NodeTreeUpdateExtraParams &params_;
  Map<bNodeTree *, TreeUpdateResult> update_result_by_tree_;
  NodeTreeRelations relations_;
  bool needs_relations_update_ = false;

 public:
  NodeTreeMainUpdater(Main *bmain, const NodeTreeUpdateExtraParams &params)
      : bmain_(bmain), params_(params), relations_(bmain)
  {
  }

  void update()
  {
    Vector<bNodeTree *> changed_ntrees;
    FOREACH_NODETREE_BEGIN (bmain_, ntree, id) {
      if (is_tree_changed(*ntree)) {
        changed_ntrees.append(ntree);
      }
    }
    FOREACH_NODETREE_END;
    this->update_rooted(changed_ntrees);
  }

  void update_rooted(Span<bNodeTree *> root_ntrees)
  {
    if (root_ntrees.is_empty()) {
      return;
    }
    PRF_scope_with_name("NodeTreeMainUpdater::update_rooted", ProfileCategory::Core);

    bool is_single_tree_update = false;

    if (root_ntrees.size() == 1) {
      bNodeTree *ntree = root_ntrees[0];
      if (!is_tree_changed(*ntree)) {
        return;
      }
      const TreeUpdateResult result = this->update_tree(*ntree);
      update_result_by_tree_.add_new(ntree, result);
      if (!result.interface_changed && !result.output_changed) {
        is_single_tree_update = true;
      }
    }

    if (!is_single_tree_update) {
      Vector<bNodeTree *> ntrees_in_order = this->get_tree_update_order(root_ntrees);
      for (bNodeTree *ntree : ntrees_in_order) {
        if (!is_tree_changed(*ntree)) {
          continue;
        }
        if (!update_result_by_tree_.contains(ntree)) {
          const TreeUpdateResult result = this->update_tree(*ntree);
          update_result_by_tree_.add_new(ntree, result);
        }
        const TreeUpdateResult result = update_result_by_tree_.lookup(ntree);
        Span<TreeNodePair> dependent_trees = relations_.get_group_node_users(ntree);
        if (result.output_changed) {
          for (const TreeNodePair &pair : dependent_trees) {
            add_node_tag(pair.first, pair.second, NTREE_CHANGED_NODE_OUTPUT);
          }
        }
        if (result.interface_changed) {
          for (const TreeNodePair &pair : dependent_trees) {
            add_node_tag(pair.first, pair.second, NTREE_CHANGED_NODE_PROPERTY);
          }
        }
      }
    }

    for (const auto item : update_result_by_tree_.items()) {
      bNodeTree *ntree = item.key;
      const TreeUpdateResult &result = item.value;

      this->reset_changed_flags(*ntree);

      if (result.interface_changed) {
        if (ntree->type == NTREE_GEOMETRY) {
          relations_.ensure_modifier_users();
          for (const ObjectModifierPair &pair : relations_.get_modifier_users(ntree)) {
            Object *object = pair.first;
            ModifierData *md = pair.second;

            if (md->type == eModifierType_Nodes) {
              MOD_nodes_update_interface(
                  *bmain_, object, reinterpret_cast<NodesModifierData *>(md));
            }
          }
        }
        if (ntree->type == NTREE_COMPOSIT) {
          relations_.ensure_strip_users();
          for (const StripModifierPair &pair : relations_.get_strip_modifier_users(ntree)) {
            Scene *scene = pair.first;
            StripModifierData *md = pair.second;

            if (md->type == eSeqModifierType_Compositor) {
              seq::compositor_modifier_nodes_update_interface(
                  *bmain_, *scene, *reinterpret_cast<SequencerCompositorModifierData *>(md));
            }
          }

          for (const StripEffectPair &pair : relations_.get_compositor_effect_users(ntree)) {
            seq::compositor_effect_nodes_update_interface(*bmain_, *pair.first, *pair.second);
          }

          relations_.ensure_scene_compositor_effects_users();
          for (const SceneCompositorEffectPair &pair :
               relations_.get_scene_compositor_effects_users(ntree))
          {
            compositor::update_effect_node_group_interface(*bmain_, *pair.first, *pair.second);
          }
        }
      }

      if (result.output_changed || result.rebuild_lf_graph) {
        ntree->runtime->geometry_nodes_lazy_function_graph_info_mutex.tag_dirty();
      }

      ID *owner_id = BKE_id_owner_get(&ntree->id);
      ID &owner_or_self_id = owner_id ? *owner_id : ntree->id;
      if (params_.tree_changed_fn) {
        params_.tree_changed_fn(*ntree, owner_or_self_id);
      }
      if (params_.tree_output_changed_fn && (result.output_changed || result.viewer_eval)) {
        params_.tree_output_changed_fn(*ntree, owner_or_self_id);
      }
    }

    if (needs_relations_update_) {
      if (bmain_) {
        DEG_relations_tag_update(bmain_);
      }
    }
    if (bmain_) {
      nodes::node_can_sync_cache_clear(*bmain_);
    }
  }

 private:
  enum class ToposortMark {
    None,
    Temporary,
    Permanent,
  };

  using ToposortMarkMap = Map<bNodeTree *, ToposortMark>;

  /**
   * Finds all trees that depend on the given trees (through node groups). Then those trees are
   * ordered such that all trees used by one tree come before it.
   */
  Vector<bNodeTree *> get_tree_update_order(Span<bNodeTree *> root_ntrees)
  {
    relations_.ensure_group_node_users();

    Set<bNodeTree *> trees_to_update = get_trees_to_update(root_ntrees);

    Vector<bNodeTree *> sorted_ntrees;

    ToposortMarkMap marks;
    for (bNodeTree *ntree : trees_to_update) {
      marks.add_new(ntree, ToposortMark::None);
    }
    for (bNodeTree *ntree : trees_to_update) {
      if (marks.lookup(ntree) == ToposortMark::None) {
        const bool cycle_detected = !this->get_tree_update_order__visit_recursive(
            ntree, marks, sorted_ntrees);
        /* This should be prevented by higher level operators. */
        BLI_assert(!cycle_detected);
        UNUSED_VARS_NDEBUG(cycle_detected);
      }
    }

    std::reverse(sorted_ntrees.begin(), sorted_ntrees.end());

    return sorted_ntrees;
  }

  bool get_tree_update_order__visit_recursive(bNodeTree *ntree,
                                              ToposortMarkMap &marks,
                                              Vector<bNodeTree *> &sorted_ntrees)
  {
    ToposortMark &mark = marks.lookup(ntree);
    if (mark == ToposortMark::Permanent) {
      return true;
    }
    if (mark == ToposortMark::Temporary) {
      /* There is a dependency cycle. */
      return false;
    }

    mark = ToposortMark::Temporary;

    for (const TreeNodePair &pair : relations_.get_group_node_users(ntree)) {
      this->get_tree_update_order__visit_recursive(pair.first, marks, sorted_ntrees);
    }
    sorted_ntrees.append(ntree);

    mark = ToposortMark::Permanent;
    return true;
  }

  Set<bNodeTree *> get_trees_to_update(Span<bNodeTree *> root_ntrees)
  {
    relations_.ensure_group_node_users();

    Set<bNodeTree *> reachable_trees;
    Stack<bNodeTree *> trees_to_check = root_ntrees;

    while (!trees_to_check.is_empty()) {
      bNodeTree *ntree = trees_to_check.pop();
      if (reachable_trees.add(ntree)) {
        for (const TreeNodePair &pair : relations_.get_group_node_users(ntree)) {
          trees_to_check.push(pair.first);
        }
      }
    }

    return reachable_trees;
  }

  /**
   * Push an interface Curve into the group only when that curve's points changed.
   * Do not push on file load or on unrelated interface edits: both used to overwrite
   * ramp/curve graphs that had already been edited on the sockets.
   * Color ramps notify from their own RNA updates and must not be copied here.
   */
  void sync_edited_interface_curves(bNodeTree &ntree)
  {
    if (bmain_ == nullptr || ntree.tree_interface.runtime == nullptr) {
      return;
    }
    ntree.tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      if (item.item_type != NodeTreeInterfaceItemType::Socket) {
        return true;
      }
      ntree.tree_interface.runtime->sync_curve_socket_if_edited(
          *bmain_, ntree, reinterpret_cast<bNodeTreeInterfaceSocket &>(item));
      return true;
    });
  }

  TreeUpdateResult update_tree(bNodeTree &ntree)
  {
    PRF_scope_with_name("NodeTreeMainUpdater::update_tree", ProfileCategory::Core);
    TreeUpdateResult result;

    ntree.runtime->link_errors.clear();
    ntree.runtime->invalid_zone_output_node_ids.clear();
    ntree.runtime->shader_node_errors.clear();

    const bool viewer_only = (ntree.type == NTREE_GEOMETRY) &&
                             geometry_nodes_output_cache_only_viewer_seeds(ntree);

    if (ntree.runtime->changed_flag & NTREE_CHANGED_ANY) {
      /* Viewer activate uses ANY but is not an interface / Group Output change.
       * Snapshot viewer_only before individual-node updates add extra dirty seeds. */
      if (!viewer_only) {
        result.interface_changed = true;
        result.output_changed = true;
      }
    }

    if (this->update_panel_toggle_names(ntree)) {
      result.interface_changed = true;
    }

    this->update_socket_link_and_use(ntree);
    this->update_individual_nodes(ntree);
    /* After sockets exist. Skips curves that were not edited, including the first
     * update after file load (interface_changed_ starts out true). */
    this->sync_edited_interface_curves(ntree);
    this->update_internal_links(ntree);
    this->update_generic_callback(ntree);
    this->make_node_previews_dirty(ntree);
    this->ensure_socket_values(ntree);

    this->propagate_runtime_flags(ntree);
    /* Image trees reuse compositor/geometry menu sockets (Blur Type, Glare, Filter, …). */
    if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_SHADER, NTREE_IMAGE, NTREE_TASK)) {
      if (this->propagate_enum_definitions(ntree)) {
        result.interface_changed = true;
      }
    }

    if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
      if (node_structure_type_inferencing::update_structure_type_interface(ntree)) {
        result.interface_changed = true;
      }
    }

    if (ntree.type == NTREE_GEOMETRY) {
      this->update_from_field_inference(ntree);
      if (node_tree_reference_lifetimes::analyse_reference_lifetimes(ntree)) {
        result.interface_changed = true;
      }
      if (gizmos::update_tree_gizmo_propagation(ntree)) {
        result.interface_changed = true;
      }
    }

    if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
      this->update_socket_shapes(ntree);
    }
    else if (ntree.type == NTREE_TASK) {
      this->update_task_socket_shapes(ntree);
    }

    if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
      this->update_eval_dependencies(ntree);
    }

    if (ntree.type == NTREE_GEOMETRY) {
      this->update_modal_events(ntree);
    }

    /* Link edits that leave every node reading from the same sockets (a reroute inserted on a
     * wire) are not a change of the output. */
    const bool unchanged_rewiring = (ntree.type == NTREE_GEOMETRY) &&
                                    geometry_nodes_output_cache_resolve_link_seeds(ntree);

    {
      const OutputChangeInfo change = this->check_if_output_changed(ntree, viewer_only);
      result.output_changed = change.group_output;
      result.viewer_eval = change.viewer && !change.group_output;
    }

    this->update_socket_link_and_use(ntree);
    this->update_link_validation(ntree);

    if (this->update_nested_node_refs(ntree)) {
      result.interface_changed = true;
    }

    if (ntree.type == NTREE_GEOMETRY) {
      this->update_simulation_input_serial(ntree);
    }

    if (ntree.type == NTREE_TEXTURE) {
      ntreeTexCheckCyclics(&ntree);
    }

    if (ntree.tree_interface.requires_dependent_tree_updates()) {
      result.interface_changed = true;
    }

    if (result.interface_changed) {
      if (ntree.type == NTREE_GEOMETRY) {
        ntree.runtime->geometry_nodes_srna_data = nodes::create_geometry_nodes_rna_for_modifier(
            ntree);
      }
      else if (ntree.type == NTREE_COMPOSIT) {
        ntree.runtime->compositor_nodes_srna_data =
            nodes::create_compositor_nodes_rna_for_strip_modifier(ntree);
        ntree.runtime->compositor_effect_nodes_srna_data =
            nodes::create_compositor_nodes_rna_for_effect(ntree);
        ntree.runtime->scene_compositor_effect_srna_data =
            nodes::create_scene_compositor_effect_inputs_srna(ntree);
      }
    }

    if (ntree.type == NTREE_GEOMETRY) {
      if (result.output_changed) {
        result.rebuild_lf_graph = true;
      }
      else if (result.viewer_eval || viewer_only) {
        /* Unused-branch wiring must not copy the entire lazy-function graph. Viewer-path
         * link changes still need a new graph; activating a Viewer does not. */
        const uint64_t flag = ntree.runtime->changed_flag;
        if (flag & (NTREE_CHANGED_LINK | NTREE_CHANGED_REMOVED_NODE |
                    NTREE_CHANGED_REMOVED_SOCKET))
        {
          result.rebuild_lf_graph = true;
        }
      }
      if (unchanged_rewiring) {
        /* Nothing is evaluated again, but the graph refers to the links and reroutes. */
        result.rebuild_lf_graph = true;
      }
      /* Consume node/tree change flags into persistent cache generations before they are reset. */
      geometry_nodes_output_cache_propagate(ntree);
    }

#ifndef NDEBUG
    /* Check the uniqueness of node identifiers. */
    Set<int32_t> node_identifiers;
    const Span<const bNode *> nodes = ntree.all_nodes();
    for (const int i : nodes.index_range()) {
      const bNode &node = *nodes[i];
      BLI_assert(node.identifier > 0);
      node_identifiers.add_new(node.identifier);
      BLI_assert(node.runtime->index_in_tree == i);
    }
#endif

    return result;
  }

  void update_socket_link_and_use(bNodeTree &tree)
  {
    tree.ensure_topology_cache();
    for (bNodeSocket *socket : tree.all_input_sockets()) {
      if (socket == nullptr || socket->runtime == nullptr) {
        continue;
      }
      if (socket->directly_linked_links().is_empty()) {
        socket->link = nullptr;
      }
      else {
        socket->link = socket->directly_linked_links()[0];
      }
    }

    this->update_socket_used_tags(tree);
  }

  void update_socket_used_tags(bNodeTree &tree)
  {
    tree.ensure_topology_cache();
    for (bNodeSocket *socket : tree.all_sockets()) {
      if (socket == nullptr || socket->runtime == nullptr) {
        continue;
      }
      const bool socket_is_linked = !socket->directly_linked_links().is_empty();
      SET_FLAG_FROM_TEST(socket->flag, socket_is_linked, SOCK_IS_LINKED);
    }
  }

  void update_individual_nodes(bNodeTree &ntree)
  {
    for (bNode *node : ntree.all_nodes()) {
      bke::node_declaration_ensure(ntree, *node);
      if (this->should_update_individual_node(ntree, *node)) {
        bke::bNodeType &ntype = *node->typeinfo;
        if (ntype.type_legacy == GEO_NODE_VIEWER) {
          this->remove_unused_geometry_nodes_viewer_sockets(ntree, *node);
        }
        if (ntype.type_legacy == SH_NODE_WRANGLE) {
          nodes::remove_unlinked_shader_wrangle_field_items(ntree, *node);
        }
        if (node->is_type("FunctionNodeFormatString"_ustr)) {
          const bNodeSocket *fmt_sock = node->inputs.first();
          const bool format_prop_edited = fmt_sock != nullptr && fmt_sock->runtime != nullptr &&
                                          (fmt_sock->runtime->changed_flag &
                                           NTREE_CHANGED_SOCKET_PROPERTY) != 0;
          nodes::sync_format_string_items_from_format_socket(ntree, *node, format_prop_edited);
        }
        if (ntype.declare) {
          /* Should have been created when the node was registered. */
          BLI_assert(ntype.static_declaration != nullptr);
          if (ntype.static_declaration->is_context_dependent) {
            nodes::update_node_declaration_and_sockets(ntree, *node, bmain_);
          }
        }
        else if (node->is_undefined()) {
          /* If a node has become undefined (it generally was unregistered from Python), it does
           * not have a declaration anymore. */
          delete node->runtime->declaration;
          node->runtime->declaration = nullptr;
          for (bNodeSocket &socket : node->inputs) {
            socket.runtime->declaration = nullptr;
          }
          for (bNodeSocket &socket : node->outputs) {
            socket.runtime->declaration = nullptr;
          }
        }
        if (ntype.updatefunc) {
          ntype.updatefunc(&ntree, node);
        }
      }
    }
  }

  bool should_update_individual_node(const bNodeTree &ntree, const bNode &node)
  {
    if (ntree.runtime->changed_flag & NTREE_CHANGED_ANY) {
      return true;
    }
    if (node.runtime->changed_flag & NTREE_CHANGED_NODE_PROPERTY) {
      return true;
    }
    /* Context-dependent declarations and node update callbacks may read boolean or menu socket
     * values to toggle socket availability (e.g. Delaunay Periodic, Lattice Deform, Compare,
     * Time Shift, Rasterize Setup). Editing a socket value only tags the socket, not the node,
     * so without this the sockets stay stale until something else rebuilds the node. */
    const bool may_depend_on_socket_value =
        node.typeinfo &&
        ((node.typeinfo->static_declaration &&
          node.typeinfo->static_declaration->is_context_dependent) ||
         node.typeinfo->updatefunc != nullptr);
    if (may_depend_on_socket_value) {
      for (const bNodeSocket &socket : node.inputs) {
        if (ELEM(socket.type, SOCK_BOOLEAN, SOCK_MENU) && socket.runtime &&
            (socket.runtime->changed_flag & NTREE_CHANGED_SOCKET_PROPERTY))
        {
          return true;
        }
      }
    }
    /* Curve / Color Ramp nodes keep the edited value on the input. Point drags tag that socket,
     * not the node. The update copies it to the output and may raise the curve subtype. */
    if (node.is_type("FunctionNodeInputCurve"_ustr) ||
        node.is_type("FunctionNodeInputColorRamp"_ustr))
    {
      const eNodeSocketDatatype data_type = node.is_type("FunctionNodeInputCurve"_ustr) ?
                                                SOCK_CURVE :
                                                SOCK_COLOR_RAMP;
      for (const bNodeSocket &socket : node.inputs) {
        if (socket.type == data_type && socket.runtime &&
            (socket.runtime->changed_flag & NTREE_CHANGED_SOCKET_PROPERTY))
        {
          return true;
        }
      }
    }
    if (node.is_type("FunctionNodeFormatString"_ustr)) {
      if (const bNodeSocket *fmt_sock = node.inputs.first()) {
        if (fmt_sock->type == SOCK_STRING && fmt_sock->runtime &&
            (fmt_sock->runtime->changed_flag & NTREE_CHANGED_SOCKET_PROPERTY))
        {
          return true;
        }
      }
    }
    if (ntree.runtime->changed_flag & NTREE_CHANGED_LINK) {
      /* Currently we have no way to tell if a node needs to be updated when a link changed. */
      return true;
    }
    if (ntree.tree_interface.requires_dependent_tree_updates()) {
      if (node.is_group_input() || node.is_group_output()) {
        return true;
      }
      /* Menu Switch Output List shape depends on interface Menu multi-selection.
       * Without re-declare, multi data can be correct while Output stays Dynamic (circle). */
      if (node.is_type("GeometryNodeMenuSwitch"_ustr)) {
        return true;
      }
    }
    /* Check paired simulation zone nodes. */
    if (all_zone_input_node_types().contains(node.type_legacy)) {
      const bNodeZoneType *zone_type = zone_type_by_node_type(node.type_legacy);
      if (zone_type) {
        if (const bNode *output_node = zone_type->get_corresponding_output(ntree, node)) {
          if (output_node && output_node->runtime &&
              (output_node->runtime->changed_flag & NTREE_CHANGED_NODE_PROPERTY))
          {
            return true;
          }
        }
      }
    }
    return false;
  }

  void remove_unused_geometry_nodes_viewer_sockets(bNodeTree &ntree, bNode &viewer_node)
  {
    ntree.ensure_topology_cache();
    Vector<int> item_indices_to_remove;
    auto &storage = *static_cast<NodeGeometryViewer *>(viewer_node.storage);
    for (const int i : IndexRange(storage.items_num)) {
      const NodeGeometryViewerItem &item = storage.items[i];
      if (!(item.flag & NODE_GEO_VIEWER_ITEM_FLAG_AUTO_REMOVE)) {
        continue;
      }
      const std::string identifier_str = GeoViewerItemsAccessor::socket_identifier_for_item(item);
      const bNodeSocket *socket = viewer_node.input_by_identifier(UString(identifier_str));
      if (!socket) {
        continue;
      }
      if (!socket->is_directly_linked()) {
        item_indices_to_remove.append(i);
      }
    }
    std::reverse(item_indices_to_remove.begin(), item_indices_to_remove.end());
    for (const int i : item_indices_to_remove) {
      dna::array::remove_index(&storage.items,
                               &storage.items_num,
                               &storage.active_index,
                               i,
                               GeoViewerItemsAccessor::destruct_item);
    }
  }

  void update_internal_links(bNodeTree &ntree)
  {
    bke::node_tree_runtime::AllowUsingOutdatedInfo allow_outdated_info{ntree};
    ntree.ensure_topology_cache();
    for (bNode *node : ntree.all_nodes()) {
      if (!this->should_update_individual_node(ntree, *node)) {
        continue;
      }
      /* Find all expected internal links. */
      Vector<bNodeInternalLink> expected_internal_links;
      for (const bNodeSocket *output_socket : node->output_sockets()) {
        if (!output_socket->is_available()) {
          continue;
        }
        if (output_socket->runtime->declaration &&
            output_socket->runtime->declaration->no_mute_links)
        {
          continue;
        }
        const bNodeSocket *input_socket = this->find_internally_linked_input(ntree, output_socket);
        if (input_socket == nullptr) {
          continue;
        }

        expected_internal_links.append(bNodeInternalLink{
            const_cast<bNodeSocket *>(input_socket), const_cast<bNodeSocket *>(output_socket)});
      }

      /* Rebuilt internal links if they have changed. */
      if (node->runtime->internal_links.size() != expected_internal_links.size()) {
        this->update_internal_links_in_node(ntree, *node, expected_internal_links);
        continue;
      }

      const bool all_expected_internal_links_exist = std::all_of(
          node->runtime->internal_links.begin(),
          node->runtime->internal_links.end(),
          [&](const bNodeInternalLink &link) {
            return expected_internal_links.as_span().contains(link);
          });

      if (all_expected_internal_links_exist) {
        continue;
      }

      this->update_internal_links_in_node(ntree, *node, expected_internal_links);
    }
  }

  const bNodeSocket *find_internally_linked_input(const bNodeTree &ntree,
                                                  const bNodeSocket *output_socket)
  {
    if (output_socket == nullptr || output_socket->runtime == nullptr ||
        output_socket->runtime->owner_node == nullptr)
    {
      return nullptr;
    }
    const bNode &node = output_socket->owner_node();
    if (node.typeinfo && node.typeinfo->internally_linked_input) {
      return node.typeinfo->internally_linked_input(ntree, node, *output_socket);
    }
    if (node.typeinfo == nullptr) {
      return nullptr;
    }

    const bNodeSocket *selected_socket = nullptr;
    int selected_priority = -1;
    bool selected_is_linked = false;
    for (const bNodeSocket *input_socket : node.input_sockets()) {
      if (!input_socket->is_available()) {
        continue;
      }
      if (input_socket->runtime->declaration && input_socket->runtime->declaration->no_mute_links)
      {
        continue;
      }
      const int priority = get_internal_link_type_priority(input_socket->typeinfo,
                                                           output_socket->typeinfo);
      if (priority < 0) {
        continue;
      }
      const bool is_linked = input_socket->is_directly_linked();
      const bool is_preferred = priority > selected_priority || (is_linked && !selected_is_linked);
      if (!is_preferred) {
        continue;
      }
      selected_socket = input_socket;
      selected_priority = priority;
      selected_is_linked = is_linked;
    }
    return selected_socket;
  }

  void update_internal_links_in_node(bNodeTree &ntree,
                                     bNode &node,
                                     Span<bNodeInternalLink> internal_links)
  {
    node.runtime->internal_links.clear();
    node.runtime->internal_links.extend(internal_links);
    BKE_ntree_update_tag_node_internal_link(&ntree, &node);
  }

  void update_generic_callback(bNodeTree &ntree)
  {
    if (ntree.typeinfo->update == nullptr) {
      return;
    }
    ntree.typeinfo->update(&ntree);
  }

  void ensure_socket_values(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();
    for (bNodeSocket *socket : ntree.all_sockets()) {
      if (socket->type == SOCK_CLOSURE) {
        this->ensure_closure_socket_value(*socket->default_value_typed<bNodeSocketValueClosure>());
      }
    }
    ntree.tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      if (item.item_type != NodeTreeInterfaceItemType::Socket) {
        return true;
      }
      auto &socket_item = reinterpret_cast<bNodeTreeInterfaceSocket &>(item);
      if (socket_item.socket_type == StringRef("NodeSocketClosure")) {
        this->ensure_closure_socket_value(
            *static_cast<bNodeSocketValueClosure *>(socket_item.socket_data));
      }
      return true;
    });
  }

  void ensure_closure_socket_value(bNodeSocketValueClosure &socket_data)
  {
    switch (ClosureSocketValueType(socket_data.type)) {
      case ClosureSocketValueType::None: {
        break;
      }
      case ClosureSocketValueType::FloatCurve:
      case ClosureSocketValueType::VectorCurves:
      case ClosureSocketValueType::RGBCurves: {
        if (!socket_data.curve_mapping) {
          socket_data.curve_mapping = BKE_curvemapping_add(4, 0.0f, 0.0f, 1.0f, 1.0f);
        }
        break;
      }
      case ClosureSocketValueType::ColorRamp: {
        if (!socket_data.color_ramp) {
          socket_data.color_ramp = BKE_colorband_add(true);
        }
        break;
      }
    }
  }

  void make_node_previews_dirty(bNodeTree &ntree)
  {
    Set<const bNodeTree *> visited;
    this->make_node_previews_dirty(ntree, visited);
  }

  void make_node_previews_dirty(bNodeTree &ntree, Set<const bNodeTree *> &visited)
  {
    /* A geometry group may contain itself. Walking that edge again overflows the stack. */
    if (!visited.add(&ntree)) {
      return;
    }
    ntree.runtime->previews_refresh_state++;
    for (bNode *node : ntree.all_nodes()) {
      if (!node->is_group()) {
        continue;
      }
      if (bNodeTree *nested_tree = reinterpret_cast<bNodeTree *>(node->id)) {
        this->make_node_previews_dirty(*nested_tree, visited);
      }
    }
  }

  void propagate_runtime_flags(const bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();

    ntree.runtime->runtime_flag = 0;

    for (const bNode *group_node : ntree.group_nodes()) {
      const bNodeTree *group = reinterpret_cast<bNodeTree *>(group_node->id);
      if (group != nullptr) {
        ntree.runtime->runtime_flag |= group->runtime->runtime_flag;
      }
    }

    if (ntree.type == NTREE_SHADER) {
      /* Check if the tree itself has an animated image. */
      for (const UString idname : {"ShaderNodeTexImage"_ustr, "ShaderNodeTexEnvironment"_ustr}) {
        for (const bNode *node : ntree.nodes_by_type(idname)) {
          Image *image = reinterpret_cast<Image *>(node->id);
          if (!image) {
            if (const bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, "Image"_ustr)) {
              if (const auto *val = sock->default_value_typed<bNodeSocketValueImage>()) {
                image = val->value;
              }
            }
          }
          if (image != nullptr && BKE_image_is_animated(image)) {
            ntree.runtime->runtime_flag |= NTREE_RUNTIME_FLAG_HAS_IMAGE_ANIMATION;
            break;
          }
        }
      }
      /* Check if the tree has a material output. */
      for (const UString idname : {"ShaderNodeOutputMaterial"_ustr,
                                   "ShaderNodeOutputLight"_ustr,
                                   "ShaderNodeOutputWorld"_ustr,
                                   "ShaderNodeOutputAOV"_ustr})
      {
        const Span<const bNode *> nodes = ntree.nodes_by_type(idname);
        if (!nodes.is_empty()) {
          ntree.runtime->runtime_flag |= NTREE_RUNTIME_FLAG_HAS_MATERIAL_OUTPUT;
          break;
        }
      }
    }
    if (ntree.type == NTREE_GEOMETRY) {
      /* Check if there is a simulation zone. */
      if (!ntree.nodes_by_type("GeometryNodeSimulationOutput"_ustr).is_empty()) {
        ntree.runtime->runtime_flag |= NTREE_RUNTIME_FLAG_HAS_SIMULATION_ZONE;
      }
    }
  }

  void update_from_field_inference(bNodeTree &ntree)
  {
    /* Automatically tag a bake item as attribute when the input is a field. The flag should not be
     * removed automatically even when the field input is disconnected because the baked data may
     * still contain attribute data instead of a single value. */
    for (bNode *node : ntree.nodes_by_type("GeometryNodeBake"_ustr)) {
      NodeGeometryBake &storage = *static_cast<NodeGeometryBake *>(node->storage);
      for (const int i : IndexRange(storage.items_num)) {
        const bNodeSocket &socket = node->input_socket(i);
        NodeGeometryBakeItem &item = storage.items[i];
        if (socket.may_be_field()) {
          item.flag |= GEO_NODE_BAKE_ITEM_IS_ATTRIBUTE;
        }
      }
    }
  }

  static eNodeSocketDisplayShape get_socket_shape(const bNodeSocket &socket,
                                                  const bool use_inferred_structure_type = false)
  {
    /* Multi-input sockets (Join Geometry, Point Stamp, …) always use the slim vertical bar
     * (LINE), not a Dynamic circle which becomes a fat capsule when extruded by link count. */
    if (socket.is_multi_input()) {
      return SOCK_DISPLAY_SHAPE_LINE;
    }
    if (socket.runtime == nullptr) {
      return SOCK_DISPLAY_SHAPE_CIRCLE;
    }
    const SocketDeclaration *decl = socket.runtime->declaration;
    if (!decl) {
      return SOCK_DISPLAY_SHAPE_CIRCLE;
    }
    /* Guard against empty/corrupt identifiers from old node trees during startup load. */
    if (!decl->identifier.is_empty() && decl->identifier == "__extend__") {
      return SOCK_DISPLAY_SHAPE_CIRCLE;
    }
    const StructureType display_structure_type = use_inferred_structure_type ?
                                                     socket.runtime->inferred_structure_type :
                                                     decl->structure_type;
    switch (display_structure_type) {
      case StructureType::Single:
        return SOCK_DISPLAY_SHAPE_LINE;
      case StructureType::Dynamic:
        return SOCK_DISPLAY_SHAPE_CIRCLE;
      case StructureType::Field:
        return SOCK_DISPLAY_SHAPE_DIAMOND;
      case StructureType::Grid:
        return SOCK_DISPLAY_SHAPE_VOLUME_GRID;
      case StructureType::List:
        return SOCK_DISPLAY_SHAPE_LIST;
    }
    BLI_assert_unreachable();
    return SOCK_DISPLAY_SHAPE_CIRCLE;
  }

  void update_socket_shapes(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();
    for (bNode *node : ntree.all_nodes()) {
      if (node->is_undefined()) {
        continue;
      }
      const bke::bNodeZoneType *closure_zone_type = bke::zone_type_by_node_type(
          NODE_CLOSURE_OUTPUT);
      switch (node->type_legacy) {
        case NODE_REROUTE: {
          node->input_socket(0).display_shape = SOCK_DISPLAY_SHAPE_CIRCLE;
          node->output_socket(0).display_shape = SOCK_DISPLAY_SHAPE_CIRCLE;
          break;
        }
        case NODE_GROUP_OUTPUT:
        case NODE_GROUP_INPUT: {
          for (bNodeSocket *socket : node->input_sockets()) {
            socket->display_shape = get_socket_shape(*socket, true);
          }
          for (bNodeSocket *socket : node->output_sockets()) {
            socket->display_shape = get_socket_shape(*socket, true);
          }
          break;
        }
        case NODE_COMBINE_BUNDLE: {
          const auto &storage = *static_cast<const NodeCombineBundle *>(node->storage);
          for (const int i : IndexRange(storage.items_num)) {
            const NodeCombineBundleItem &item = storage.items[i];
            bNodeSocket &socket = node->input_socket(i);
            socket.display_shape = get_socket_shape(
                socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          bNodeSocket &socket = *node->output_by_identifier("Bundle"_ustr);
          socket.display_shape = get_socket_shape(socket);
          break;
        }
        case NODE_SEPARATE_BUNDLE: {
          const auto &storage = *static_cast<const NodeSeparateBundle *>(node->storage);
          bNodeSocket &socket = *node->input_by_identifier("Bundle"_ustr);
          socket.display_shape = get_socket_shape(socket);
          for (const int i : IndexRange(storage.items_num)) {
            const NodeSeparateBundleItem &item = storage.items[i];
            bNodeSocket &socket = node->output_socket(i);
            socket.display_shape = get_socket_shape(
                socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          break;
        }
        case NODE_CLOSURE_INPUT: {
          if (closure_zone_type == nullptr) {
            break;
          }
          if (const bNode *closure_output_node = closure_zone_type->get_corresponding_output(
                  ntree, *node))
          {
            if (closure_output_node->storage == nullptr) {
              break;
            }
            const auto &storage = *static_cast<const NodeClosureOutput *>(
                closure_output_node->storage);
            for (const int i : IndexRange(storage.input_items.items_num)) {
              const NodeClosureInputItem &item = storage.input_items.items[i];
              bNodeSocket &socket = node->output_socket(i);
              socket.display_shape = get_socket_shape(
                  socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
            }
          }
          break;
        }
        case NODE_CLOSURE_OUTPUT: {
          const auto &storage = *static_cast<const NodeClosureOutput *>(node->storage);
          for (const int i : IndexRange(storage.output_items.items_num)) {
            const NodeClosureOutputItem &item = storage.output_items.items[i];
            bNodeSocket &socket = node->input_socket(i);
            socket.display_shape = get_socket_shape(
                socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          bNodeSocket &socket = *node->output_by_identifier("Closure"_ustr);
          socket.display_shape = get_socket_shape(socket);
          break;
        }
        case NODE_EVALUATE_CLOSURE: {
          const auto &storage = *static_cast<const NodeEvaluateClosure *>(node->storage);
          bNodeSocket &socket = *node->input_by_identifier("Closure"_ustr);
          socket.display_shape = get_socket_shape(socket);
          for (const int i : IndexRange(storage.input_items.items_num)) {
            const NodeEvaluateClosureInputItem &item = storage.input_items.items[i];
            bNodeSocket &socket = node->input_socket(i + 1);
            socket.display_shape = get_socket_shape(
                socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          for (const int i : IndexRange(storage.output_items.items_num)) {
            const NodeEvaluateClosureOutputItem &item = storage.output_items.items[i];
            bNodeSocket &socket = node->output_socket(i);
            socket.display_shape = get_socket_shape(
                socket, item.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          break;
        }
        default: {
          /* For other nodes we just use the static structure types defined in the declaration. */
          for (bNodeSocket *socket : node->input_sockets()) {
            socket->display_shape = get_socket_shape(*socket);
          }
          for (bNodeSocket *socket : node->output_sockets()) {
            socket->display_shape = get_socket_shape(*socket);
          }

          if (node->is_type("NodeGetBundleItem"_ustr)) {
            bNodeSocket &socket = *node->output_by_identifier("Item"_ustr);
            const auto &storage = *static_cast<const NodeGetBundleItem *>(node->storage);
            socket.display_shape = get_socket_shape(
                socket, storage.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          else if (node->is_type("NodeStoreBundleItem"_ustr)) {
            bNodeSocket &socket = *node->input_by_identifier("Item"_ustr);
            const auto &storage = *static_cast<const NodeStoreBundleItem *>(node->storage);
            socket.display_shape = get_socket_shape(
                socket, storage.structure_type == NodeSocketInterfaceStructureType::Auto);
          }
          break;
        }
      }
    }
  }

  void update_task_socket_shapes(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();
    for (bNode *node : ntree.all_nodes()) {
      if (node->is_undefined()) {
        continue;
      }
      auto set_shape = [](bNodeSocket *socket) {
        if (STREQ(socket->idname, "NodeSocketTaskExec")) {
          socket->display_shape = SOCK_DISPLAY_SHAPE_DIAMOND;
        }
        else if (socket->runtime && socket->runtime->declaration &&
                 socket->runtime->declaration->structure_type == StructureType::List)
        {
          socket->display_shape = SOCK_DISPLAY_SHAPE_LIST;
        }
        else {
          socket->display_shape = SOCK_DISPLAY_SHAPE_CIRCLE;
        }
      };
      for (bNodeSocket *socket : node->input_sockets()) {
        set_shape(socket);
      }
      for (bNodeSocket *socket : node->output_sockets()) {
        set_shape(socket);
      }
    }
  }

  void update_eval_dependencies(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();
    nodes::EvalDependencies new_deps = nodes::gather_eval_dependencies_with_cache(ntree);

    /* Check if the dependencies have changed. */
    if (!ntree.runtime->eval_dependencies || new_deps != *ntree.runtime->eval_dependencies) {
      needs_relations_update_ = true;
      ntree.runtime->eval_dependencies = std::make_unique<nodes::EvalDependencies>(
          std::move(new_deps));
    }
  }

  void update_modal_events(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();
    nodes::ModalEventsInfo new_events = nodes::gather_modal_events_with_cache(ntree);

    /* Only replace the cache when the events actually changed. Node tool operator types include
     * the events in their hash, so they only register their modal keymap again in that case. */
    if (!ntree.runtime->modal_events || new_events != *ntree.runtime->modal_events) {
      ntree.runtime->modal_events = std::make_unique<nodes::ModalEventsInfo>(
          std::move(new_events));
    }
  }

  /* An exposed menu can gain its items after the interface is created. Keep existing valid
   * selections and resolve missing single-selection defaults once the definition is known. */
  static bool resolve_menu_default(bNodeSocketValueMenu &menu, const int preferred)
  {
    if ((menu.runtime_flag & NODE_MENU_MULTI_SELECTION) || !menu.enum_items ||
        menu.enum_items->items.is_empty())
    {
      return false;
    }
    const auto has_identifier = [&](const int value) {
      for (const RuntimeNodeEnumItem &item : menu.enum_items->items) {
        if (item.identifier == value) {
          return true;
        }
      }
      return false;
    };
    if (has_identifier(menu.value)) {
      return false;
    }
    menu.value = has_identifier(preferred) ? preferred : menu.enum_items->items.first().identifier;
    return true;
  }

  bool propagate_enum_definitions(bNodeTree &ntree)
  {
    ntree.ensure_interface_cache();

    /* Propagation from right to left to determine which enum
     * definition to use for menu sockets. */
    for (bNode *node : ntree.toposort_right_to_left()) {
      const bool node_updated = this->should_update_individual_node(ntree, *node);

      Vector<bNodeSocket *> locally_defined_enums;
      if (node->is_type("GeometryNodeMenuSwitch"_ustr)) {
        bNodeSocket &enum_input = node->input_socket(0);
        BLI_assert(enum_input.is_available() && enum_input.type == SOCK_MENU);
        /* Generate new enum items when the node has changed, otherwise keep existing items. */
        if (node_updated) {
          const NodeMenuSwitch &storage = *static_cast<NodeMenuSwitch *>(node->storage);
          const RuntimeNodeEnumItems *enum_items = this->create_runtime_enum_items(
              storage.enum_definition);

          this->set_enum_ptr(*enum_input.default_value_typed<bNodeSocketValueMenu>(), enum_items);
          /* Remove initial user. */
          enum_items->remove_user_and_delete_if_last();
        }
        locally_defined_enums.append(&enum_input);
      }
      else if (!node->is_group()) {
        /* Gather built-in menus defined by this node. */
        for (bNodeSocket *input_socket : node->input_sockets()) {
          if (!input_socket->is_available()) {
            continue;
          }
          if (input_socket->type != SOCK_MENU) {
            continue;
          }
          const auto *socket_decl = dynamic_cast<const nodes::decl::Menu *>(
              input_socket->runtime->declaration);
          if (!socket_decl) {
            continue;
          }
          this->set_enum_ptr(*input_socket->default_value_typed<bNodeSocketValueMenu>(),
                             socket_decl->items.get());
          locally_defined_enums.append(input_socket);
        }
      }

      /* Clear current enum references. */
      for (bNodeSocket *socket : node->input_sockets()) {
        if (socket->is_available() && socket->type == SOCK_MENU &&
            !locally_defined_enums.contains(socket))
        {
          clear_enum_reference(*socket);
        }
      }
      for (bNodeSocket *socket : node->output_sockets()) {
        if (socket->is_available() && socket->type == SOCK_MENU) {
          clear_enum_reference(*socket);
        }
      }

      /* Propagate enum references from output links. */
      for (bNodeSocket *output : node->output_sockets()) {
        if (!output->is_available() || output->type != SOCK_MENU) {
          continue;
        }
        for (const bNodeSocket *input : output->directly_linked_sockets()) {
          if (!input->is_available() || input->type != SOCK_MENU) {
            continue;
          }
          this->update_socket_enum_definition(*output->default_value_typed<bNodeSocketValueMenu>(),
                                              *input->default_value_typed<bNodeSocketValueMenu>());
        }
      }

      if (node->is_group()) {
        /* Node groups expose internal enum definitions. */
        if (node->id == nullptr) {
          continue;
        }
        const bNodeTree *group_tree = reinterpret_cast<bNodeTree *>(node->id);
        group_tree->ensure_interface_cache();

        for (const int socket_i : group_tree->interface_inputs().index_range()) {
          bNodeSocket &input = *node->input_sockets()[socket_i];
          const bNodeTreeInterfaceSocket &iosocket = *group_tree->interface_inputs()[socket_i];
          BLI_assert(STREQ(input.identifier, iosocket.identifier));
          if (input.is_available() && input.type == SOCK_MENU) {
            BLI_assert(STREQ(iosocket.socket_type, "NodeSocketMenu"));
            auto &input_menu = *input.default_value_typed<bNodeSocketValueMenu>();
            const auto &interface_menu = *static_cast<const bNodeSocketValueMenu *>(
                iosocket.socket_data);
            this->update_socket_enum_definition(input_menu, interface_menu);
            resolve_menu_default(input_menu, interface_menu.value);
          }
        }
      }
      else if (node->is_type("GeometryNodeMenuSwitch"_ustr)) {
        /* First input is always the node's own menu, propagate only to the enum case inputs. */
        const bNodeSocket *output = node->output_sockets().first();
        for (bNodeSocket *input : node->input_sockets().drop_front(1)) {
          if (input->is_available() && input->type == SOCK_MENU) {
            this->update_socket_enum_definition(
                *input->default_value_typed<bNodeSocketValueMenu>(),
                *output->default_value_typed<bNodeSocketValueMenu>());
          }
        }
      }
      else if (node->is_type("GeometryNodeForeachGeometryElementInput"_ustr)) {
        /* Propagate menu from element inputs to field inputs. */
        BLI_assert(node->input_sockets().size() == node->output_sockets().size());
        /* Inputs Geometry, Selection and outputs Index, Element are ignored. */
        const IndexRange sockets = node->input_sockets().index_range().drop_front(2);
        for (const int socket_i : sockets) {
          bNodeSocket *input = node->input_sockets()[socket_i];
          bNodeSocket *output = node->output_sockets()[socket_i];
          if (input->is_available() && input->type == SOCK_MENU && output->is_available() &&
              output->type == SOCK_MENU)
          {
            this->update_socket_enum_definition(
                *input->default_value_typed<bNodeSocketValueMenu>(),
                *output->default_value_typed<bNodeSocketValueMenu>());
          }
        }
      }
      else {
        /* Propagate over internal relations. */
        /* XXX Placeholder implementation just propagates all outputs
         * to all inputs for built-in nodes This could perhaps use
         * input/output relations to handle propagation generically? */
        for (bNodeSocket *input : node->input_sockets()) {
          if (input->is_available() && input->type == SOCK_MENU) {
            for (const bNodeSocket *output : node->output_sockets()) {
              if (output->is_available() && output->type == SOCK_MENU) {
                this->update_socket_enum_definition(
                    *input->default_value_typed<bNodeSocketValueMenu>(),
                    *output->default_value_typed<bNodeSocketValueMenu>());
              }
            }
          }
        }
      }
    }

    /* Find conflicts between on corresponding menu sockets on different group input nodes. */
    const Span<bNode *> group_input_nodes = ntree.group_input_nodes();
    for (const int interface_input_i : ntree.interface_inputs().index_range()) {
      const bNodeTreeInterfaceSocket &interface_socket =
          *ntree.interface_inputs()[interface_input_i];
      if (interface_socket.socket_type != StringRef("NodeSocketMenu")) {
        continue;
      }
      const RuntimeNodeEnumItems *found_enum_items = nullptr;
      bool found_conflict = false;
      for (bNode *input_node : group_input_nodes) {
        const bNodeSocket &socket = input_node->output_socket(interface_input_i);
        const auto &socket_value = *socket.default_value_typed<bNodeSocketValueMenu>();
        if (socket_value.has_conflict()) {
          found_conflict = true;
          break;
        }
        if (found_enum_items == nullptr) {
          found_enum_items = socket_value.enum_items;
        }
        else if (socket_value.enum_items != nullptr) {
          if (found_enum_items != socket_value.enum_items) {
            found_conflict = true;
            break;
          }
        }
      }
      if (found_conflict) {
        /* Make sure that all group input sockets know that there is a conflict. */
        for (bNode *input_node : group_input_nodes) {
          bNodeSocket &socket = input_node->output_socket(interface_input_i);
          auto &socket_value = *socket.default_value_typed<bNodeSocketValueMenu>();
          if (socket_value.enum_items) {
            socket_value.enum_items->remove_user_and_delete_if_last();
            socket_value.enum_items = nullptr;
          }
          socket_value.runtime_flag |= NodeSocketValueMenuRuntimeFlag::NODE_MENU_ITEMS_CONFLICT;
        }
      }
      else if (found_enum_items != nullptr) {
        /* Make sure all corresponding menu sockets have the same menu reference. */
        for (bNode *input_node : group_input_nodes) {
          bNodeSocket &socket = input_node->output_socket(interface_input_i);
          auto &socket_value = *socket.default_value_typed<bNodeSocketValueMenu>();
          if (socket_value.enum_items == nullptr) {
            found_enum_items->add_user();
            socket_value.enum_items = found_enum_items;
          }
        }
      }
    }

    /* Build list of new enum items for the node tree interface. */
    Vector<bNodeSocketValueMenu> interface_enum_items(ntree.interface_inputs().size(), {0});
    for (const bNode *group_input_node : ntree.group_input_nodes()) {
      for (const int socket_i : ntree.interface_inputs().index_range()) {
        const bNodeSocket &output = *group_input_node->output_sockets()[socket_i];

        if (output.is_available() && output.type == SOCK_MENU) {
          this->update_socket_enum_definition(interface_enum_items[socket_i],
                                              *output.default_value_typed<bNodeSocketValueMenu>());
        }
      }
    }

    /* Move enum items to the interface and detect if anything changed. */
    bool changed = false;
    for (const int socket_i : ntree.interface_inputs().index_range()) {
      bNodeTreeInterfaceSocket &iosocket = *ntree.interface_inputs()[socket_i];
      if (STREQ(iosocket.socket_type, "NodeSocketMenu")) {
        bNodeSocketValueMenu &dst = *static_cast<bNodeSocketValueMenu *>(iosocket.socket_data);
        const bNodeSocketValueMenu &src = interface_enum_items[socket_i];
        if (dst.enum_items != src.enum_items || dst.has_conflict() != src.has_conflict()) {
          changed = true;
          if (dst.enum_items) {
            dst.enum_items->remove_user_and_delete_if_last();
          }
          /* Items are moved, no need to change user count. */
          dst.enum_items = src.enum_items;
          SET_FLAG_FROM_TEST(dst.runtime_flag, src.has_conflict(), NODE_MENU_ITEMS_CONFLICT);
        }
        else {
          /* If the item isn't move make sure it gets released again. */
          if (src.enum_items) {
            src.enum_items->remove_user_and_delete_if_last();
          }
        }
        /* Keep multi-selection runtime flag in sync with the interface DNA flag (load + toggles). */
        const bool multi = (iosocket.flag & NODE_INTERFACE_SOCKET_MENU_MULTI_SELECTION) != 0;
        SET_FLAG_FROM_TEST(dst.runtime_flag, multi, NODE_MENU_MULTI_SELECTION);
        if (resolve_menu_default(dst, dst.value)) {
          changed = true;
        }
        for (bNode *input_node : group_input_nodes) {
          bNodeSocket &socket = input_node->output_socket(socket_i);
          if (socket.type == SOCK_MENU) {
            auto &socket_value = *socket.default_value_typed<bNodeSocketValueMenu>();
            SET_FLAG_FROM_TEST(socket_value.runtime_flag, multi, NODE_MENU_MULTI_SELECTION);
          }
        }
      }
    }

    return changed;
  }

  /**
   * Make a runtime copy of the DNA enum items.
   * The runtime items list is shared by sockets.
   */
  const RuntimeNodeEnumItems *create_runtime_enum_items(const NodeEnumDefinition &enum_def)
  {
    RuntimeNodeEnumItems *enum_items = new RuntimeNodeEnumItems();
    enum_items->items.reinitialize(enum_def.items_num);
    for (const int i : enum_def.items().index_range()) {
      const NodeEnumItem &src = enum_def.items()[i];
      RuntimeNodeEnumItem &dst = enum_items->items[i];

      dst.identifier = src.identifier;
      dst.name = src.name ? src.name : "";
      dst.description = src.description ? src.description : "";
    }
    return enum_items;
  }

  void clear_enum_reference(bNodeSocket &socket)
  {
    BLI_assert(socket.is_available() && socket.type == SOCK_MENU);
    bNodeSocketValueMenu &default_value = *socket.default_value_typed<bNodeSocketValueMenu>();
    this->reset_enum_ptr(default_value);
    default_value.runtime_flag &= ~NODE_MENU_ITEMS_CONFLICT;
  }

  void update_socket_enum_definition(bNodeSocketValueMenu &dst, const bNodeSocketValueMenu &src)
  {
    if (dst.has_conflict()) {
      /* Target enum already has a conflict. */
      BLI_assert(dst.enum_items == nullptr);
      return;
    }

    if (src.has_conflict()) {
      /* Target conflict if any source enum has a conflict. */
      this->reset_enum_ptr(dst);
      dst.runtime_flag |= NODE_MENU_ITEMS_CONFLICT;
    }
    else if (!dst.enum_items) {
      /* First connection, set the reference. */
      this->set_enum_ptr(dst, src.enum_items);
    }
    else if (src.enum_items && dst.enum_items != src.enum_items) {
      /* Error if enum ref does not match other connections. */
      this->reset_enum_ptr(dst);
      dst.runtime_flag |= NODE_MENU_ITEMS_CONFLICT;
    }
  }

  void reset_enum_ptr(bNodeSocketValueMenu &dst)
  {
    if (dst.enum_items) {
      dst.enum_items->remove_user_and_delete_if_last();
      dst.enum_items = nullptr;
    }
  }

  void set_enum_ptr(bNodeSocketValueMenu &dst, const RuntimeNodeEnumItems *enum_items)
  {
    if (dst.enum_items) {
      dst.enum_items->remove_user_and_delete_if_last();
      dst.enum_items = nullptr;
    }
    if (enum_items) {
      enum_items->add_user();
      dst.enum_items = enum_items;
    }
  }

  static Array<ShaderNodeAncestorFlags> shader_tree_tag_inputs_by_ancestor(bNodeTree &ntree)
  {
    Array<ShaderNodeAncestorFlags> input_ancestors(ntree.all_input_sockets().size(),
                                                   ShaderNodeAncestorFlags::None);

    for (const bNode *node : ntree.toposort_right_to_left()) {
      if (ELEM(node->type_legacy,
               SH_NODE_OUTPUT_MATERIAL,
               SH_NODE_OUTPUT_WORLD,
               SH_NODE_OUTPUT_LIGHT))
      {
        for (const bNodeSocket *socket : node->input_sockets()) {
          input_ancestors[socket->index_in_all_inputs()] =
              (node->type_legacy == SH_NODE_OUTPUT_MATERIAL &&
               socket->identifier_ustr() == "Surface"_ustr) ?
                  ShaderNodeAncestorFlags::ShaderMaterialOutput :
                  ShaderNodeAncestorFlags::OtherOutput;
        }
        continue;
      }
      if (node->type_legacy == SH_NODE_OUTPUT_AOV) {
        for (const bNodeSocket *socket : node->input_sockets()) {
          input_ancestors[socket->index_in_all_inputs()] = ShaderNodeAncestorFlags::AOVOutput;
        }
        continue;
      }

      ShaderNodeAncestorFlags node_flags = ShaderNodeAncestorFlags::None;
      for (const bNodeSocket *socket : node->output_sockets()) {
        for (const bNodeLink *link : socket->directly_linked_links()) {
          if (link->is_used()) {
            node_flags |= input_ancestors[link->tosock->index_in_all_inputs()];
          }
        }
      }

      if (node->type_legacy == SH_NODE_SHADERTORGB) {
        node_flags |= ShaderNodeAncestorFlags::ShaderToRGB;
      }
      else if (ELEM(node->type_legacy,
                    SH_NODE_LIGHT_ACCUMULATION,
                    SH_NODE_LIGHT_ITER_INTERNAL_OUTPUT))
      {
        /* Reset. We only care about what a lighting node reaches before passing through
         * LightAccumulation/LightIter. */
        node_flags = ShaderNodeAncestorFlags::None;
      }

      for (const bNodeSocket *socket : node->input_sockets()) {
        ShaderNodeAncestorFlags &socket_flags = input_ancestors[socket->index_in_all_inputs()];
        socket_flags = node_flags;
        if (node->type_legacy == SH_NODE_LIGHT_ACCUMULATION && ELEM(socket->identifier_ustr(),
                                                                    "Diffuse Color"_ustr,
                                                                    "Glossy Color"_ustr,
                                                                    "Transmission Color"_ustr))
        {
          socket_flags |= ShaderNodeAncestorFlags::LightAccumulationColor;
        }
      }
    }

    return input_ancestors;
  }

  static bool is_lighting_node(const bNode &node)
  {
    switch (node.type_legacy) {
      case SH_NODE_LIGHT_ACCUMULATION:
      case SH_NODE_LIGHT_INFO:
      case SH_NODE_LIGHT_EVALUATION:
      case SH_NODE_SHADOW_RAYCAST:
        return true;
      /* Attribute and Vector Transform nodes are only lighting nodes in light mode. */
      case SH_NODE_ATTRIBUTE:
        return static_cast<const NodeShaderAttribute *>(node.storage)->type == SHD_ATTRIBUTE_LIGHT;
      case SH_NODE_VECT_TRANSFORM: {
        const NodeShaderVectTransform *nodeprop = static_cast<const NodeShaderVectTransform *>(
            node.storage);
        return ELEM(SHD_VECT_TRANSFORM_SPACE_LIGHT, nodeprop->convert_from, nodeprop->convert_to);
      }
      default:
        return false;
    }
  }

  static const char *shader_tree_link_error(bNodeLink &link,
                                            const Span<ShaderNodeAncestorFlags> input_ancestors)
  {
    const bNode &from_node = *link.fromnode;
    if (!is_lighting_node(from_node)) {
      return nullptr;
    }
    const ShaderNodeAncestorFlags to_flags = input_ancestors[link.tosock->index_in_all_inputs()];
    if (bool(to_flags & ShaderNodeAncestorFlags::ShaderToRGB)) {
      return TIP_("Shader To RGB can't evaluate Lighting nodes");
    }
    if (from_node.type_legacy == SH_NODE_LIGHT_ACCUMULATION) {
      if (bool(to_flags & ShaderNodeAncestorFlags::OtherOutput)) {
        return TIP_("Light Accumulation can only be used for the Material Output Surface");
      }
    }
    else {
      if (bool(to_flags & (ShaderNodeAncestorFlags::ShaderMaterialOutput |
                           ShaderNodeAncestorFlags::OtherOutput)))
      {
        return TIP_(
            "Lighting nodes must be connected to the Light sockets of a Light Accumulation node "
            "before reaching an output");
      }
      if (bool(to_flags & ShaderNodeAncestorFlags::LightAccumulationColor)) {
        return TIP_(
            "Lighting nodes can't be connected to the Color sockets of a Light Accumulation node");
      }
    }
    return nullptr;
  }

  void update_link_validation(bNodeTree &ntree)
  {
    const bNodeTreeZones *fallback_zones = nullptr;
    if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_SHADER, NTREE_IMAGE, NTREE_COMPOSIT) &&
        !ntree.zones() && ntree.runtime->last_valid_zones)
    {
      fallback_zones = ntree.runtime->last_valid_zones.get();
    }

    /* Clear the validity from the previous update first. */
    for (bNodeLink &link : ntree.links) {
      link.flag |= NODE_LINK_VALID;
    }

    Array<ShaderNodeAncestorFlags> shader_input_ancestors;
    if (ntree.type == NTREE_SHADER) {
      shader_input_ancestors = shader_tree_tag_inputs_by_ancestor(ntree);
    }

    Set<StringRef> seen_task_group_input_exec;

    for (bNodeLink &link : ntree.links) {
      if (!link.fromsock->is_available() || !link.tosock->is_available()) {
        link.flag &= ~NODE_LINK_VALID;
        continue;
      }
      if (link.fromsock->type == SOCK_MENU && link.tosock->type == SOCK_MENU) {
        const bNodeSocketValueMenu *from_value =
            link.fromsock->default_value_typed<bNodeSocketValueMenu>();
        const bNodeSocketValueMenu *to_value =
            link.tosock->default_value_typed<bNodeSocketValueMenu>();
        if (from_value->has_conflict() || to_value->has_conflict()) {
          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(
              NodeLinkKey{link},
              NodeLinkError{TIP_("Use node groups to reuse the same menu multiple times")});
          continue;
        }
      }
      const bNode &from_node = *link.fromnode;
      const bNode &to_node = *link.tonode;
      const bool is_task_exec_link = (ntree.type == NTREE_TASK &&
                                      STREQ(link.fromsock->idname, "NodeSocketTaskExec") &&
                                      STREQ(link.tosock->idname, "NodeSocketTaskExec"));
      if (!is_task_exec_link &&
          from_node.runtime->toposort_left_to_right_index >
              to_node.runtime->toposort_left_to_right_index)
      {
        link.flag &= ~NODE_LINK_VALID;
        ntree.runtime->link_errors.add(
            NodeLinkKey{link},
            NodeLinkError{TIP_("The links form a cycle which is not supported")});
        continue;
      }
      if (is_task_exec_link && from_node.is_group_input() && !(link.flag & NODE_LINK_MUTED)) {
        if (!seen_task_group_input_exec.add(link.fromsock->identifier)) {
          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(
              NodeLinkKey{link},
              NodeLinkError{TIP_("Group Input Exec pin can only be used once")});
          continue;
        }
      }
      if (ntree.typeinfo->validate_link) {
        const eNodeSocketDatatype from_type = link.fromsock->type;
        const eNodeSocketDatatype to_type = link.tosock->type;
        if (!ntree.typeinfo->validate_link(from_type, to_type)) {
          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(
              NodeLinkKey{link},
              NodeLinkError{fmt::format("{}: {} " BLI_STR_UTF8_BLACK_RIGHT_POINTING_SMALL_TRIANGLE
                                        " {}",
                                        TIP_("Conversion is not supported"),
                                        TIP_(link.fromsock->typeinfo->label),
                                        TIP_(link.tosock->typeinfo->label))});
          continue;
        }
      }
      if (ntree.type == NTREE_TASK) {
        if (STREQ(link.tonode->idname, "TaskNodeSetObjectData") &&
            STREQ(link.tosock->identifier, "Geometry"))
        {
          auto object_kind = [](const Object *object) {
            if (!object) return 0;
            if (object->type == OB_MESH) return 1;
            if (ELEM(object->type, OB_CURVES_LEGACY, OB_CURVES, OB_SURF, OB_FONT)) return 2;
            if (object->type == OB_POINTCLOUD) return 3;
            return 4;
          };
          std::function<int(const bNode &, int)> target_kind;
          target_kind = [&](const bNode &node, int depth) -> int {
            if (depth > 16) return 0;
            if (STREQ(node.idname, "TaskNodeCreateObject") || STREQ(node.idname, "TaskNodeConvertObject")) {
              for (const bNodeSocket &socket : node.inputs) {
                if (STREQ(socket.identifier, "Type") && socket.default_value) {
                  const int value = socket.default_value_typed<bNodeSocketValueMenu>()->value;
                  if (STREQ(node.idname, "TaskNodeConvertObject")) return value + 1;
                  return value == 0 ? 1 : value == 1 ? 2 : value == 6 ? 3 : 4;
                }
              }
            }
            for (const bNodeSocket &socket : node.inputs) {
              if (socket.type == SOCK_OBJECT && socket.default_value) {
                if (const Object *object = socket.default_value_typed<bNodeSocketValueObject>()->value) return object_kind(object);
              }
            }
            for (const bNodeLink &candidate : ntree.links) {
              if (candidate.tonode == &node && candidate.fromsock->type == SOCK_OBJECT) {
                if (const int kind = target_kind(*candidate.fromnode, depth + 1)) return kind;
              }
            }
            return 0;
          };
          const bNode *source = link.fromnode;
          for (int depth = 0; source->is_reroute() && depth < 16; depth++) {
            const bNode *previous = source;
            for (const bNodeLink &candidate : ntree.links) {
              if (candidate.tonode == source) { source = candidate.fromnode; break; }
            }
            if (previous == source) break;
          }
          int from_kind = STREQ(source->idname, "TaskNodeCreatePrimitive") ? source->custom1 + 1 : 0;
          if (STREQ(source->idname, "TaskNodeGetObjectData")) {
            bool evaluated = false;
            for (const bNodeSocket &socket : source->inputs) {
              if (STREQ(socket.identifier, "Evaluated") && socket.default_value) {
                evaluated = socket.default_value_typed<bNodeSocketValueBoolean>()->value;
              }
            }
            if (!evaluated) from_kind = target_kind(*source, 0);
          }
          if (from_kind) {
            const int to_kind = target_kind(*link.tonode, 0);
            if (to_kind && to_kind != from_kind) {
              link.flag &= ~NODE_LINK_VALID;
              ntree.runtime->link_errors.add(NodeLinkKey{link}, NodeLinkError{TIP_("Geometry type mismatch; use Convert Object before Set Object Data")});
              continue;
            }
          }
        }
        const bool from_virtual = STREQ(link.fromsock->idname, "NodeSocketVirtual");
        const bool to_virtual = STREQ(link.tosock->idname, "NodeSocketVirtual");
        if (!from_virtual && !to_virtual) {
          const bool from_exec = STREQ(link.fromsock->idname, "NodeSocketTaskExec");
          const bool to_exec = STREQ(link.tosock->idname, "NodeSocketTaskExec");
          const bool from_settings = STREQ(link.fromsock->idname, "NodeSocketTaskSettings");
          const bool to_settings = STREQ(link.tosock->idname, "NodeSocketTaskSettings");
          if (from_settings != to_settings) {
            link.flag &= ~NODE_LINK_VALID;
            ntree.runtime->link_errors.add(NodeLinkKey{link},
                NodeLinkError{TIP_("Settings sockets can only connect to Settings sockets")});
            continue;
          }
          if (from_exec != to_exec) {
            link.flag &= ~NODE_LINK_VALID;
            ntree.runtime->link_errors.add(
                NodeLinkKey{link},
                NodeLinkError{TIP_("Exec sockets can only connect to Exec sockets")});
            continue;
          }
        }
      }
      if (fallback_zones) {
        if (!fallback_zones->link_between_sockets_is_allowed(*link.fromsock, *link.tosock)) {
          if (const bNodeTreeZone *from_zone = fallback_zones->get_zone_by_socket(*link.fromsock))
          {
            ntree.runtime->invalid_zone_output_node_ids.add(*from_zone->output_node_id);
          }

          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(
              NodeLinkKey{link}, NodeLinkError{TIP_("Links can only go into a zone but not out")});
          continue;
        }
      }
      if (ntree.type != NTREE_TASK) {
        if (const char *error = this->get_structure_type_link_error(link)) {
          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(NodeLinkKey{link}, NodeLinkError{error});
          continue;
        }
      }
      if (ntree.type == NTREE_SHADER) {
        if (const char *error = shader_tree_link_error(link, shader_input_ancestors)) {
          link.flag &= ~NODE_LINK_VALID;
          ntree.runtime->link_errors.add(NodeLinkKey{link}, NodeLinkError{error});
          continue;
        }
      }
    }

    if (ntree.has_available_link_cycle()) {
      for (const bNode *node : ntree.all_nodes()) {
        if (!node_is_store_named_portal(*node)) {
          continue;
        }
        const bNodeLink *link = node->input_socket(0).link;
        if (!link) {
          continue;
        }
        ntree.runtime->link_errors.add(
            NodeLinkKey{*link},
            NodeLinkError{TIP_("The hidden Store Named Portal dependency forms a cycle. Geometry "
                               "Nodes evaluation has been stopped")});
      }
    }
  }

  const char *get_structure_type_link_error(const bNodeLink &link)
  {
    const nodes::StructureType from_inferred_type =
        link.fromsock->runtime->inferred_structure_type;
    if (from_inferred_type == StructureType::Dynamic) {
      /* Showing errors in this case results in many false positives in cases where Blender is not
       * sure what the actual type is. */
      return nullptr;
    }
    const int from_shape = link.fromsock->display_shape;
    const int to_shape = link.tosock->display_shape;
    switch (to_shape) {
      case SOCK_DISPLAY_SHAPE_CIRCLE: {
        return nullptr;
      }
      case SOCK_DISPLAY_SHAPE_LINE: {
        if (from_shape == SOCK_DISPLAY_SHAPE_LINE) {
          return nullptr;
        }
        if (from_inferred_type == StructureType::Single) {
          return nullptr;
        }
        return TIP_("Input expects a single value");
      }
      case SOCK_DISPLAY_SHAPE_DIAMOND: {
        if (ELEM(from_shape, SOCK_DISPLAY_SHAPE_LINE, SOCK_DISPLAY_SHAPE_DIAMOND)) {
          return nullptr;
        }
        if (ELEM(from_inferred_type, StructureType::Single, StructureType::Field)) {
          return nullptr;
        }
        return TIP_("Input expects a field or single value");
      }
      case SOCK_DISPLAY_SHAPE_VOLUME_GRID: {
        if (from_shape == SOCK_DISPLAY_SHAPE_VOLUME_GRID) {
          return nullptr;
        }
        if (from_inferred_type == StructureType::Grid) {
          return nullptr;
        }
        return TIP_("Input expects a volume grid");
      }
      case SOCK_DISPLAY_SHAPE_LIST: {
        if (from_shape == SOCK_DISPLAY_SHAPE_LIST) {
          return nullptr;
        }
        if (from_inferred_type == StructureType::List) {
          return nullptr;
        }
        return TIP_("Input expects a list");
      }
    }
    return nullptr;
  }

  OutputChangeInfo compute_dirty_seed_reach(const bNodeTree &tree) const
  {
    OutputChangeInfo reach;
    if (tree.type != NTREE_GEOMETRY) {
      return reach;
    }
    Vector<int32_t> seed_ids;
    geometry_nodes_output_cache_copy_dirty_seeds(tree, seed_ids);
    tree.ensure_topology_cache();
    for (const bNode *node : tree.all_nodes()) {
      if (node->is_reroute()) {
        /* Reroutes are looked through, see #geometry_nodes_output_cache_resolve_link_seeds. */
        continue;
      }
      const uint64_t node_flag = node->runtime->changed_flag;
      if (node_flag & (NTREE_CHANGED_NODE_PROPERTY | NTREE_CHANGED_NODE_OUTPUT)) {
        seed_ids.append(node->identifier);
      }
    }
    Stack<const bNode *> stack;
    Set<const bNode *> visited;
    for (const int32_t id : seed_ids) {
      if (const bNode *node = tree.node_by_id(id)) {
        stack.push(node);
      }
    }
    while (!stack.is_empty()) {
      const bNode *node = stack.pop();
      if (!visited.add(node)) {
        continue;
      }
      if (node->type_legacy == GEO_NODE_VIEWER) {
        reach.viewer = true;
      }
      else if (this->is_output_node(*node)) {
        reach.group_output = true;
      }
      for (const bNodeSocket *output : node->output_sockets()) {
        if (!output->is_available()) {
          continue;
        }
        for (const bNodeLink *link : output->directly_linked_links()) {
          if (link->is_muted() || !link->is_available() || link->tonode == nullptr) {
            continue;
          }
          stack.push(link->tonode);
        }
      }
      if (reach.group_output && reach.viewer) {
        break;
      }
    }
    return reach;
  }

  OutputChangeInfo check_if_output_changed(const bNodeTree &tree, const bool viewer_only)
  {
    OutputChangeInfo info;
    tree.ensure_topology_cache();

    /* Compute a hash that represents the node topology connected to the output. This always has
     * to be updated even if it is not used to detect changes right now. Otherwise
     * #btree.runtime.output_topology_hash will go out of date. */
    const Vector<const bNodeSocket *> tree_output_sockets = this->find_output_sockets(tree);
    const uint32_t old_topology_hash = tree.runtime->output_topology_hash;
    const uint32_t new_topology_hash = this->get_combined_socket_topology_hash(
        tree, tree_output_sockets);
    tree.runtime->output_topology_hash = new_topology_hash;

    if (const AnimData *adt = BKE_animdata_from_id(&tree.id)) {
      /* Drivers may copy values in the node tree around arbitrarily and may cause the output to
       * change even if it wouldn't without drivers. Only some special drivers like `frame/5` can
       * be used without causing updates all the time currently. In the future we could try to
       * handle other drivers better as well.
       * Note that this optimization only works in practice when the depsgraph didn't also get a
       * copy-on-evaluation tag for the node tree (which happens when changing node properties). It
       * does work in a few situations like adding reroutes and duplicating nodes though. */
      for (const FCurve &fcurve : adt->drivers) {
        const ChannelDriver *driver = fcurve.driver;
        const StringRef expression = driver->expression;
        if (expression.startswith("frame")) {
          const StringRef remaining_expression = expression.drop_known_prefix("frame");
          if (remaining_expression.find_first_not_of(" */+-0123456789.") == StringRef::not_found) {
            continue;
          }
        }
        /* Unrecognized driver, assume that the output always changes. */
        info.group_output = true;
        return info;
      }
    }

    if (tree.type != NTREE_GEOMETRY) {
      if (tree.runtime->changed_flag & NTREE_CHANGED_ANY) {
        info.group_output = true;
        return info;
      }
      if (old_topology_hash != new_topology_hash) {
        info.group_output = true;
        return info;
      }
      if (tree.runtime->changed_flag ==
          (tree.runtime->changed_flag & (NTREE_CHANGED_LINK | NTREE_CHANGED_REMOVED_NODE)))
      {
        if (old_topology_hash == new_topology_hash) {
          return info;
        }
      }
      info.group_output = this->check_if_socket_outputs_changed_based_on_flags(
          tree, tree_output_sockets);
      return info;
    }

    /* Geometry: Viewer is excluded from the Group Output topology hash. Unused side-branches
     * (connected but not feeding Group Output or Viewer) must not recook. */
    if ((tree.runtime->changed_flag & NTREE_CHANGED_ANY) && !viewer_only) {
      info.group_output = true;
      return info;
    }
    if (old_topology_hash != new_topology_hash) {
      info.group_output = true;
      return info;
    }

    const OutputChangeInfo reach = this->compute_dirty_seed_reach(tree);
    if (reach.group_output) {
      info.group_output = true;
      return info;
    }
    if (reach.viewer || viewer_only) {
      info.viewer = true;
      return info;
    }
    return info;
  }

  Vector<const bNodeSocket *> find_output_sockets(const bNodeTree &tree)
  {
    Vector<const bNodeSocket *> sockets;
    for (const bNode *node : tree.all_nodes()) {
      if (!this->is_output_node(*node)) {
        continue;
      }
      for (const bNodeSocket *socket : node->input_sockets()) {
        if (!STREQ(socket->idname, "NodeSocketVirtual")) {
          sockets.append(socket);
        }
      }
    }
    return sockets;
  }

  bool is_output_node(const bNode &node) const
  {
    /* Viewer is NODE_CLASS_OUTPUT but preview rewires must not count as Group Output topology. */
    if (node.type_legacy == GEO_NODE_VIEWER) {
      return false;
    }
    if (node.typeinfo->nclass == NODE_CLASS_OUTPUT) {
      return true;
    }
    if (node.is_group_output()) {
      return true;
    }
    if (node.is_type("GeometryNodeWarning"_ustr)) {
      return true;
    }
    /* Set Group Input Default remaps every Group Input of that identifier. Connecting
     * Default must dirty the tree even when the node's own output is unused. */
    if (node.is_type("GeometryNodeSetGroupInputDefault"_ustr)) {
      return true;
    }
    if (nodes::gizmos::is_builtin_gizmo_node(node)) {
      return true;
    }
    /* Assume node groups without output sockets are outputs. */
    if (node.is_group()) {
      const bNodeTree *node_group = reinterpret_cast<const bNodeTree *>(node.id);
      if (node_group != nullptr &&
          node_group->runtime->runtime_flag & NTREE_RUNTIME_FLAG_HAS_MATERIAL_OUTPUT)
      {
        return true;
      }
    }
    return false;
  }

  /**
   * Computes a hash that changes when the node tree topology connected to an output node
   * changes. Adding reroutes does not have an effect on the hash.
   */
  uint32_t get_combined_socket_topology_hash(const bNodeTree &tree,
                                             Span<const bNodeSocket *> sockets)
  {
    if (tree.has_available_link_cycle()) {
      /* Return dummy value when the link has any cycles. The algorithm below could be improved
       * to handle cycles more gracefully. */
      return 0;
    }
    Array<uint32_t> hashes = this->get_socket_topology_hashes(tree, sockets);
    uint32_t combined_hash = 0;
    for (uint32_t hash : hashes) {
      combined_hash = noise::hash(combined_hash, hash);
    }
    return combined_hash;
  }

  Array<uint32_t> get_socket_topology_hashes(const bNodeTree &tree,
                                             const Span<const bNodeSocket *> sockets)
  {
    BLI_assert(!tree.has_available_link_cycle());
    Array<std::optional<uint32_t>> hash_by_socket_id(tree.all_sockets().size());
    Stack<const bNodeSocket *> sockets_to_check = sockets;

    auto get_socket_ptr_hash = [&](const bNodeSocket &socket) {
      const uint64_t socket_ptr = uintptr_t(&socket);
      return noise::hash(socket_ptr, socket_ptr >> 32);
    };
    const bNodeTreeZones *zones = tree.zones();

    while (!sockets_to_check.is_empty()) {
      const bNodeSocket &socket = *sockets_to_check.peek();
      const bNode &node = socket.owner_node();

      if (hash_by_socket_id[socket.index_in_tree()].has_value()) {
        sockets_to_check.pop();
        /* Socket is handled already. */
        continue;
      }

      uint32_t socket_hash = 0;
      if (socket.is_input()) {
        /* For input sockets, first compute the hashes of all linked sockets. */
        bool all_origins_computed = true;
        bool get_value_from_origin = false;
        Vector<const bNodeSocket *, 16> origin_sockets;
        for (const bNodeLink *link : socket.directly_linked_links()) {
          if (link->is_muted()) {
            continue;
          }
          if (!link->is_available()) {
            continue;
          }
          if (tree.type == NTREE_TASK &&
              (STREQ(link->fromsock->idname, "NodeSocketTaskExec") ||
               STREQ(link->tosock->idname, "NodeSocketTaskExec")))
          {
            continue;
          }
          origin_sockets.append(link->fromsock);
        }
        if (zones) {
          if (const bNodeTreeZone *zone = zones->get_zone_by_socket(socket)) {
            if (zone->output_node_id == node.identifier) {
              if (const bNode *input_node = zone->input_node()) {
                origin_sockets.extend(input_node->input_sockets());
              }
            }
          }
        }
        for (const bNodeSocket *origin_socket : origin_sockets) {
          const std::optional<uint32_t> origin_hash =
              hash_by_socket_id[origin_socket->index_in_tree()];
          if (origin_hash.has_value()) {
            if (get_value_from_origin || socket.type != origin_socket->type) {
              socket_hash = noise::hash(socket_hash, *origin_hash);
            }
            else {
              /* Copy the socket hash because the link did not change it. */
              socket_hash = *origin_hash;
            }
            get_value_from_origin = true;
          }
          else {
            sockets_to_check.push(origin_socket);
            all_origins_computed = false;
          }
        }
        if (!all_origins_computed) {
          continue;
        }

        if (!get_value_from_origin) {
          socket_hash = get_socket_ptr_hash(socket);
        }
      }
      else {
        bool all_available_inputs_computed = true;
        Vector<const bNodeSocket *, 16> input_sockets = node.input_sockets();
        if (node_is_named_portal(node) && node.storage) {
          const StringRef name = static_cast<const NodeGeometryPortal *>(node.storage)->name;
          if (const bNode *matching_store = find_store_named_portal(tree, name)) {
            input_sockets.append(&matching_store->input_socket(0));
          }
        }
        if (node.is_group_input()) {
          if (const bNode *set_default = find_set_group_input_default_for_identifier(
                  tree, socket.identifier))
          {
            /* Only Default: Value is this Group Input and would cycle the hash walk. */
            if (const bNodeSocket *default_in = set_default->input_by_identifier("Default"_ustr)) {
              input_sockets.append(default_in);
            }
          }
        }
        for (const bNodeSocket *input_socket : input_sockets) {
          if (input_socket->is_available()) {
            if (!hash_by_socket_id[input_socket->index_in_tree()].has_value()) {
              sockets_to_check.push(input_socket);
              all_available_inputs_computed = false;
            }
          }
        }
        if (!all_available_inputs_computed) {
          continue;
        }
        if (node.is_reroute()) {
          socket_hash = *hash_by_socket_id[node.input_socket(0).index_in_tree()];
        }
        else if (node.is_muted()) {
          const bNodeSocket *internal_input = socket.internal_link_input();
          if (internal_input == nullptr) {
            socket_hash = get_socket_ptr_hash(socket);
          }
          else {
            socket_hash = *hash_by_socket_id[internal_input->index_in_tree()];
          }
        }
        else {
          socket_hash = get_socket_ptr_hash(socket);
          for (const bNodeSocket *input_socket : input_sockets) {
            if (input_socket->is_available()) {
              const uint32_t input_socket_hash = *hash_by_socket_id[input_socket->index_in_tree()];
              socket_hash = noise::hash(socket_hash, input_socket_hash);
            }
          }

          /* The Image Texture node has a special case. The behavior of the color output changes
           * depending on whether the Alpha output is linked. */
          if (node.is_type("ShaderNodeTexImage"_ustr) && socket.index() == 0) {
            BLI_assert(STREQ(socket.name, "Color"));
            const bNodeSocket &alpha_socket = node.output_socket(1);
            BLI_assert(STREQ(alpha_socket.name, "Alpha"));
            if (alpha_socket.is_directly_linked()) {
              socket_hash = noise::hash(socket_hash);
            }
          }
        }
      }
      hash_by_socket_id[socket.index_in_tree()] = socket_hash;
      /* Check that nothing has been pushed in the meantime. */
      BLI_assert(sockets_to_check.peek() == &socket);
      sockets_to_check.pop();
    }

    /* Create output array. */
    Array<uint32_t> hashes(sockets.size());
    for (const int i : sockets.index_range()) {
      hashes[i] = *hash_by_socket_id[sockets[i]->index_in_tree()];
    }
    return hashes;
  }

  /**
   * Returns true when any of the provided sockets changed its values. A change is detected by
   * checking the #changed_flag on connected sockets and nodes.
   */
  bool check_if_socket_outputs_changed_based_on_flags(const bNodeTree &tree,
                                                      Span<const bNodeSocket *> sockets)
  {
    /* Avoid visiting the same socket twice when multiple links point to the same socket. */
    Array<bool> pushed_by_socket_id(tree.all_sockets().size(), false);
    Stack<const bNodeSocket *> sockets_to_check = sockets;

    for (const bNodeSocket *socket : sockets) {
      pushed_by_socket_id[socket->index_in_tree()] = true;
    }

    while (!sockets_to_check.is_empty()) {
      const bNodeSocket &socket = *sockets_to_check.pop();
      const bNode &node = socket.owner_node();
      if (socket.runtime->changed_flag != NTREE_CHANGED_NOTHING) {
        return true;
      }
      if (node.runtime->changed_flag != NTREE_CHANGED_NOTHING) {
        bool change_affects_output = true;
        if (!node.is_muted() && node.runtime->changed_flag == NTREE_CHANGED_INTERNAL_LINK) {
          change_affects_output = false;
        }
        if (node.runtime->changed_flag == NTREE_CHANGED_PARENT) {
          change_affects_output = false;
        }
        if (node.is_muted() && node.runtime->changed_flag == NTREE_CHANGED_NODE_PROPERTY) {
          change_affects_output = false;
        }
        if (change_affects_output) {
          return true;
        }
      }
      if (socket.is_input()) {
        for (const bNodeSocket *origin_socket : socket.directly_linked_sockets()) {
          bool &pushed = pushed_by_socket_id[origin_socket->index_in_tree()];
          if (!pushed) {
            sockets_to_check.push(origin_socket);
            pushed = true;
          }
        }
      }
      else {
        if (node_is_named_portal(node) && node.storage) {
          const StringRef name = static_cast<const NodeGeometryPortal *>(node.storage)->name;
          if (const bNode *matching_store = find_store_named_portal(tree, name)) {
            const bNodeSocket *store_input = &matching_store->input_socket(0);
            bool &pushed = pushed_by_socket_id[store_input->index_in_tree()];
            if (!pushed) {
              sockets_to_check.push(store_input);
              pushed = true;
            }
          }
        }
        if (node.is_group_input()) {
          if (const bNode *set_default = find_set_group_input_default_for_identifier(
                  tree, socket.identifier))
          {
            if (const bNodeSocket *default_in = set_default->input_by_identifier("Default"_ustr)) {
              bool &pushed = pushed_by_socket_id[default_in->index_in_tree()];
              if (!pushed) {
                sockets_to_check.push(default_in);
                pushed = true;
              }
            }
          }
        }
        for (const bNodeSocket *input_socket : node.input_sockets()) {
          if (input_socket->is_available()) {
            bool &pushed = pushed_by_socket_id[input_socket->index_in_tree()];
            if (!pushed) {
              sockets_to_check.push(input_socket);
              pushed = true;
            }
          }
        }
        /* Zones may propagate changes from the input node to the output node even though there is
         * no explicit link. */
        switch (node.type_legacy) {
          case GEO_NODE_REPEAT_OUTPUT:
          case GEO_NODE_SIMULATION_OUTPUT:
          case GEO_NODE_FOREACH_GEOMETRY_ELEMENT_OUTPUT: {
            const bNodeTreeZones *zones = tree.zones();
            if (!zones) {
              break;
            }
            const bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
            if (!zone || !zone->input_node()) {
              break;
            }
            for (const bNodeSocket *input_socket : zone->input_node()->input_sockets()) {
              if (input_socket->is_available()) {
                bool &pushed = pushed_by_socket_id[input_socket->index_in_tree()];
                if (!pushed) {
                  sockets_to_check.push(input_socket);
                  pushed = true;
                }
              }
            }
            break;
          }
        }
        /* The Normal node has a special case, because the value stored in the first output
         * socket is used as input in the node. */
        if ((node.is_type("ShaderNodeNormal"_ustr) || node.is_type("CompositorNodeNormal"_ustr)) &&
            socket.index() == 1)
        {
          BLI_assert(STREQ(socket.name, "Dot"));
          const bNodeSocket &normal_output = node.output_socket(0);
          BLI_assert(STREQ(normal_output.name, "Normal"));
          bool &pushed = pushed_by_socket_id[normal_output.index_in_tree()];
          if (!pushed) {
            sockets_to_check.push(&normal_output);
            pushed = true;
          }
        }
      }
    }
    return false;
  }

  static bool node_tree_contains_simulation(const bNodeTree &tree)
  {
    if (tree.id.tag & ID_TAG_MISSING) {
      return false;
    }
    for (const bNestedNodeRef &ref : tree.nested_node_refs_span()) {
      const bNode *node = tree.find_nested_node(ref.id);
      if (node && node->type_legacy == GEO_NODE_SIMULATION_OUTPUT) {
        return true;
      }
    }
    tree.ensure_topology_cache();
    return !tree.nodes_by_type("GeometryNodeSimulationOutput"_ustr).is_empty();
  }

  /**
   * Bump the per-tree simulation-input serial when the data-flow into any simulation zone
   * may have changed. Edits that only affect nodes downstream of Simulation Output (or
   * downstream of a group that contains a simulation) must not bump this, so the modifier can
   * keep its simulation cache.
   */
  void update_simulation_input_serial(bNodeTree &tree)
  {
    tree.ensure_topology_cache();
    std::lock_guard lock{simulation_input_serial_mutex()};
    SimulationInputSerialState &state = simulation_input_serial_state_for(tree);

    Vector<const bNodeSocket *> sim_io_sockets;
    Vector<const bNodeSocket *> nested_sim_group_inputs;

    for (const bNode *node : tree.nodes_by_type("GeometryNodeSimulationOutput"_ustr)) {
      for (const bNodeSocket *socket : node->input_sockets()) {
        if (socket->is_available()) {
          sim_io_sockets.append(socket);
        }
      }
    }
    for (const bNode *node : tree.nodes_by_type("GeometryNodeSimulationInput"_ustr)) {
      for (const bNodeSocket *socket : node->input_sockets()) {
        if (socket->is_available()) {
          sim_io_sockets.append(socket);
        }
      }
    }
    for (const bNode *node : tree.group_nodes()) {
      const bNodeTree *group = reinterpret_cast<const bNodeTree *>(node->id);
      if (group == nullptr || (group->id.tag & ID_TAG_MISSING)) {
        continue;
      }
      if (!node_tree_contains_simulation(*group)) {
        continue;
      }
      for (const bNodeSocket *socket : node->input_sockets()) {
        if (socket->is_available()) {
          nested_sim_group_inputs.append(socket);
        }
      }
    }

    Vector<const bNodeSocket *> all_dep_sockets = sim_io_sockets;
    all_dep_sockets.extend(nested_sim_group_inputs);

    if (all_dep_sockets.is_empty()) {
      state.topology_hash = 0;
      return;
    }

    const uint32_t old_hash = state.topology_hash;
    const uint32_t new_hash = tree.has_available_link_cycle() ?
                                  old_hash :
                                  this->get_combined_socket_topology_hash(tree, all_dep_sockets);
    state.topology_hash = new_hash;
    const bool topology_changed = (old_hash != new_hash);

    bool flags_changed = false;
    if (!sim_io_sockets.is_empty()) {
      flags_changed |= this->check_if_socket_outputs_changed_based_on_flags(tree, sim_io_sockets);
    }
    /* Group-node NODE_OUTPUT means the nested tree's output changed. That is handled by the
     * nested tree's own serial — do not treat it as a change to this group's *inputs*.
     * Mute / ID / property edits on the group node itself still invalidate. */
    for (const bNodeSocket *socket : nested_sim_group_inputs) {
      const bNode &group_node = socket->owner_node();
      const uint32_t node_flag = group_node.runtime->changed_flag;
      if (node_flag & ~(NTREE_CHANGED_NODE_OUTPUT | NTREE_CHANGED_PARENT |
                        NTREE_CHANGED_INTERNAL_LINK))
      {
        flags_changed = true;
        break;
      }
      if (socket->runtime->changed_flag != NTREE_CHANGED_NOTHING) {
        flags_changed = true;
        break;
      }
    }
    if (!flags_changed && !nested_sim_group_inputs.is_empty()) {
      Vector<const bNodeSocket *> origins;
      for (const bNodeSocket *socket : nested_sim_group_inputs) {
        for (const bNodeSocket *origin : socket->directly_linked_sockets()) {
          origins.append(origin);
        }
      }
      if (!origins.is_empty()) {
        flags_changed |= this->check_if_socket_outputs_changed_based_on_flags(tree, origins);
      }
    }

    /* Unknown-scope edits (undo repair, missing runtime, …) may not have per-socket flags.
     * Viewer-only ANY is excluded: Ctrl-Shift preview must not drop the simulation cache. */
    const bool unknown_scope = (tree.runtime->changed_flag & NTREE_CHANGED_ANY) &&
                               !geometry_nodes_output_cache_only_viewer_seeds(tree);

    if (topology_changed || flags_changed || unknown_scope) {
      state.serial++;
    }
  }

  /**
   * Make sure that the #bNodeTree::nested_node_refs is up to date. It's supposed to contain a
   * reference to all (nested) simulation zones.
   */
  bool update_nested_node_refs(bNodeTree &ntree)
  {
    ntree.ensure_topology_cache();

    /* Simplify lookup of old ids. */
    Map<bNestedNodePath, int32_t> old_id_by_path;
    Set<int32_t> old_ids;
    for (const bNestedNodeRef &ref : ntree.nested_node_refs_span()) {
      old_id_by_path.add(ref.path, ref.id);
      old_ids.add(ref.id);
    }

    Vector<bNestedNodePath> nested_node_paths;

    /* Don't forget nested node refs just because the linked file is not available right now. */
    for (const bNestedNodePath &path : old_id_by_path.keys()) {
      const bNode *node = ntree.node_by_id(path.node_id);
      if (node && node->is_group() && node->id) {
        if (node->id->tag & ID_TAG_MISSING) {
          nested_node_paths.append(path);
        }
      }
    }
    if (ntree.type == NTREE_GEOMETRY) {
      /* Create references for simulations and bake nodes in geometry nodes.
       * Those are the nodes that we want to store settings for at a higher level. */
      for (const UString idname : {"GeometryNodeSimulationOutput"_ustr,
                                   "GeometryNodeBake"_ustr,
                                   "GeometryNodeBoneDeform"_ustr,
                                   "GeometryNodeTimeShift"_ustr})
      {
        for (const bNode *node : ntree.nodes_by_type(idname)) {
          nested_node_paths.append({node->identifier, -1});
        }
      }
    }
    /* Propagate references to nested nodes in group nodes. */
    for (const bNode *node : ntree.group_nodes()) {
      const bNodeTree *group = reinterpret_cast<const bNodeTree *>(node->id);
      if (group == nullptr) {
        continue;
      }
      for (const int i : group->nested_node_refs_span().index_range()) {
        const bNestedNodeRef &child_ref = group->nested_node_refs[i];
        nested_node_paths.append({node->identifier, child_ref.id});
      }
    }

    /* Used to generate new unique IDs if necessary. */
    RandomNumberGenerator rng = RandomNumberGenerator::from_random_seed();

    Map<int32_t, bNestedNodePath> new_path_by_id;
    for (const bNestedNodePath &path : nested_node_paths) {
      const int32_t old_id = old_id_by_path.lookup_default(path, -1);
      if (old_id != -1) {
        /* The same path existed before, it should keep the same ID as before. */
        new_path_by_id.add(old_id, path);
        continue;
      }
      int32_t new_id;
      while (true) {
        new_id = rng.get_int32(INT32_MAX);
        if (!old_ids.contains(new_id) && !new_path_by_id.contains(new_id)) {
          break;
        }
      }
      /* The path is new, it should get a new ID that does not collide with any existing IDs. */
      new_path_by_id.add(new_id, path);
    }

    /* Check if the old and new references are identical. */
    if (!this->nested_node_refs_changed(ntree, new_path_by_id)) {
      return false;
    }

    MEM_SAFE_DELETE(ntree.nested_node_refs);
    if (new_path_by_id.is_empty()) {
      ntree.nested_node_refs_num = 0;
      return true;
    }

    /* Allocate new array for the nested node references contained in the node tree. */
    bNestedNodeRef *new_refs = MEM_new_array<bNestedNodeRef>(size_t(new_path_by_id.size()),
                                                             __func__);
    int index = 0;
    for (const auto item : new_path_by_id.items()) {
      bNestedNodeRef &ref = new_refs[index];
      ref.id = item.key;
      ref.path = item.value;
      index++;
    }

    ntree.nested_node_refs = new_refs;
    ntree.nested_node_refs_num = new_path_by_id.size();

    return true;
  }

  bool nested_node_refs_changed(const bNodeTree &ntree,
                                const Map<int32_t, bNestedNodePath> &new_path_by_id)
  {
    if (ntree.nested_node_refs_num != new_path_by_id.size()) {
      return true;
    }
    for (const bNestedNodeRef &ref : ntree.nested_node_refs_span()) {
      if (!new_path_by_id.contains(ref.id)) {
        return true;
      }
    }
    return false;
  }

  void reset_changed_flags(bNodeTree &ntree)
  {
    /* Image Process dirty ids are recorded at tag sites (#image_process_mark_node_dirty).
     * Do not re-scan flags here — declaration/interface updates during update_tree pollute
     * many sockets and would mark every branch dirty (re-running unrelated Repeat multipass). */

    ntree.runtime->changed_flag = NTREE_CHANGED_NOTHING;
    for (bNode *node : ntree.all_nodes()) {
      node->runtime->changed_flag = NTREE_CHANGED_NOTHING;
      node->runtime->update = 0;
      for (bNodeSocket &socket : node->inputs) {
        socket.runtime->changed_flag = NTREE_CHANGED_NOTHING;
      }
      for (bNodeSocket &socket : node->outputs) {
        socket.runtime->changed_flag = NTREE_CHANGED_NOTHING;
      }
    }

    ntree.tree_interface.reset_interface_changed();
  }

  /**
   * Update the panel toggle sockets to use the same name as the panel.
   */
  bool update_panel_toggle_names(bNodeTree &ntree)
  {
    bool changed = false;
    ntree.ensure_interface_cache();
    for (bNodeTreeInterfaceItem *item : ntree.interface_items()) {
      if (item->item_type != NodeTreeInterfaceItemType::Panel) {
        continue;
      }
      bNodeTreeInterfacePanel *panel = reinterpret_cast<bNodeTreeInterfacePanel *>(item);
      if (bNodeTreeInterfaceSocket *toggle_socket = panel->header_toggle_socket()) {
        if (!STREQ(panel->name_, toggle_socket->name_)) {
          MEM_SAFE_DELETE(toggle_socket->name_);
          toggle_socket->name_ = BLI_strdup_null(panel->name_);
          changed = true;
        }
      }
    }
    return changed;
  }
};

}  // namespace bke

void BKE_ntree_update_tag_all(bNodeTree *ntree)
{
  add_tree_tag(ntree, NTREE_CHANGED_ANY);
  /* Unknown scope of change — Image Process must full-cook (may touch any branch). */
  image_process_mark_topology_dirty(ntree);
  if (ntree && ntree->type == NTREE_IMAGE) {
    /* Drop any prior per-node ids so cook logic does not mis-partial this unknown edit. */
    image_process_tree_dirty_state(ntree->id.session_uid).dirty_node_ids.clear();
  }
}

void BKE_ntree_output_cache_discard_node(bNodeTree *ntree, const bNode *node)
{
  geometry_nodes_output_cache_discard_node(ntree, node);
}

int BKE_ntree_output_cache_debug_count(const bNodeTree *ntree, const bNode *node)
{
  return geometry_nodes_output_cache_debug_count(ntree, node);
}

void BKE_ntree_update_tag_node_property(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_NODE_PROPERTY);
}

void BKE_ntree_update_tag_node_new(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_NODE_PROPERTY);
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_node_type(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_NODE_PROPERTY);
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_socket_property(bNodeTree *ntree, bNodeSocket *socket)
{
  add_socket_tag(ntree, socket, NTREE_CHANGED_SOCKET_PROPERTY);
}

void BKE_ntree_update_tag_socket_new(bNodeTree *ntree, bNodeSocket *socket)
{
  /* Declaration refresh calls this for every socket, including reused ones. Do not cache-tag
   * the owner: that treated unused-branch wiring as if every context-dependent node recooked. */
  add_tree_tag(ntree, NTREE_CHANGED_SOCKET_PROPERTY);
  if (socket && socket->runtime) {
    socket->runtime->changed_flag |= NTREE_CHANGED_SOCKET_PROPERTY;
  }
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_socket_removed(bNodeTree *ntree)
{
  add_tree_tag(ntree, NTREE_CHANGED_REMOVED_SOCKET);
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_socket_type(bNodeTree *ntree, bNodeSocket *socket)
{
  add_socket_tag(ntree, socket, NTREE_CHANGED_SOCKET_PROPERTY);
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_socket_availability(bNodeTree *ntree, bNodeSocket *socket)
{
  add_socket_tag(ntree, socket, NTREE_CHANGED_SOCKET_PROPERTY);
}

void BKE_ntree_update_tag_node_removed(bNodeTree *ntree, const bNode *node)
{
  if (node) {
    image_process_mark_removed_node_neighbors(ntree, *node);
    if (ntree) {
      geometry_nodes_output_cache_discard_node(ntree, node);
      for (const bNodeLink &link : ntree->links) {
        if (link.fromnode == node && link.tonode && link.tonode != node) {
          geometry_nodes_output_cache_tag_node_links(ntree, link.tonode);
        }
      }
    }
  }
  add_tree_tag(ntree, NTREE_CHANGED_REMOVED_NODE);
  image_process_mark_topology_dirty(ntree);
}

void BKE_ntree_update_tag_node_mute(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_NODE_PROPERTY);
}

void BKE_ntree_update_tag_node_internal_link(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_INTERNAL_LINK);
}

void BKE_ntree_update_tag_link_changed(bNodeTree *ntree, const bNodeLink *link)
{
  add_tree_tag(ntree, NTREE_CHANGED_LINK);
  image_process_mark_topology_dirty(ntree);
  /* Only the destination node must recook (plus BFS downstream). The source keeps its cache. */
  if (link) {
    image_process_mark_link_endpoints(ntree, link);
    if (link->tonode) {
      geometry_nodes_output_cache_tag_node_links(ntree, link->tonode);
    }
  }
}

void BKE_ntree_update_tag_link_removed(bNodeTree *ntree, const bNodeLink *link)
{
  add_tree_tag(ntree, NTREE_CHANGED_LINK);
  image_process_mark_topology_dirty(ntree);
  /* Remaining endpoints still exist — partial cook must reach Image Output / Viewer. */
  image_process_mark_link_endpoints(ntree, link);
  if (link && link->tonode) {
    geometry_nodes_output_cache_tag_node_links(ntree, link->tonode);
  }
}

void BKE_ntree_update_tag_link_added(bNodeTree *ntree, bNodeLink *link)
{
  add_tree_tag(ntree, NTREE_CHANGED_LINK);
  image_process_mark_topology_dirty(ntree);
  /* Known endpoints → partial demand cook (avoids full multipass of every Image Output).
   * Does not clear viewer_preview_only so Ctrl-Shift preview can still skip Image Output. */
  image_process_mark_link_endpoints(ntree, link);
  if (link && link->tonode) {
    geometry_nodes_output_cache_tag_node_links(ntree, link->tonode);
  }
}

void BKE_ntree_update_tag_link_mute(bNodeTree *ntree, bNodeLink *link)
{
  add_tree_tag(ntree, NTREE_CHANGED_LINK);
  image_process_mark_topology_dirty(ntree);
  image_process_mark_link_endpoints(ntree, link);
  if (link && link->tonode) {
    geometry_nodes_output_cache_tag_node(ntree, link->tonode);
  }
}

void BKE_ntree_update_tag_active_output_changed(bNodeTree *ntree)
{
  add_tree_tag(ntree, NTREE_CHANGED_ANY);
}

void BKE_ntree_update_tag_modal_keymap(bNodeTree *ntree)
{
  add_tree_tag(ntree, NTREE_CHANGED_MODAL_KEYMAP);
}

void BKE_ntree_update_tag_missing_runtime_data(bNodeTree *ntree)
{
  add_tree_tag(ntree, NTREE_CHANGED_ALL);
}

void BKE_ntree_update_tag_parent_change(bNodeTree *ntree, bNode *node)
{
  add_node_tag(ntree, node, NTREE_CHANGED_PARENT);
}

void BKE_ntree_update_tag_id_changed(Main *bmain, ID *id)
{
  FOREACH_NODETREE_BEGIN (bmain, ntree, ntree_id) {
    for (bNode *node : ntree->all_nodes()) {
      if (node->id == id) {
        node->runtime->update |= NODE_UPDATE_ID;
        add_node_tag(ntree, node, NTREE_CHANGED_NODE_PROPERTY);
      }
    }
  }
  FOREACH_NODETREE_END;
}

void BKE_ntree_update_tag_image_user_changed(bNodeTree *ntree, ImageUser * /*iuser*/)
{
  /* Would have to search for the node that uses the image user for a more detailed tag. */
  add_tree_tag(ntree, NTREE_CHANGED_ANY);
}

uint64_t bNestedNodePath::hash() const
{
  return get_default_hash(this->node_id, this->id_in_node);
}

bool operator==(const bNestedNodePath &a, const bNestedNodePath &b)
{
  return a.node_id == b.node_id && a.id_in_node == b.id_in_node;
}

void BKE_ntree_update(Main &bmain,
                      const std::optional<Span<bNodeTree *>> modified_trees,
                      const NodeTreeUpdateExtraParams &params)
{
  /* Protect from recursive calls into the updating function. Some node update functions might
   * trigger this from Python or in other cases. */
  if (bmain.is_updating_node_trees) {
    return;
  }

  bmain.is_updating_node_trees = true;
  bke::NodeTreeMainUpdater updater{&bmain, params};
  if (modified_trees.has_value()) {
    updater.update_rooted(*modified_trees);
  }
  else {
    updater.update();
  }
  bmain.is_updating_node_trees = false;
}

void BKE_ntree_update_after_single_tree_change(Main &bmain,
                                               bNodeTree &modified_tree,
                                               const NodeTreeUpdateExtraParams &params)
{
  BKE_ntree_update(bmain, Span{&modified_tree}, params);
}

void BKE_ntree_update_without_main(bNodeTree &tree)
{
  BLI_assert(tree.id.tag & ID_TAG_NO_MAIN);

  /* Protect from recursive calls, see #BKE_ntree_update. */
  if (tree.runtime->is_updating) {
    return;
  }

  tree.runtime->is_updating = true;
  NodeTreeUpdateExtraParams params;
  bke::NodeTreeMainUpdater updater{nullptr, params};
  updater.update_rooted({&tree});
  tree.runtime->is_updating = false;
}

}  // namespace blender
