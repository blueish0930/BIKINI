/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup ed_node
 *
 * Shared Enter geometry resolve for Select Elements / Edit Elements.
 *
 * Primary path (Visual Geometry to Objects on an isolated modifier output):
 * 1. Wire this node's Geometry output to the Geometry Nodes modifier Group Output
 *    (and parent group outputs when the node sits in a nested group).
 * 2. Temporarily disable every modifier below that Geometry Nodes modifier,
 *    keeping modifiers above it.
 * 3. Evaluate, copy the object's visual geometry, then restore links + modifiers.
 * Fallback: node input cache, then original mesh datablock.
 *
 * The geometry is returned with all its components: mesh, curves, point cloud and instances.
 */

#include "BKE_context.hh"
#include "BKE_curves.h"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_geometry_set_instances.hh"
#include "BKE_instances.hh"
#include "BKE_main.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_pointcloud.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"

#include "BLI_listbase.hh"
#include "BLI_vector.hh"
#include "BLI_vector_set.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "DNA_curves_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_space_types.h"

#include "ED_geometry_edit.hh"
#include "ED_node.hh"

#include "GEO_realize_instances.hh"

#include "NOD_geo_edit_armature.hh"
#include "NOD_geo_edit_elements.hh"
#include "NOD_geo_elements_component.hh"
#include "NOD_geo_select_elements.hh"

#include "node_intern.hh"

namespace blender::ed::space_node {

static const bNodeSocket *find_geometry_input_socket(const bNode &node)
{
  for (const bNodeSocket *sock : node.input_sockets()) {
    if (sock->is_available() && sock->type == SOCK_GEOMETRY) {
      return sock;
    }
  }
  return nullptr;
}

/**
 * The geometry when it has anything that can be selected or edited. The data is owned by the
 * result, because the evaluated geometry it comes from does not outlive the next evaluation.
 */
static std::optional<bke::GeometrySet> editable_geometry(bke::GeometrySet geometry)
{
  if (!nodes::elements_component_pick(geometry, bke::GeometryComponent::Type::Mesh)) {
    return std::nullopt;
  }
  geometry.ensure_owns_direct_data();
  return geometry;
}

static std::optional<bke::GeometrySet> copy_node_input_cache(const bNodeTree &tree,
                                                              const bNode &node)
{
  if (nodes::is_select_elements_node(node)) {
    return nodes::select_elements_copy_cached_geometry(tree, node);
  }
  if (nodes::is_edit_elements_node(node)) {
    return nodes::edit_elements_copy_cached_geometry(tree, node);
  }
  return std::nullopt;
}

static bNodeSocket *find_first_geometry_socket(bNode &node, const eNodeSocketInOut in_out)
{
  ListBaseT<bNodeSocket> &sockets = (in_out == SOCK_OUT) ? node.outputs : node.inputs;
  for (bNodeSocket &socket : sockets) {
    if (socket.is_available() && socket.type == SOCK_GEOMETRY) {
      return &socket;
    }
  }
  return nullptr;
}

static bNode *find_active_group_output(bNodeTree &tree)
{
  bNode *fallback = nullptr;
  for (bNode &node : tree.nodes) {
    if (!node.is_group_output()) {
      continue;
    }
    if (node.flag & NODE_DO_OUTPUT) {
      return &node;
    }
    if (fallback == nullptr) {
      fallback = &node;
    }
  }
  return fallback;
}

/**
 * Temporarily isolate a node as the Geometry Nodes modifier output, then restore.
 *
 * - Rewire Geometry → Group Output along the editor tree path.
 * - Disable modifiers after the current Geometry Nodes modifier.
 */
struct IsolatedModifierOutput {
  struct SavedLink {
    bNodeTree *tree = nullptr;
    bNode *fromnode = nullptr;
    bNodeSocket *fromsock = nullptr;
    bNode *tonode = nullptr;
    bNodeSocket *tosock = nullptr;
    eNodeLink_Flag flag = {};
    int multi_input_sort_id = 0;
  };

  Main *bmain = nullptr;
  Object *object = nullptr;
  Vector<SavedLink> removed_links;
  Vector<SavedLink> added_links;
  Vector<ModifierData *> disabled_modifiers;
  VectorSet<bNodeTree *> modified_trees;
  bool restored = false;

  IsolatedModifierOutput(Main *bmain, Object *object) : bmain(bmain), object(object) {}

  ~IsolatedModifierOutput()
  {
    restore();
  }

  IsolatedModifierOutput(const IsolatedModifierOutput &) = delete;
  IsolatedModifierOutput &operator=(const IsolatedModifierOutput &) = delete;
  IsolatedModifierOutput(IsolatedModifierOutput &&) = delete;
  IsolatedModifierOutput &operator=(IsolatedModifierOutput &&) = delete;

  void restore()
  {
    if (restored) {
      return;
    }
    restored = true;

    for (const SavedLink &added : added_links) {
      if (added.tree == nullptr || added.fromsock == nullptr || added.tosock == nullptr) {
        continue;
      }
      Vector<bNodeLink *> matches;
      for (bNodeLink &link : added.tree->links) {
        if (link.fromsock == added.fromsock && link.tosock == added.tosock) {
          matches.append(&link);
        }
      }
      for (bNodeLink *link : matches) {
        bke::node_remove_link(added.tree, *link);
      }
      modified_trees.add(added.tree);
    }

    for (const SavedLink &saved : removed_links) {
      if (saved.tree == nullptr || saved.fromnode == nullptr || saved.fromsock == nullptr ||
          saved.tonode == nullptr || saved.tosock == nullptr)
      {
        continue;
      }
      saved.tree->ensure_topology_cache();
      bNodeLink &link = bke::node_add_link(
          *saved.tree, *saved.fromnode, *saved.fromsock, *saved.tonode, *saved.tosock);
      link.flag = saved.flag;
      link.multi_input_sort_id = saved.multi_input_sort_id;
      modified_trees.add(saved.tree);
    }

    for (ModifierData *md : disabled_modifiers) {
      md->mode &= ~eModifierMode_DisableTemporary;
    }

    tag_and_update_trees();
    if (object) {
      DEG_id_tag_update(&object->id, ID_RECALC_GEOMETRY);
    }
  }

  void tag_and_update_trees()
  {
    if (!bmain || modified_trees.is_empty()) {
      return;
    }
    Vector<bNodeTree *> trees;
    for (bNodeTree *tree : modified_trees) {
      trees.append(tree);
    }
    BKE_ntree_update(*bmain, trees.as_span());
    for (bNodeTree *tree : trees) {
      DEG_id_tag_update(&tree->id, ID_RECALC_NTREE_OUTPUT | ID_RECALC_SYNC_TO_EVAL);
    }
  }

  bool connect_geometry_to_group_output(bNodeTree &tree, bNode &from_node)
  {
    bNode *output = find_active_group_output(tree);
    if (output == nullptr) {
      return false;
    }
    bNodeSocket *from_sock = find_first_geometry_socket(from_node, SOCK_OUT);
    bNodeSocket *to_sock = find_first_geometry_socket(*output, SOCK_IN);
    if (from_sock == nullptr || to_sock == nullptr) {
      return false;
    }

    bool already_connected = false;
    Vector<bNodeLink *> to_remove;
    for (bNodeLink &link : tree.links) {
      if (link.tosock != to_sock) {
        continue;
      }
      if (link.fromsock == from_sock && link.fromnode == &from_node && !link.is_muted()) {
        already_connected = true;
        continue;
      }
      to_remove.append(&link);
    }

    for (bNodeLink *link : to_remove) {
      SavedLink saved;
      saved.tree = &tree;
      saved.fromnode = link->fromnode;
      saved.fromsock = link->fromsock;
      saved.tonode = link->tonode;
      saved.tosock = link->tosock;
      saved.flag = link->flag;
      saved.multi_input_sort_id = link->multi_input_sort_id;
      removed_links.append(saved);
      bke::node_remove_link(&tree, *link);
    }

    if (!already_connected) {
      tree.ensure_topology_cache();
      bke::node_add_link(tree, from_node, *from_sock, *output, *to_sock);
      SavedLink added;
      added.tree = &tree;
      added.fromnode = &from_node;
      added.fromsock = from_sock;
      added.tonode = output;
      added.tosock = to_sock;
      added_links.append(added);
    }

    modified_trees.add(&tree);
    return true;
  }

  bool isolate_node_as_modifier_output(SpaceNode &snode, bNode &node)
  {
    if (!connect_geometry_to_group_output(node.owner_tree(), node)) {
      return false;
    }

    Vector<bNodeTreePath *> path;
    for (bNodeTreePath &item : snode.treepath) {
      path.append(&item);
    }
    if (path.size() <= 1 || path.last()->nodetree != &node.owner_tree()) {
      return true;
    }

    for (int i = int(path.size()) - 1; i > 0; --i) {
      bNodeTree *parent_tree = path[i - 1]->nodetree;
      if (parent_tree == nullptr) {
        return false;
      }
      bNode *group_node = bke::node_find_node_by_name(*parent_tree, path[i]->node_name);
      if (group_node == nullptr) {
        return false;
      }
      if (!connect_geometry_to_group_output(*parent_tree, *group_node)) {
        return false;
      }
    }
    return true;
  }

  void disable_modifiers_after(const NodesModifierData &nmd)
  {
    if (object == nullptr) {
      return;
    }
    bool seen_nodes_modifier = false;
    for (ModifierData &md : object->modifiers) {
      if (&md == &nmd.modifier) {
        seen_nodes_modifier = true;
        continue;
      }
      if (!seen_nodes_modifier) {
        continue;
      }
      if (md.mode & eModifierMode_DisableTemporary) {
        continue;
      }
      md.mode |= eModifierMode_DisableTemporary;
      disabled_modifiers.append(&md);
    }
  }
};

std::optional<bke::GeometrySet> resolve_visual_geometry_for_elements_node(
    bContext *C, SpaceNode &snode, bNode &node, ReportList *reports, Object **r_transform_from)
{
  *r_transform_from = nullptr;

  const std::optional<ObjectAndModifier> object_and_modifier =
      find_object_and_nodes_modifier_for_geometry_edit(C, snode);
  if (!object_and_modifier) {
    BKE_report(reports,
               RPT_ERROR,
               "No object with a Geometry Nodes modifier using this tree "
               "(select the object / open the tree from the modifier)");
    return std::nullopt;
  }

  Object *object = const_cast<Object *>(object_and_modifier->object);
  const NodesModifierData *nmd = object_and_modifier->nmd;
  *r_transform_from = object;

  if (!nmd->node_group) {
    BKE_report(reports, RPT_ERROR, "No root node tree on modifier");
    return std::nullopt;
  }
  if (!(nmd->modifier.mode & eModifierMode_Realtime)) {
    BKE_report(reports, RPT_ERROR, "Enable Geometry Nodes modifier viewport visibility");
    return std::nullopt;
  }

  bNodeTree &edit_tree = *snode.edittree;
  edit_tree.ensure_topology_cache();

  const bNodeSocket *geometry_in = find_geometry_input_socket(node);
  if (!geometry_in) {
    BKE_report(reports, RPT_ERROR, "Node has no Geometry input");
    return std::nullopt;
  }
  if (!geometry_in->is_logically_linked()) {
    BKE_report(reports,
               RPT_ERROR,
               "Geometry input is not connected — connect the previous node's Geometry output");
    return std::nullopt;
  }

  Main *bmain = CTX_data_main(C);
  Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(C);

  std::optional<bke::GeometrySet> result;

  /* Isolate this node as the modifier output, drop later modifiers, then evaluate visual geo.
   * Copy the mesh before restoring so we don't keep pointers into evaluated data. */
  if (bmain && depsgraph) {
    IsolatedModifierOutput isolation(bmain, object);
    const bool wired = isolation.isolate_node_as_modifier_output(snode, node);
    isolation.disable_modifiers_after(*nmd);
    isolation.tag_and_update_trees();
    DEG_id_tag_update(&object->id, ID_RECALC_GEOMETRY);
    DEG_id_tag_update(&nmd->node_group->id, ID_RECALC_NTREE_OUTPUT);
    DEG_id_tag_update(&edit_tree.id, ID_RECALC_NTREE_OUTPUT);
    BKE_scene_graph_update_tagged(depsgraph, bmain);

    Object *object_eval = DEG_get_evaluated(depsgraph, object);
    if (object_eval) {
      bke::GeometrySet eval_geo = bke::object_get_evaluated_geometry_set(*object_eval);
      if (!eval_geo.is_empty()) {
        result = editable_geometry(std::move(eval_geo));
        if (result) {
          BKE_report(reports,
                     RPT_INFO,
                     wired ? "Using visual geometry at this node "
                             "(wired to modifier output, later modifiers disabled)" :
                             "Using visual geometry with later modifiers disabled");
        }
      }
    }
    /* Destructor restores original links and modifier flags. */
  }

  if (!result) {
    std::optional<bke::GeometrySet> raw = copy_node_input_cache(edit_tree, node);
    if (raw && !raw->is_empty()) {
      result = editable_geometry(std::move(*raw));
      if (result) {
        BKE_report(reports, RPT_INFO, "Using previous-node geometry (node input cache)");
      }
    }
  }

  if (!result && object->type == OB_MESH && object->data) {
    const Mesh *mesh_orig = reinterpret_cast<const Mesh *>(object->data);
    if (mesh_orig->verts_num > 0) {
      result = bke::GeometrySet::from_mesh(BKE_mesh_copy_for_eval(*mesh_orig));
      BKE_report(reports, RPT_INFO, "Using original object mesh (no evaluated geometry yet)");
    }
  }

  if (!result) {
    BKE_report(reports,
               RPT_ERROR,
               "Could not get visual geometry. Ensure the Geometry Nodes modifier is enabled, "
               "the previous node outputs a mesh, curves, a point cloud or instances, and the "
               "object is visible in the viewport");
    return std::nullopt;
  }

  return result;
}

std::optional<bke::GeometrySet> resolve_visual_geometry_for_armature_node(
    bContext *C, SpaceNode &snode, bNode &node, ReportList *reports, Object **r_transform_from)
{
  *r_transform_from = nullptr;

  const std::optional<ObjectAndModifier> object_and_modifier =
      find_object_and_nodes_modifier_for_geometry_edit(C, snode);
  if (object_and_modifier) {
    *r_transform_from = const_cast<Object *>(object_and_modifier->object);
  }

  bNodeTree &edit_tree = *snode.edittree;
  edit_tree.ensure_topology_cache();

  /* First check if the runtime cache already holds a valid Armature input. */
  if (std::optional<bke::GeometrySet> cached = nodes::edit_armature_copy_cached_geometry(
          edit_tree, node))
  {
    if (cached->has_armature()) {
      return cached;
    }
  }

  const bNodeSocket *geometry_in = find_geometry_input_socket(node);
  if (!geometry_in || !geometry_in->is_logically_linked()) {
    return std::nullopt;
  }

  if (!object_and_modifier) {
    BKE_report(reports,
               RPT_ERROR,
               "No object with a Geometry Nodes modifier using this tree "
               "(select the object / open the tree from the modifier)");
    return std::nullopt;
  }

  Object *object = const_cast<Object *>(object_and_modifier->object);
  const NodesModifierData *nmd = object_and_modifier->nmd;
  if (!nmd->node_group) {
    return std::nullopt;
  }

  Main *bmain = CTX_data_main(C);
  Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(C);
  std::optional<bke::GeometrySet> result;

  /* Isolate this node as the modifier output and evaluate so both the evaluated GeometrySet and
   * the Edit Armature input cache are populated even if the node is not wired to Group Output. */
  if (bmain && depsgraph) {
    IsolatedModifierOutput isolation(bmain, object);
    isolation.isolate_node_as_modifier_output(snode, node);
    isolation.disable_modifiers_after(*nmd);
    isolation.tag_and_update_trees();
    DEG_id_tag_update(&object->id, ID_RECALC_GEOMETRY);
    DEG_id_tag_update(&nmd->node_group->id, ID_RECALC_NTREE_OUTPUT);
    DEG_id_tag_update(&edit_tree.id, ID_RECALC_NTREE_OUTPUT);
    BKE_scene_graph_update_tagged(depsgraph, bmain);

    if (std::optional<bke::GeometrySet> cached = nodes::edit_armature_copy_cached_geometry(
            edit_tree, node))
    {
      if (cached->has_armature() || cached->has_mesh()) {
        cached->ensure_owns_direct_data();
        result = std::move(cached);
      }
    }
    if (!result) {
      Object *object_eval = DEG_get_evaluated(depsgraph, object);
      if (object_eval) {
        bke::GeometrySet eval_geo = bke::object_get_evaluated_geometry_set(*object_eval);
        if (eval_geo.has_armature() || eval_geo.has_mesh()) {
          eval_geo.ensure_owns_direct_data();
          result = std::move(eval_geo);
        }
      }
    }
  }

  return result;
}

bool elements_session_params_from_geometry(const bke::GeometrySet &geometry,
                                           const bke::GeometryComponent::Type component_type,
                                           const PointCloud *instance_points,
                                           const bool elements_as_objects,
                                           ed::geometry_edit::SessionParams &r_params,
                                           ElementsSessionData &r_data)
{
  using ComponentType = bke::GeometryComponent::Type;
  r_data.geometry = geometry;
  r_params.component_type = component_type;
  r_params.elements_as_objects = elements_as_objects;

  switch (component_type) {
    case ComponentType::Mesh:
      r_params.mesh = r_data.geometry.get_mesh();
      break;
    case ComponentType::Curve:
      r_params.curves = r_data.geometry.get_curves();
      break;
    case ComponentType::Armature:
      r_params.armature = r_data.geometry.get_armature();
      break;
    case ComponentType::PointCloud:
      r_params.pointcloud = r_data.geometry.get_pointcloud();
      break;
    case ComponentType::Instance: {
      if (elements_as_objects) {
        r_params.instances = r_data.geometry.get_instances();
        break;
      }
      /* Instances have no edit mode, a point at the origin of each one is edited instead. */
      if (instance_points) {
        r_data.instance_points = bke::GeometrySet::from_pointcloud(
            BKE_pointcloud_copy_for_eval(instance_points));
      }
      else if (const bke::Instances *instances = r_data.geometry.get_instances()) {
        r_data.instance_points = bke::GeometrySet::from_pointcloud(
            nodes::elements_instances_to_points(*instances));
      }
      r_params.pointcloud = r_data.instance_points.get_pointcloud();
      break;
    }
    default:
      return false;
  }
  if (!r_params.mesh && !r_params.curves && !r_params.armature && !r_params.pointcloud &&
      !r_params.instances)
  {
    return false;
  }

  /* Everything else is shown for context. The instances themselves too when only their origins
   * are edited. */
  bke::GeometrySet rest = r_data.geometry;
  if (component_type != ComponentType::Instance || elements_as_objects) {
    rest.remove(component_type);
  }
  if (rest.has_mesh() || rest.has_instances()) {
    geometry::RealizeInstancesOptions options;
    r_data.reference = geometry::realize_instances(std::move(rest), options).geometry;
    r_params.reference_mesh = r_data.reference.get_mesh();
  }
  return true;
}

}  // namespace blender::ed::space_node
