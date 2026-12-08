/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup ed_node
 *
 * Edit Armature node -> native Armature Edit Mode or Pose Mode on a temporary OB_ARMATURE object.
 * Esc/Enter/Tab commits the edited/posed ArmatureGeometry back into node storage.
 */

#include "BKE_armature_geometry.hh"
#include "BKE_context.hh"
#include "BKE_geometry_set.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"

#include "BLI_vector_set.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_space_types.h"
#include "DNA_windowmanager_types.h"

#include "ED_geometry_edit.hh"
#include "ED_node.hh"

#include "NOD_geo_edit_armature.hh"

#include "RNA_access.hh"
#include "RNA_define.hh"

#include <climits>

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_intern.hh"

namespace blender::ed::space_node {

struct EditArmatureSessionBridge {
  bNodeTree *ntree = nullptr;
  int32_t node_identifier = 0;
  bool active = false;
};

static EditArmatureSessionBridge &armature_bridge()
{
  static EditArmatureSessionBridge b;
  return b;
}

static bNode *find_node_by_identifier(bNodeTree &ntree, const int32_t identifier)
{
  for (bNode *node : ntree.all_nodes()) {
    if (node->identifier == identifier) {
      return node;
    }
  }
  return nullptr;
}

static bNode *find_single_selected_edit_armature_node(bNodeTree &ntree)
{
  VectorSet<bNode *> selected = get_selected_nodes(ntree);
  if (selected.size() != 1) {
    return nullptr;
  }
  bNode *node = *selected.begin();
  if (!nodes::is_edit_armature_node(*node)) {
    return nullptr;
  }
  return node;
}

struct ArmatureSessionData {
  bke::ArmatureGeometry armature;
  std::optional<bke::GeometrySet> ref_geometry;
};

static bool resolve_armature_edit_params(bContext *C,
                                         SpaceNode &snode,
                                         bNode &node,
                                         ReportList *reports,
                                         geometry_edit::SessionParams &r_params,
                                         ArmatureSessionData &r_data)
{
  const NodeGeometryEditArmature &storage = *static_cast<const NodeGeometryEditArmature *>(
      node.storage);
  const bool is_pose = storage.edit_mode == GEO_NODE_EDIT_ARMATURE_MODE_POSE;

  Object *host_object = nullptr;
  r_data.ref_geometry = resolve_visual_geometry_for_armature_node(
      C, snode, node, reports, &host_object);
  if (host_object == nullptr) {
    if (const std::optional<ObjectAndModifier> om =
            find_object_and_nodes_modifier_for_geometry_edit(C, snode))
    {
      host_object = const_cast<Object *>(om->object);
    }
  }
  r_params.host_object = host_object;
  if (host_object) {
    r_params.object_to_world = host_object->object_to_world();
  }

  if (r_data.ref_geometry) {
    if (const Mesh *ref_mesh = r_data.ref_geometry->get_mesh()) {
      if (ref_mesh->verts_num > 0) {
        r_params.reference_mesh = ref_mesh;
      }
    }
  }

  /* Prefer stored edit result if present; otherwise seed from evaluated/cached input armature. */
  if (std::optional<bke::ArmatureGeometry> stored = nodes::edit_armature_copy_result(node)) {
    r_data.armature = std::move(*stored);
  }
  else if (r_data.ref_geometry && r_data.ref_geometry->has_armature()) {
    r_data.armature = *r_data.ref_geometry->get_armature();
  }
  else {
    snode.edittree->ensure_topology_cache();
    const bNodeSocket *arm_in = node.input_by_identifier("Armature"_ustr);
    if (arm_in && arm_in->is_logically_linked()) {
      BKE_report(reports,
                 RPT_ERROR,
                 "Could not evaluate input Armature geometry (ensure the modifier is enabled and "
                 "the connected node outputs an Armature)");
      return false;
    }
    if (is_pose) {
      BKE_report(reports, RPT_ERROR, "The Armature input has no bones to pose");
      return false;
    }
  }

  if (is_pose && r_data.armature.is_empty()) {
    BKE_report(reports, RPT_ERROR, "The Armature has no bones to pose");
    return false;
  }

  r_params.component_type = bke::GeometryComponent::Type::Armature;
  r_params.armature = &r_data.armature;
  r_params.kind = is_pose ? geometry_edit::SessionKind::ArmaturePose :
                            geometry_edit::SessionKind::ArmatureEdit;
  return true;
}

static bool commit_armature_from_bridge(bContext *C)
{
  EditArmatureSessionBridge b_copy = armature_bridge();
  armature_bridge() = {};

  if (!b_copy.ntree || b_copy.node_identifier == 0) {
    if (geometry_edit::session_is_active()) {
      geometry_edit::session_cancel(C);
    }
    return false;
  }

  bke::ArmatureGeometry committed;
  if (!geometry_edit::session_commit_armature(C, committed)) {
    return false;
  }

  Main *bmain = CTX_data_main(C);
  bNode *node = find_node_by_identifier(*b_copy.ntree, b_copy.node_identifier);
  if (!node || !nodes::is_edit_armature_node(*node) || !bmain) {
    return false;
  }

  nodes::edit_armature_set_result(*node, &committed);

  bNodeTree &tree = node->owner_tree();
  BKE_ntree_update_tag_node_property(&tree, node);
  BKE_main_ensure_invariants(*bmain, tree.id);
  DEG_id_tag_update(&tree.id, ID_RECALC_NTREE_OUTPUT);
  WM_main_add_notifier(NC_NODE | NA_EDITED, &tree);
  WM_main_add_notifier(NC_OBJECT | ND_MODIFIER, nullptr);
  return true;
}

static wmOperatorStatus edit_armature_edit_invoke(bContext *C,
                                                  wmOperator *op,
                                                  const wmEvent * /*event*/)
{
  if (geometry_edit::session_is_active() || armature_bridge().active) {
    BKE_report(op->reports, RPT_WARNING, "Already in a Geometry Edit session");
    return OPERATOR_CANCELLED;
  }

  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree || !ED_node_is_geometry(snode)) {
    return OPERATOR_CANCELLED;
  }

  bNodeTree &ntree = *snode->edittree;
  bNode *node = nullptr;
  const int node_id = RNA_int_get(op->ptr, "node_id");
  if (node_id != 0) {
    if (bNode *found = ntree.node_by_id(node_id)) {
      if (nodes::is_edit_armature_node(*found)) {
        node = found;
      }
    }
  }
  if (!node) {
    node = find_single_selected_edit_armature_node(ntree);
  }
  if (!node) {
    return OPERATOR_PASS_THROUGH | OPERATOR_CANCELLED;
  }

  geometry_edit::SessionParams params;
  ArmatureSessionData session_data;
  if (!resolve_armature_edit_params(C, *snode, *node, op->reports, params, session_data)) {
    return OPERATOR_CANCELLED;
  }
  params.ntree = &ntree;
  params.node_identifier = node->identifier;

  if (!geometry_edit::session_begin(C, params, op->reports)) {
    return OPERATOR_CANCELLED;
  }

  armature_bridge().active = true;
  armature_bridge().ntree = &ntree;
  armature_bridge().node_identifier = node->identifier;

  if (params.kind == geometry_edit::SessionKind::ArmaturePose) {
    WM_global_report(RPT_INFO,
                     "Edit Armature: Pose Mode — pose bones freely. "
                     "Esc / Enter / Tab commits the pose into the node");
  }
  else {
    WM_global_report(RPT_INFO,
                     "Edit Armature: Edit Mode — edit rest bones freely. "
                     "Esc / Enter / Tab commits the armature into the node");
  }

  WM_event_add_modal_handler(C, op);
  return OPERATOR_RUNNING_MODAL;
}

static wmOperatorStatus edit_armature_edit_modal(bContext *C,
                                                 wmOperator * /*op*/,
                                                 const wmEvent *event)
{
  if (!geometry_edit::session_is_active() ||
      !ELEM(geometry_edit::session_kind(),
            geometry_edit::SessionKind::ArmatureEdit,
            geometry_edit::SessionKind::ArmaturePose))
  {
    armature_bridge() = {};
    return OPERATOR_CANCELLED;
  }

  if (event->val == KM_PRESS &&
      ELEM(event->type, EVT_ESCKEY, EVT_RETKEY, EVT_PADENTER, EVT_TABKEY))
  {
    commit_armature_from_bridge(C);
    return OPERATOR_FINISHED;
  }

  return OPERATOR_PASS_THROUGH;
}

static void edit_armature_edit_cancel(bContext *C, wmOperator * /*op*/)
{
  if (geometry_edit::session_is_active()) {
    geometry_edit::session_cancel(C);
  }
  armature_bridge() = {};
}

static bool edit_armature_edit_poll(bContext *C)
{
  if (geometry_edit::session_is_active() || armature_bridge().active) {
    return false;
  }
  SpaceNode *snode = CTX_wm_space_node(C);
  return snode && snode->edittree && ED_node_is_geometry(snode);
}

void NODE_OT_edit_armature_edit(wmOperatorType *ot)
{
  ot->name = "Edit Armature";
  ot->idname = "NODE_OT_edit_armature_edit";
  ot->description =
      "Open a temporary Armature object in Edit Mode or Pose Mode to interactively edit or pose "
      "the Armature geometry. Esc / Enter / Tab commits the result back into the node";

  ot->invoke = edit_armature_edit_invoke;
  ot->modal = edit_armature_edit_modal;
  ot->cancel = edit_armature_edit_cancel;
  ot->poll = edit_armature_edit_poll;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  PropertyRNA *prop = RNA_def_int(ot->srna,
                                  "node_id",
                                  0,
                                  INT_MIN,
                                  INT_MAX,
                                  "Node Identifier",
                                  "Identifier of the Edit Armature node to edit",
                                  INT_MIN,
                                  INT_MAX);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);
}

static bNode *find_edit_armature_node_for_op(bNodeTree &ntree, const wmOperator *op)
{
  const int node_id = RNA_int_get(op->ptr, "node_id");
  if (node_id != 0) {
    if (bNode *node = ntree.node_by_id(node_id)) {
      if (nodes::is_edit_armature_node(*node)) {
        return node;
      }
    }
  }
  if (bNode *node = find_single_selected_edit_armature_node(ntree)) {
    return node;
  }
  if (bNode *active = bke::node_get_active(ntree)) {
    if (nodes::is_edit_armature_node(*active)) {
      return active;
    }
  }
  return nullptr;
}

static wmOperatorStatus edit_armature_reset_exec(bContext *C, wmOperator *op)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree) {
    return OPERATOR_CANCELLED;
  }
  bNode *node = find_edit_armature_node_for_op(*snode->edittree, op);
  if (!node) {
    BKE_report(op->reports, RPT_ERROR, "Select an Edit Armature node");
    return OPERATOR_CANCELLED;
  }

  nodes::edit_armature_set_result(*node, nullptr);
  nodes::edit_armature_clear_cache(*snode->edittree, *node);
  if (snode->edittree) {
    nodes::edit_armature_clear_cache(*DEG_get_original(snode->edittree), *node);
  }

  Main *bmain = CTX_data_main(C);
  BKE_ntree_update_tag_node_property(snode->edittree, node);
  BKE_main_ensure_invariants(*bmain, snode->edittree->id);
  DEG_id_tag_update(&snode->edittree->id, ID_RECALC_NTREE_OUTPUT);
  WM_event_add_notifier(C, NC_NODE | NA_EDITED, snode->edittree);
  WM_event_add_notifier(C, NC_OBJECT | ND_MODIFIER, nullptr);
  return OPERATOR_FINISHED;
}

void NODE_OT_edit_armature_reset(wmOperatorType *ot)
{
  ot->name = "Reset Edit Armature";
  ot->idname = "NODE_OT_edit_armature_reset";
  ot->description = "Clear stored armature edit/pose result and runtime geometry cache";

  ot->exec = edit_armature_reset_exec;
  ot->poll = nullptr;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  PropertyRNA *prop = RNA_def_int(ot->srna,
                                  "node_id",
                                  0,
                                  INT_MIN,
                                  INT_MAX,
                                  "Node",
                                  "Edit Armature node identifier (0 = use selection)",
                                  INT_MIN,
                                  INT_MAX);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);
}

}  // namespace blender::ed::space_node
