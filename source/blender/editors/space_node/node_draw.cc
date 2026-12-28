/* SPDX-FileCopyrightText: 2008 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 * \brief higher level node drawing for the node editor.
 */

#include <iomanip>

#include "BKE_idprop.hh"
#include "MEM_guardedalloc.h"

#include "DNA_image_types.h"
#include "DNA_light_types.h"
#include "DNA_linestyle_types.h"
#include "DNA_material_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_text_types.h"
#include "DNA_world_types.h"

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_convexhull_2d.hh"
#include "BLI_function_ref.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_color_c.hh"
#include "BLI_set.hh"
#include "BLI_span.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"
#include "BLI_time.hh"
#include "BLI_vector.hh"

#include "BLT_translation.hh"

#include "BKE_compute_context_cache.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_context.hh"
#include "BKE_curves.hh"
#include "BKE_global.hh"
#include "BKE_idtype.hh"
#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_node_tree_zones.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"
#include "BKE_scene_runtime.hh"
#include "BKE_screen.hh"

#include "IMB_imbuf.hh"

#include "DEG_depsgraph.hh"

#include "BLF_api.hh"

#include "BIF_glutil.hh"

#include "GPU_framebuffer.hh"
#include "GPU_immediate.hh"
#include "GPU_immediate_util.hh"
#include "GPU_matrix.hh"
#include "GPU_state.hh"
#include "GPU_viewport.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_gpencil_legacy.hh"
#include "ED_node.hh"
#include "ED_node_preview.hh"
#include "ED_screen.hh"
#include "ED_space_api.hh"
#include "ED_util.hh"
#include "ED_viewer_path.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"
#include "UI_view2d.hh"

#include "RNA_access.hh"
#include "RNA_path.hh"
#include "RNA_prototypes.hh"

#include "NOD_eval_log.hh"
#include "NOD_image_preview.hh"
#include "NOD_geo_edit_armature.hh"
#include "NOD_geo_edit_elements.hh"
#include "NOD_geo_select_elements.hh"
#include "NOD_image_paint.hh"
#include "NOD_geometry_nodes_gizmos.hh"
#include "NOD_node_declaration.hh"
#include "NOD_node_extra_info.hh"
#include "NOD_sync_sockets.hh"
#include "NOD_trace_values.hh"

#include "GEO_fillet_curves.hh"

#include "node_intern.hh" /* own include */

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <sstream>

namespace blender {

using bke::bNodeTreeZone;
using bke::bNodeTreeZones;
using ed::space_node::NestedTreePreviews;
using nodes::NodeExtraInfoRow;

namespace ed::space_node {

#define NODE_ZONE_PADDING UI_UNIT_X
#define ZONE_ZONE_PADDING 0.3f * UI_UNIT_X
#define EXTRA_INFO_ROW_HEIGHT (20.0f * UI_SCALE_FAC)

/**
 * This is passed to many functions which draw the node editor.
 */
struct TreeDrawContext {
  Main *bmain;
  wmWindow *window;
  Scene *scene;
  ARegion *region;
  Depsgraph *depsgraph;

  /**
   * Whether a viewer node is active in geometry nodes can not be determined by a flag on the node
   * alone. That's because if the node group with the viewer is used multiple times, it's only
   * active in one of these cases.
   * The active node is cached here to avoid doing the more expensive check for every viewer node
   * in the tree.
   */
  const bNode *active_geometry_nodes_viewer = nullptr;
  /**
   * Geometry nodes logs various data during execution. The logged data that corresponds to the
   * currently drawn node tree can be retrieved from the log below.
   */
  nodes::eval_log::ContextualNodeTreeLogs tree_logs;

  NestedTreePreviews *nested_group_infos = nullptr;

  /**
   * Label for reroute nodes that is derived from upstream reroute nodes.
   */
  Map<const bNode *, StringRef> reroute_auto_labels;

  /**
   * Index Switch nodes can draw labels retrieved from a connected menu switch node. The
   * corresponding node pairs are preprocessed to avoid the overhead of having to detect them while
   * drawing individual sockets.
   */
  Map<const bNode *, const bNode *> menu_switch_source_by_index_switch;

  /**
   * Precomputed extra info rows for each node. This avoids having to compute them multiple times
   * during drawing. The array is indexed by `bNode::index()`.
   */
  Array<Vector<NodeExtraInfoRow>> extra_info_rows_per_node;

  Map<int32_t, VectorSet<nodes::NodeWarning>> shader_node_errors;

  ~TreeDrawContext()
  {
    for (MutableSpan<NodeExtraInfoRow> rows : this->extra_info_rows_per_node) {
      for (NodeExtraInfoRow &row : rows) {
        if (row.tooltip_fn_free_arg) {
          BLI_assert(row.tooltip_fn_copy_arg);
          row.tooltip_fn_free_arg(row.tooltip_fn_arg);
        }
      }
    }
  }
};

float grid_size_get()
{
  return NODE_GRID_STEP_SIZE;
}

void tree_update(const bContext *C)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (snode) {
    snode_set_context(*C);

    if (snode->nodetree) {
      id_us_ensure_real(&snode->nodetree->id);
    }
  }
}

static void node_socket_add_tooltip_in_node_editor(const bNodeSocket &sock, ui::Layout &layout);

/** Return true when \a a should be behind \a b and false otherwise. */
static bool compare_node_depth(const bNode *a, const bNode *b)
{
  /* These tell if either the node or any of the parent nodes is selected.
   * A selected parent means an unselected node is also in foreground! */
  bool a_select = a->is_selected(), b_select = b->is_selected();
  bool a_active = (a->flag & NODE_ACTIVE) != 0, b_active = (b->flag & NODE_ACTIVE) != 0;

  /* If one is an ancestor of the other. */
  /* XXX there might be a better sorting algorithm for stable topological sort,
   * this is O(n^2) worst case. */
  for (bNode *parent = a->parent; parent; parent = parent->parent) {
    /* If B is an ancestor, it is always behind A. */
    if (parent == b) {
      return false;
    }
    /* Any selected ancestor moves the node forward. */
    if (parent->flag & NODE_ACTIVE) {
      a_active = true;
    }
    if (parent->is_selected()) {
      a_select = true;
    }
  }
  for (bNode *parent = b->parent; parent; parent = parent->parent) {
    /* If A is an ancestor, it is always behind B. */
    if (parent == a) {
      return true;
    }
    /* Any selected ancestor moves the node forward. */
    if (parent->flag & NODE_ACTIVE) {
      b_active = true;
    }
    if (parent->is_selected()) {
      b_select = true;
    }
  }

  if (a->is_frame() && !b->is_frame()) {
    return true;
  }
  if (b->is_frame() && !a->is_frame()) {
    return false;
  }

  /* One has a higher selection state (active > selected > nothing). */
  if (a_active && !b_active) {
    return false;
  }
  if (b_active && !a_active) {
    return true;
  }
  if (!b_select && (a_active || a_select)) {
    return false;
  }
  if (!a_select && (b_active || b_select)) {
    return true;
  }

  return false;
}

void tree_draw_order_update(bNodeTree &ntree)
{
  Array<bNode *> sort_nodes = ntree.all_nodes();
  std::ranges::sort(sort_nodes, [](bNode *a, bNode *b) { return a->ui_order < b->ui_order; });
  std::stable_sort(sort_nodes.begin(), sort_nodes.end(), compare_node_depth);
  for (const int i : sort_nodes.index_range()) {
    sort_nodes[i]->ui_order = i;
  }
}

Array<bNode *> tree_draw_order_calc_nodes(bNodeTree &ntree)
{
  Array<bNode *> nodes = ntree.all_nodes();
  if (nodes.is_empty()) {
    return {};
  }
  std::ranges::sort(nodes,
                    [](const bNode *a, const bNode *b) { return a->ui_order < b->ui_order; });
  return nodes;
}

Array<bNode *> tree_draw_order_calc_nodes_reversed(bNodeTree &ntree)
{
  Array<bNode *> nodes = ntree.all_nodes();
  if (nodes.is_empty()) {
    return {};
  }
  std::ranges::sort(nodes,
                    [](const bNode *a, const bNode *b) { return a->ui_order > b->ui_order; });
  return nodes;
}

static Array<ui::Block *> node_uiblocks_init(const bContext &C, const Span<bNode *> nodes)
{
  Array<ui::Block *> blocks(nodes.size());

  /* Add node ui::Blocks in drawing order - prevents events going to overlapping nodes. */
  Scene *scene = CTX_data_scene(&C);
  wmWindow *window = CTX_wm_window(&C);
  ARegion *region = CTX_wm_region(&C);
  for (const int i : nodes.index_range()) {
    const bNode &node = *nodes[i];
    std::string block_name = "node_" + std::string(node.name);
    ui::Block *block = block_begin(
        &C, scene, window, region, std::move(block_name), ui::EmbossType::Emboss);
    blocks[node.index()] = block;
    /* This cancels events for background nodes. */
    block_flag_enable(block, ui::BLOCK_CLIP_EVENTS);
  }

  return blocks;
}

float2 node_to_view(const float2 &co)
{
  return co * UI_SCALE_FAC;
}

static rctf node_to_rect(const bNode &node)
{
  rctf rect{};
  rect.xmin = node.location[0];
  rect.ymin = node.location[1] - node.height;
  rect.xmax = node.location[0] + node.width;
  rect.ymax = node.location[1];
  return rect;
}

void node_to_updated_rect(const bNode &node, rctf &r_rect)
{
  r_rect = node_to_rect(node);
  BLI_rctf_mul(&r_rect, UI_SCALE_FAC);
}

float2 node_from_view(const float2 &co)
{
  return co / UI_SCALE_FAC;
}

static bool is_node_panels_supported(const bNode &node)
{
  return node.declaration() && node.declaration()->use_custom_socket_order;
}

/* Draw UI for options, buttons, and previews. */
static bool node_update_basis_buttons(const bContext &C,
                                      bNodeTree &ntree,
                                      bNode &node,
                                      FunctionRef<nodes::DrawNodeLayoutFn> draw_buttons,
                                      ui::Block &block,
                                      int &dy)
{
  /* Always show body buttons for Select/Edit Elements, Edit Armature and Paint (Reset/Edit live there). */
  if (draw_buttons && (nodes::is_select_elements_node(node) || nodes::is_edit_elements_node(node) ||
                       nodes::is_edit_armature_node(node) || nodes::is_paint_node(node)))
  {
    node.flag |= NODE_OPTIONS;
  }

  /* Buttons rect? */
  const bool node_options = draw_buttons && (node.flag & NODE_OPTIONS);
  if (!node_options) {
    return false;
  }

  PointerRNA nodeptr = RNA_pointer_create_discrete(&ntree.id, RNA_Node, &node);

  /* Round the node origin because text contents are always pixel-aligned. */
  const float2 loc = math::round(node_to_view(node.location));

  dy -= NODE_DYS / 4;

  ui::Layout &layout = ui::block_layout(&block,
                                        ui::LayoutDirection::Vertical,
                                        ui::LayoutType::Panel,
                                        loc.x + NODE_DYS,
                                        dy,
                                        NODE_WIDTH(node) - NODE_DY,
                                        0,
                                        0,
                                        ui::style_get_dpi());

  if (node.is_muted()) {
    layout.active_set(false);
  }
  if (!ID_IS_EDITABLE(&ntree.id)) {
    layout.enabled_set(false);
  }

  layout.context_ptr_set("node", &nodeptr);

  draw_buttons(layout, const_cast<bContext *>(&C), &nodeptr);

  block_align_end(&block);
  const int buty = ui::block_layout_resolve(&block).y;

  dy = buty - NODE_DYS / 4;
  return true;
}

const char *node_socket_get_label(const bNodeSocket *socket, const char *panel_label)
{
  /* Get the short label if possible. This is used when grouping sockets under panels,
   * to avoid redundancy in the label. */
  const std::optional<StringRefNull> socket_short_label = bke::node_socket_short_label(*socket);
  const char *socket_translation_context = bke::node_socket_translation_context(*socket);

  if (socket_short_label.has_value()) {
    return CTX_IFACE_(socket_translation_context, socket_short_label->c_str());
  }

  const StringRefNull socket_label = bke::node_socket_label(*socket);
  const char *translated_socket_label = CTX_IFACE_(socket_translation_context,
                                                   socket_label.c_str());

  /* Shorten socket label if it begins with the panel label. */
  if (panel_label) {
    const int len_prefix = strlen(panel_label);
    if (STREQLEN(translated_socket_label, panel_label, len_prefix) &&
        translated_socket_label[len_prefix] == ' ')
    {
      return translated_socket_label + len_prefix + 1;
    }
  }

  /* Full label. */
  return translated_socket_label;
}

const char *node_socket_get_description(const bNodeSocket *socket)
{
  if (socket->runtime->declaration == nullptr) {
    if (socket->description[0]) {
      return TIP_(socket->description);
    }
    return nullptr;
  }
  const nodes::SocketDeclaration &socket_decl = *socket->runtime->declaration;
  if (!socket_decl.description.empty()) {
    return TIP_(socket_decl.description.c_str());
  }
  return nullptr;
}

static void draw_socket_layout(TreeDrawContext &tree_draw_ctx,
                               const bContext &C,
                               ui::Layout &layout,
                               bNodeSocket &socket,
                               bNodeTree &ntree,
                               bNode &node,
                               PointerRNA &node_ptr,
                               PointerRNA &socket_ptr,
                               const char *panel_label)
{
  const nodes::SocketDeclaration *socket_decl = socket.runtime->declaration;
  const StringRefNull label = node_socket_get_label(&socket, panel_label);
  nodes::CustomSocketDrawParams params{C,
                                       layout,
                                       ntree,
                                       node,
                                       socket,
                                       node_ptr,
                                       socket_ptr,
                                       label,
                                       &tree_draw_ctx.menu_switch_source_by_index_switch};
  if (socket_decl) {
    if (socket_decl->custom_draw_fn) {
      (*socket_decl->custom_draw_fn)(params);
      return;
    }
  }
  params.draw_standard(layout);
}

/** Center-to-center step for fanned sockets (full socket diameter + hairline). */
static float joined_socket_fan_step()
{
  return 2.0f * NODE_SOCKSIZE + UI_SCALE_FAC;
}

/**
 * Height from content_top through the outer bottom of the last fanned socket when the first
 * socket center is at the classic position (content_top - NODE_DYS).
 */
static float joined_sockets_extent_from_content_top(const int count)
{
  if (count <= 0) {
    return 0.0f;
  }
  if (count == 1) {
    return float(NODE_DYS) + NODE_SOCKSIZE;
  }
  const float step = joined_socket_fan_step();
  return float(NODE_DYS) + step * float(count - 1) + NODE_SOCKSIZE;
}

/**
 * Place sockets on one side of a row.
 * - Classic: one socket at #first_center_y.
 * - Joined fan: first socket at classic Y, further sockets fan downward so spacing to the previous
 *   row matches normal interface rows. Socket draw size stays full #NODE_SOCKSIZE.
 */
static void place_sockets_on_row_side(const Span<bNodeSocket *> sockets,
                                      const float x,
                                      const float first_center_y,
                                      const bool fan_down_from_first)
{
  if (sockets.is_empty()) {
    return;
  }
  if (!fan_down_from_first || sockets.size() == 1) {
    if (sockets[0] && sockets[0]->runtime) {
      sockets[0]->runtime->location = float2(round(x), round(first_center_y));
    }
    return;
  }
  const float step = joined_socket_fan_step();
  for (const int i : sockets.index_range()) {
    if (sockets[i] == nullptr || sockets[i]->runtime == nullptr) {
      continue;
    }
    sockets[i]->runtime->location = float2(round(x),
                                           round(first_center_y - step * float(i)));
  }
}

/* Disabled per user preference: keep outputs in standard top-down order with Then at the top. */
static std::pair<bNodeSocket *, bNodeSocket *> task_exec_row(const bNodeTree & /*tree*/,
                                                             bNode & /*node*/)
{
  return {nullptr, nullptr};
}

static bool node_update_basis_socket_row(TreeDrawContext &tree_draw_ctx,
                                         const bContext &C,
                                         bNodeTree &ntree,
                                         bNode &node,
                                         const char *panel_label,
                                         Span<bNodeSocket *> input_sockets,
                                         Span<bNodeSocket *> output_sockets,
                                         ui::Block &block,
                                         const int &locx,
                                         int &locy)
{
  Vector<bNodeSocket *, 4> visible_inputs;
  Vector<bNodeSocket *, 4> visible_outputs;
  for (bNodeSocket *socket : input_sockets) {
    if (socket && socket->is_visible()) {
      visible_inputs.append(socket);
    }
  }
  for (bNodeSocket *socket : output_sockets) {
    if (socket && socket->is_visible()) {
      visible_outputs.append(socket);
    }
  }
  if (visible_inputs.is_empty() && visible_outputs.is_empty()) {
    return false;
  }

  const int topy = locy;
  const int max_side = std::max(visible_inputs.size(), visible_outputs.size());

  /* Multi-input sockets grow taller with link count. */
  bNodeSocket *multi_input_socket = nullptr;
  for (bNodeSocket *socket : visible_inputs) {
    if (socket->flag & SOCK_MULTI_INPUT) {
      multi_input_socket = socket;
      break;
    }
  }
  const float multi_input_socket_offset =
      (multi_input_socket && multi_input_socket->runtime) ?
          std::max(multi_input_socket->runtime->total_inputs - 2, 0) * NODE_MULTI_INPUT_LINK_GAP :
          0.0f;

  /*
   * Classic path (Set Position / Transform Geometry / etc.): at most one socket per side.
   * Joined multi-socket rows (max_side > 1) fan dots downward from the classic first-socket Y.
   *
   * Always start the value layout at content_top (like classic). Pre-centering with an assumed
   * NODE_DY breaks Vector / multi-line widgets and ruins inter-row spacing.
   */
  const bool is_joined_multi = max_side > 1;
  const float multi_half = multi_input_socket_offset * 0.5f;
  const float content_top = float(topy) - multi_half;

  /* First socket of every row uses the classic Y so inter-row pitch matches normal interfaces. */
  const float first_socket_y = content_top - float(NODE_DYS);

  ui::Layout &layout = ui::block_layout(&block,
                                        ui::LayoutDirection::Vertical,
                                        ui::LayoutType::Panel,
                                        locx + NODE_DYS,
                                        content_top,
                                        NODE_WIDTH(node) - NODE_DY,
                                        NODE_DY,
                                        0,
                                        ui::style_get_dpi());

  if (node.is_muted()) {
    layout.active_set(false);
  }
  if (!ID_IS_EDITABLE(&ntree.id)) {
    layout.enabled_set(false);
  }

  ui::Layout *row = &layout.row(true);
  PointerRNA nodeptr = RNA_pointer_create_discrete(&ntree.id, RNA_Node, &node);
  row->context_ptr_set("node", &nodeptr);

  /* Prefer drawing input value widgets; output-only rows draw outputs.
   * Multiple inputs (join) share one horizontal strip. When there is also an output on the same
   * row (classic align_with_previous), only inputs get widgets — output is socket-only. */
  if (!visible_inputs.is_empty()) {
    row->alignment_set(ui::LayoutAlign::Expand);
    ui::Layout *inputs_row = is_joined_multi ? &row->row(true) : row;
    const float second_factor =
        (is_joined_multi && visible_inputs.size() == 2 && visible_inputs[1]->runtime->declaration) ?
            visible_inputs[1]->runtime->declaration->align_width_factor :
            0.0f;
    ui::Layout *split_layout =
        (second_factor > 0.05f && second_factor < 0.95f) ?
            &inputs_row->split(1.0f - second_factor, true) :
            nullptr;
    for (bNodeSocket *input_socket : visible_inputs) {
      ui::Layout *cell = split_layout    ? &split_layout->row(true) :
                         is_joined_multi ? &inputs_row->row(true) :
                                           inputs_row;
      PointerRNA sockptr = RNA_pointer_create_discrete(&ntree.id, RNA_NodeSocket, input_socket);
      cell->context_ptr_set("socket", &sockptr);
      draw_socket_layout(
          tree_draw_ctx, C, *cell, *input_socket, ntree, node, nodeptr, sockptr, panel_label);
      node_socket_add_tooltip_in_node_editor(*input_socket, *cell);
    }
    if (visible_inputs.size() == 1 && visible_outputs.size() == 1 &&
        !(visible_outputs[0]->runtime->declaration &&
          visible_outputs[0]->runtime->declaration->custom_draw_fn))
    {
      const bool is_task_exec = (ntree.type == NTREE_TASK &&
                                 STREQ(visible_inputs[0]->idname, "NodeSocketTaskExec") &&
                                 STREQ(visible_outputs[0]->idname, "NodeSocketTaskExec"));
      const StringRef in_label = node_socket_get_label(visible_inputs[0], panel_label);
      const StringRef out_label = node_socket_get_label(visible_outputs[0], panel_label);
      const bool out_optional = visible_outputs[0]->runtime->declaration &&
                                visible_outputs[0]->runtime->declaration->optional_label;
      if (is_task_exec || (!out_optional && !out_label.is_empty() && out_label != in_label)) {
        ui::Layout &right = row->row(true);
        right.alignment_set(ui::LayoutAlign::Right);
        right.label(out_label, ICON_NONE);
      }
    }
  }
  else {
    row->alignment_set(ui::LayoutAlign::Right);
    ui::Layout *outputs_row = is_joined_multi ? &row->row(true) : row;
    for (bNodeSocket *output_socket : visible_outputs) {
      ui::Layout *cell = is_joined_multi ? &outputs_row->row(true) : outputs_row;
      PointerRNA sockptr = RNA_pointer_create_discrete(&ntree.id, RNA_NodeSocket, output_socket);
      cell->context_ptr_set("socket", &sockptr);
      draw_socket_layout(
          tree_draw_ctx, C, *cell, *output_socket, ntree, node, nodeptr, sockptr, panel_label);
      node_socket_add_tooltip_in_node_editor(*output_socket, *cell);
    }
  }

  block_align_end(&block);
  int buty = ui::block_layout_resolve(&block).y;
  /* Ensure minimum socket height in case layout is empty. */
  buty = min_ii(buty, topy - NODE_DY);

  if (is_joined_multi) {
    /* Measured widget height (Vector = multi-line) + fanned socket extent. */
    const float actual_widget_h = content_top - float(buty);
    const float sockets_extent = joined_sockets_extent_from_content_top(max_side);
    const float row_h = std::max(actual_widget_h, sockets_extent);
    place_sockets_on_row_side(visible_inputs, float(locx), first_socket_y, true);
    place_sockets_on_row_side(
        visible_outputs, float(locx + NODE_WIDTH(node)), first_socket_y, true);
    locy = int(floorf(content_top - row_h - multi_half));
  }
  else {
    place_sockets_on_row_side(visible_inputs, float(locx), first_socket_y, false);
    place_sockets_on_row_side(
        visible_outputs, float(locx + NODE_WIDTH(node)), first_socket_y, false);
    locy = buty - multi_half;
  }
  return true;
}

static bool node_update_basis_socket(TreeDrawContext &tree_draw_ctx,
                                     const bContext &C,
                                     bNodeTree &ntree,
                                     bNode &node,
                                     const char *panel_label,
                                     bNodeSocket *input_socket,
                                     bNodeSocket *output_socket,
                                     ui::Block &block,
                                     const int &locx,
                                     int &locy)
{
  bNodeSocket *inputs[1] = {input_socket};
  bNodeSocket *outputs[1] = {output_socket};
  return node_update_basis_socket_row(tree_draw_ctx,
                                      C,
                                      ntree,
                                      node,
                                      panel_label,
                                      (input_socket ? Span<bNodeSocket *>(inputs, 1) :
                                                      Span<bNodeSocket *>()),
                                      (output_socket ? Span<bNodeSocket *>(outputs, 1) :
                                                       Span<bNodeSocket *>()),
                                      block,
                                      locx,
                                      locy);
}

namespace flat_item {

enum class Type {
  Socket,
  Separator,
  Layout,
  PanelHeader,
  PanelContentBegin,
  PanelContentEnd,
};

struct Socket {
  static constexpr Type type = Type::Socket;
  /** One or more inputs/outputs sharing a single node-body row (join / align_with_previous). */
  Vector<bNodeSocket *, 2> inputs;
  Vector<bNodeSocket *, 2> outputs;
  const nodes::PanelDeclaration *panel_decl = nullptr;
};
struct Separator {
  static constexpr Type type = Type::Separator;
};
struct PanelHeader {
  static constexpr Type type = Type::PanelHeader;
  const nodes::PanelDeclaration *decl;
  /** Optional input that is drawn in the header. */
  bNodeSocket *input = nullptr;
};
struct PanelContentBegin {
  static constexpr Type type = Type::PanelContentBegin;
  const nodes::PanelDeclaration *decl;
};
struct PanelContentEnd {
  static constexpr Type type = Type::PanelContentEnd;
  const nodes::PanelDeclaration *decl;
};
struct Layout {
  static constexpr Type type = Type::Layout;
  const nodes::LayoutDeclaration *decl;
};

}  // namespace flat_item

struct FlatNodeItem {
  std::variant<flat_item::Socket,
               flat_item::Separator,
               flat_item::PanelHeader,
               flat_item::PanelContentBegin,
               flat_item::PanelContentEnd,
               flat_item::Layout>
      item;

  flat_item::Type type() const
  {
    return std::visit([](auto &&item) { return item.type; }, this->item);
  }
};

static const bNodeSocket *socket_by_decl_or_null(const bNode &node,
                                                  const nodes::SocketDeclaration &decl)
{
  if (node.runtime == nullptr) {
    return nullptr;
  }
  const Span<const bNodeSocket *> sockets = (decl.in_out == SOCK_IN) ? node.input_sockets() :
                                                                         node.output_sockets();
  if (!sockets.index_range().contains(decl.index)) {
    return nullptr;
  }
  const bNodeSocket *socket = sockets[decl.index];
  if (socket == nullptr || socket->runtime == nullptr) {
    return nullptr;
  }
  return socket;
}

/* A panel made entirely of custom controls has no sockets to drive visibility. */
static bool panel_has_only_layouts(const nodes::PanelDeclaration &panel)
{
  if (panel.items.is_empty()) {
    return false;
  }
  for (const nodes::ItemDeclaration *item : panel.items) {
    if (!dynamic_cast<const nodes::LayoutDeclaration *>(item)) {
      return false;
    }
  }
  return true;
}

static void determine_potentially_visible_panels_recursive(
    const bNode &node, const nodes::PanelDeclaration &panel_decl, MutableSpan<bool> r_result)
{
  bool potentially_visible = panel_has_only_layouts(panel_decl);
  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (const auto *socket_decl = dynamic_cast<const nodes::SocketDeclaration *>(item_decl)) {
      const bNodeSocket *socket = socket_by_decl_or_null(node, *socket_decl);
      if (socket) {
        potentially_visible |= socket->is_visible();
      }
    }
    else if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl))
    {
      determine_potentially_visible_panels_recursive(node, *sub_panel_decl, r_result);
      if (r_result.index_range().contains(sub_panel_decl->index)) {
        potentially_visible |= r_result[sub_panel_decl->index];
      }
    }
  }
  if (r_result.index_range().contains(panel_decl.index)) {
    r_result[panel_decl.index] = potentially_visible;
  }
}

/**
 * Show layout-only panels and panels containing a visible socket or sub-panel.
 */
static void determine_potentially_visible_panels(const bNode &node, MutableSpan<bool> r_result)
{
  for (const nodes::ItemDeclaration *item_decl : node.declaration()->root_items) {
    if (const auto *panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
      determine_potentially_visible_panels_recursive(node, *panel_decl, r_result);
    }
  }
}

static void determine_visible_panels_impl_recursive(const bNode &node,
                                                    const nodes::PanelDeclaration &panel_decl,
                                                    const Span<bool> potentially_visible_states,
                                                    MutableSpan<bool> r_result)
{
  if (!potentially_visible_states.index_range().contains(panel_decl.index) ||
      !potentially_visible_states[panel_decl.index])
  {
    /* This panel has no visible content. */
    return;
  }
  if (r_result.index_range().contains(panel_decl.index)) {
    r_result[panel_decl.index] = true;
  }
  if (!node.panel_states().index_range().contains(panel_decl.index)) {
    return;
  }
  const bNodePanelState &panel_state = node.panel_states_array[panel_decl.index];
  if (panel_state.is_collapsed()) {
    /* The sub-panels can't be visible if this panel is collapsed. */
    return;
  }
  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
      determine_visible_panels_impl_recursive(
          node, *sub_panel_decl, potentially_visible_states, r_result);
    }
  }
}

static void determine_visible_panels_impl(const bNode &node,
                                          const Span<bool> potentially_visible_states,
                                          MutableSpan<bool> r_result)
{
  for (const nodes::ItemDeclaration *item_decl : node.declaration()->root_items) {
    if (const auto *panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
      determine_visible_panels_impl_recursive(
          node, *panel_decl, potentially_visible_states, r_result);
    }
  }
}

/**
 * A panel is visible if all of the following are true:
 * - All parent panels are visible and not collapsed.
 * - The panel has visible content.
 */
static void determine_visible_panels(const bNode &node, MutableSpan<bool> r_visibility_states)
{
  Array<bool> potentially_visible_states(r_visibility_states.size(), false);
  determine_potentially_visible_panels(node, potentially_visible_states);
  determine_visible_panels_impl(node, potentially_visible_states, r_visibility_states);
}

static void add_flat_items_for_socket(bNode &node,
                                      const nodes::SocketDeclaration &socket_decl,
                                      const nodes::PanelDeclaration *panel_decl,
                                      const nodes::SocketDeclaration *prev_socket_decl,
                                      Vector<FlatNodeItem> &r_items)
{
  bNodeSocket *socket = const_cast<bNodeSocket *>(socket_by_decl_or_null(node, socket_decl));
  if (socket == nullptr || !socket->is_visible()) {
    return;
  }
  const bNodeSocket *prev_socket = prev_socket_decl ?
                                       socket_by_decl_or_null(node, *prev_socket_decl) :
                                       nullptr;
  const bool join_with_previous = socket_decl.align_with_previous_socket && prev_socket &&
                                  prev_socket->is_visible() && !r_items.is_empty() &&
                                  std::holds_alternative<flat_item::Socket>(r_items.last().item);
  if (!join_with_previous) {
    r_items.append({flat_item::Socket()});
  }
  flat_item::Socket &item = std::get<flat_item::Socket>(r_items.last().item);
  if (socket_decl.in_out == SOCK_IN) {
    item.inputs.append(socket);
  }
  else {
    item.outputs.append(socket);
  }
  item.panel_decl = panel_decl;
}

static void add_flat_items_for_separator(Vector<FlatNodeItem> &r_items)
{
  r_items.append({flat_item::Separator()});
}

static void add_flat_items_for_layout(const bNode &node,
                                      const nodes::LayoutDeclaration &layout_decl,
                                      Vector<FlatNodeItem> &r_items)
{
  if (!(node.flag & NODE_OPTIONS)) {
    return;
  }
  r_items.append({flat_item::Layout{&layout_decl}});
}

static void add_flat_items_for_panel(bNode &node,
                                     const nodes::PanelDeclaration &panel_decl,
                                     const Span<bool> panel_visibility,
                                     Vector<FlatNodeItem> &r_items)
{
  if (!panel_visibility.index_range().contains(panel_decl.index) ||
      !panel_visibility[panel_decl.index])
  {
    return;
  }
  if (!node.panel_states().index_range().contains(panel_decl.index)) {
    return;
  }
  flat_item::PanelHeader header_item;
  header_item.decl = &panel_decl;
  const nodes::SocketDeclaration *panel_input_decl = panel_decl.panel_input_decl();
  if (panel_input_decl) {
    header_item.input = const_cast<bNodeSocket *>(
        socket_by_decl_or_null(node, *panel_input_decl));
  }
  r_items.append({header_item});

  const bNodePanelState &panel_state = node.panel_states_array[panel_decl.index];
  if (panel_state.is_collapsed()) {
    return;
  }
  r_items.append({flat_item::PanelContentBegin{&panel_decl}});
  const nodes::SocketDeclaration *prev_socket_decl = nullptr;
  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (item_decl == panel_input_decl) {
      continue;
    }
    if (const auto *socket_decl = dynamic_cast<const nodes::SocketDeclaration *>(item_decl)) {
      add_flat_items_for_socket(node, *socket_decl, &panel_decl, prev_socket_decl, r_items);
      prev_socket_decl = socket_decl;
    }
    else {
      if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
        add_flat_items_for_panel(node, *sub_panel_decl, panel_visibility, r_items);
      }
      else if (dynamic_cast<const nodes::SeparatorDeclaration *>(item_decl)) {
        add_flat_items_for_separator(r_items);
      }
      else if (const auto *layout_decl = dynamic_cast<const nodes::LayoutDeclaration *>(item_decl))
      {
        add_flat_items_for_layout(node, *layout_decl, r_items);
      }
      prev_socket_decl = nullptr;
    }
  }
  r_items.append({flat_item::PanelContentEnd{&panel_decl}});
}

/**
 * Flattens the visible panels, sockets etc. of the node into a list that is then used to draw it.
 */
static Vector<FlatNodeItem> make_flat_node_items(bNode &node)
{
  BLI_assert(is_node_panels_supported(node));
  BLI_assert(node.runtime->panels.size() == node.num_panel_states);

  const int panels_num = node.num_panel_states;
  Array<bool> panel_visibility(panels_num, false);
  determine_visible_panels(node, panel_visibility);

  const nodes::SocketDeclaration *prev_socket_decl = nullptr;

  Vector<FlatNodeItem> items;
  for (const nodes::ItemDeclaration *item_decl : node.declaration()->root_items) {
    if (const auto *socket_decl = dynamic_cast<const nodes::SocketDeclaration *>(item_decl)) {
      add_flat_items_for_socket(node, *socket_decl, nullptr, prev_socket_decl, items);
      prev_socket_decl = socket_decl;
    }
    else {
      if (const auto *panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
        add_flat_items_for_panel(node, *panel_decl, panel_visibility, items);
      }
      else if (dynamic_cast<const nodes::SeparatorDeclaration *>(item_decl)) {
        add_flat_items_for_separator(items);
      }
      else if (const auto *layout_decl = dynamic_cast<const nodes::LayoutDeclaration *>(item_decl))
      {
        add_flat_items_for_layout(node, *layout_decl, items);
      }
      prev_socket_decl = nullptr;
    }
  }
  if (node.runtime->owner_tree) {
    const auto [exec, then] = task_exec_row(*node.runtime->owner_tree, node);
    int input_row = -1, output_row = -1;
    if (exec && then) {
      for (const int i : items.index_range()) {
        if (auto *row = std::get_if<flat_item::Socket>(&items[i].item)) {
          if (row->panel_decl) continue;
          if (row->inputs.size() == 1 && row->inputs[0] == exec && row->outputs.is_empty()) input_row = i;
          if (row->outputs.size() == 1 && row->outputs[0] == then && row->inputs.is_empty()) output_row = i;
        }
      }
      if (input_row >= 0 && output_row >= 0) {
        std::get<flat_item::Socket>(items[input_row].item).outputs.append(then);
        items.remove(output_row);
      }
    }
  }
  return items;
}

/** Get the height of an empty node body. */
static float get_margin_empty()
{
  return NODE_DYS;
}

/** Get the margin between the node header and the first item. */
static float get_margin_from_top(const Span<FlatNodeItem> items)
{
  const FlatNodeItem &first_item = items[0];
  const flat_item::Type first_item_type = first_item.type();
  switch (first_item_type) {
    case flat_item::Type::Socket:
      return 2 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::Separator:
      return NODE_ITEM_SPACING_Y / 2;
    case flat_item::Type::Layout:
      return 3 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::PanelHeader:
      return 4 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::PanelContentBegin:
    case flat_item::Type::PanelContentEnd:
      break;
  }
  BLI_assert_unreachable();
  return 0;
}

/** Get the margin between the last item and the node bottom. */
static float get_margin_to_bottom(const Span<FlatNodeItem> items)
{
  const FlatNodeItem &last_item = items.last();
  const flat_item::Type last_item_type = last_item.type();
  switch (last_item_type) {
    case flat_item::Type::Socket:
      return 2 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::Separator:
      return NODE_ITEM_SPACING_Y;
    case flat_item::Type::Layout:
      return 5 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::PanelHeader:
      return 4 * NODE_ITEM_SPACING_Y;
    case flat_item::Type::PanelContentBegin:
      break;
    case flat_item::Type::PanelContentEnd:
      return 1 * NODE_ITEM_SPACING_Y;
  }
  BLI_assert_unreachable();
  return 0;
}

/**
 * Geometry node groups, Simulation, and Repeat zones use Blender's own interface
 * separator spacing. Other nodes keep the heavier local separator.
 */
static bool node_interface_separator_is_official(const bNodeTree &ntree, const bNode &node)
{
  switch (node.type_legacy) {
    case GEO_NODE_SIMULATION_INPUT:
    case GEO_NODE_SIMULATION_OUTPUT:
    case GEO_NODE_REPEAT_INPUT:
    case GEO_NODE_REPEAT_OUTPUT:
      return true;
    case NODE_GROUP_INPUT:
    case NODE_GROUP_OUTPUT:
      return ntree.type == NTREE_GEOMETRY;
    case NODE_GROUP:
    case NODE_CUSTOM_GROUP: {
      const bNodeTree *group = reinterpret_cast<const bNodeTree *>(node.id);
      return group && group->type == NTREE_GEOMETRY;
    }
    default:
      return false;
  }
}

/** Get the margin between two consecutive items. */
static float get_margin_between_elements(const Span<FlatNodeItem> items,
                                         const int next_index,
                                         const bool official_separator)
{
  BLI_assert(next_index >= 1);
  const FlatNodeItem &prev = items[next_index - 1];
  const FlatNodeItem &next = items[next_index];
  using flat_item::Type;
  const Type prev_type = prev.type();
  const Type next_type = next.type();

  /* Handle all cases explicitly. This simplifies modifying the margins for specific cases
   * without breaking other cases significantly. */
  switch (prev_type) {
    case Type::Socket: {
      switch (next_type) {
        case Type::Socket:
          /* Same gap as classic interface rows; join fans start at the same first-socket Y. */
          return NODE_ITEM_SPACING_Y;
        case Type::Separator:
          /* Official: line sits on the socket edge. Local: small gap, padding is in the layout. */
          return official_separator ? 0.0f : NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return 2 * NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          break;
        case Type::PanelContentEnd:
          return 2 * NODE_ITEM_SPACING_Y;
      }
      break;
    }
    case Type::Layout: {
      switch (next_type) {
        case Type::Socket:
          return 2 * NODE_ITEM_SPACING_Y;
        case Type::Separator:
          return official_separator ? 0.0f : 2 * NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          break;
        case Type::PanelContentEnd:
          return 2 * NODE_ITEM_SPACING_Y;
      }
      break;
    }
    case Type::Separator: {
      switch (next_type) {
        case Type::Socket:
          return official_separator ? 2 * NODE_ITEM_SPACING_Y : NODE_ITEM_SPACING_Y;
        case Type::Separator:
          return NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          break;
        case Type::PanelContentEnd:
          return NODE_ITEM_SPACING_Y;
      }
      break;
    }
    case Type::PanelHeader: {
      switch (next_type) {
        case Type::Socket:
          return 4 * NODE_ITEM_SPACING_Y;
        case Type::Separator:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return 5 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentEnd:
          return 3 * NODE_ITEM_SPACING_Y;
      }
      break;
    }
    case Type::PanelContentBegin: {
      switch (next_type) {
        case Type::Socket:
          return 2 * NODE_ITEM_SPACING_Y;
        case Type::Separator:
          return NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return 2 * NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          break;
        case Type::PanelContentEnd:
          return NODE_ITEM_SPACING_Y;
      }
      break;
    }
    case Type::PanelContentEnd: {
      switch (next_type) {
        case Type::Socket:
          return NODE_ITEM_SPACING_Y;
        case Type::Separator:
          return NODE_ITEM_SPACING_Y;
        case Type::Layout:
          return NODE_ITEM_SPACING_Y;
        case Type::PanelHeader:
          return 3 * NODE_ITEM_SPACING_Y;
        case Type::PanelContentBegin:
          break;
        case Type::PanelContentEnd:
          return 0;
      }
      break;
    }
  }
  BLI_assert_unreachable();
  return 0.0f;
}

/** Tags all the sockets in the panel as collapsed and updates their positions. */
static void mark_sockets_collapsed_recursive(bNode &node,
                                             const int node_left_x,
                                             const nodes::PanelDeclaration &visible_panel_decl,
                                             const nodes::PanelDeclaration &panel_decl)
{
  if (node.runtime == nullptr ||
      !node.runtime->panels.index_range().contains(visible_panel_decl.index))
  {
    return;
  }
  const bke::bNodePanelRuntime &visible_panel_runtime =
      node.runtime->panels[visible_panel_decl.index];

  /* If the panel runtime is not initialized, then it is not visible. */
  if (!visible_panel_runtime.header_center_y.has_value()) {
    return;
  }

  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (const auto *socket_decl = dynamic_cast<const nodes::SocketDeclaration *>(item_decl)) {
      bNodeSocket *socket = const_cast<bNodeSocket *>(socket_by_decl_or_null(node, *socket_decl));
      if (socket == nullptr || socket->runtime == nullptr) {
        continue;
      }
      const int socket_x = socket->in_out == SOCK_IN ? node_left_x : node_left_x + NODE_WIDTH(node);
      socket->runtime->location = math::round(
          float2(socket_x, *visible_panel_runtime.header_center_y));
      socket->flag |= SOCK_PANEL_COLLAPSED;
    }
    else if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl))
    {
      mark_sockets_collapsed_recursive(node, node_left_x, visible_panel_decl, *sub_panel_decl);
    }
  }
}

static void update_collapsed_sockets_recursive(bNode &node,
                                               const int node_left_x,
                                               const nodes::PanelDeclaration &panel_decl)
{
  if (!node.panel_states().index_range().contains(panel_decl.index)) {
    return;
  }
  const bNodePanelState &panel_state = node.panel_states_array[panel_decl.index];
  if (panel_state.is_collapsed()) {
    mark_sockets_collapsed_recursive(node, node_left_x, panel_decl, panel_decl);
    return;
  }
  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
      update_collapsed_sockets_recursive(node, node_left_x, *sub_panel_decl);
    }
  }
}

/**
 * Finds all collapsed sockets and updates them based on the visible parent panel that contains
 * them.
 */
static void update_collapsed_sockets(bNode &node, const int node_left_x)
{
  for (const nodes::ItemDeclaration *item_decl : node.declaration()->root_items) {
    if (const auto *panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl)) {
      update_collapsed_sockets_recursive(node, node_left_x, *panel_decl);
    }
  }
}

/**
 * Tag the innermost panel that goes to the very end of the node. The background color of that
 * panel is extended to fill the entire rest of the node.
 */
static void tag_final_panel(bNode &node, const Span<FlatNodeItem> items)
{
  const flat_item::PanelContentEnd *final_panel = nullptr;
  for (int item_i = items.size() - 1; item_i >= 0; item_i--) {
    const FlatNodeItem &item = items[item_i];
    if (const auto *panel_item = std::get_if<flat_item::PanelContentEnd>(&item.item)) {
      final_panel = panel_item;
    }
    else {
      break;
    }
  }
  if (final_panel) {
    bke::bNodePanelRuntime &final_panel_runtime = node.runtime->panels[final_panel->decl->index];
    final_panel_runtime.content_extent->fill_node_end = true;
  }
}

/* Advanced drawing with panels and arbitrary input/output ordering. */
static void node_update_basis_from_declaration(TreeDrawContext &tree_draw_ctx,
                                               const bContext &C,
                                               bNodeTree &ntree,
                                               bNode &node,
                                               ui::Block &block,
                                               const int locx,
                                               int &locy)
{
  BLI_assert(is_node_panels_supported(node));
  BLI_assert(node.runtime->panels.size() == node.num_panel_states);

  /* Reset states. */
  for (bke::bNodePanelRuntime &panel_runtime : node.runtime->panels) {
    panel_runtime.header_center_y.reset();
    panel_runtime.content_extent.reset();
    panel_runtime.input_socket = nullptr;
  }
  for (bNodeSocket *socket : node.input_sockets()) {
    socket->flag &= ~SOCK_PANEL_COLLAPSED;
  }
  for (bNodeSocket *socket : node.output_sockets()) {
    socket->flag &= ~SOCK_PANEL_COLLAPSED;
  }

  /* Gather flattened list of items in the node. */
  const Vector<FlatNodeItem> flat_items = make_flat_node_items(node);
  if (flat_items.is_empty()) {
    const float margin = get_margin_empty();
    locy -= margin;
    return;
  }

  const bool official_separator = node_interface_separator_is_official(ntree, node);

  for (const int item_i : flat_items.index_range()) {
    /* Apply margins. This should be the only place that applies margins between elements so that
     * it is easy change later on. */
    if (item_i == 0) {
      const float margin = get_margin_from_top(flat_items);
      locy -= margin;
    }
    else {
      const float margin = get_margin_between_elements(flat_items, item_i, official_separator);
      locy -= margin;
    }

    const FlatNodeItem &item_variant = flat_items[item_i];
    std::visit(
        [&](const auto &item) {
          using ItemT = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<ItemT, flat_item::Socket>) {
            const nodes::PanelDeclaration *panel_decl = item.panel_decl;
            const char *parent_label = panel_decl ? panel_decl->name.c_str() : "";
            node_update_basis_socket_row(tree_draw_ctx,
                                         C,
                                         ntree,
                                         node,
                                         parent_label,
                                         item.inputs.as_span(),
                                         item.outputs.as_span(),
                                         block,
                                         locx,
                                         locy);
          }
          else if constexpr (std::is_same_v<ItemT, flat_item::Layout>) {
            const nodes::LayoutDeclaration &decl = *item.decl;
            /* Round the node origin because text contents are always pixel-aligned. */
            const float2 loc = math::round(node_to_view(node.location));
            ui::Layout &layout = ui::block_layout(&block,
                                                  ui::LayoutDirection::Vertical,
                                                  ui::LayoutType::Panel,
                                                  loc.x + NODE_DYS,
                                                  locy,
                                                  NODE_WIDTH(node) - NODE_DY,
                                                  0,
                                                  0,
                                                  ui::style_get_dpi());
            if (node.is_muted()) {
              layout.active_set(false);
            }
            if (!ID_IS_EDITABLE(&ntree.id)) {
              layout.enabled_set(false);
            }
            PointerRNA node_ptr = RNA_pointer_create_discrete(&ntree.id, RNA_Node, &node);
            layout.context_ptr_set("node", &node_ptr);
            decl.draw(layout, const_cast<bContext *>(&C), &node_ptr);
            block_align_end(&block);
            locy = ui::block_layout_resolve(&block).y;
          }
          else if constexpr (std::is_same_v<ItemT, flat_item::Separator>) {
            if (official_separator) {
              /* Upstream interface separator: one hairline. Margins own the gap, so the
               * resolved layout Y is intentionally discarded. */
              ui::Layout &layout = ui::block_layout(&block,
                                                    ui::LayoutDirection::Vertical,
                                                    ui::LayoutType::Panel,
                                                    locx + NODE_DYS,
                                                    locy,
                                                    NODE_WIDTH(node) - NODE_DY,
                                                    NODE_DY,
                                                    0,
                                                    ui::style_get_dpi());
              layout.separator(1.0f, ui::LayoutSeparatorType::Line, true);
              (void)ui::block_layout_resolve(&block);
            }
            else {
              /* Full-width single thick line with ~1–2px padding (factor * 6 * UI_SCALE_FAC).
               * Must advance locy from block_layout_resolve (do not discard). */
              ui::Layout &layout = ui::block_layout(&block,
                                                    ui::LayoutDirection::Vertical,
                                                    ui::LayoutType::Panel,
                                                    locx + NODE_DYS,
                                                    locy,
                                                    NODE_WIDTH(node) - NODE_DY,
                                                    NODE_DYS,
                                                    0,
                                                    ui::style_get_dpi());
              layout.separator(0.3f, ui::LayoutSeparatorType::Space);
              layout.separator(1.0f, ui::LayoutSeparatorType::Line);
              layout.separator(0.3f, ui::LayoutSeparatorType::Space);
              locy = ui::block_layout_resolve(&block).y;
            }
          }
          else if constexpr (std::is_same_v<ItemT, flat_item::PanelHeader>) {
            const nodes::PanelDeclaration &node_decl = *item.decl;
            bke::bNodePanelRuntime &panel_runtime = node.runtime->panels[node_decl.index];
            const float panel_header_height = NODE_DYS;
            locy -= panel_header_height / 2;
            panel_runtime.header_center_y = locy;
            locy -= panel_header_height / 2;
            bNodeSocket *input_socket = item.input;
            if (input_socket) {
              panel_runtime.input_socket = input_socket;
              input_socket->runtime->location = float2(locx, *panel_runtime.header_center_y);
            }
          }
          else if constexpr (std::is_same_v<ItemT, flat_item::PanelContentBegin>) {
            const nodes::PanelDeclaration &node_decl = *item.decl;
            bke::bNodePanelRuntime &panel_runtime = node.runtime->panels[node_decl.index];
            panel_runtime.content_extent.emplace();
            panel_runtime.content_extent->max_y = locy;
          }
          else if constexpr (std::is_same_v<ItemT, flat_item::PanelContentEnd>) {
            const nodes::PanelDeclaration &node_decl = *item.decl;
            bke::bNodePanelRuntime &panel_runtime = node.runtime->panels[node_decl.index];
            panel_runtime.content_extent->min_y = locy;
          }
          else {
            BLI_assert_unreachable_static_t(ItemT);
          }
        },
        item_variant.item);
  }

  const float bottom_margin = get_margin_to_bottom(flat_items);
  locy -= bottom_margin;

  update_collapsed_sockets(node, locx);
  tag_final_panel(node, flat_items);
}

/* Conventional drawing in outputs/buttons/inputs order. */
static void node_update_basis_from_socket_lists(TreeDrawContext &tree_draw_ctx,
                                                const bContext &C,
                                                bNodeTree &ntree,
                                                bNode &node,
                                                ui::Block &block,
                                                const int locx,
                                                int &locy)
{
  const auto [task_exec, task_then] = task_exec_row(ntree, node);
  /* Space at the top. */
  locy -= NODE_ITEM_SPACING_Y * 2;

  /* Output sockets. */
  bool add_output_space = false;

  for (bNodeSocket *socket : node.output_sockets()) {
    /* Clear flag, conventional drawing does not support panels. */
    socket->flag &= ~SOCK_PANEL_COLLAPSED;
    if (socket == task_then) continue;

    if (socket->is_visible() && add_output_space) {
      locy -= NODE_ITEM_SPACING_Y;
    }
    if (node_update_basis_socket(
            tree_draw_ctx, C, ntree, node, nullptr, nullptr, socket, block, locx, locy))
    {
      add_output_space = true;
    }
  }

  const bool add_button_space = node_update_basis_buttons(
      C, ntree, node, node.typeinfo->draw_buttons, block, locy);

  bool add_input_space = false;
  const bool add_before_first_input = add_output_space && !add_button_space;

  /* Input sockets. */
  for (bNodeSocket *socket : node.input_sockets()) {
    /* Clear flag, conventional drawing does not support panels. */
    socket->flag &= ~SOCK_PANEL_COLLAPSED;

    if (socket->is_visible() && (add_input_space || add_before_first_input)) {
      locy -= NODE_ITEM_SPACING_Y;
    }
    if (node_update_basis_socket(
            tree_draw_ctx, C, ntree, node, nullptr, socket,
            socket == task_exec ? task_then : nullptr, block, locx, locy))
    {
      add_input_space = true;
    }
  }

  /* Little bit of padding at the bottom. */
  if (add_output_space || add_input_space || add_button_space) {
    locy -= NODE_ITEM_SPACING_Y * 2;
  }
}

/**
 * Based on settings and sockets in node, set drawing rect info.
 */
static void node_update_basis(const bContext &C,
                              TreeDrawContext &tree_draw_ctx,
                              bNodeTree &ntree,
                              bNode &node,
                              ui::Block &block)
{
  /* Round the node origin because text contents are always pixel-aligned. */
  const float2 loc = math::round(node_to_view(node.location));

  int dy = loc.y;

  /* Header. */
  dy -= NODE_DY;

  if (is_node_panels_supported(node)) {
    node_update_basis_from_declaration(tree_draw_ctx, C, ntree, node, block, loc.x, dy);
  }
  else {
    node_update_basis_from_socket_lists(tree_draw_ctx, C, ntree, node, block, loc.x, dy);
  }

  node.runtime->draw_bounds.xmin = loc.x;
  node.runtime->draw_bounds.xmax = loc.x + NODE_WIDTH(node);
  node.runtime->draw_bounds.ymax = loc.y;
  node.runtime->draw_bounds.ymin = min_ff(dy, loc.y - 2 * NODE_DY);

  /* Set the block bounds to clip mouse events from underlying nodes.
   * Add a margin for sockets on each side. */
  block_bounds_set_explicit(&block,
                            node.runtime->draw_bounds.xmin - NODE_SOCKSIZE,
                            node.runtime->draw_bounds.ymin,
                            node.runtime->draw_bounds.xmax + NODE_SOCKSIZE,
                            node.runtime->draw_bounds.ymax);
}

/**
 * Based on settings in node, sets drawing rect info.
 */
static void node_update_collapsed(bNode &node, ui::Block &block)
{
  int totin = 0, totout = 0;

  /* Round the node origin because text contents are always pixel-aligned. */
  const float2 loc = math::round(node_to_view(node.location));

  /* Calculate minimal radius. */
  for (const bNodeSocket *socket : node.input_sockets()) {
    if (socket->is_visible()) {
      totin++;
    }
  }
  for (const bNodeSocket *socket : node.output_sockets()) {
    if (socket->is_visible()) {
      totout++;
    }
  }

  const float dy = NODE_DY * 0.5f;
  const float height = dy * std::max({totin, totout, 2}) + BASIS_RAD * 2.0f;
  /* This offset for Y values keeps the text in the same spot as in non-collapsed nodes. */
  const float offset = NODE_DY * -0.5f;

  node.runtime->draw_bounds.xmin = loc.x;
  node.runtime->draw_bounds.xmax = loc.x + NODE_WIDTH(node);
  node.runtime->draw_bounds.ymax = loc.y + height * 0.5f + offset;
  node.runtime->draw_bounds.ymin = loc.y - height * 0.5f + offset;

  /* Output sockets. */
  {
    const float x = node.runtime->draw_bounds.xmax;
    float y = loc.y + dy * float(totout - 1) * 0.5f + offset;
    for (bNodeSocket *socket : node.output_sockets()) {
      if (socket->is_visible()) {
        socket->runtime->location = {x, y};
        y -= dy;
      }
    }
  }

  /* Input sockets. */
  {
    const float x = node.runtime->draw_bounds.xmin;
    float y = loc.y + dy * float(totin - 1) * 0.5f + offset;
    for (bNodeSocket *socket : node.input_sockets()) {
      if (socket->is_visible()) {
        socket->runtime->location = {x, y};
        y -= dy;
      }
    }
  }

  /* Set the block bounds to clip mouse events from underlying nodes.
   * Add a margin for sockets on each side. */
  block_bounds_set_explicit(&block,
                            node.runtime->draw_bounds.xmin - NODE_SOCKSIZE,
                            node.runtime->draw_bounds.ymin,
                            node.runtime->draw_bounds.xmax + NODE_SOCKSIZE,
                            node.runtime->draw_bounds.ymax);
}

static int node_get_colorid(TreeDrawContext &tree_draw_ctx, const bNode &node)
{
  const int nclass = (node.typeinfo->ui_class == nullptr) ? node.typeinfo->nclass :
                                                            node.typeinfo->ui_class(&node);
  switch (nclass) {
    case NODE_CLASS_INPUT:
      return TH_NODE_INPUT;
    case NODE_CLASS_OUTPUT: {
      if (node.type_legacy == GEO_NODE_VIEWER) {
        return &node == tree_draw_ctx.active_geometry_nodes_viewer ? TH_NODE_OUTPUT : TH_NODE;
      }
      /* Image Process Bake / Viewer always use the dark-red output color. */
      const bool is_image_process_output = node.is_type("ImageNodeBakeImage"_ustr) ||
                                           node.is_type("ImageNodeViewer"_ustr);
      const bool is_output_node = (node.flag & NODE_DO_OUTPUT) ||
                                  (node.type_legacy == CMP_NODE_OUTPUT_FILE) ||
                                  is_image_process_output;
      return is_output_node ? TH_NODE_OUTPUT : TH_NODE;
    }
    case NODE_CLASS_CONVERTER:
      return TH_NODE_CONVERTER;
    case NODE_CLASS_OP_COLOR:
      return TH_NODE_COLOR;
    case NODE_CLASS_OP_VECTOR:
      return TH_NODE_VECTOR;
    case NODE_CLASS_OP_FILTER:
      return TH_NODE_FILTER;
    case NODE_CLASS_GROUP:
      return TH_NODE_GROUP;
    case NODE_CLASS_INTERFACE:
      return TH_NODE_INTERFACE;
    case NODE_CLASS_MATTE:
      return TH_NODE_MATTE;
    case NODE_CLASS_DISTORT:
      return TH_NODE_DISTORT;
    case NODE_CLASS_TEXTURE:
      return TH_NODE_TEXTURE;
    case NODE_CLASS_SHADER:
      return TH_NODE_SHADER;
    case NODE_CLASS_SCRIPT:
      return TH_NODE_SCRIPT;
    case NODE_CLASS_GEOMETRY:
      return TH_NODE_GEOMETRY;
    case NODE_CLASS_ATTRIBUTE:
      return TH_NODE_ATTRIBUTE;
    case NODE_CLASS_LAYOUT:
      return node.is_frame() ? TH_NODE_FRAME : TH_NODE;
    default:
      return TH_NODE;
  }
}

static void node_draw_mute_line(const bContext &C,
                                const View2D &v2d,
                                const SpaceNode &snode,
                                const bNode &node)
{
  GPU_blend(GPU_BLEND_ALPHA);

  for (const bNodeInternalLink &internal_link : node.internal_links()) {
    bNodeLink link{};
    link.fromnode = const_cast<bNode *>(&node);
    link.tonode = const_cast<bNode *>(&node);
    link.fromsock = internal_link.in;
    link.tosock = internal_link.out;
    link.flag |= NODE_LINK_VALID;
    if (internal_link.in->is_multi_input()) {
      for (const bNodeLink *connected_link : internal_link.in->directly_linked_links()) {
        if (!connected_link->fromnode->is_dangling_reroute()) {
          link.multi_input_sort_id = connected_link->multi_input_sort_id;
          break;
        }
      }
    }
    if (!bke::node_link_is_hidden(link)) {
      node_draw_link_bezier(C, v2d, snode, link, TH_WIRE_INNER, TH_WIRE_INNER, TH_WIRE, false);
    }
  }

  GPU_blend(GPU_BLEND_NONE);
}

static void node_socket_tooltip_from_tree_index(bContext &C,
                                                ui::TooltipData &tip,
                                                ui::Button *but,
                                                void *argN)
{
  const SpaceNode *snode = CTX_wm_space_node(&C);
  if (snode == nullptr || snode->edittree == nullptr) {
    return;
  }
  const bNodeTree &ntree = *snode->edittree;
  const int index_in_tree = POINTER_AS_INT(argN);
  ntree.ensure_topology_cache();
  const Span<const bNodeSocket *> sockets = ntree.all_sockets();
  if (!sockets.index_range().contains(index_in_tree) || sockets[index_in_tree] == nullptr) {
    return;
  }
  build_socket_tooltip(tip, C, but, ntree, *sockets[index_in_tree]);
}

static void node_socket_tooltip_set(ui::Block &block,
                                    const int socket_index_in_tree,
                                    const float2 location,
                                    const float2 size)
{
  /* Ideally sockets themselves should be buttons, but they aren't currently. So add an invisible
   * button on top of them for the tooltip. */
  ui::Button *but = uiDefIconBut(&block,
                                 ui::ButtonType::Label,
                                 ICON_NONE,
                                 location.x - size.x / 2.0f,
                                 location.y - size.y / 2.0f,
                                 size.x,
                                 size.y,
                                 nullptr,
                                 0,
                                 0,
                                 std::nullopt);

  button_func_tooltip_custom_set(
      but, node_socket_tooltip_from_tree_index, POINTER_FROM_INT(socket_index_in_tree), nullptr);
}

static const float virtual_node_socket_outline_color[4] = {0.5, 0.5, 0.5, 1.0};

static void node_socket_outline_color_get(const bool selected,
                                          const int socket_type,
                                          float r_outline_color[4])
{
  /* Explicitly use the node editor theme for the outline color to ensure consistency even when
   * sockets are drawn in other editors.
   */
  if (selected) {
    ui::theme::get_color_type_4fv(TH_ACTIVE, SPACE_NODE, r_outline_color);
  }
  else if (ELEM(socket_type, SOCK_CUSTOM, SOCK_DYNAMIC)) {
    /* Until there is a better place for per socket color,
     * the outline color for virtual sockets is set here. */
    copy_v4_v4(r_outline_color, virtual_node_socket_outline_color);
  }
  else {
    ui::theme::get_color_type_4fv(TH_WIRE, SPACE_NODE, r_outline_color);
    r_outline_color[3] = 1.0f;
  }
}

void node_socket_color_get(const bContext &C,
                           const bNodeTree &ntree,
                           PointerRNA &node_ptr,
                           const bNodeSocket &sock,
                           float r_color[4])
{
  if (!sock.typeinfo->draw_color) {
    /* Fall back to the simple variant. If not defined either, fall back to a magenta color. */
    if (sock.typeinfo->draw_color_simple) {
      sock.typeinfo->draw_color_simple(sock.typeinfo, r_color);
    }
    else {
      copy_v4_v4(r_color, float4(1.0f, 0.0f, 1.0f, 1.0f));
    }
    return;
  }

  BLI_assert(RNA_struct_is_a(node_ptr.type, RNA_Node));
  PointerRNA ptr = RNA_pointer_create_discrete(
      &const_cast<ID &>(ntree.id), RNA_NodeSocket, &const_cast<bNodeSocket &>(sock));
  sock.typeinfo->draw_color(const_cast<bContext *>(&C), &ptr, &node_ptr, r_color);
}

static void node_socket_add_tooltip_in_node_editor(const bNodeSocket &sock, ui::Layout &layout)
{
  uiLayoutSetTooltipCustomFunc(&layout,
                               node_socket_tooltip_from_tree_index,
                               POINTER_FROM_INT(sock.index_in_tree()),
                               nullptr,
                               nullptr);
}

void node_socket_add_tooltip(const bNodeTree &ntree, const bNodeSocket &sock, ui::Layout &layout)
{
  struct SocketTooltipData {
    const bNodeTree *ntree;
    const bNodeSocket *socket;
  };

  SocketTooltipData *data = MEM_new_zeroed<SocketTooltipData>(__func__);
  data->ntree = &ntree;
  data->socket = &sock;

  uiLayoutSetTooltipCustomFunc(
      &layout,
      [](bContext &C, ui::TooltipData &tip, ui::Button *but, void *argN) {
        SocketTooltipData *data = static_cast<SocketTooltipData *>(argN);
        build_socket_tooltip(tip, C, but, *data->ntree, *data->socket);
      },
      data,
      ui::but_func_argN_copy<SocketTooltipData>,
      ui::but_func_argN_free<SocketTooltipData>);
}

#define NODE_SOCKET_OUTLINE U.pixelsize

static bool is_task_exec_socket(const bNodeSocket &sock)
{
  return sock.type == SOCK_CUSTOM && sock.typeinfo != nullptr &&
         sock.typeinfo->idname == "NodeSocketTaskExec"_ustr;
}

static void draw_task_exec_socket(const float2 center,
                                  const float half_width,
                                  const float socket_color[4],
                                  const float outline_color[4],
                                  const float outline_thickness,
                                  const bool is_linked,
                                  const bool selected)
{
  /* Match the visual weight of ordinary sockets. Keep the glyph centered on the
   * link anchor and use the same silhouette for inputs and outputs. */
  const float w = half_width * 0.90f;
  const float h = half_width * 0.82f;
  const float corner = half_width * 0.14f;
  const float cx = center.x;
  const float cy = center.y;

  const float2 poly[7] = {
      {cx - w + corner, cy + h},
      {cx, cy + h},
      {cx + w, cy},
      {cx, cy - h},
      {cx - w + corner, cy - h},
      {cx - w, cy - h + corner},
      {cx - w, cy + h - corner},
  };

  float fill_col[4];
  if (is_linked) {
    copy_v4_v4(fill_col, socket_color);
  }
  else {
    rgba_float_args_set(fill_col, 0.14f, 0.14f, 0.14f, 0.85f);
  }

  float border_col[4];
  if (selected) {
    ui::theme::get_color_4fv(TH_ACTIVE, border_col);
  }
  else if (is_linked) {
    copy_v4_v4(border_col, outline_color);
  }
  else {
    copy_v4_v4(border_col, socket_color);
  }

  GPU_blend(GPU_BLEND_ALPHA);

  /* Compact right-pointing arrow with lightly beveled back corners. */
  {
    const uint pos = GPU_vertformat_attr_add(
        immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);
    immUniformColor4fv(fill_col);
    immBegin(GPU_PRIM_TRI_FAN, ARRAY_SIZE(poly));
    for (const float2 &pt : poly) {
      immVertex2f(pos, pt.x, pt.y);
    }
    immEnd();
    immUnbindProgram();
  }

  /* Use one fine contour; additional chevrons make small sockets look too wide. */
  {
    float viewport[4] = {};
    GPU_viewport_size_get_f(viewport);
    const float line_w = std::max(1.0f, outline_thickness);

    const uint pos = GPU_vertformat_attr_add(
        immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
    immUniform2fv("viewportSize", &viewport[2]);
    immUniform1f("lineWidth", line_w);
    immUniformColor4fv(border_col);

    immBegin(GPU_PRIM_LINE_STRIP, ARRAY_SIZE(poly) + 1);
    for (const float2 &pt : poly) {
      immVertex2f(pos, pt.x, pt.y);
    }
    immVertex2f(pos, poly[0].x, poly[0].y);
    immEnd();


    immUnbindProgram();
  }

  GPU_blend(GPU_BLEND_NONE);
}

void node_socket_draw(bNodeSocket *sock, const rcti *rect, const float color[4], float scale)
{
  const float radius = NODE_SOCKSIZE * scale;
  const float2 center = {BLI_rcti_cent_x_fl(rect), BLI_rcti_cent_y_fl(rect)};
  const rctf draw_rect = {
      center.x - radius,
      center.x + radius,
      center.y - radius,
      center.y + radius,
  };

  ColorTheme4f outline_color;
  node_socket_outline_color_get(sock->flag & SELECT, sock->type, outline_color);

  if (sock != nullptr && is_task_exec_socket(*sock)) {
    draw_task_exec_socket(center,
                          radius,
                          color,
                          outline_color,
                          NODE_SOCKET_OUTLINE * scale,
                          sock->is_directly_linked(),
                          (sock->flag & SELECT) != 0);
    return;
  }

  node_draw_nodesocket(&draw_rect,
                       color,
                       outline_color,
                       NODE_SOCKET_OUTLINE * scale,
                       sock->display_shape,
                       1.0 / scale);
}

/** Some elements of the node UI are hidden, when they get too small. */
#define NODE_TREE_SCALE_SMALL 0.2f

/** The node tree scales both with the view and with the UI. */
static float node_tree_view_scale(const SpaceNode &snode)
{
  return (1.0f / snode.runtime->aspect) * UI_SCALE_FAC;
}

/* Some elements of the node tree like labels or node sockets are hardly visible when zoomed
 * out and can slow down the drawing quite a bit.
 * This function can be used to check if it's worth to draw those details and return
 * early. */
static bool draw_node_details(const SpaceNode &snode)
{
  return node_tree_view_scale(snode) > NODE_TREE_SCALE_SMALL * UI_INV_SCALE_FAC;
}

static void node_draw_preview_background(rctf *rect)
{
  GPUVertFormat *format = immVertexFormat();
  uint pos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);

  immBindBuiltinProgram(GPU_SHADER_2D_CHECKER);

  /* Drawing the checkerboard. */
  const float checker_dark = UI_ALPHA_CHECKER_DARK / 255.0f;
  const float checker_light = UI_ALPHA_CHECKER_LIGHT / 255.0f;
  immUniform4f("color1", checker_dark, checker_dark, checker_dark, 1.0f);
  immUniform4f("color2", checker_light, checker_light, checker_light, 1.0f);
  immUniform1i("size", 8);
  immRectf(pos, rect->xmin, rect->ymin, rect->xmax, rect->ymax);
  immUnbindProgram();
}

/* Not a callback. */
static void node_draw_preview(const Scene *scene,
                              const ImBuf *preview,
                              const rctf *prv,
                              const bool stretch = false,
                              const bool show_image_outline = false)
{
  float xrect = BLI_rctf_size_x(prv);
  float yrect = BLI_rctf_size_y(prv);
  float xscale = xrect / float(preview->x);
  float yscale = yrect / float(preview->y);
  float zoom_x = xscale;
  float zoom_y = yscale;

  rctf draw_rect = *prv;
  if (!stretch) {
    /* Uniform scale and offset (Fit / Canvas Size). */
    if (xscale < yscale) {
      float offset = 0.5f * (yrect - float(preview->y) * xscale);
      draw_rect.ymin += offset;
      draw_rect.ymax -= offset;
      zoom_x = zoom_y = xscale;
    }
    else {
      float offset = 0.5f * (xrect - float(preview->x) * yscale);
      draw_rect.xmin += offset;
      draw_rect.xmax -= offset;
      zoom_x = zoom_y = yscale;
    }
  }

  node_draw_preview_background(&draw_rect);

  GPU_blend(GPU_BLEND_ALPHA);
  /* Pre-multiply graphics. */
  GPU_blend(GPU_BLEND_ALPHA);

  ED_draw_imbuf(preview,
                draw_rect.xmin,
                draw_rect.ymin,
                false,
                &scene->view_settings,
                &scene->display_settings,
                zoom_x,
                zoom_y);

  GPU_blend(GPU_BLEND_NONE);

  if (show_image_outline) {
    draw_image_preview_outline(*preview, draw_rect);
    return;
  }

  float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  draw_roundbox_corner_set(ui::CNR_ALL);
  const float outline_width = 1.0f;
  draw_rect.xmin -= outline_width;
  draw_rect.xmax += outline_width;
  draw_rect.ymin -= outline_width;
  draw_rect.ymax += outline_width;
  ui::draw_roundbox_4fv(&draw_rect, false, BASIS_RAD / 2, black);
}

static bool node_is_image_process_viewer(const bNode &node)
{
  return node.is_type("ImageNodeViewer"_ustr);
}

static const ImBuf *node_image_preview_ibuf(TreeDrawContext &tree_draw_ctx, const bNode &node)
{
  const nodes::eval_log::NodeTreeLog *tree_log = tree_draw_ctx.tree_logs.get_main_tree_log(node);
  if (tree_log == nullptr) {
    return nullptr;
  }
  const nodes::eval_log::NodeLog *node_log = tree_log->find_node_log(node.identifier);
  if (node_log == nullptr) {
    return nullptr;
  }
  return node_log->image_preview;
}

/* GTE Python add-on draws each Viewer thumbnail inside the node body (POST_VIEW overlay). */
static void node_draw_image_viewer_body_preview(const bContext &C,
                                                TreeDrawContext &tree_draw_ctx,
                                                const SpaceNode &snode,
                                                const bNode &node,
                                                const ui::Block &block)
{
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) ||
      !(snode.overlay.flag & SN_OVERLAY_SHOW_PREVIEWS))
  {
    return;
  }
  if (!(node.flag & NODE_PREVIEW) || node.is_muted()) {
    return;
  }
  const ImBuf *preview = node_image_preview_ibuf(tree_draw_ctx, node);
  if (preview == nullptr || !(preview->x > 0 && preview->y > 0)) {
    return;
  }

  rctf preview_rect;
  if (ui::block_last_roundbox_rect_get(&block, &preview_rect)) {
    /* Align strictly inside the layout.box() roundbox border (node_draw_preview adds 1px outline). */
    const float inset = 1.0f;
    preview_rect.xmin += inset;
    preview_rect.xmax -= inset;
    preview_rect.ymin += inset;
    preview_rect.ymax -= inset;
  }
  else {
    const rctf &rct = node.runtime->draw_bounds;
    const float padding = 5.0f * UI_SCALE_FAC;
    const float top_controls = NODE_DY + UI_UNIT_Y + 2.0f * padding;
    preview_rect.xmin = rct.xmin + NODE_DYS;
    preview_rect.xmax = rct.xmax - NODE_DYS;
    preview_rect.ymax = rct.ymax - top_controls;
    preview_rect.ymin = rct.ymin + NODE_DY + padding;
  }
  if (BLI_rctf_size_x(&preview_rect) < 16.0f || BLI_rctf_size_y(&preview_rect) < 16.0f) {
    return;
  }

  const bool stretch = node.custom2 == int(nodes::ImagePreviewMode::Stretch);
  node_draw_preview(CTX_data_scene(&C), preview, &preview_rect, stretch, true);
}

/* Common handle function for operator buttons that need to select the node first. */
static void node_toggle_button_cb(bContext *C, void *node_argv, void *op_argv)
{
  SpaceNode &snode = *CTX_wm_space_node(C);
  bNodeTree &node_tree = *snode.edittree;
  bNode &node = *node_tree.node_by_id(POINTER_AS_INT(node_argv));
  const char *opname = static_cast<const char *>(op_argv);

  /* Select & activate only the button's node. */
  node_select_single(*C, node);

  WM_operator_name_call(C, opname, wm::OpCallContext::InvokeDefault, nullptr, nullptr);
}

static void node_draw_shadow(const SpaceNode &snode,
                             const bNode &node,
                             const float radius,
                             const float alpha)
{
  const rctf &rct = node.runtime->draw_bounds;
  draw_roundbox_corner_set(ui::CNR_ALL);

  const float shadow_width = 0.4f * U.widget_unit;
  const float shadow_alpha = 0.2f * alpha;

  ui::draw_dropshadow(&rct, radius, shadow_width, snode.runtime->aspect, shadow_alpha);

  /* Outline emphasis. Slight darkening _inside_ the outline. */
  const float color[4] = {0.0f, 0.0f, 0.0f, 0.4f};
  rctf rect{};
  rect.xmin = rct.xmin - 0.5f;
  rect.xmax = rct.xmax + 0.5f;
  rect.ymin = rct.ymin - 0.5f;
  rect.ymax = rct.ymax + 0.5f;
  ui::draw_roundbox_4fv(&rect, false, radius + 0.5f, color);
}

/* Node groups draw two "copies" of the node body underneath, just narrower and dimmer. */
static void node_draw_node_group_indicator(const SpaceNode &snode,
                                           const bNode &node,
                                           const rctf &rect,
                                           const float radius,
                                           const float color[4])
{
  if (node.type_legacy != NODE_GROUP) {
    return;
  }

  /* How far it extends down and narrows. */
  const bool is_selected = node.is_selected();
  const bool is_collapsed = node.flag & NODE_COLLAPSED;
  const float offset_x = 3.6f * UI_SCALE_FAC;
  const float offset_y = 2.4f * UI_SCALE_FAC;
  const float shadow_width = 0.2f * U.widget_unit;
  const float shadow_alpha = is_selected ? 0.4f : 0.2f;
  const float dim_collapsed = is_collapsed ? 0.2f : 0.0f;

  const float outline_width = is_selected ? 1.0f : 0.5f;
  float outline_color[4];
  ui::theme::get_color_4fv(TH_NODE_OUTLINE, outline_color);

  if (is_selected) {
    ui::theme::get_color_4fv((node.flag & NODE_ACTIVE) ? TH_ACTIVE : TH_SELECT, outline_color);
  }

  ui::draw_roundbox_corner_set(ui::CNR_BOTTOM_LEFT | ui::CNR_BOTTOM_RIGHT);

  /* Start with the last copy. */
  {
    const rctf rect_group_front = {
        rect.xmin + offset_x * 4,
        rect.xmax - offset_x * 4,
        rect.ymin - (offset_y * 2) - U.pixelsize,
        rect.ymin - offset_y + (U.pixelsize * 2),
    };

    const rctf rect_group_front_shadow = {
        rect_group_front.xmin + outline_width,
        rect_group_front.xmax - outline_width,
        rect_group_front.ymin + outline_width,
        rect_group_front.ymax - outline_width,
    };

    ui::draw_dropshadow(&rect_group_front_shadow,
                        radius + outline_width,
                        shadow_width,
                        snode.runtime->aspect,
                        shadow_alpha);

    /* Use the node color (or header color when collapsed) but slightly darker. */
    float fill_color_front[4], outline_color_front[4];
    copy_v4_v4(fill_color_front, color);
    mul_v3_fl(fill_color_front, 0.8f - dim_collapsed);

    copy_v4_v4(outline_color_front, outline_color);
    mul_v3_fl(outline_color_front, (is_selected ? 0.5f : 1.0f) - dim_collapsed);

    ui::draw_roundbox_4fv_ex(&rect_group_front,
                             fill_color_front,
                             nullptr,
                             0.0f,
                             outline_color_front,
                             outline_width,
                             radius);
  }

  /* Draw the first copy in the front. */
  {
    const rctf rect_group_back = {
        rect.xmin + offset_x * 2,
        rect.xmax - offset_x * 2,
        rect.ymin - offset_y - U.pixelsize,
        rect.ymin + (U.pixelsize * 2),
    };

    const rctf rect_group_back_shadow = {
        rect_group_back.xmin + outline_width,
        rect_group_back.xmax - outline_width,
        rect_group_back.ymin + outline_width,
        rect_group_back.ymax - outline_width,
    };

    ui::draw_dropshadow(&rect_group_back_shadow,
                        radius + outline_width,
                        shadow_width,
                        snode.runtime->aspect,
                        shadow_alpha);

    float fill_color_back[4], outline_color_back[4];
    copy_v4_v4(fill_color_back, color);
    mul_v3_fl(fill_color_back, 0.9f - dim_collapsed);

    copy_v4_v4(outline_color_back, outline_color);
    mul_v3_fl(outline_color_back, (is_selected ? 0.7f : 1.1f) - dim_collapsed);

    ui::draw_roundbox_4fv_ex(&rect_group_back,
                             fill_color_back,
                             nullptr,
                             0.0f,
                             outline_color_back,
                             outline_width,
                             radius);
  }
}

static void node_draw_socket(const bContext &C,
                             const bNodeTree &ntree,
                             const bNode &node,
                             PointerRNA &node_ptr,
                             ui::Block &block,
                             const bNodeSocket &sock,
                             const float outline_thickness,
                             const bool selected,
                             const float aspect)
{
  const float half_width = NODE_SOCKSIZE;

  const bool multi_socket = (sock.flag & SOCK_MULTI_INPUT) && !(node.flag & NODE_COLLAPSED);
  float half_height = multi_socket ? node_socket_calculate_height(sock) : half_width;

  ColorTheme4f socket_color;
  ColorTheme4f outline_color;
  node_socket_color_get(C, ntree, node_ptr, sock, socket_color);
  node_socket_outline_color_get(selected, sock.type, outline_color);

  const float2 socket_location = sock.runtime->location;

  const rctf rect = {
      socket_location.x - half_width,
      socket_location.x + half_width,
      socket_location.y - half_height,
      socket_location.y + half_height,
  };

  node_draw_nodesocket(
      &rect, socket_color, outline_color, outline_thickness, sock.display_shape, aspect);

  node_socket_tooltip_set(
      block, sock.index_in_tree(), socket_location, float2(2.0f * half_width, 2.0f * half_height));
}

static void node_draw_sockets(const bContext &C,
                              ui::Block &block,
                              const SpaceNode &snode,
                              const bNodeTree &ntree,
                              const bNode &node)
{
  if (!draw_node_details(snode)) {
    return;
  }

  if (node.input_sockets().is_empty() && node.output_sockets().is_empty()) {
    return;
  }

  PointerRNA nodeptr = RNA_pointer_create_discrete(
      const_cast<ID *>(&ntree.id), RNA_Node, const_cast<bNode *>(&node));

  const float outline_thickness = NODE_SOCKET_OUTLINE;
  bool has_task_exec = false;

  nodesocket_batch_start();
  /* Input sockets. */
  for (const bNodeSocket *sock : node.input_sockets()) {
    if (!sock->is_icon_visible()) {
      continue;
    }
    if (is_task_exec_socket(*sock)) {
      has_task_exec = true;
      node_socket_tooltip_set(block,
                              sock->index_in_tree(),
                              sock->runtime->location,
                              float2(2.0f * NODE_SOCKSIZE, 2.0f * NODE_SOCKSIZE));
      continue;
    }
    const bool selected = (sock->flag & SELECT);
    node_draw_socket(
        C, ntree, node, nodeptr, block, *sock, outline_thickness, selected, snode.runtime->aspect);
  }

  /* Output sockets. */
  for (const bNodeSocket *sock : node.output_sockets()) {
    if (!sock->is_icon_visible()) {
      continue;
    }
    if (is_task_exec_socket(*sock)) {
      has_task_exec = true;
      node_socket_tooltip_set(block,
                              sock->index_in_tree(),
                              sock->runtime->location,
                              float2(2.0f * NODE_SOCKSIZE, 2.0f * NODE_SOCKSIZE));
      continue;
    }
    const bool selected = (sock->flag & SELECT);
    node_draw_socket(
        C, ntree, node, nodeptr, block, *sock, outline_thickness, selected, snode.runtime->aspect);
  }
  nodesocket_batch_end();

  if (has_task_exec) {
    auto draw_exec_list = [&](const Span<const bNodeSocket *> sockets) {
      for (const bNodeSocket *sock : sockets) {
        if (!sock->is_icon_visible() || !is_task_exec_socket(*sock)) {
          continue;
        }
        const bool selected = (sock->flag & SELECT) != 0;
        ColorTheme4f socket_color;
        ColorTheme4f outline_color;
        node_socket_color_get(C, ntree, nodeptr, *sock, socket_color);
        node_socket_outline_color_get(selected, sock->type, outline_color);
        draw_task_exec_socket(sock->runtime->location,
                              NODE_SOCKSIZE,
                              socket_color,
                              outline_color,
                              outline_thickness,
                              sock->is_directly_linked(),
                              selected);
      }
    };
    draw_exec_list(node.input_sockets());
    draw_exec_list(node.output_sockets());
  }
}

static void node_panel_toggle_button_cb(bContext *C, void *panel_state_argv, void *ntree_argv)
{
  Main *bmain = CTX_data_main(C);
  bNodePanelState *panel_state = static_cast<bNodePanelState *>(panel_state_argv);
  bNodeTree *ntree = static_cast<bNodeTree *>(ntree_argv);

  panel_state->flag ^= NODE_PANEL_COLLAPSED;

  BKE_main_ensure_invariants(*bmain, ntree->id);
}

/* Draw panel backgrounds first, so other node elements can be rendered on top. */
static void node_draw_panels_background(const bNode &node)
{
  BLI_assert(is_node_panels_supported(node));

  float panel_color[4];
  ui::theme::get_color_4fv(TH_PANEL_SUB_BACK, panel_color);
  /* Increase contrast in nodes a bit. */
  panel_color[3] *= 1.5f;
  const rctf &draw_bounds = node.runtime->draw_bounds;

  const nodes::PanelDeclaration *final_panel_decl = nullptr;

  const nodes::NodeDeclaration &node_decl = *node.declaration();
  for (const int panel_i : node_decl.panels.index_range()) {
    const nodes::PanelDeclaration &panel_decl = *node_decl.panels[panel_i];
    const bke::bNodePanelRuntime &panel_runtime = node.runtime->panels[panel_i];
    if (!panel_runtime.content_extent.has_value()) {
      continue;
    }
    const rctf content_rect = {draw_bounds.xmin,
                               draw_bounds.xmax,
                               panel_runtime.content_extent->min_y,
                               panel_runtime.content_extent->max_y};
    ui::draw_roundbox_corner_set(ui::CNR_NONE);
    ui::draw_roundbox_4fv(&content_rect, true, BASIS_RAD, panel_color);
    if (panel_runtime.content_extent->fill_node_end) {
      final_panel_decl = &panel_decl;
    }
  }
  if (final_panel_decl) {
    const bke::bNodePanelRuntime &final_panel_runtime =
        node.runtime->panels[final_panel_decl->index];
    const rctf content_rect = {draw_bounds.xmin,
                               draw_bounds.xmax,
                               draw_bounds.ymin,
                               final_panel_runtime.content_extent->min_y};
    ui::draw_roundbox_corner_set(ui::CNR_BOTTOM_RIGHT | ui::CNR_BOTTOM_LEFT);
    const int repeats = final_panel_decl->depth() + 1;
    for ([[maybe_unused]] const int i : IndexRange(repeats)) {
      ui::draw_roundbox_4fv(&content_rect, true, BASIS_RAD, panel_color);
    }
  }
}

/**
 * Note that this is different from #panel_has_input_affecting_node_output in how it treats output
 * sockets. Within the node UI, the panel should not be grayed out if it has an output socket.
 * However, the sidebar only shows inputs, so output sockets should be ignored.
 */
static bool panel_has_only_inactive_inputs(const bNode &node,
                                           const nodes::PanelDeclaration &panel_decl)
{
  if (panel_has_only_layouts(panel_decl)) {
    return false;
  }
  for (const nodes::ItemDeclaration *item_decl : panel_decl.items) {
    if (const auto *socket_decl = dynamic_cast<const nodes::SocketDeclaration *>(item_decl)) {
      if (socket_decl->in_out == SOCK_OUT) {
        return false;
      }
      const bNodeSocket *socket = socket_by_decl_or_null(node, *socket_decl);
      if (socket == nullptr) {
        continue;
      }
      if (!socket->is_inactive()) {
        return false;
      }
    }
    else if (const auto *sub_panel_decl = dynamic_cast<const nodes::PanelDeclaration *>(item_decl))
    {
      if (!panel_has_only_inactive_inputs(node, *sub_panel_decl)) {
        return false;
      }
    }
  }
  return true;
}

static void node_draw_panels(bNodeTree &ntree, const bNode &node, ui::Block &block)
{
  BLI_assert(is_node_panels_supported(node));
  const rctf &draw_bounds = node.runtime->draw_bounds;

  const nodes::NodeDeclaration &node_decl = *node.declaration();
  for (const int panel_i : node_decl.panels.index_range()) {
    if (panel_i >= node.runtime->panels.size() || node.panel_states_array == nullptr ||
        panel_i >= node.num_panel_states)
    {
      continue;
    }
    const nodes::PanelDeclaration &panel_decl = *node_decl.panels[panel_i];
    const bke::bNodePanelRuntime &panel_runtime = node.runtime->panels[panel_i];
    bNodeSocket *input_socket = panel_runtime.input_socket;
    const bNodePanelState &panel_state = node.panel_states_array[panel_i];
    if (!panel_runtime.header_center_y.has_value()) {
      continue;
    }
    const bool only_inactive_inputs = panel_has_only_inactive_inputs(node, panel_decl);
    const bool panel_is_inactive = node.is_muted() || only_inactive_inputs;

    const rctf header_rect = {draw_bounds.xmin,
                              draw_bounds.xmax,
                              *panel_runtime.header_center_y - NODE_DYS,
                              *panel_runtime.header_center_y + NODE_DYS};
    block_emboss_set(&block, ui::EmbossType::None);

    /* Invisible button covering the entire header for collapsing/expanding. */
    const int header_but_margin = NODE_MARGIN_X / 3;
    ui::Button *toggle_action_but = uiDefIconBut(
        &block,
        ui::ButtonType::ButToggle,
        ICON_NONE,
        header_rect.xmin + header_but_margin,
        header_rect.ymin,
        std::max(int(header_rect.xmax - header_rect.xmin - 2 * header_but_margin), 0),
        header_rect.ymax - header_rect.ymin,
        nullptr,
        0.0f,
        0.0f,
        !panel_decl.description.empty() ? TIP_(panel_decl.description.c_str()) : "");
    button_flag_disable(toggle_action_but, ui::BUT_UNDO);
    button_func_pushed_state_set(toggle_action_but, [&panel_state](const ui::Button &) {
      return panel_state.is_collapsed();
    });
    button_func_set(toggle_action_but,
                    node_panel_toggle_button_cb,
                    const_cast<bNodePanelState *>(&panel_state),
                    &ntree);

    /* Collapse/expand icon. */
    const int but_size = U.widget_unit * 0.8f;
    const int but_padding = NODE_MARGIN_X / 4;
    int offsetx = draw_bounds.xmin + (NODE_MARGIN_X / 3);
    uiDefIconBut(&block,
                 ui::ButtonType::Label,
                 panel_state.is_collapsed() ? ICON_RIGHTARROW : ICON_DOWNARROW_HLT,
                 offsetx,
                 *panel_runtime.header_center_y - but_size / 2,
                 but_size,
                 but_size,
                 nullptr,
                 0.0f,
                 0.0f,
                 "");
    offsetx += but_size + but_padding;

    block_emboss_set(&block, ui::EmbossType::Emboss);

    /* Panel toggle. */
    if (input_socket && !input_socket->is_logically_linked()) {
      PointerRNA socket_ptr = RNA_pointer_create_discrete(&ntree.id, RNA_NodeSocket, input_socket);
      ui::Button *panel_toggle_but = uiDefButR(&block,
                                               ui::ButtonType::Checkbox,
                                               "",
                                               offsetx,
                                               int(*panel_runtime.header_center_y - NODE_DYS),
                                               UI_UNIT_X,
                                               NODE_DY,
                                               &socket_ptr,
                                               "default_value",
                                               0,
                                               0,
                                               0,
                                               "");
      button_func_tooltip_custom_set(panel_toggle_but,
                                     node_socket_tooltip_from_tree_index,
                                     POINTER_FROM_INT(input_socket->index_in_tree()),
                                     nullptr);
      if (panel_is_inactive) {
        button_flag_enable(panel_toggle_but, ui::BUT_INACTIVE);
      }
      offsetx += UI_UNIT_X;
    }

    /* Panel label. */
    const char *panel_translation_context = (panel_decl.translation_context.has_value() ?
                                                 panel_decl.translation_context->c_str() :
                                                 nullptr);
    const float left_padding = (input_socket == nullptr) ? 40.0f : 60.0f;
    ui::Button *label_but = uiDefBut(
        &block,
        ui::ButtonType::Label,
        CTX_IFACE_(panel_translation_context, panel_decl.name.ref()),
        offsetx,
        int(*panel_runtime.header_center_y - NODE_DYS),
        short(draw_bounds.xmax - draw_bounds.xmin - (left_padding * UI_SCALE_FAC)),
        NODE_DY,
        nullptr,
        0,
        0,
        "");

    if (panel_is_inactive) {
      button_flag_enable(label_but, ui::BUT_INACTIVE);
    }
  }
}

template<typename WarningsRange>
static nodes::NodeWarningType node_error_highest_priority(const WarningsRange &warnings)
{
  int highest_priority = 0;
  nodes::NodeWarningType highest_priority_type = nodes::NodeWarningType::Info;
  for (const auto &warning : warnings) {
    const int priority = node_warning_type_severity(warning.type);
    if (priority > highest_priority) {
      highest_priority = priority;
      highest_priority_type = warning.type;
    }
  }
  return highest_priority_type;
}

static std::string node_errors_tooltip_fn(const Span<nodes::NodeWarning> warnings)
{
  std::string complete_string;

  for (const nodes::NodeWarning &warning : warnings.drop_back(1)) {
    complete_string += warning.message;
    /* Adding the period is not ideal for multi-line messages, but it is consistent
     * with other tooltip implementations in Blender, so it is added here. */
    complete_string += '.';
    complete_string += '\n';
  }

  /* Let the tooltip system automatically add the last period. */
  complete_string += warnings.last().message;

  return complete_string;
}

#define NODE_HEADER_ICON_SIZE (0.8f * U.widget_unit)

static ui::Button *add_error_message_button(ui::Block &block,
                                            const rctf &rect,
                                            const int icon,
                                            float &icon_offset,
                                            const char *tooltip = nullptr)
{
  icon_offset -= NODE_HEADER_ICON_SIZE;
  block_emboss_set(&block, ui::EmbossType::None);
  ui::Button *but = uiDefIconBut(&block,
                                 ui::ButtonType::But,
                                 icon,
                                 icon_offset,
                                 rect.ymax - NODE_DY,
                                 NODE_HEADER_ICON_SIZE,
                                 UI_UNIT_Y,
                                 nullptr,
                                 0,
                                 0,
                                 tooltip);
  block_emboss_set(&block, ui::EmbossType::Emboss);
  return but;
}

static void node_add_error_message_button(const TreeDrawContext &tree_draw_ctx,
                                          const bNodeTree &ntree,
                                          const bNode &node,
                                          ui::Block &block,
                                          const rctf &rect,
                                          float &icon_offset)
{
  if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
    nodes::eval_log::NodeTreeLog *geo_tree_log = [&]() -> nodes::eval_log::NodeTreeLog * {
      const bNodeTreeZones *zones = node.owner_tree().zones();
      if (!zones) {
        return nullptr;
      }
      const bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
      if (zone && ELEM(node.identifier, zone->input_node_id, zone->output_node_id)) {
        zone = zone->parent_zone;
      }
      return tree_draw_ctx.tree_logs.get_main_tree_log(zone);
    }();

    Span<nodes::NodeWarning> warnings;
    if (geo_tree_log) {
      nodes::eval_log::NodeLog *node_log = geo_tree_log->find_node_log(node.identifier);
      if (node_log != nullptr) {
        warnings = node_log->warnings;
      }
    }
    if (warnings.is_empty()) {
      return;
    }

    const nodes::NodeWarningType display_type = node_error_highest_priority(warnings);

    ui::Button *but = add_error_message_button(
        block, rect, nodes::node_warning_type_icon(display_type), icon_offset);
    button_func_quick_tooltip_set(
        but, [warnings = Array<nodes::NodeWarning>(warnings)](const ui::Button * /*but*/) {
          return node_errors_tooltip_fn(warnings);
        });
    return;
  }
  if (ntree.type == NTREE_SHADER) {
    const VectorSet<nodes::NodeWarning> *errors = tree_draw_ctx.shader_node_errors.lookup_ptr(
        node.identifier);
    if (!errors) {
      return;
    }
    if (errors->is_empty()) {
      return;
    }
    const nodes::NodeWarningType display_type = node_error_highest_priority(*errors);
    ui::Button *but = add_error_message_button(
        block, rect, nodes::node_warning_type_icon(display_type), icon_offset);
    button_func_quick_tooltip_set(but, [errors = *errors](const ui::Button * /*but*/) {
      Vector<std::string> tooltip_lines;
      for (const nodes::NodeWarning &error : errors) {
        std::string message = error.message;
        if (message.empty()) {
          continue;
        }
        if (!message.ends_with(".")) {
          message += ".";
        }
        tooltip_lines.append(std::move(message));
      }
      return fmt::format("{}", fmt::join(tooltip_lines, "\n"));
    });
  }
}

static nodes::eval_log::NodeTreeLog *node_get_timing_tree_log(
    const TreeDrawContext &tree_draw_ctx, const SpaceNode &snode, const bNode &node)
{
  const bNodeTree &ntree = *snode.edittree;
  const bke::bNodeTreeZones *zones = ntree.zones();
  if (!zones) {
    return tree_draw_ctx.tree_logs.get_main_tree_log(nullptr);
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
  if (zone && (zone->input_node_id == node.identifier || zone->output_node_id == node.identifier))
  {
    zone = zone->parent_zone;
  }
  nodes::eval_log::NodeTreeLog *tree_log = tree_draw_ctx.tree_logs.get_main_tree_log(zone);
  if (tree_log == nullptr && ntree.type == NTREE_IMAGE && zone != nullptr) {
    tree_log = tree_draw_ctx.tree_logs.get_main_tree_log(nullptr);
  }
  return tree_log;
}

static std::optional<std::chrono::nanoseconds> node_get_execution_time(
    const TreeDrawContext &tree_draw_ctx, const SpaceNode &snode, const bNode &node)
{
  const bNodeTree &ntree = *snode.edittree;
  if (!ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
    return std::nullopt;
  }

  nodes::eval_log::NodeTreeLog *tree_log = node_get_timing_tree_log(tree_draw_ctx, snode, node);

  if (tree_log == nullptr) {
    return std::nullopt;
  }
  const auto displayed_time = [&](const nodes::eval_log::NodeLog &log) {
    if (ntree.type == NTREE_IMAGE && log.gpu_time && !log.from_cache) {
      return log.execution_time + *log.gpu_time;
    }
    return log.execution_time;
  };
  if (node.is_group_output()) {
    if (ntree.type == NTREE_IMAGE) {
      if ((node.flag & NODE_DO_OUTPUT) && tree_log->execution_time.count() > 0) {
        return tree_log->execution_time;
      }
      if (const nodes::eval_log::NodeLog *node_log = tree_log->find_node_log(node.identifier)) {
        return displayed_time(*node_log);
      }
      return std::nullopt;
    }
    return tree_log->execution_time;
  }
  if (node.is_type("CompositorNodeViewer"_ustr) ||
      (ntree.type != NTREE_IMAGE && node.is_type("ImageNodeViewer"_ustr)))
  {
    /* Don't display execution times on viewer nodes for consistency with Geometry Nodes. */
    return std::nullopt;
  }
  if (node.is_frame()) {
    /* Could be cached in the future if this recursive code turns out to be slow. */
    std::chrono::nanoseconds run_time{0};
    bool found_node = false;

    for (const bNode *tnode : node.direct_children_in_frame()) {
      if (tnode->is_frame() || ntree.type == NTREE_IMAGE) {
        std::optional<std::chrono::nanoseconds> sub_frame_run_time = node_get_execution_time(
            tree_draw_ctx, snode, *tnode);
        if (sub_frame_run_time.has_value()) {
          run_time += *sub_frame_run_time;
          found_node = true;
        }
      }
      else {
        if (const nodes::eval_log::NodeLog *node_log = tree_log->find_node_log(tnode->identifier))
        {
          found_node = true;
          run_time += node_log->execution_time;
        }
      }
    }
    if (found_node) {
      return run_time;
    }
    return std::nullopt;
  }
  if (const nodes::eval_log::NodeLog *node_log = tree_log->find_node_log(node.identifier)) {
    return displayed_time(*node_log);
  }
  if (ntree.type == NTREE_IMAGE) {
    if (nodes::eval_log::NodeTreeLog *root_log = tree_draw_ctx.tree_logs.get_main_tree_log(nullptr);
        root_log != nullptr && root_log != tree_log)
    {
      if (const nodes::eval_log::NodeLog *node_log = root_log->find_node_log(node.identifier)) {
        return displayed_time(*node_log);
      }
    }
  }
  return std::nullopt;
}

static std::string node_get_execution_time_label(TreeDrawContext &tree_draw_ctx,
                                                 const SpaceNode &snode,
                                                 const bNode &node)
{
  const std::optional<std::chrono::nanoseconds> exec_time = node_get_execution_time(
      tree_draw_ctx, snode, node);

  if (!exec_time.has_value()) {
    return std::string("");
  }

  if (snode.edittree->type == NTREE_IMAGE && exec_time->count() > 0) {
    return exec_time->count() < 10000 ? std::string("< 0.01 ms") :
                                        fmt::format("{:.2f} ms", double(exec_time->count()) * 1e-6);
  }

  const uint64_t exec_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(*exec_time).count();

  /* Don't show time if execution time is 0 microseconds. */
  if (exec_time_us == 0) {
    return std::string("-");
  }
  if (exec_time_us < 100) {
    return std::string("< 0.1 ms");
  }

  int precision = 0;
  /* Show decimal if value is below 1ms */
  if (exec_time_us < 1000) {
    precision = 2;
  }
  else if (exec_time_us < 10000) {
    precision = 1;
  }

  std::stringstream stream;
  stream << std::fixed << std::setprecision(precision) << (exec_time_us / 1000.0f);
  return stream.str() + " ms";
}

struct NamedAttributeTooltipArg {
  Map<StringRefNull, nodes::eval_log::NamedAttributeUsage> usage_by_attribute;
};

static std::string named_attribute_tooltip(bContext * /*C*/, void *argN, const StringRef /*tip*/)
{
  NamedAttributeTooltipArg &arg = *static_cast<NamedAttributeTooltipArg *>(argN);

  fmt::memory_buffer buf;
  fmt::format_to(fmt::appender(buf), "{}", TIP_("Accessed named attributes:"));
  fmt::format_to(fmt::appender(buf), "\n");

  struct NameWithUsage {
    StringRefNull name;
    nodes::eval_log::NamedAttributeUsage usage;
  };

  Vector<NameWithUsage> sorted_used_attribute;
  for (auto &&item : arg.usage_by_attribute.items()) {
    sorted_used_attribute.append({item.key, item.value});
  }
  std::ranges::sort(sorted_used_attribute, [](const NameWithUsage &a, const NameWithUsage &b) {
    return BLI_strcasecmp_natural(a.name.c_str(), b.name.c_str()) < 0;
  });

  for (const NameWithUsage &attribute : sorted_used_attribute) {
    const StringRefNull name = attribute.name;
    const nodes::eval_log::NamedAttributeUsage usage = attribute.usage;
    fmt::format_to(fmt::appender(buf), fmt::runtime(TIP_("  \u2022 \"{}\": ")), name);
    Vector<std::string> usages;
    if (flag_is_set(usage, nodes::eval_log::NamedAttributeUsage::Read)) {
      usages.append(TIP_("read"));
    }
    if (flag_is_set(usage, nodes::eval_log::NamedAttributeUsage::Write)) {
      usages.append(TIP_("write"));
    }
    if (flag_is_set(usage, nodes::eval_log::NamedAttributeUsage::Remove)) {
      usages.append(TIP_("remove"));
    }
    for (const int i : usages.index_range()) {
      fmt::format_to(fmt::appender(buf), "{}", usages[i]);
      if (i < usages.size() - 1) {
        fmt::format_to(fmt::appender(buf), ", ");
      }
    }
    fmt::format_to(fmt::appender(buf), "\n");
  }
  fmt::format_to(fmt::appender(buf), "\n");
  fmt::format_to(
      fmt::appender(buf),
      fmt::runtime(TIP_("Attributes with these names used within the group may conflict with "
                        "existing attributes")));
  return fmt::to_string(buf);
}

static NodeExtraInfoRow row_from_used_named_attribute(
    const Map<StringRefNull, nodes::eval_log::NamedAttributeUsage> &usage_by_attribute_name)
{
  const int attributes_num = usage_by_attribute_name.size();

  NodeExtraInfoRow row;
  row.text = std::to_string(attributes_num) +
             (attributes_num == 1 ? RPT_(" Named Attribute") : RPT_(" Named Attributes"));
  row.icon = ICON_SPREADSHEET;
  row.tooltip_fn = named_attribute_tooltip;
  row.tooltip_fn_arg = new NamedAttributeTooltipArg{usage_by_attribute_name};
  row.tooltip_fn_free_arg = [](void *arg) { delete static_cast<NamedAttributeTooltipArg *>(arg); };
  row.tooltip_fn_copy_arg = [](void *arg) -> void * {
    return new NamedAttributeTooltipArg(*static_cast<NamedAttributeTooltipArg *>(arg));
  };
  return row;
}

static std::optional<NodeExtraInfoRow> node_get_accessed_attributes_row(
    TreeDrawContext &tree_draw_ctx, const bNode &node)
{
  nodes::eval_log::NodeTreeLog *geo_tree_log = tree_draw_ctx.tree_logs.get_main_tree_log(node);
  if (geo_tree_log == nullptr) {
    return std::nullopt;
  }
  if (ELEM(node.type_legacy,
           GEO_NODE_STORE_NAMED_ATTRIBUTE,
           GEO_NODE_REMOVE_ATTRIBUTE,
           GEO_NODE_INPUT_NAMED_ATTRIBUTE))
  {
    /* Only show the overlay when the name is passed in from somewhere else. */
    for (const bNodeSocket *socket : node.input_sockets()) {
      if (STREQ(socket->name, "Name")) {
        if (!socket->is_directly_linked()) {
          return std::nullopt;
        }
      }
    }
  }
  geo_tree_log->ensure_used_named_attributes();
  nodes::eval_log::NodeLog *node_log = geo_tree_log->find_node_log(node.identifier);
  if (node_log == nullptr) {
    return std::nullopt;
  }
  if (node_log->used_named_attributes.is_empty()) {
    return std::nullopt;
  }
  return row_from_used_named_attribute(node_log->used_named_attributes);
}

static bool node_output_cache_ui_supported(const SpaceNode &snode, const bNode &node)
{
  if (snode.edittree == nullptr || snode.edittree->type != NTREE_GEOMETRY) {
    return false;
  }
  if (node.is_frame() || node.is_reroute() || node.is_group_input() || node.is_group_output()) {
    return false;
  }
  if (ELEM(node.type_legacy, GEO_NODE_SIMULATION_INPUT, GEO_NODE_SIMULATION_OUTPUT, GEO_NODE_VIEWER))
  {
    return false;
  }
  const bke::bNodeTreeZones *zones = snode.edittree->zones();
  if (zones) {
    const bke::bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
    if (zone && zone->input_node_id != node.identifier && zone->output_node_id != node.identifier)
    {
      return false;
    }
    if (zone && ELEM(node.identifier, zone->input_node_id, zone->output_node_id) &&
        ELEM(node.type_legacy, GEO_NODE_SIMULATION_INPUT, GEO_NODE_SIMULATION_OUTPUT))
    {
      return false;
    }
  }
  return true;
}

static std::optional<NodeExtraInfoRow> node_get_execution_time_label_row(
    TreeDrawContext &tree_draw_ctx, const SpaceNode &snode, const bNode &node)
{
  NodeExtraInfoRow row;
  row.text = node_get_execution_time_label(tree_draw_ctx, snode, node);
  const bool cache_supported = node_output_cache_ui_supported(snode, node);
  if (row.text.empty() && !cache_supported) {
    return std::nullopt;
  }
  if (row.text.empty()) {
    row.text = "-";
  }

  const bool cache_active = cache_supported && ((node.flag & NODE_OUTPUT_CACHE) != 0);
  row.cache_toggle = cache_supported;
  row.cache_active = cache_active;
  row.icon = ICON_FREEZE;
  if (cache_supported) {
    if (cache_active) {
      row.tooltip = TIP_(
          "Output cache is on. Time is the first complete cook. Click the snowflake to disable "
          "caching and free the stored data. Ctrl-click to toggle without a confirmation.");
    }
    else {
      row.tooltip = TIP_(
          "Output cache is off (default). Click the snowflake to cache this node's output in "
          "memory so unchanged cooks are skipped. Uses extra RAM. Ctrl-click to toggle without "
          "a confirmation.");
    }
    const std::string node_name = node.name;
    row.set_execute_fn = [node_name](ui::Button &but) {
      wmOperatorType *ot = WM_operatortype_find("NODE_OT_output_cache_toggle", false);
      if (ot == nullptr) {
        return;
      }
      button_operator_set(&but, ot, wm::OpCallContext::InvokeDefault);
      PointerRNA *opptr = button_operator_ptr_ensure(&but);
      opptr->data = bke::idprop::create_group("wmOperatorProperties").release();
      RNA_string_set(opptr, "node_name", node_name.c_str());
    };
  }
  else {
    row.icon = ICON_PREVIEW_RANGE;
    row.tooltip = TIP_(
        "The execution time from the node tree's latest evaluation. For frame and group "
        "nodes, the time for all sub-nodes. Field nodes are lazy: their real cost is "
        "included in the geometry node that evaluates them (for example Debug or Viewer)");
  }
  return row;
}

static void node_get_compositor_extra_info(TreeDrawContext &tree_draw_ctx,
                                           const SpaceNode &snode,
                                           const bNode &node,
                                           Vector<NodeExtraInfoRow> &rows)
{
  if (snode.overlay.flag & SN_OVERLAY_SHOW_TIMINGS) {
    std::optional<NodeExtraInfoRow> row = node_get_execution_time_label_row(
        tree_draw_ctx, snode, node);
    if (row.has_value()) {
      if (snode.edittree->type == NTREE_IMAGE) {
        row->tooltip = TIP_(
            "Cumulative CPU and GPU time for this node. Overlapping work is counted twice, "
            "so node times may not add up to the elapsed evaluation time");
      }
      rows.append(std::move(*row));
    }
  }
}

/**
 * Reconstruct the name Blender would show if the node had no custom label.
 *
 * Nodes with a #labelfunc (Math, Compare, Group, …) only put the dynamic part
 * in the header, so compose `Type > dynamic` to keep the type visible.
 */
static std::string node_original_label(const bNodeTree &ntree, const bNode &node)
{
  const std::string type_name = IFACE_(node.typeinfo->ui_name);
  if (node.typeinfo->labelfunc) {
    char label_buffer[MAX_NAME];
    node.typeinfo->labelfunc(&ntree, &node, MutableCStr(label_buffer));
    if (label_buffer[0] != '\0' && !STREQ(label_buffer, type_name.c_str())) {
      return fmt::format("{} > {}", type_name, label_buffer);
    }
  }
  return type_name;
}

static void node_add_original_label_extra_info(const SpaceNode &snode,
                                               const bNode &node,
                                               Vector<NodeExtraInfoRow> &rows)
{
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_ORIGINAL_LABELS)) {
    return;
  }
  /* Frames / reroutes already expose their identity differently. */
  if (node.is_frame() || node.is_reroute()) {
    return;
  }
  if (node.label[0] == '\0') {
    return;
  }

  std::string original = node_original_label(*snode.edittree, node);
  if (original == node.label) {
    return;
  }

  NodeExtraInfoRow row;
  row.text = std::move(original);
  row.icon = ICON_NODE;
  row.tooltip = TIP_("Original node type, hidden because a custom label is set");
  /* Inserted first so the type name sits closest to the header; timings stack above. */
  rows.append(std::move(row));
}

static Vector<NodeExtraInfoRow> node_get_extra_info(const bContext &C,
                                                    TreeDrawContext &tree_draw_ctx,
                                                    const SpaceNode &snode,
                                                    const bNode &node)
{
  Vector<NodeExtraInfoRow> rows;

  /* First row: original type. Extra-info items added below (timings, attributes, …)
   * draw higher up, so they cannot overlap this label. */
  node_add_original_label_extra_info(snode, node, rows);

  if (node.typeinfo->get_extra_info) {
    nodes::NodeExtraInfoParams params{rows, *snode.edittree, node, C};
    node.typeinfo->get_extra_info(params);
  }

  if (node.typeinfo->deprecation_notice) {
    NodeExtraInfoRow row;
    row.text = IFACE_("Deprecated");
    row.icon = ICON_STATUS_INFO;
    row.tooltip = TIP_(node.typeinfo->deprecation_notice);
    rows.append(std::move(row));
  }

  if (snode.edittree->type == NTREE_COMPOSIT || snode.edittree->type == NTREE_IMAGE) {
    /* Compositor and Image Process: timings overlay (same marker style as Geometry Nodes). */
    node_get_compositor_extra_info(tree_draw_ctx, snode, node, rows);
    return rows;
  }

  if (snode.edittree->type == NTREE_TASK) {
    if ((snode.overlay.flag & SN_OVERLAY_SHOW_TIMINGS) && !node.is_frame() && !node.is_reroute() &&
        node.runtime && node.runtime->task_elapsed_ms >= 0.0f)
    {
      const float ms = node.runtime->task_elapsed_ms;
      NodeExtraInfoRow row;
      if (ms < 0.1f) {
        row.text = "< 0.1 ms";
      }
      else if (ms < 1.0f) {
        row.text = fmt::format("{:.2f} ms", ms);
      }
      else if (ms < 10.0f) {
        row.text = fmt::format("{:.1f} ms", ms);
      }
      else if (ms < 1000.0f) {
        row.text = fmt::format("{:.0f} ms", ms);
      }
      else {
        row.text = fmt::format("{:.2f} s", ms * 0.001f);
      }
      row.icon = ICON_PREVIEW_RANGE;
      row.tooltip = TIP_("The execution time from the task node's latest run");
      rows.append(std::move(row));
    }
    return rows;
  }

  if (!(snode.edittree->type == NTREE_GEOMETRY)) {
    /* Currently geometry, compositor, and image process nodes have extra info per node. */
    return rows;
  }

  if (snode.overlay.flag & SN_OVERLAY_SHOW_NAMED_ATTRIBUTES) {
    if (std::optional<NodeExtraInfoRow> row = node_get_accessed_attributes_row(tree_draw_ctx,
                                                                               node))
    {
      rows.append(std::move(*row));
    }
  }

  if (snode.overlay.flag & SN_OVERLAY_SHOW_TIMINGS &&
      (ELEM(node.typeinfo->nclass, NODE_CLASS_GEOMETRY, NODE_CLASS_GROUP, NODE_CLASS_ATTRIBUTE) ||
       /* Converter nodes like Linear Solver / Sparse Matrix Math still cook in
        * geometry_node_execute; their cost is not billed to Set Position. */
       (node.typeinfo->geometry_node_execute != nullptr) ||
       ELEM(node.type_legacy,
            NODE_FRAME,
            NODE_GROUP_OUTPUT,
            GEO_NODE_SIMULATION_OUTPUT,
            GEO_NODE_REPEAT_OUTPUT,
            GEO_NODE_FOREACH_GEOMETRY_ELEMENT_OUTPUT,
            NODE_EVALUATE_CLOSURE,
            /* Debug is NODE_CLASS_OUTPUT (viewport overlay), but it evaluates the Value
             * field onto geometry. Field-node time is billed here; hiding the overlay
             * would make that preceding field-graph cost invisible. */
            GEO_NODE_DEBUG,
            /* Same field-eval billing as Debug when Viewer samples a field. */
            GEO_NODE_VIEWER) ||
       StringRef(node.idname).startswith("GeometryNodeImport") ||
       node.is_type("GeometryNodeClosureToList"_ustr) ||
       node.is_type("GeometryNodeCombineList"_ustr) ||
       node.is_type("GeometryNodeFilterList"_ustr) ||
       node.is_type("GeometryNodeListGetItem"_ustr) ||
       node.is_type("GeometryNodeFieldToList"_ustr) ||
       node.is_type("GeometryNodeListLength"_ustr)))
  {
    std::optional<NodeExtraInfoRow> row = node_get_execution_time_label_row(
        tree_draw_ctx, snode, node);
    if (row.has_value()) {
      rows.append(std::move(*row));
    }
  }

  /* Debug-message extra-info rows used to crash here (AV at 0x1FFFFFFFF20) when the eval-log
   * NodeLog layout disagreed with this TU. They are developer-only; skip them so a node editor
   * in the user's startup file cannot take the whole process down. */

  return rows;
}

static void node_draw_extra_info_row(const bNode &node,
                                     ui::Block &block,
                                     const rctf &rect,
                                     const int row,
                                     const NodeExtraInfoRow &extra_info_row)
{
  const float but_icon_left = rect.xmin + 6.0f * UI_SCALE_FAC;
  const float but_icon_width = extra_info_row.cache_toggle ? NODE_HEADER_ICON_SIZE * 0.55f :
                                                             NODE_HEADER_ICON_SIZE * 0.8f;
  const float but_icon_right = but_icon_left + but_icon_width;

  void *tooltip_arg = extra_info_row.tooltip_fn_arg;
  if (tooltip_arg && extra_info_row.tooltip_fn_free_arg) {
    BLI_assert(extra_info_row.tooltip_fn_copy_arg);
    tooltip_arg = extra_info_row.tooltip_fn_copy_arg(tooltip_arg);
  }

  block_emboss_set(&block, ui::EmbossType::None);
  ui::Button *but_icon = uiDefIconBut(&block,
                                      ui::ButtonType::But,
                                      extra_info_row.icon,
                                      int(but_icon_left),
                                      int(rect.ymin + row * EXTRA_INFO_ROW_HEIGHT),
                                      but_icon_width,
                                      UI_UNIT_Y,
                                      nullptr,
                                      0,
                                      0,
                                      extra_info_row.tooltip);
  if (extra_info_row.set_execute_fn) {
    extra_info_row.set_execute_fn(*but_icon);
  }
  if (extra_info_row.tooltip_fn != nullptr) {
    button_func_tooltip_set(
        but_icon, extra_info_row.tooltip_fn, tooltip_arg, extra_info_row.tooltip_fn_free_arg);
  }

  const float but_text_left = but_icon_right + 6.0f * UI_SCALE_FAC;
  const float but_text_right = rect.xmax;
  const float but_text_width = but_text_right - but_text_left;

  ui::Button *but_text = uiDefBut(&block,
                                  ui::ButtonType::Label,
                                  extra_info_row.text.c_str(),
                                  int(but_text_left),
                                  int(rect.ymin + row * EXTRA_INFO_ROW_HEIGHT),
                                  short(but_text_width),
                                  NODE_DY,
                                  nullptr,
                                  0,
                                  0,
                                  extra_info_row.tooltip);
  button_drawflag_enable(but_text, ui::BUT_TEXT_LEFT);
  if (extra_info_row.cache_toggle) {
    if (extra_info_row.cache_active) {
      const uchar ice_blue[4] = {120, 200, 255, 255};
      ui::button_color_set(but_icon, ice_blue);
      ui::button_color_set(but_text, ice_blue);
    }
    else {
      const uchar white[4] = {255, 255, 255, 255};
      ui::button_color_set(but_icon, white);
      ui::button_color_set(but_text, white);
    }
  }
  if (extra_info_row.tooltip_fn != nullptr) {
    /* Don't pass tooltip free function because it's already used on the ui::Button above. */
    button_func_tooltip_set(but_text, extra_info_row.tooltip_fn, tooltip_arg, nullptr);
  }

  if (node.is_muted()) {
    button_flag_enable(but_text, ui::BUT_INACTIVE);
    button_flag_enable(but_icon, ui::BUT_INACTIVE);
  }

  block_emboss_set(&block, ui::EmbossType::Emboss);
}

static void node_draw_extra_info_panel_back(const bNode &node, const rctf &extra_info_rect)
{
  rctf panel_back_rect = extra_info_rect;

  ColorTheme4f color;
  if (node.is_muted()) {
    ui::theme::get_color_blend_4f(TH_BACK, TH_NODE, 0.2f, color);
  }
  else {
    ui::theme::get_color_blend_4f(TH_BACK, TH_NODE, 0.75f, color);
  }
  color.a -= 0.35f;

  ColorTheme4f color_outline;
  ui::theme::get_color_blend_shade_4fv(TH_BACK, TH_NODE, 0.4f, -20, color_outline);

  const float outline_width = U.pixelsize;
  BLI_rctf_pad(&panel_back_rect, outline_width, outline_width);

  ui::draw_roundbox_corner_set(ui::CNR_TOP_LEFT | ui::CNR_TOP_RIGHT);
  ui::draw_roundbox_4fv_ex(
      &panel_back_rect, color, nullptr, 0.0f, color_outline, outline_width, BASIS_RAD);
}

static void node_draw_extra_info_panel(const bContext &C,
                                       TreeDrawContext &tree_draw_ctx,
                                       const SpaceNode &snode,
                                       const bNode &node,
                                       const ImBuf *preview,
                                       ui::Block &block)
{
  const Scene *scene = CTX_data_scene(&C);
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS)) {
    return;
  }
  if (preview && !(preview->x > 0 && preview->y > 0)) {
    /* If the preview has an non-drawable size, just don't draw it. */
    preview = nullptr;
  }
  const Span<NodeExtraInfoRow> extra_info_rows =
      tree_draw_ctx.extra_info_rows_per_node[node.index()];
  if (extra_info_rows.is_empty() && !preview) {
    return;
  }

  const rctf &rct = node.runtime->draw_bounds;
  rctf extra_info_rect;

  if (node.is_frame()) {
    extra_info_rect.xmin = rct.xmin;
    extra_info_rect.xmax = rct.xmin + 95.0f * UI_SCALE_FAC;
    extra_info_rect.ymin = rct.ymin + 2.0f * UI_SCALE_FAC;
    extra_info_rect.ymax = rct.ymin + 2.0f * UI_SCALE_FAC;
  }
  else {
    const float padding = 3.0f * UI_SCALE_FAC;

    extra_info_rect.xmin = rct.xmin + padding;
    extra_info_rect.xmax = rct.xmax - padding;
    extra_info_rect.ymin = rct.ymax;
    extra_info_rect.ymax = rct.ymax + extra_info_rows.size() * EXTRA_INFO_ROW_HEIGHT;

    float preview_height = 0.0f;
    rctf preview_rect;
    if (preview) {
      const float width = BLI_rctf_size_x(&extra_info_rect);
      if (preview->x > preview->y) {
        preview_height = (width - 2.0f * padding) * float(preview->y) / float(preview->x) +
                         2.0f * padding;
        preview_rect.ymin = extra_info_rect.ymin + padding;
        preview_rect.ymax = extra_info_rect.ymin + preview_height - padding;
        preview_rect.xmin = extra_info_rect.xmin + padding;
        preview_rect.xmax = extra_info_rect.xmax - padding;
        extra_info_rect.ymax += preview_height;
      }
      else {
        preview_height = width;
        const float preview_width = (width - 2.0f * padding) * float(preview->x) /
                                        float(preview->y) +
                                    2.0f * padding;
        preview_rect.ymin = extra_info_rect.ymin + padding;
        preview_rect.ymax = extra_info_rect.ymin + preview_height - padding;
        preview_rect.xmin = extra_info_rect.xmin + padding + (width - preview_width) / 2;
        preview_rect.xmax = extra_info_rect.xmax - padding - (width - preview_width) / 2;
        extra_info_rect.ymax += preview_height;
      }
    }

    node_draw_extra_info_panel_back(node, extra_info_rect);

    if (preview) {
      node_draw_preview(scene, preview, &preview_rect);
    }

    /* Resize the rect to draw the textual infos on top of the preview. */
    extra_info_rect.ymin += preview_height;
  }

  for (int row : extra_info_rows.index_range()) {
    node_draw_extra_info_row(node, block, extra_info_rect, row, extra_info_rows[row]);
  }
}

static int node_header_type_icon(const bNodeTree &ntree, const bNode &node)
{
  /* Custom nodes (and the GTE Python replica) expose bl_icon via typeinfo->ui_icon. */
  if (node.typeinfo->ui_icon != ICON_NONE) {
    return node.typeinfo->ui_icon;
  }
  /* Image Process: compositor/function nodes reused in this tree have no ui_icon.
   * Fall back to the same theme class layers used for header color. */
  if (ntree.type != NTREE_IMAGE) {
    return ICON_NONE;
  }
  const int nclass = (node.typeinfo->ui_class == nullptr) ? node.typeinfo->nclass :
                                                            node.typeinfo->ui_class(&node);
  switch (nclass) {
    case NODE_CLASS_INPUT:
      return ICON_IMAGE_DATA;
    case NODE_CLASS_OUTPUT:
      return ICON_OUTPUT;
    case NODE_CLASS_OP_COLOR:
      return ICON_COLOR;
    case NODE_CLASS_OP_VECTOR:
      return ICON_ORIENTATION_GIMBAL;
    case NODE_CLASS_OP_FILTER:
      return ICON_FILTER;
    case NODE_CLASS_CONVERTER:
      return ICON_DRIVER_TRANSFORM;
    case NODE_CLASS_DISTORT:
      return ICON_MOD_SIMPLEDEFORM;
    case NODE_CLASS_TEXTURE:
      return ICON_TEXTURE;
    case NODE_CLASS_INTERFACE:
      return ICON_NODETREE;
    case NODE_CLASS_GEOMETRY:
      return ICON_MESH_DATA;
    case NODE_CLASS_GROUP:
      return ICON_NODETREE;
    case NODE_CLASS_LAYOUT:
      return ICON_NONE;
    default:
      return ICON_NODE;
  }
}

static short get_viewer_shortcut_icon(const bNode &node)
{
  BLI_assert(node.is_type("CompositorNodeViewer"_ustr) || node.is_type("GeometryNodeViewer"_ustr));
  switch (node.custom1) {
    case NODE_VIEWER_SHORTCUT_NONE:
      /* No change by default. */
      return node.typeinfo->ui_icon;
    case NODE_VIEWER_SHORTCUT_SLOT_1:
      return ICON_EVENT_ONEKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_2:
      return ICON_EVENT_TWOKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_3:
      return ICON_EVENT_THREEKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_4:
      return ICON_EVENT_FOURKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_5:
      return ICON_EVENT_FIVEKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_6:
      return ICON_EVENT_SIXKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_7:
      return ICON_EVENT_SEVENKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_8:
      return ICON_EVENT_EIGHTKEY;
    case NODE_VIEWER_SHORTCUT_SLOT_9:
      return ICON_EVENT_NINEKEY;
  }

  return node.typeinfo->ui_icon;
}

/* Returns true if the given node has an undefined type, a missing group node tree, or is
 * unsupported in the given node tree. */
static bool node_undefined_or_unsupported(const bNodeTree &node_tree, const bNode &node)
{
  if (node.typeinfo == &bke::NodeTypeUndefined) {
    return true;
  }

  const char *disabled_hint = nullptr;
  if (!node.typeinfo->poll(node.typeinfo, &node_tree, &disabled_hint)) {
    return true;
  }

  if (node.is_group()) {
    const ID *group_tree = node.id;
    if (group_tree == nullptr) {
      return false;
    }
    if (!ID_IS_LINKED(group_tree)) {
      return false;
    }
    if ((group_tree->tag & ID_TAG_MISSING) == 0) {
      return false;
    }
    return true;
  }
  return false;
}

static ColorTheme4f node_header_color_get(const bNodeTree &ntree,
                                          const bNode &node,
                                          const int color_id)
{
  ColorTheme4f color_header;
  /* Use node backdrop alpha for node header, blend between 0.55 - 1.0. */
  ColorTheme4f color_alpha;
  ui::theme::get_color_4fv(TH_NODE, color_alpha);
  const float alpha = 0.55f + color_alpha.a * (1.0f - 0.55f);

  /* The base color of the node header. */
  if (node_undefined_or_unsupported(ntree, node)) {
    /* Use warning color to indicate undefined types. */
    ColorTheme4f color_alert;
    ui::theme::get_color_4fv(TH_REDALERT, color_alert);
    ui::theme::get_color_blend_shade_3fv(
        TH_REDALERT, color_id, 1.0f - color_alert.a, -60, color_header);
    color_header.a = alpha;
  }
  else if ((node.flag & NODE_COLLAPSED) && (node.flag & NODE_CUSTOM_COLOR)) {
    rgba_float_args_set(color_header, node.color[0], node.color[1], node.color[2], alpha);
  }
  else {
    ui::theme::get_color_4fv(color_id, color_header);
    color_header.a = alpha;
  }

  /* Draw selected nodes fully opaque. */
  if (node.is_selected()) {
    color_header.a = 1.0f;
  }

  /* Muted nodes get a mix of the background with the node color and are drawn slightly
   * transparent so the wires inside are visible. */
  if (node.is_muted()) {
    ColorTheme4f color_background;
    ui::theme::get_color_4fv(TH_BACK, color_background);

    ui::theme::get_color_blend_alpha_4fv(
        color_header, color_background, 0.6f, -0.2f, color_header);
  }

  return color_header;
}

static void node_header_custom_tooltip(const bNodeTree &ntree, const bNode &node, ui::Button &but)
{
  button_func_tooltip_custom_set_cpp(
      but, [&node, &ntree](bContext & /*C*/, ui::TooltipData &data) {
        const std::string description = node.typeinfo->ui_description_fn ?
                                            TIP_(node.typeinfo->ui_description_fn(node)) :
                                            TIP_(node.typeinfo->ui_description);
        const bool have_description = !description.empty();
        if (have_description) {
          tooltip_text_field_add(
              data, std::move(description), "", ui::TIP_STYLE_NORMAL, ui::TIP_LC_NORMAL);
        }
        if (U.flag & USER_TOOLTIPS_PYTHON) {
          PointerRNA nodeptr = RNA_pointer_create_discrete(
              const_cast<ID *>(&ntree.id), RNA_Node, const_cast<bNode *>(&node));
          tooltip_text_field_add(data,
                                 fmt::format("Python: {}\n{}",
                                             node.idname,
                                             RNA_path_full_struct_py(&nodeptr).value_or("")),
                                 "",
                                 ui::TIP_STYLE_MONO,
                                 ui::TIP_LC_DIMMED,
                                 have_description);
        }
      });
}

static void task_status_color_get(const int8_t status, float r_col[4])
{
  switch (status) {
    case TASK_NODE_STATUS_QUEUED:
      rgba_float_args_set(r_col, 0.60f, 0.60f, 0.60f, 0.80f);
      break;
    case TASK_NODE_STATUS_RUNNING:
      rgba_float_args_set(r_col, 0.25f, 0.60f, 1.00f, 1.00f);
      break;
    case TASK_NODE_STATUS_DONE:
      rgba_float_args_set(r_col, 0.25f, 0.82f, 0.38f, 1.00f);
      break;
    case TASK_NODE_STATUS_CACHED:
      rgba_float_args_set(r_col, 0.20f, 0.82f, 0.85f, 1.00f);
      break;
    case TASK_NODE_STATUS_FAILED:
      rgba_float_args_set(r_col, 0.95f, 0.22f, 0.22f, 1.00f);
      break;
    case TASK_NODE_STATUS_PAUSED:
      rgba_float_args_set(r_col, 1.00f, 0.48f, 0.07f, 1.00f);
      break;
    case TASK_NODE_STATUS_IDLE:
    default:
      rgba_float_args_set(r_col, 0.50f, 0.50f, 0.50f, 1.00f);
      break;
  }
}

static void draw_task_dot(const float cx,
                          const float cy,
                          const float radius,
                          const float fill_col[4],
                          const float rim_col[4],
                          const float rim_width)
{
  const rctf dot_rect = {cx - radius, cx + radius, cy - radius, cy + radius};
  ui::draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_roundbox_4fv_ex(&dot_rect, fill_col, nullptr, 0.0f, rim_col, rim_width, radius);
}

static const char *task_status_label_get(const int8_t status)
{
  switch (status) {
    case TASK_NODE_STATUS_QUEUED:
      return "Queued";
    case TASK_NODE_STATUS_RUNNING:
      return "Running";
    case TASK_NODE_STATUS_DONE:
      return "Done";
    case TASK_NODE_STATUS_CACHED:
      return "Cached";
    case TASK_NODE_STATUS_FAILED:
      return "Failed";
    case TASK_NODE_STATUS_PAUSED:
      return "Paused";
    case TASK_NODE_STATUS_IDLE:
    default:
      return "Idle";
  }
}

struct TaskWorkItemDotSlot {
  int index = 0;
  float cx = 0.0f;
  float cy = 0.0f;
  int8_t status = TASK_NODE_STATUS_IDLE;
};

struct TaskWorkItemTrayLayout {
  rctf tray_rect = {};
  float dot_r = 0.0f;
  int total_count = 0;
  int done_count = 0;
  int cached_count = 0;
  int failed_count = 0;
  int hidden_count = 0;
  Vector<TaskWorkItemDotSlot> slots;
};

static TaskWorkItemTrayLayout compute_task_work_item_tray(const bNode &node)
{
  TaskWorkItemTrayLayout layout;
  if (node.runtime == nullptr || node.runtime->task_work_items.empty()) {
    return layout;
  }

  const std::string &work_items = node.runtime->task_work_items;
  const rctf &rct = node.runtime->draw_bounds;

  const float margin_x = 3.0f * UI_SCALE_FAC;
  const float tray_xmin = rct.xmin + margin_x;
  const float tray_xmax = rct.xmax - margin_x;
  const float tray_width = std::max(tray_xmax - tray_xmin, 36.0f * UI_SCALE_FAC);

  const float dot_r = 4.6f * UI_SCALE_FAC;
  const float step_x = 13.0f * UI_SCALE_FAC;
  const float step_y = 13.0f * UI_SCALE_FAC;
  const float pad_x = 9.0f * UI_SCALE_FAC;
  const float pad_top = 8.0f * UI_SCALE_FAC;
  const float pad_bottom = 6.0f * UI_SCALE_FAC;
  const float summary_row_h = 13.5f * UI_SCALE_FAC;
  const int max_rows = 4;

  const float inner_w = std::max(tray_width - 2.0f * pad_x, dot_r * 2.0f);
  const int cols = std::max(1, int(std::floor((inner_w - dot_r * 2.0f) / step_x)) + 1);
  const int max_visible = cols * max_rows;

  layout.dot_r = dot_r;
  layout.total_count = int(work_items.size());

  int visible_count = 0;
  for (int i = 0; i < layout.total_count; ++i) {
    const char ch = work_items[i];
    const int8_t st = (ch >= '0' && ch <= '6') ? int8_t(ch - '0') : int8_t(TASK_NODE_STATUS_IDLE);
    if (st == TASK_NODE_STATUS_DONE) {
      layout.done_count++;
    }
    else if (st == TASK_NODE_STATUS_CACHED) {
      layout.cached_count++;
    }
    else if (st == TASK_NODE_STATUS_FAILED) {
      layout.failed_count++;
    }
    if (i < max_visible) {
      visible_count++;
    }
  }
  layout.hidden_count = layout.total_count - visible_count;

  const int rows_drawn = std::max(1, (visible_count + cols - 1) / cols);
  const float grid_h = float(rows_drawn - 1) * step_y + 2.0f * dot_r;
  const float tray_h = pad_top + grid_h + summary_row_h + pad_bottom;

  layout.tray_rect = {tray_xmin, tray_xmin + tray_width, rct.ymin - tray_h, rct.ymin};

  const int first_row_cols = std::min(visible_count, cols);
  const float row_span_w = float(first_row_cols - 1) * step_x + 2.0f * dot_r;
  const float start_x = (rows_drawn == 1 && row_span_w < inner_w) ?
                            (tray_xmin + 0.5f * (tray_width - row_span_w) + dot_r) :
                            (tray_xmin + pad_x + dot_r);
  const float start_y = rct.ymin - pad_top - dot_r;

  layout.slots.reserve(visible_count);
  for (int i = 0; i < visible_count; ++i) {
    const int r = i / cols;
    const int c = i % cols;
    const char ch = work_items[i];
    const int8_t st = (ch >= '0' && ch <= '6') ? int8_t(ch - '0') : int8_t(TASK_NODE_STATUS_IDLE);
    layout.slots.append({i, start_x + float(c) * step_x, start_y - float(r) * step_y, st});
  }

  return layout;
}

struct TaskWorkItemTooltipArg {
  int index = 0;
  int8_t status = TASK_NODE_STATUS_IDLE;
};

static std::string task_work_item_tooltip_fn(bContext * /*C*/,
                                             void *argN,
                                             const StringRef /*tip*/)
{
  const auto &arg = *static_cast<const TaskWorkItemTooltipArg *>(argN);
  return fmt::format("{} #{} — {} ({})",
                     TIP_("Work Item"),
                     arg.index,
                     IFACE_(task_status_label_get(arg.status)),
                     TIP_("click to inspect"));
}

static void node_draw_task_work_items_buttons(const SpaceNode &snode,
                                              const bNodeTree &ntree,
                                              const bNode &node,
                                              ui::Block &block)
{
  if (ntree.type != NTREE_TASK || ELEM(node.type_legacy, NODE_FRAME, NODE_REROUTE) ||
      node.runtime == nullptr || node.runtime->task_work_items.empty())
  {
    return;
  }
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) || !draw_node_details(snode)) {
    return;
  }

  wmOperatorType *ot = WM_operatortype_find("NODE_OT_task_select_work_item", false);
  if (ot == nullptr) {
    return;
  }

  const TaskWorkItemTrayLayout tray = compute_task_work_item_tray(node);
  const float hit_r = tray.dot_r + 1.4f * UI_SCALE_FAC;
  const int hit_size = std::max(6, int(std::round(hit_r * 2.0f)));

  block_emboss_set(&block, ui::EmbossType::None);
  for (const TaskWorkItemDotSlot &slot : tray.slots) {
    ui::Button *but = uiDefBut(&block,
                               ui::ButtonType::But,
                               "",
                               int(std::round(slot.cx - hit_r)),
                               int(std::round(slot.cy - hit_r)),
                               hit_size,
                               hit_size,
                               nullptr,
                               0,
                               0,
                               nullptr);
    button_operator_set(but, ot, wm::OpCallContext::InvokeDefault);
    PointerRNA *opptr = button_operator_ptr_ensure(but);
    opptr->data = bke::idprop::create_group("wmOperatorProperties").release();
    RNA_int_set(opptr, "item_index", slot.index);
    RNA_string_set(opptr, "zone_node", node.name);

    auto *tip_arg = new TaskWorkItemTooltipArg{slot.index, slot.status};
    button_func_tooltip_set(but, task_work_item_tooltip_fn, tip_arg, [](void *arg) {
      delete static_cast<TaskWorkItemTooltipArg *>(arg);
    });
  }
  block_emboss_set(&block, ui::EmbossType::Emboss);
}

static void node_draw_task_exec_link_highlights(const SpaceNode &snode, const bNodeTree &ntree)
{
  if (ntree.type != NTREE_TASK || ntree.runtime == nullptr) {
    return;
  }
  const std::string &active_raw = ntree.runtime->task_active_link;
  const std::string &traversed_raw = ntree.runtime->task_traversed_links;
  if (active_raw.empty() && traversed_raw.empty()) {
    return;
  }
  auto parse_keys = [](const std::string &raw) {
    Set<StringRef> out;
    size_t begin = 0;
    while (begin < raw.size()) {
      size_t end = raw.find('\n', begin);
      if (end == std::string::npos) {
        end = raw.size();
      }
      if (end > begin) {
        out.add(StringRef(raw.data() + begin, int64_t(end - begin)));
      }
      begin = end + 1;
    }
    return out;
  };
  const Set<StringRef> active = parse_keys(active_raw);
  const Set<StringRef> traversed = parse_keys(traversed_raw);

  float viewport[4];
  GPU_viewport_size_get_f(viewport);
  const double now = BLI_time_now_seconds();
  const float phase = float(fmod(now * 0.42, 1.0));
  const float breath = 0.78f + 0.22f * sinf(float(now * 2.6));

  GPU_blend(GPU_BLEND_ALPHA);
  GPUVertFormat *format = immVertexFormat();
  const uint pos_attr = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
  immUniform2fv("viewportSize", &viewport[2]);

  for (const bNodeLink *link : ntree.all_links()) {
    if (bke::node_link_is_hidden(*link) || !link->fromnode || !link->tonode ||
        !link->fromsock || !link->tosock)
    {
      continue;
    }
    const std::string key = fmt::format("{}\t{}\t{}\t{}",
                                        link->fromnode->name,
                                        link->fromsock->identifier,
                                        link->tonode->name,
                                        link->tosock->identifier);
    const bool is_active = active.contains(key);
    const bool is_traversed = !is_active && traversed.contains(key);
    if (!is_active && !is_traversed) {
      continue;
    }

    std::array<float2, NODE_LINK_RESOL + 1> coords;
    node_link_bezier_points_evaluated(snode, *link, coords);

    if (is_traversed) {
      /* Subtle, calm cyan-white tint on already-visited Exec links. */
      immUniform1f("lineWidth", 2.2f * U.pixelsize);
      immUniformColor4f(0.45f, 0.78f, 0.96f, 0.34f);
      immBegin(GPU_PRIM_LINE_STRIP, NODE_LINK_RESOL + 1);
      for (const float2 &point : coords) {
        immVertex2f(pos_attr, point.x, point.y);
      }
      immEnd();
      continue;
    }

    /* Active / breakpoint incoming Exec link: sleek soft outer halo + crisp warm core +
     * smooth tapered light comet (no harsh neon or jagged chevrons). */
    immUniform1f("lineWidth", 6.0f * U.pixelsize);
    immUniformColor4f(0.98f, 0.72f, 0.28f, 0.16f * breath);
    immBegin(GPU_PRIM_LINE_STRIP, NODE_LINK_RESOL + 1);
    for (const float2 &point : coords) {
      immVertex2f(pos_attr, point.x, point.y);
    }
    immEnd();

    immUniform1f("lineWidth", 2.4f * U.pixelsize);
    immUniformColor4f(0.99f, 0.78f, 0.38f, 0.82f * breath);
    immBegin(GPU_PRIM_LINE_STRIP, NODE_LINK_RESOL + 1);
    for (const float2 &point : coords) {
      immVertex2f(pos_attr, point.x, point.y);
    }
    immEnd();

    /* Smooth Gaussian-tapered comet gliding along the bezier curve. */
    const int comet_len = 8;
    const float center_f = phase * float(NODE_LINK_RESOL);
    for (int s = 0; s < comet_len; ++s) {
      const int idx0 = int(center_f) - (comet_len / 2) + s;
      const int idx1 = idx0 + 1;
      if (idx0 < 0 || idx1 > NODE_LINK_RESOL) {
        continue;
      }
      const float dist = (float(idx0) + 0.5f - center_f) / (float(comet_len) * 0.5f);
      const float falloff = std::max(0.0f, 1.0f - dist * dist);
      const float alpha = 0.65f * falloff * falloff;
      if (alpha < 0.02f) {
        continue;
      }
      immUniform1f("lineWidth", (2.8f + 1.4f * falloff) * U.pixelsize);
      immUniformColor4f(1.0f, 0.94f, 0.76f, alpha);
      immBegin(GPU_PRIM_LINES, 2);
      immVertex2f(pos_attr, coords[idx0].x, coords[idx0].y);
      immVertex2f(pos_attr, coords[idx1].x, coords[idx1].y);
      immEnd();
    }
  }
  immUnbindProgram();
  GPU_blend(GPU_BLEND_NONE);
}


std::optional<int> task_work_item_dot_hit_test(const bNode &node, const float2 cursor_view)
{
  if (node.runtime == nullptr || node.runtime->task_work_items.empty()) {
    return std::nullopt;
  }
  const TaskWorkItemTrayLayout tray = compute_task_work_item_tray(node);
  if (tray.slots.is_empty() || !BLI_rctf_isect_pt_v(&tray.tray_rect, cursor_view)) {
    return std::nullopt;
  }
  const float hit_r = tray.dot_r + 2.0f * UI_SCALE_FAC;
  const float hit_r2 = hit_r * hit_r;
  for (const TaskWorkItemDotSlot &slot : tray.slots) {
    const float dx = cursor_view.x - slot.cx;
    const float dy = cursor_view.y - slot.cy;
    if (dx * dx + dy * dy <= hit_r2) {
      return slot.index;
    }
  }
  return std::nullopt;
}

static bool task_image_preview_visible(const bNode &node)
{
  if (node.runtime != nullptr && !node.runtime->task_show_preview) {
    return false;
  }
  const IDProperty *hidden = node.prop ? IDP_GetPropertyFromGroup(node.prop, "_task_preview_hidden") : nullptr;
  return !hidden || !ELEM(hidden->type, IDP_INT, IDP_BOOLEAN) || !IDP_int_or_bool_get(hidden);
}

static void node_draw_task_overlay(const TreeDrawContext &tree_draw_ctx,
                                   const SpaceNode &snode,
                                   const bNodeTree &ntree,
                                   const bNode &node)
{
  if (ntree.type != NTREE_TASK || ELEM(node.type_legacy, NODE_FRAME, NODE_REROUTE) ||
      node.runtime == nullptr)
  {
    return;
  }

  const rctf &rct = node.runtime->draw_bounds;
  const int8_t status = node.runtime->task_status;
  const float elapsed_ms = node.runtime->task_elapsed_ms;
  const bool has_breakpoint = (node.flag & NODE_TASK_BREAKPOINT) != 0;
  const bool show_overlays = (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) != 0;

  /* 1. Sleek soft breathing outer halo + crisp inner focus ring for active/paused/failed states. */
  if (ELEM(status, TASK_NODE_STATUS_RUNNING, TASK_NODE_STATUS_PAUSED, TASK_NODE_STATUS_FAILED)) {
    float accent_col[4];
    if (status == TASK_NODE_STATUS_PAUSED) {
      /* Refined warm amber-gold for breakpoint pause. */
      accent_col[0] = 0.98f;
      accent_col[1] = 0.72f;
      accent_col[2] = 0.24f;
      accent_col[3] = 1.0f;
    }
    else if (status == TASK_NODE_STATUS_RUNNING) {
      /* Refined sky-cyan for active running node. */
      accent_col[0] = 0.36f;
      accent_col[1] = 0.78f;
      accent_col[2] = 1.00f;
      accent_col[3] = 1.0f;
    }
    else {
      task_status_color_get(status, accent_col);
    }
    const float breath = (status == TASK_NODE_STATUS_FAILED) ?
                             1.0f :
                             (0.74f + 0.26f * sinf(float(BLI_time_now_seconds() * 2.6)));
    ui::draw_roundbox_corner_set(ui::CNR_ALL);
    const float halo_pads[3] = {5.5f * U.pixelsize, 3.2f * U.pixelsize, 1.4f * U.pixelsize};
    const float halo_alphas[3] = {0.11f * breath, 0.24f * breath, 0.88f * breath};
    for (int layer = 0; layer < 3; ++layer) {
      const float pad = halo_pads[layer];
      const rctf halo_rect = {
          rct.xmin - pad,
          rct.xmax + pad,
          rct.ymin - pad,
          rct.ymax + pad,
      };
      float col[4] = {accent_col[0], accent_col[1], accent_col[2], halo_alphas[layer]};
      ui::draw_roundbox_4fv(&halo_rect, false, BASIS_RAD + pad, col);
    }
  }

  /* 2. Status indicator dot on top-left of header (skip IDLE when never run). */
  if (status != TASK_NODE_STATUS_IDLE || elapsed_ms >= 0.0f) {
    float dot_col[4];
    task_status_color_get(status, dot_col);
    const float rim_col[4] = {0.08f, 0.08f, 0.08f, 0.90f};
    const float radius = 4.2f * UI_SCALE_FAC;
    draw_task_dot(rct.xmin + 2.0f * UI_SCALE_FAC,
                  rct.ymax - 2.0f * UI_SCALE_FAC,
                  radius,
                  dot_col,
                  rim_col,
                  1.0f * UI_SCALE_FAC);
  }

  /* 3. Breakpoint badge on top-right corner of header. */
  if (has_breakpoint) {
    const float bp_fill[4] = {0.92f, 0.16f, 0.16f, 1.00f};
    const float bp_rim[4] = {1.00f, 0.85f, 0.85f, 0.95f};
    const float radius = 5.0f * UI_SCALE_FAC;
    draw_task_dot(rct.xmax - 2.0f * UI_SCALE_FAC,
                  rct.ymax - 2.0f * UI_SCALE_FAC,
                  radius,
                  bp_fill,
                  bp_rim,
                  1.2f * UI_SCALE_FAC);
  }

  /* 3b. Execution heat bar along top edge scaled by node_elapsed / tree_total_elapsed. */
  if (show_overlays && (snode.overlay.flag & SN_OVERLAY_SHOW_TIMINGS) && elapsed_ms >= 0.0f &&
      ntree.runtime != nullptr && ntree.runtime->task_total_elapsed_ms > 0.0f)
  {
    const float ratio = std::clamp(
        elapsed_ms / ntree.runtime->task_total_elapsed_ms, 0.0f, 1.0f);
    const float inset_x = 2.0f * UI_SCALE_FAC;
    const float max_bar_w = std::max(BLI_rctf_size_x(&rct) - 2.0f * inset_x, 0.0f);
    const float bar_w = ratio * max_bar_w;
    if (bar_w > 0.0f) {
      float heat_col[4] = {0.25f, 0.82f, 0.45f, 0.92f};
      if (ratio <= 0.5f) {
        const float t = ratio * 2.0f;
        heat_col[0] = 0.25f + (0.98f - 0.25f) * t;
        heat_col[1] = 0.82f + (0.72f - 0.82f) * t;
        heat_col[2] = 0.45f + (0.18f - 0.45f) * t;
      }
      else {
        const float t = (ratio - 0.5f) * 2.0f;
        heat_col[0] = 0.98f + (0.95f - 0.98f) * t;
        heat_col[1] = 0.72f + (0.28f - 0.72f) * t;
        heat_col[2] = 0.18f + (0.25f - 0.18f) * t;
      }
      const float bar_h = 3.0f * UI_SCALE_FAC;
      const rctf heat_rect = {
          rct.xmin + inset_x,
          std::min(rct.xmin + inset_x + bar_w, rct.xmax - inset_x),
          rct.ymax - bar_h,
          rct.ymax,
      };
      ui::draw_roundbox_corner_set(ui::CNR_TOP_LEFT | ui::CNR_TOP_RIGHT);
      ui::draw_roundbox_4fv(&heat_rect, true, 1.5f * UI_SCALE_FAC, heat_col);
    }
  }

  if (!show_overlays || !draw_node_details(snode)) {
    return;
  }

  BLFStyle style = ui::fontstyle_blf(&ui::style_get()->widget);
  const float aspect = std::max(snode.runtime->aspect, 1e-4f);

  /* 4. Houdini TOPs-style work-item tray along bottom edge for batch zones. */
  float bottom_caption_offset = 0.0f;
  const std::string &work_items = node.runtime->task_work_items;
  if (!work_items.empty()) {
    const TaskWorkItemTrayLayout tray = compute_task_work_item_tray(node);
    bottom_caption_offset = BLI_rctf_size_y(&tray.tray_rect) + 3.0f * UI_SCALE_FAC;

    /* Translucent rounded footer tray matching top extra_info aesthetic. */
    ColorTheme4f tray_bg;
    ui::theme::get_color_blend_shade_4fv(TH_BACK, TH_NODE, 0.68f, -18, tray_bg);
    tray_bg.a = node.is_muted() ? 0.50f : 0.88f;

    ColorTheme4f tray_outline;
    ui::theme::get_color_blend_shade_4fv(TH_BACK, TH_NODE, 0.42f, -24, tray_outline);
    tray_outline.a = 0.95f;

    rctf bg_rect = tray.tray_rect;
    const float outline_w = U.pixelsize;
    BLI_rctf_pad(&bg_rect, outline_w, outline_w);
    ui::draw_roundbox_corner_set(ui::CNR_BOTTOM_LEFT | ui::CNR_BOTTOM_RIGHT);
    ui::draw_roundbox_4fv_ex(
        &bg_rect, tray_bg, nullptr, 0.0f, tray_outline, outline_w, BASIS_RAD);

    const int selected_idx = node.runtime->task_selected_work_item;
    const float dark_rim[4] = {0.06f, 0.07f, 0.08f, 0.95f};
    const float queued_fill[4] = {0.18f, 0.19f, 0.21f, 0.95f};
    const float queued_rim[4] = {0.58f, 0.60f, 0.64f, 0.90f};
    const float fail_rim[4] = {1.00f, 0.78f, 0.78f, 0.95f};
    const float cache_pin[4] = {0.88f, 0.99f, 1.00f, 0.95f};
    const float running_halo[4] = {0.25f, 0.62f, 1.00f, 0.34f};
    const float clear_col[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float select_rim[4] = {1.00f, 0.94f, 0.68f, 1.00f};

    for (const TaskWorkItemDotSlot &slot : tray.slots) {
      if (slot.status == TASK_NODE_STATUS_RUNNING) {
        draw_task_dot(
            slot.cx, slot.cy, tray.dot_r + 2.0f * UI_SCALE_FAC, running_halo, clear_col, 0.0f);
      }

      if (ELEM(slot.status, TASK_NODE_STATUS_IDLE, TASK_NODE_STATUS_QUEUED)) {
        draw_task_dot(slot.cx, slot.cy, tray.dot_r, queued_fill, queued_rim, 1.3f * UI_SCALE_FAC);
      }
      else {
        float item_col[4];
        task_status_color_get(slot.status, item_col);
        const float *rim = (slot.status == TASK_NODE_STATUS_FAILED) ? fail_rim : dark_rim;
        const float rim_w = (slot.status == TASK_NODE_STATUS_FAILED) ? 1.25f * UI_SCALE_FAC :
                                                                       1.05f * UI_SCALE_FAC;
        draw_task_dot(slot.cx, slot.cy, tray.dot_r, item_col, rim, rim_w);

        if (slot.status == TASK_NODE_STATUS_CACHED) {
          draw_task_dot(
              slot.cx, slot.cy, tray.dot_r * 0.36f, cache_pin, clear_col, 0.0f);
        }
      }

      if (slot.index == selected_idx) {
        draw_task_dot(slot.cx,
                      slot.cy,
                      tray.dot_r + 2.1f * UI_SCALE_FAC,
                      clear_col,
                      select_rim,
                      1.6f * UI_SCALE_FAC);
      }
    }

    /* Compact summary bar inside the tray footer (e.g. "4/4" or "3/4 · 1 failed · +8"). */
    const int completed = tray.done_count + tray.cached_count;
    std::string summary = fmt::format("{}/{}", completed, tray.total_count);
    if (tray.cached_count > 0 && tray.cached_count == completed && tray.failed_count == 0) {
      summary += " cached";
    }
    if (tray.failed_count > 0) {
      summary += fmt::format(" \u00b7 {} failed", tray.failed_count);
    }
    if (tray.hidden_count > 0) {
      summary += fmt::format(" \u00b7 +{}", tray.hidden_count);
    }

    style.size = 9.5f * UI_SCALE_FAC / aspect;
    BLFDrawParams params;
    params.aspect = float3(aspect, aspect, 1.0f);
    params.color = float4(
        tray.failed_count > 0 ? 1.00f : 0.78f,
        tray.failed_count > 0 ? 0.45f : 0.82f,
        tray.failed_count > 0 ? 0.45f : 0.87f,
        0.92f);
    params.position = float3(
        tray.tray_rect.xmin + 8.0f * UI_SCALE_FAC,
        tray.tray_rect.ymin + 5.0f * UI_SCALE_FAC,
        0.0f);
    BLF_draw(style, params, summary);
  }

  /* 5. Error caption below FAILED node (timings are drawn natively via node_get_extra_info). */
  const bool draw_error = (status == TASK_NODE_STATUS_FAILED) &&
                          !node.runtime->task_message.empty();
  if (draw_error) {
    style.size = 10.0f * UI_SCALE_FAC / aspect;

    std::string msg;
    msg.reserve(std::min<size_t>(node.runtime->task_message.size(), 56));
    for (const char ch : node.runtime->task_message) {
      if (ch == '\n' || ch == '\r') {
        msg.push_back(' ');
      }
      else {
        msg.push_back(ch);
      }
      if (msg.size() >= 48) {
        msg += "...";
        break;
      }
    }
    BLFDrawParams params;
    params.aspect = float3(aspect, aspect, 1.0f);
    params.color = float4(1.00f, 0.36f, 0.36f, 1.00f);
    params.position = float3(
        rct.xmin + 2.0f * UI_SCALE_FAC,
        rct.ymin - 13.0f * UI_SCALE_FAC - bottom_caption_offset,
        0.0f);
    BLF_draw(style, params, msg);
    bottom_caption_offset += 16.0f * UI_SCALE_FAC;
  }

  /* 6. In-node image thumbnail preview for Render / BakeTexture / RunImageNodes. */
  if (task_image_preview_visible(node) && !node.runtime->task_preview_image.empty() &&
      tree_draw_ctx.bmain != nullptr && tree_draw_ctx.scene != nullptr &&
      ELEM(StringRef(node.idname),
           "TaskNodeRender",
           "TaskNodeBakeTexture",
           "TaskNodeRunImageNodes"))
  {
    Image *ima = reinterpret_cast<Image *>(
        BKE_libblock_find_name(tree_draw_ctx.bmain, ID_IM, node.runtime->task_preview_image.c_str()));
    if (ima != nullptr) {
      void *lock = nullptr;
      ImBuf *ibuf = BKE_image_acquire_ibuf(ima, nullptr, &lock);
      if (ibuf != nullptr && ibuf->x > 0 && ibuf->y > 0) {
        const float pad = 4.0f * UI_SCALE_FAC;
        const float max_w = std::max(BLI_rctf_size_x(&rct) - 2.0f * pad, 40.0f * UI_SCALE_FAC);
        const float max_h = 120.0f * UI_SCALE_FAC;
        const float img_aspect = float(ibuf->x) / float(ibuf->y);
        float draw_w = max_w;
        float draw_h = draw_w / std::max(img_aspect, 1e-4f);
        if (draw_h > max_h) {
          draw_h = max_h;
          draw_w = draw_h * img_aspect;
        }
        const float cx = 0.5f * (rct.xmin + rct.xmax);
        const float prv_ymax = rct.ymin - bottom_caption_offset - 6.0f * UI_SCALE_FAC;
        const rctf prv_rect = {
            cx - 0.5f * draw_w,
            cx + 0.5f * draw_w,
            prv_ymax - draw_h,
            prv_ymax,
        };
        rctf frame_rect = prv_rect;
        BLI_rctf_pad(&frame_rect, 2.0f * UI_SCALE_FAC, 2.0f * UI_SCALE_FAC);
        const float frame_bg[4] = {0.08f, 0.08f, 0.09f, 0.92f};
        const float frame_border[4] = {0.32f, 0.34f, 0.38f, 0.95f};
        ui::draw_roundbox_corner_set(ui::CNR_ALL);
        ui::draw_roundbox_4fv_ex(
            &frame_rect, frame_bg, nullptr, 0.0f, frame_border, U.pixelsize, 3.0f * UI_SCALE_FAC);
        node_draw_preview(tree_draw_ctx.scene, ibuf, &prv_rect);
      }
      BKE_image_release_ibuf(ima, ibuf, lock);
    }
  }
}

static void node_draw_basis(const bContext &C,
                            TreeDrawContext &tree_draw_ctx,
                            const View2D &v2d,
                            const SpaceNode &snode,
                            bNodeTree &ntree,
                            const bNode &node,
                            ui::Block &block)
{
  const float iconbutw = NODE_HEADER_ICON_SIZE;
  const bool show_preview = (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) &&
                            (snode.overlay.flag & SN_OVERLAY_SHOW_PREVIEWS) &&
                            (node.flag & NODE_PREVIEW) &&
                            (USER_EXPERIMENTAL_TEST(&U, use_shader_node_previews) ||
                             ntree.type != NTREE_SHADER);

  /* Skip if out of view. */
  rctf rect_with_preview = node.runtime->draw_bounds;
  if (show_preview) {
    rect_with_preview.ymax += NODE_WIDTH(node);
  }
  if (ntree.type == NTREE_TASK && node.runtime) {
    if (!node.runtime->task_work_items.empty()) {
      rect_with_preview.ymin -= 96.0f * UI_SCALE_FAC;
    }
    if (task_image_preview_visible(node) && !node.runtime->task_preview_image.empty()) {
      rect_with_preview.ymin -= 140.0f * UI_SCALE_FAC;
    }
  }
  if (BLI_rctf_isect(&rect_with_preview, &v2d.cur, nullptr) == false) {
    block_end_ex(&C,
                 tree_draw_ctx.bmain,
                 tree_draw_ctx.window,
                 tree_draw_ctx.scene,
                 tree_draw_ctx.region,
                 tree_draw_ctx.depsgraph,
                 &block);
    return;
  }

  /* Shadow. */
  if (!bke::all_zone_node_types().contains(node.type_legacy)) {
    node_draw_shadow(snode, node, BASIS_RAD, 1.0f);
  }

  const rctf &rct = node.runtime->draw_bounds;
  float color[4], color_alert[4];
  ui::theme::get_color_4fv(TH_REDALERT, color_alert);
  int color_id = node_get_colorid(tree_draw_ctx, node);

  GPU_line_width(1.0f);

  /* Overlay atop the node. */
  {
    bool drawn_with_previews = false;

    if (show_preview) {
      NestedTreePreviews *previews_shader = tree_draw_ctx.nested_group_infos;

      if (previews_shader) {
        ImBuf *preview = node_preview_acquire_ibuf(ntree, *previews_shader, node);
        node_draw_extra_info_panel(C, tree_draw_ctx, snode, node, preview, block);
        node_release_preview_ibuf(*previews_shader);
        drawn_with_previews = true;
      }

      if (const nodes::eval_log::NodeTreeLog *tree_log = tree_draw_ctx.tree_logs.get_main_tree_log(
              node))
      {
        if (const nodes::eval_log::NodeLog *node_log = tree_log->find_node_log(node.identifier)) {
          if (node_log->image_preview && !node_is_image_process_viewer(node)) {
            node_draw_extra_info_panel(
                C, tree_draw_ctx, snode, node, node_log->image_preview, block);
            drawn_with_previews = true;
          }
        }
      }
    }

    if (drawn_with_previews == false) {
      node_draw_extra_info_panel(C, tree_draw_ctx, snode, node, nullptr, block);
    }
  }

  const float padding = 0.5f;
  const float corner_radius = BASIS_RAD + padding;
  const float outline_width = U.pixelsize;
  /* Header. */
  {
    /* Add some padding to prevent transparent gaps with the outline. */
    const rctf rect = {
        rct.xmin - padding,
        rct.xmax + padding,
        rct.ymax - NODE_DY - padding,
        rct.ymax + padding,
    };

    const ColorTheme4f color_header = node_header_color_get(ntree, node, color_id);

    ui::draw_roundbox_corner_set(ui::CNR_TOP_LEFT | ui::CNR_TOP_RIGHT);
    ui::draw_roundbox_4fv(&rect, true, corner_radius, color_header);
  }

  /* Show/hide icons. */
  float iconofs = rct.xmax - 0.35f * U.widget_unit;

  if (nodes::node_can_sync_sockets(C, ntree, node)) {
    iconofs -= iconbutw;
    block_emboss_set(&block, ui::EmbossType::None);
    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::ButToggle,
                                   ICON_FILE_REFRESH,
                                   iconofs,
                                   rct.ymax - NODE_DY,
                                   iconbutw,
                                   UI_UNIT_Y,
                                   nullptr,
                                   0,
                                   0,
                                   "");

    wmOperatorType *ot = WM_operatortype_find("NODE_OT_sockets_sync", false);
    button_operator_set(but, ot, wm::OpCallContext::InvokeDefault);
    PointerRNA *opptr = button_operator_ptr_ensure(but);
    opptr->data = bke::idprop::create_group("wmOperatorProperties").release();
    RNA_string_set(opptr, "node_name", node.name);
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }

  /* Task thumbnails have a direct, persistent-in-session eye control in the node header. */
  if (ntree.type == NTREE_TASK && ELEM(StringRef(node.idname),
      "TaskNodeRender", "TaskNodeBakeTexture", "TaskNodeRunImageNodes")) {
    iconofs -= iconbutw;
    block_emboss_set(&block, ui::EmbossType::None);
    ui::Button *button = uiDefIconBut(&block, ui::ButtonType::But,
        task_image_preview_visible(node) ? ICON_HIDE_OFF : ICON_HIDE_ON,
        iconofs, rct.ymax - NODE_DY, iconbutw, UI_UNIT_Y, nullptr, 0, 0,
        TIP_("Show or hide the image preview"));
    button_flag_disable(button, ui::BUT_UNDO);
    button_func_set(button, [](bContext *C, void *node_arg, void *) {
      SpaceNode *space = CTX_wm_space_node(C);
      if (space && space->edittree) {
        bNode *target = bke::node_find_node_by_name(*space->edittree, static_cast<char *>(node_arg));
        if (target && target->runtime) {
          PointerRNA ptr = RNA_pointer_create_discrete(&space->edittree->id, RNA_Node, target);
          RNA_boolean_set(&ptr, "task_show_preview", !RNA_boolean_get(&ptr, "task_show_preview"));
          ED_region_tag_redraw(CTX_wm_region(C));
        }
      }
    }, const_cast<char *>(node.name), nullptr);
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }

  /* Preview. */
  if (node_is_previewable(snode, ntree, node)) {
    const bool is_active = node.flag & NODE_PREVIEW;
    iconofs -= iconbutw;
    block_emboss_set(&block, ui::EmbossType::None);
    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::ButToggle,
                                   is_active ? ICON_HIDE_OFF : ICON_HIDE_ON,
                                   iconofs,
                                   rct.ymax - NODE_DY,
                                   iconbutw,
                                   UI_UNIT_Y,
                                   nullptr,
                                   0,
                                   0,
                                   "");
    /* The operator already adds an undo step, so no need for the button to also add one. */
    button_flag_disable(but, ui::BUT_UNDO);
    button_func_set(but,
                    node_toggle_button_cb,
                    POINTER_FROM_INT(node.identifier),
                    (void *)("NODE_OT_preview_toggle"));
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }
  /* Type icon (Python bl_icon, Image Process ui_icon, or nclass fallback in GTE). */
  if (ELEM(node.type_legacy, NODE_CUSTOM, NODE_CUSTOM_GROUP) || ntree.type == NTREE_IMAGE) {
    const int type_icon = node_header_type_icon(ntree, node);
    if (type_icon != ICON_NONE) {
      iconofs -= iconbutw;
      block_emboss_set(&block, ui::EmbossType::None);
      uiDefIconBut(&block,
                   ui::ButtonType::But,
                   type_icon,
                   iconofs,
                   rct.ymax - NODE_DY,
                   iconbutw,
                   UI_UNIT_Y,
                   nullptr,
                   0,
                   0,
                   "");
      block_emboss_set(&block, ui::EmbossType::Emboss);
    }
  }
  if (node.type_legacy == GEO_NODE_VIEWER) {
    const bool is_active = &node == tree_draw_ctx.active_geometry_nodes_viewer;
    iconofs -= iconbutw;
    block_emboss_set(&block, ui::EmbossType::None);
    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::But,
                                   is_active ? ICON_RESTRICT_VIEW_OFF : ICON_RESTRICT_VIEW_ON,
                                   iconofs,
                                   rct.ymax - NODE_DY,
                                   iconbutw,
                                   UI_UNIT_Y,
                                   nullptr,
                                   0,
                                   0,
                                   "");
    /* Selection implicitly activates the node. */
    const char *operator_idname = is_active ? "NODE_OT_deactivate_viewer" :
                                              "NODE_OT_activate_viewer";
    button_func_set(
        but, node_toggle_button_cb, POINTER_FROM_INT(node.identifier), (void *)(operator_idname));

    short shortcut_icon = get_viewer_shortcut_icon(node);
    uiDefIconBut(&block,
                 ui::ButtonType::But,
                 shortcut_icon,
                 iconofs - 1.2 * iconbutw,
                 rct.ymax - NODE_DY,
                 iconbutw,
                 UI_UNIT_Y,
                 nullptr,
                 0,
                 0,
                 "");
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }
  /* Viewer node shortcuts. */
  if (node.is_type("CompositorNodeViewer"_ustr)) {
    short shortcut_icon = get_viewer_shortcut_icon(node);
    iconofs -= iconbutw;
    const bool is_active = node.flag & NODE_DO_OUTPUT;
    block_emboss_set(&block, ui::EmbossType::None);
    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::But,
                                   is_active ? ICON_RESTRICT_VIEW_OFF : ICON_RESTRICT_VIEW_ON,
                                   iconofs,
                                   rct.ymax - NODE_DY,
                                   iconbutw,
                                   UI_UNIT_Y,
                                   nullptr,
                                   0,
                                   0,
                                   "");

    button_func_set(but,
                    node_toggle_button_cb,
                    POINTER_FROM_INT(node.identifier),
                    (void *)("NODE_OT_activate_viewer"));

    uiDefIconBut(&block,
                 ui::ButtonType::But,
                 shortcut_icon,
                 iconofs - 1.2 * iconbutw,
                 rct.ymax - NODE_DY,
                 iconbutw,
                 UI_UNIT_Y,
                 nullptr,
                 0,
                 0,
                 "");
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }

  node_add_error_message_button(tree_draw_ctx, ntree, node, block, rct, iconofs);

  /* Title. */
  if (node.is_selected()) {
    ui::theme::get_color_4fv(TH_SELECT, color);
  }
  else {
    ui::theme::get_color_blend_shade_4fv(TH_SELECT, color_id, 0.4f, 10, color);
  }

  /* Collapse/expand icon. */
  {
    const int but_size = U.widget_unit * 0.8f;
    block_emboss_set(&block, ui::EmbossType::None);

    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::ButToggle,
                                   ICON_DOWNARROW_HLT,
                                   rct.xmin + (NODE_MARGIN_X / 3),
                                   rct.ymax - NODE_DY / 2.2f - but_size / 2,
                                   but_size,
                                   but_size,
                                   nullptr,
                                   0.0f,
                                   0.0f,
                                   "");

    /* The operator already adds an undo step, so no need for the button to also add one. */
    button_flag_disable(but, ui::BUT_UNDO);
    button_func_set(but,
                    node_toggle_button_cb,
                    POINTER_FROM_INT(node.identifier),
                    (void *)("NODE_OT_hide_toggle"));
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }

  const std::string showname = bke::node_label(ntree, node);

  ui::Button *but = uiDefBut(&block,
                             ui::ButtonType::Label,
                             showname,
                             round_fl_to_int(rct.xmin + NODE_MARGIN_X),
                             int(rct.ymax - NODE_DY),
                             short(iconofs - rct.xmin - NODE_MARGIN_X),
                             NODE_DY,
                             nullptr,
                             0,
                             0,
                             std::nullopt);
  node_header_custom_tooltip(ntree, node, *but);

  if (node.is_muted()) {
    button_flag_enable(but, ui::BUT_INACTIVE);
  }

  /* Wire across the node when muted/disabled. */
  if (node.is_muted()) {
    node_draw_mute_line(C, v2d, snode, node);
  }

  /* Body. */
  {
    /* Use warning color to indicate undefined types. */
    if (node_undefined_or_unsupported(ntree, node)) {
      ui::theme::get_color_blend_shade_3fv(
          TH_REDALERT, color_id, 1.0f - color_alert[3], -80, color);
    }
    else if (node.flag & NODE_CUSTOM_COLOR) {
      rgba_float_args_set(color, node.color[0], node.color[1], node.color[2], 1.0f);
    }
    else {
      ui::theme::get_color_4fv(TH_NODE, color);
    }

    /* Draw selected nodes fully opaque. */
    if (node.is_selected()) {
      color[3] = 1.0f;
    }

    /* Muted nodes get a mix of the background with the node color and are drawn slightly
     * transparent so the wires inside are visible. */
    if (node.is_muted()) {
      float color_background[4];
      ui::theme::get_color_4fv(TH_BACK, color_background);

      ui::theme::get_color_blend_alpha_4fv(color, color_background, 0.8f, -0.2f, color);
    }

    /* Add some padding to prevent transparent gaps with the outline. */
    const rctf rect = {
        rct.xmin - padding,
        rct.xmax + padding,
        rct.ymin - padding,
        rct.ymax - NODE_DY + padding,
    };

    /* Node Group indicator. */
    if (draw_node_details(snode)) {
      node_draw_node_group_indicator(snode, node, rect, corner_radius, color);
    }

    ui::draw_roundbox_corner_set(ui::CNR_BOTTOM_LEFT | ui::CNR_BOTTOM_RIGHT);
    ui::draw_roundbox_4fv(&rect, true, corner_radius, color);

    if (is_node_panels_supported(node)) {
      node_draw_panels_background(node);
    }
  }

  /* Outline around the entire node to highlight selection, alert, or for simulation zones. */
  {
    const rctf rect_node = {
        rct.xmin - outline_width,
        rct.xmax + outline_width,
        rct.ymin - outline_width,
        rct.ymax + outline_width,
    };
    float color_outline[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (node.is_selected()) {
      ui::theme::get_color_4fv((node.flag & NODE_ACTIVE) ? TH_ACTIVE : TH_SELECT, color_outline);
    }
    else if (node_undefined_or_unsupported(ntree, node)) {
      ui::theme::get_color_4fv(TH_REDALERT, color_outline);
      color_outline[3] = 1.0f;
    }
    else if (const bke::bNodeZoneType *zone_type = bke::zone_type_by_node_type(node.type_legacy)) {
      ui::theme::get_color_4fv(zone_type->theme_id, color_outline);
      color_outline[3] = 1.0f;
    }
    else {
      ui::theme::get_color_4fv(TH_NODE_OUTLINE, color_outline);
    }
    ui::draw_roundbox_corner_set(ui::CNR_ALL);
    ui::draw_roundbox_4fv(&rect_node, false, BASIS_RAD + outline_width, color_outline);
  }

  /* Skip slow socket drawing if zoom is small. */
  if (draw_node_details(snode)) {
    node_draw_sockets(C, block, snode, ntree, node);
  }

  if (is_node_panels_supported(node)) {
    node_draw_panels(ntree, node, block);
  }

  node_draw_task_work_items_buttons(snode, ntree, node, block);

  block_end_ex(&C,
               tree_draw_ctx.bmain,
               tree_draw_ctx.window,
               tree_draw_ctx.scene,
               tree_draw_ctx.region,
               tree_draw_ctx.depsgraph,
               &block);
  block_draw(&C, &block);

  /* After widgets so the thumbnail sits on the reserved body, matching the GTE add-on overlay. */
  if (node_is_image_process_viewer(node)) {
    node_draw_image_viewer_body_preview(C, tree_draw_ctx, snode, node, block);
  }

  node_draw_task_overlay(tree_draw_ctx, snode, ntree, node);
}

static void node_draw_collapsed(const bContext &C,
                                TreeDrawContext &tree_draw_ctx,
                                const View2D &v2d,
                                const SpaceNode &snode,
                                bNodeTree &ntree,
                                bNode &node,
                                ui::Block &block)
{
  const rctf &rct = node.runtime->draw_bounds;
  float centy = BLI_rctf_cent_y(&rct);

  float scale;
  ui::view2d_scale_get(&v2d, &scale, nullptr);

  const int color_id = node_get_colorid(tree_draw_ctx, node);

  node_draw_extra_info_panel(C, tree_draw_ctx, snode, node, nullptr, block);

  /* Shadow. */
  node_draw_shadow(snode, node, BASIS_RAD, 1.0f);

  /* Wire across the node when muted/disabled. */
  if (node.is_muted()) {
    node_draw_mute_line(C, v2d, snode, node);
  }

  /* Body. */
  ColorTheme4f color = node_header_color_get(ntree, node, color_id);
  {
    /* Add some padding to prevent transparent gaps with the outline. */
    const float padding = 0.5f;
    const rctf rect = {
        rct.xmin - padding,
        rct.xmax + padding,
        rct.ymin - padding,
        rct.ymax + padding,
    };

    /* Node Group indicator. */
    if (draw_node_details(snode)) {
      node_draw_node_group_indicator(snode, node, rect, BASIS_RAD + padding, color);
    }

    draw_roundbox_corner_set(ui::CNR_ALL);
    ui::draw_roundbox_4fv(&rect, true, BASIS_RAD + padding, color);
  }

  /* Title. */
  if (node.is_selected()) {
    ui::theme::get_color_4fv(TH_SELECT, color);
  }
  else {
    ui::theme::get_color_blend_shade_4fv(TH_SELECT, color_id, 0.4f, 10, color);
  }

  const rctf header_rect = {
      rct.xmin,
      rct.xmax,
      centy - NODE_DY * 0.5f,
      centy + NODE_DY * 0.5f,
  };

  float iconofs = rct.xmax - 0.35f * U.widget_unit;
  node_add_error_message_button(tree_draw_ctx, ntree, node, block, header_rect, iconofs);

  /* Collapse/expand icon. */
  {
    const int but_size = 0.8f * U.widget_unit;
    block_emboss_set(&block, ui::EmbossType::None);

    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::ButToggle,
                                   ICON_RIGHTARROW,
                                   rct.xmin + (NODE_MARGIN_X / 3) + 0.1f * U.widget_unit,
                                   centy - but_size / 2,
                                   but_size,
                                   but_size,
                                   nullptr,
                                   0.0f,
                                   0.0f,
                                   "");

    /* The operator already adds an undo step, so no need for the button to also add one. */
    button_flag_disable(but, ui::BUT_UNDO);
    button_func_set(but,
                    node_toggle_button_cb,
                    POINTER_FROM_INT(node.identifier),
                    (void *)("NODE_OT_hide_toggle"));
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }

  const std::string showname = bke::node_label(ntree, node);

  ui::Button *but = uiDefBut(&block,
                             ui::ButtonType::Label,
                             showname,
                             round_fl_to_int(rct.xmin + NODE_MARGIN_X),
                             round_fl_to_int(centy - NODE_DY * 0.5f),
                             short(iconofs - rct.xmin - NODE_MARGIN_X),
                             NODE_DY,
                             nullptr,
                             0,
                             0,
                             std::nullopt);
  node_header_custom_tooltip(ntree, node, *but);

  /* Outline. */
  {
    const float outline_width = U.pixelsize;
    const rctf rect = {
        rct.xmin - outline_width,
        rct.xmax + outline_width,
        rct.ymin - outline_width,
        rct.ymax + outline_width,
    };

    /* Color the outline according to active, selected, or undefined status. */
    float color_outline[4];

    if (node.is_selected()) {
      ui::theme::get_color_4fv((node.flag & NODE_ACTIVE) ? TH_ACTIVE : TH_SELECT, color_outline);
    }
    else if (node_undefined_or_unsupported(ntree, node)) {
      ui::theme::get_color_4fv(TH_REDALERT, color_outline);
      color_outline[3] = 1.0f;
    }
    else if (node.is_muted()) {
      /* Muted nodes get a mix of the background with the node color. */
      ui::theme::get_color_blend_shade_4fv(TH_BACK, color_id, .4f, 10, color_outline);
    }
    else {
      ui::theme::get_color_4fv(TH_NODE_OUTLINE, color_outline);
    }

    draw_roundbox_corner_set(ui::CNR_ALL);
    ui::draw_roundbox_4fv(&rect, false, BASIS_RAD + outline_width, color_outline);
  }

  if (node.is_muted()) {
    button_flag_enable(but, ui::BUT_INACTIVE);
  }

  node_draw_sockets(C, block, snode, ntree, node);
  node_draw_task_work_items_buttons(snode, ntree, node, block);

  block_end_ex(&C,
               tree_draw_ctx.bmain,
               tree_draw_ctx.window,
               tree_draw_ctx.scene,
               tree_draw_ctx.region,
               tree_draw_ctx.depsgraph,
               &block);
  block_draw(&C, &block);

  node_draw_task_overlay(tree_draw_ctx, snode, ntree, node);
}

int node_get_resize_cursor(NodeResizeDirection directions)
{
  if (directions == 0) {
    return WM_CURSOR_DEFAULT;
  }
  if ((directions & ~(NODE_RESIZE_TOP | NODE_RESIZE_BOTTOM)) == 0) {
    return WM_CURSOR_Y_MOVE;
  }
  if ((directions & ~(NODE_RESIZE_RIGHT | NODE_RESIZE_LEFT)) == 0) {
    return WM_CURSOR_X_MOVE;
  }
  return WM_CURSOR_EDIT;
}

static const bNode *find_node_under_cursor(SpaceNode &snode, const float2 &cursor)
{
  for (const bNode *node : tree_draw_order_calc_nodes_reversed(*snode.edittree)) {
    if (BLI_rctf_isect_pt(&node->runtime->draw_bounds, cursor[0], cursor[1])) {
      return node;
    }
  }
  return nullptr;
}

void node_set_cursor(wmWindow &win, ARegion &region, SpaceNode &snode, const float2 &cursor)
{
  const bNodeTree *ntree = snode.edittree;
  if (ntree == nullptr) {
    WM_cursor_set(&win, WM_CURSOR_DEFAULT);
    return;
  }
  if (node_find_indicated_socket(snode, region, cursor, SOCK_IN | SOCK_OUT)) {
    WM_cursor_set(&win, WM_CURSOR_DEFAULT);
    return;
  }
  const bNode *node = find_node_under_cursor(snode, cursor);
  if (!node) {
    WM_cursor_set(&win, WM_CURSOR_DEFAULT);
    return;
  }
  const NodeResizeDirection dir = node_get_resize_direction(snode, node, cursor[0], cursor[1]);
  if (node->is_frame() && dir == NODE_RESIZE_NONE) {
    /* Indicate that frame nodes can be moved/selected on their borders. */
    const rctf frame_inside = node_frame_rect_inside(snode, *node);
    if (!BLI_rctf_isect_pt(&frame_inside, cursor[0], cursor[1])) {
      WM_cursor_set(&win, WM_CURSOR_NSEW_SCROLL);
      return;
    }
    WM_cursor_set(&win, WM_CURSOR_DEFAULT);
    return;
  }

  WM_cursor_set(&win, node_get_resize_cursor(dir));
}

static void count_multi_input_socket_links(bNodeTree &ntree, SpaceNode &snode)
{
  for (bNode *node : ntree.all_nodes()) {
    for (bNodeSocket *socket : node->input_sockets()) {
      if (socket->is_multi_input()) {
        socket->runtime->total_inputs = socket->directly_linked_links().size();
      }
    }
  }
  /* Count temporary links going into this socket. */
  if (snode.runtime->linkdrag) {
    for (const bNodeLink &link : snode.runtime->linkdrag->links) {
      if (link.tosock && (link.tosock->flag & SOCK_MULTI_INPUT)) {
        link.tosock->runtime->total_inputs++;
      }
    }
  }
}

struct FrameNodeLayout {
  float margin = 0;
  float margin_top = 0;
  float label_height = 0;
  float label_baseline = 0;
  bool has_label = false;
};

static FrameNodeLayout frame_node_layout(const bNode &frame_node)
{
  BLI_assert(frame_node.is_frame());

  const NodeFrame *frame_data = static_cast<NodeFrame *>(frame_node.storage);

  FrameNodeLayout frame_layout;

  frame_layout.has_label = frame_node.label[0] != '\0';

  /* This is not the actual height of the letters in the label, but an approximation that includes
   * some of the white-space above and below the actual letters. */
  frame_layout.label_height = frame_data->label_size * UI_SCALE_FAC;

  /* The side and bottom margins are 50% bigger than the widget unit */
  frame_layout.margin = 1.5f * U.widget_unit;

  if (frame_layout.has_label) {
    /* The label takes up 1.5 times the label height plus 0.2 times the margin.
     * These coefficients are selected to provide good layout and spacing for the descenders. */
    float room_for_label = 1.5f * frame_layout.label_height + 0.2f * frame_layout.margin;

    /* Make top margin bigger, if needed for the label, but never smaller than the side margins. */
    frame_layout.margin_top = std::max(frame_layout.margin, room_for_label);

    /* This adjustment approximately centers the cap height in the margin.
     * This is achieved by finding the y value that is the center of the top margin, then lowering
     * that by 35% of the label height. Since font cap heights are typically about 70% of the total
     * line height, moving the text by half that achieves rough centering. */
    frame_layout.label_baseline = 0.5f * frame_layout.margin_top +
                                  0.35f * frame_layout.label_height;
  }
  else {
    /* If there is no label, the top margin is the same as the sides. */
    frame_layout.margin_top = frame_layout.margin;
    frame_layout.label_baseline = 0;
  }

  return frame_layout;
}

/**
 * Does a bounding box update by iterating over all children.
 * Not ideal to do this in every draw call, but doing as transform callback doesn't work,
 * since the frame node automatic size depends on the size of each node which is only calculated
 * while drawing.
 */
static rctf calc_node_frame_dimensions(const bContext &C,
                                       TreeDrawContext &tree_draw_ctx,
                                       const SpaceNode &snode,
                                       bNode &node)
{
  if (!node.is_frame()) {
    rctf node_bounds = node.runtime->draw_bounds;

    float zone_padding = 0;
    float extra_row_padding = 0;

    /* Pad if the node type is a zone input or output. */
    if (bke::zone_type_by_node_type(node.type_legacy) != nullptr) {
      zone_padding = NODE_ZONE_PADDING;
    }

    /* Compute the height of the info row for each node, which may vary per child node.
     * This has to get the full extra_rows information (including all the text strings), even
     * though all that's actually needed is the count of how many info_rows there are. */
    if (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) {
      extra_row_padding = tree_draw_ctx.extra_info_rows_per_node[node.index()].size() *
                          EXTRA_INFO_ROW_HEIGHT;
    }

    node_bounds.ymax += std::max(zone_padding, extra_row_padding);
    node_bounds.ymin -= zone_padding;

    return node_bounds;
  }

  NodeFrame *data = static_cast<NodeFrame *>(node.storage);

  const FrameNodeLayout frame_layout = frame_node_layout(node);

  /* Initialize rect from current frame size. */
  rctf rect;
  node_to_updated_rect(node, rect);

  /* Frame can be resized manually only if shrinking is disabled or no children are attached. */
  data->flag |= NODE_FRAME_RESIZEABLE;
  /* For shrinking bounding box, initialize the rect from first child node. */
  bool bbinit = (data->flag & NODE_FRAME_SHRINK);
  /* Fit bounding box to all children. */
  for (bNode *child : node.direct_children_in_frame()) {
    /* Add margin to node rect. */
    rctf noderect = calc_node_frame_dimensions(C, tree_draw_ctx, snode, *child);

    noderect.xmin -= frame_layout.margin;
    noderect.xmax += frame_layout.margin;
    noderect.ymin -= frame_layout.margin;
    noderect.ymax += frame_layout.margin_top;

    /* First child initializes frame. */
    if (bbinit) {
      bbinit = false;
      rect = noderect;
      data->flag &= ~NODE_FRAME_RESIZEABLE;
    }
    else {
      BLI_rctf_union(&rect, &noderect);
    }
  }

  /* Now adjust the frame size from view-space bounding box. */
  const float2 min = node_from_view({rect.xmin, rect.ymin});
  const float2 max = node_from_view({rect.xmax, rect.ymax});
  node.location[0] = min.x;
  node.location[1] = max.y;
  node.width = max.x - min.x;
  node.height = max.y - min.y;

  node.runtime->draw_bounds = rect;
  return rect;
}

static void reroute_node_prepare_for_draw(bNode &node)
{
  const float2 loc = node_to_view(node.location);

  /* When the node is collapsed, the input and output socket are both in the same place. */
  node.input_socket(0).runtime->location = loc;
  node.output_socket(0).runtime->location = loc;

  const float radius = NODE_SOCKSIZE;
  node.width = radius * 2;
  node.runtime->draw_bounds.xmin = loc.x - radius;
  node.runtime->draw_bounds.xmax = loc.x + radius;
  node.runtime->draw_bounds.ymax = loc.y + radius;
  node.runtime->draw_bounds.ymin = loc.y - radius;
}

static void node_comment_edit_button_cb(bContext *C, void *node_argv, void * /*arg*/)
{
  SpaceNode &snode = *CTX_wm_space_node(C);
  bNodeTree &node_tree = *snode.edittree;
  bNode &node = *node_tree.node_by_id(POINTER_AS_INT(node_argv));

  node_select_single(*C, node);

  PointerRNA props_ptr = WM_operator_properties_create("NODE_OT_comment_edit");
  RNA_boolean_set(&props_ptr, "use_active", true);
  WM_operator_name_call(
      C, "NODE_OT_comment_edit", wm::OpCallContext::InvokeDefault, &props_ptr, nullptr);
  WM_operator_properties_free(&props_ptr);
}

static bool comment_node_is_edit(const SpaceNode &snode, const bNode &node)
{
  return snode.runtime->comment_identifier_to_edit == node.identifier;
}

static void comment_node_prepare_for_draw(const bContext &C,
                                          bNodeTree &ntree,
                                          bNode &node,
                                          ui::Block &block)
{
  Main &bmain = *CTX_data_main(&C);
  SpaceNode &snode = *CTX_wm_space_node(&C);
  NodeComment &storage = *static_cast<NodeComment *>(node.storage);
  const bool is_edit = comment_node_is_edit(snode, node);
  const StringRef text = storage.text;

  const float2 loc = node_to_view(node.location);
  PointerRNA node_ptr = RNA_pointer_create_discrete(&ntree.id, RNA_Node, &node);

  float bottom_y;
  if (is_edit) {
    const int but_h = ui::textbox_but_height(storage.textbox_state_node);
    ui::Button *but = uiDefButTextBoxR(&block,
                                       &node_ptr,
                                       "text",
                                       &storage.textbox_state_node,
                                       loc.x,
                                       loc.y - but_h,
                                       int(node.width * UI_SCALE_FAC));
    /* Same approach to detecting when a text property is not active anymore is used elsewhere
     * (e.g. #outliner_buttons) */
    if (!ui::button_active_only(&C, CTX_wm_region(&C), &block, but)) {
      snode.runtime->comment_identifier_to_edit.reset();
      WM_event_add_notifier(&C, NC_NODE | ND_DISPLAY, nullptr);
    }
    bottom_y = loc.y - but_h;
  }
  else {
    /* Different paddings are used here to compensate for padding applied elsewhere. */
    const int pad_left = 0.4 * UI_UNIT_X;
    const int pad_right = 0.45 * UI_UNIT_X;
    const int pad_top = 0.4 * UI_UNIT_Y;
    const int pad_bottom = 0.4 * UI_UNIT_Y;

    ui::Layout &layout = ui::block_layout(&block,
                                          ui::LayoutDirection::Vertical,
                                          ui::LayoutType::Panel,
                                          loc.x + pad_left,
                                          loc.y - pad_top,
                                          node.width * UI_SCALE_FAC - pad_left - pad_right,
                                          0,
                                          0,
                                          ui::style_get_dpi());
    layout.label_markdown(text);
    block_align_end(&block);
    bottom_y = ui::block_layout_resolve(&block).y - pad_bottom;
  }

  const float icon_pad = 0.15f * U.widget_unit;
  float height = std::max<float>(is_edit || !text.trim().is_empty() ? loc.y - bottom_y : 0,
                                 NODE_HEADER_ICON_SIZE + 2 * icon_pad + 0.1 * U.widget_unit);

  node.runtime->draw_bounds.xmin = loc.x;
  node.runtime->draw_bounds.xmax = loc.x + node.width * UI_SCALE_FAC;
  node.runtime->draw_bounds.ymin = loc.y - height;
  node.runtime->draw_bounds.ymax = loc.y;

  if (!is_edit && node.is_selected() && BKE_id_is_editable(&bmain, &ntree.id)) {
    block_emboss_set(&block, ui::EmbossType::None);
    const int but_x = node.runtime->draw_bounds.xmax - icon_pad - NODE_HEADER_ICON_SIZE;
    const int but_y = node.runtime->draw_bounds.ymax - icon_pad - NODE_HEADER_ICON_SIZE;
    ui::Button *but = uiDefIconBut(&block,
                                   ui::ButtonType::But,
                                   ICON_GREASEPENCIL,
                                   but_x,
                                   but_y,
                                   NODE_HEADER_ICON_SIZE,
                                   NODE_HEADER_ICON_SIZE,
                                   nullptr,
                                   0,
                                   0,
                                   "");
    /* The operator already adds an undo step, so no need for the button to also add one. */
    button_flag_disable(but, ui::BUT_UNDO);
    button_func_set(but, node_comment_edit_button_cb, POINTER_FROM_INT(node.identifier), nullptr);
    block_emboss_set(&block, ui::EmbossType::Emboss);
  }
}

static void node_update_nodetree(const bContext &C,
                                 TreeDrawContext &tree_draw_ctx,
                                 bNodeTree &ntree,
                                 Span<bNode *> nodes,
                                 Span<ui::Block *> blocks)
{
  /* Make sure socket "used" tags are correct, for displaying value buttons. */
  SpaceNode *snode = CTX_wm_space_node(&C);

  count_multi_input_socket_links(ntree, *snode);

  for (const int i : nodes.index_range()) {
    bNode &node = *nodes[i];
    ui::Block &block = *blocks[node.index()];
    if (node.is_frame()) {
      /* Frame sizes are calculated after all other nodes have calculating their #draw_bounds. */
      continue;
    }

    if (node.is_reroute()) {
      reroute_node_prepare_for_draw(node);
    }
    else if (node.is_type("NodeComment"_ustr)) {
      comment_node_prepare_for_draw(C, ntree, node, block);
    }
    else {
      if (node.flag & NODE_COLLAPSED) {
        node_update_collapsed(node, block);
      }
      else {
        node_update_basis(C, tree_draw_ctx, ntree, node, block);
      }
    }
  }

  /* Now calculate the size of frame nodes, which can depend on the size of other nodes. */
  for (bNode *frame : ntree.root_frames()) {
    calc_node_frame_dimensions(C, tree_draw_ctx, *snode, *frame);
  }
}

static void node_frame_get_color(const bNode &node, float r_color[4])
{
  if (node.flag & NODE_CUSTOM_COLOR) {
    rgba_float_args_set(r_color, node.color[0], node.color[1], node.color[2], 1.0f);
  }
  else {
    /* Checking for nested frames. */
    int depth = 0;
    for (const bNode *parent = node.parent; parent; parent = parent->parent) {
      depth++;
    }
    if (depth % 2 == 0) {
      ui::theme::get_color_4fv(TH_NODE_FRAME, r_color);
    }
    else {
      ui::theme::get_color_shade_4fv(TH_NODE_FRAME, 20, r_color);
    }
  }
}

static void node_frame_get_label_color(const float bgcolor[4], uchar r_color[3])
{
  float text_color_rgb[3];
  ui::theme::get_color_3fv(TH_TEXT, text_color_rgb);

  float text_color_hsl[3];
  rgb_to_hsl_v(text_color_rgb, text_color_hsl);

  if (srgb_to_grayscale(bgcolor) > 0.5f) {
    /* Light background -> dark text. */
    text_color_hsl[2] = 0.05f;
  }
  else {
    /* Dark background -> light text. */
    text_color_hsl[2] = 0.95f;
  }

  hsl_to_rgb_v(text_color_hsl, text_color_rgb);
  rgb_float_to_uchar(r_color, text_color_rgb);
}

static void frame_node_draw_label(const bNode &node, const SpaceNode &snode)
{
  BLFStyle style = ui::fontstyle_blf(&ui::style_get()->widget);
  BLFDrawParams params;
  const NodeFrame *data = static_cast<const NodeFrame *>(node.storage);

  /* Setting the aspect and then counter-scaling by aspect in the size has no effect on the
   * rendered text size, because the two adjustments cancel each other out. But, using aspect
   * renders the text at higher resolution, which sharpens the rasterization of the text. */
  const float aspect = snode.runtime->aspect;
  params.aspect = float3(aspect, aspect, 1.0f);
  style.size = data->label_size * UI_SCALE_FAC / aspect;

  const FrameNodeLayout frame_layout = frame_node_layout(node);

  /* Calculate frame background color to determine text contrast. */
  float bgcolor[4];
  node_frame_get_color(node, bgcolor);

  /* The Text color changes according to background color. */
  uchar text_color[3];
  node_frame_get_label_color(bgcolor, text_color);
  rgb_uchar_to_float(params.color, text_color);

  const float label_width = BLF_width(style, node.label) * aspect;

  const rctf &rct = node.runtime->draw_bounds;
  const float label_x = BLI_rctf_cent_x(&rct) - (0.5f * label_width);
  const float label_y = rct.ymax - frame_layout.label_baseline;

  /* Label. */
  if (frame_layout.has_label) {
    params.position = float3(label_x, label_y, 0);
    BLF_draw(style, params, node.label);
  }

  /* Draw text body. */
  if (node.id) {
    const Text *text = id_cast<const Text *>(node.id);
    const float line_spacing = BLF_metrics(style).line_height * aspect;
    const float line_width = (BLI_rctf_size_x(&rct) - 2 * frame_layout.margin) / aspect;

    const float x = rct.xmin + frame_layout.margin;
    float y = rct.ymax - frame_layout.label_height -
              (frame_layout.has_label ? line_spacing + frame_layout.margin : 0);

    const int y_min = rct.ymin + frame_layout.margin;

    params.clip_rect = rcti{
        int(rct.xmin), int(rct.xmax), int(rct.ymin + frame_layout.margin), int(rct.ymax)};

    style.flags |= BLF_WORD_WRAP;
    style.wrap_width = int(line_width);

    for (const TextLine &line : text->lines) {
      if (line.line[0]) {
        params.position = float3(x, y, 0);
        ResultBLF info;
        BLF_draw(style, params, StringRef(line.line, line.len), &info);
        y -= line_spacing * info.lines;
      }
      else {
        y -= line_spacing;
      }
      if (y < y_min) {
        break;
      }
    }
  }
}

static void frame_node_draw_background(const ARegion &region,
                                       const SpaceNode &snode,
                                       const bNode &node)
{
  /* Skip if out of view. */
  if (BLI_rctf_isect(&node.runtime->draw_bounds, &region.v2d.cur, nullptr) == false) {
    return;
  }

  /* Use opacity from theme, but color from the frame. */
  float temp_theme_color[4];
  ui::theme::get_color_4fv(TH_NODE_FRAME, temp_theme_color);
  const float alpha = temp_theme_color[3];

  float color[4];
  node_frame_get_color(node, color);
  color[3] = alpha;

  node_draw_shadow(snode, node, BASIS_RAD, alpha);

  const rctf &rct = node.runtime->draw_bounds;
  draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_roundbox_4fv(&rct, true, BASIS_RAD, color);
}

static void frame_node_draw_outline(const ARegion &region,
                                    const SpaceNode &snode,
                                    const bNode &node)
{
  /* Skip if out of view. */
  const rctf &rct = node.runtime->draw_bounds;
  if (BLI_rctf_isect(&rct, &region.v2d.cur, nullptr) == false) {
    return;
  }

  ColorTheme4f outline_color;
  bool draw_outline = false;

  if (snode.runtime->frame_identifier_to_highlight == node.identifier) {
    draw_outline = true;
    ui::theme::get_color_shade_alpha_4fv(TH_ACTIVE, 0, -100, outline_color);
  }
  else if (node.is_selected()) {
    draw_outline = true;
    if (node.flag & NODE_ACTIVE) {
      ui::theme::get_color_shade_alpha_4fv(TH_ACTIVE, 0, -40, outline_color);
    }
    else {
      ui::theme::get_color_shade_alpha_4fv(TH_SELECT, 0, -40, outline_color);
    }
  }

  if (draw_outline) {
    ui::draw_roundbox_aa(&rct, false, BASIS_RAD, outline_color);
  }
}

static void frame_node_draw_overlay(const bContext &C,
                                    TreeDrawContext &tree_draw_ctx,
                                    const ARegion &region,
                                    const SpaceNode &snode,
                                    const bNode &node,
                                    ui::Block &block)
{
  /* Skip if out of view. */
  if (BLI_rctf_isect(&node.runtime->draw_bounds, &region.v2d.cur, nullptr) == false) {
    block_end_ex(&C,
                 tree_draw_ctx.bmain,
                 tree_draw_ctx.window,
                 tree_draw_ctx.scene,
                 tree_draw_ctx.region,
                 tree_draw_ctx.depsgraph,
                 &block);
    return;
  }

  /* Label and text. */
  frame_node_draw_label(node, snode);

  node_draw_extra_info_panel(C, tree_draw_ctx, snode, node, nullptr, block);

  block_end_ex(&C,
               tree_draw_ctx.bmain,
               tree_draw_ctx.window,
               tree_draw_ctx.scene,
               tree_draw_ctx.region,
               tree_draw_ctx.depsgraph,
               &block);
  block_draw(&C, &block);
}

static Set<const bNodeSocket *> find_sockets_on_active_gizmo_paths(
    const bContext &C, const SpaceNode &snode, bke::ComputeContextCache &compute_context_cache)
{
  const std::optional<ed::space_node::ObjectAndModifier> object_and_modifier =
      ed::space_node::get_geometry_nodes_modifier_for_node_editor(snode);
  if (!object_and_modifier) {
    return {};
  }
  snode.edittree->ensure_topology_cache();

  const ComputeContext *current_compute_context = ed::space_node::compute_context_for_edittree(
      snode, compute_context_cache);
  if (!current_compute_context) {
    return {};
  }

  Set<const bNodeSocket *> sockets_on_gizmo_paths;

  nodes::gizmos::foreach_active_gizmo(
      C,
      compute_context_cache,
      [&](const Object &gizmo_object,
          const NodesModifierData &gizmo_nmd,
          const ComputeContext &gizmo_context,
          const bNode &gizmo_node,
          const bNodeSocket &gizmo_socket) {
        if (&gizmo_object != object_and_modifier->object) {
          return;
        }
        if (&gizmo_nmd != object_and_modifier->nmd) {
          return;
        }
        nodes::gizmos::foreach_socket_on_gizmo_path(
            gizmo_context,
            gizmo_node,
            gizmo_socket,
            [&](const ComputeContext &compute_context,
                const bNodeSocket &socket,
                const nodes::inverse_eval::ElemVariant & /*elem*/) {
              if (compute_context.hash() == current_compute_context->hash()) {
                sockets_on_gizmo_paths.add(&socket);
              }
            });
      });

  return sockets_on_gizmo_paths;
}

/**
 * Returns the reroute node linked to the input of the given reroute, if there is one.
 */
static const bNode *reroute_node_get_linked_reroute(const bNode &reroute)
{
  BLI_assert(reroute.is_reroute());

  const bNodeSocket *input_socket = reroute.input_sockets().first();
  if (input_socket->directly_linked_links().is_empty()) {
    return nullptr;
  }
  const bNodeLink *input_link = input_socket->directly_linked_links().first();
  const bNode *from_node = input_link->fromnode;
  return from_node->is_reroute() ? from_node : nullptr;
}

/**
 * The auto label overlay displays a label on reroute nodes based on the user-defined label of a
 * linked reroute upstream.
 */
static StringRef reroute_node_get_auto_label(TreeDrawContext &tree_draw_ctx,
                                             const bNode &src_reroute)
{
  BLI_assert(src_reroute.is_reroute());

  if (src_reroute.label[0] != '\0') {
    return src_reroute.label;
  }

  Map<const bNode *, StringRef> &reroute_auto_labels = tree_draw_ctx.reroute_auto_labels;

  StringRef label;
  Vector<const bNode *> reroute_path;

  /* Traverse reroute path backwards until label, non-reroute node or link-cycle is found. */
  for (const bNode *reroute = &src_reroute; reroute;
       reroute = reroute_node_get_linked_reroute(*reroute))
  {
    reroute_path.append(reroute);
    if (const StringRef *label_ptr = reroute_auto_labels.lookup_ptr(reroute)) {
      label = *label_ptr;
      break;
    }
    if (reroute->label[0] != '\0') {
      label = reroute->label;
      break;
    }
    /* This makes sure that the loop eventually ends even if there are link-cycles. */
    reroute_auto_labels.add(reroute, "");
  }

  /* Remember the label for each node on the path to avoid recomputing it. */
  for (const bNode *reroute : reroute_path) {
    reroute_auto_labels.add_overwrite(reroute, label);
  }

  return label;
}

static void reroute_node_draw_body(const bContext &C,
                                   const SpaceNode &snode,
                                   const bNodeTree &ntree,
                                   const bNode &node,
                                   ui::Block &block,
                                   const bool selected)
{
  BLI_assert(node.is_reroute());

  bNodeSocket &sock = *node.inputs.first();

  PointerRNA nodeptr = RNA_pointer_create_discrete(
      const_cast<ID *>(&ntree.id), RNA_Node, const_cast<bNode *>(&node));

  ColorTheme4f socket_color;
  ColorTheme4f outline_color;

  node_socket_color_get(C, ntree, nodeptr, sock, socket_color);
  node_socket_outline_color_get(selected, sock.type, outline_color);

  const float2 location = float2(BLI_rctf_cent_x(&node.runtime->draw_bounds),
                                 BLI_rctf_cent_y(&node.runtime->draw_bounds));
  const float2 size = float2(BLI_rctf_size_x(&node.runtime->draw_bounds),
                             BLI_rctf_size_y(&node.runtime->draw_bounds));

  if (is_task_exec_socket(sock)) {
    const bNodeSocket *out_sock = node.outputs.first();
    const bool is_linked = sock.is_directly_linked() ||
                           (out_sock != nullptr && out_sock->is_directly_linked());
    draw_task_exec_socket(location,
                          0.5f * size.x,
                          socket_color,
                          outline_color,
                          NODE_SOCKET_OUTLINE,
                          is_linked,
                          selected);
  }
  else {
    node_draw_nodesocket(&node.runtime->draw_bounds,
                         socket_color,
                         outline_color,
                         NODE_SOCKET_OUTLINE,
                         sock.display_shape,
                         snode.runtime->aspect);
  }

  node_socket_tooltip_set(block, sock.index_in_tree(), location, size);
}

static void reroute_node_draw_label(TreeDrawContext &tree_draw_ctx,
                                    const SpaceNode &snode,
                                    const bNode &node,
                                    ui::Block &block)
{
  const bool has_label = node.label[0] != '\0';
  const bool use_auto_label = !has_label && (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) &&
                              (snode.overlay.flag & SN_OVERLAY_SHOW_REROUTE_AUTO_LABELS);

  if (!has_label && !use_auto_label) {
    return;
  }

  /* Don't show the automatic label, when being zoomed out. */
  if (!has_label && !draw_node_details(snode)) {
    return;
  }

  const StringRef text = has_label ? node.label : reroute_node_get_auto_label(tree_draw_ctx, node);
  if (text.is_empty()) {
    return;
  }

  const short width = 512;
  const int x = BLI_rctf_cent_x(&node.runtime->draw_bounds) - (width / 2);
  const int y = node.runtime->draw_bounds.ymax - 4 * UI_SCALE_FAC;

  ui::Button *label_but = uiDefBut(
      &block, ui::ButtonType::Label, text, x, y, width, NODE_DY, nullptr, 0, 0, std::nullopt);

  button_drawflag_disable(label_but, ui::BUT_TEXT_LEFT);

  if (use_auto_label && !node.is_selected()) {
    button_flag_enable(label_but, ui::BUT_INACTIVE);
  }
}

static void reroute_node_draw(const bContext &C,
                              TreeDrawContext &tree_draw_ctx,
                              ARegion &region,
                              const SpaceNode &snode,
                              bNodeTree &ntree,
                              const bNode &node,
                              ui::Block &block)
{
  const rctf &rct = node.runtime->draw_bounds;
  const View2D &v2d = region.v2d;

  /* Skip if out of view. */
  if (rct.xmax < v2d.cur.xmin || rct.xmin > v2d.cur.xmax || rct.ymax < v2d.cur.ymin ||
      node.runtime->draw_bounds.ymin > v2d.cur.ymax)
  {
    block_end_ex(&C,
                 tree_draw_ctx.bmain,
                 tree_draw_ctx.window,
                 tree_draw_ctx.scene,
                 tree_draw_ctx.region,
                 tree_draw_ctx.depsgraph,
                 &block);
    return;
  }

  if (draw_node_details(snode)) {
    reroute_node_draw_label(tree_draw_ctx, snode, node, block);
  }

  /* Only draw the input socket, since all sockets are at the same location. */
  const bool selected = node.is_selected();
  reroute_node_draw_body(C, snode, ntree, node, block, selected);

  block_end_ex(&C,
               tree_draw_ctx.bmain,
               tree_draw_ctx.window,
               tree_draw_ctx.scene,
               tree_draw_ctx.region,
               tree_draw_ctx.depsgraph,
               &block);
  block_draw(&C, &block);
}

static void node_draw_comment(const bContext &C,
                              TreeDrawContext &tree_draw_ctx,
                              ARegion &region,
                              bNode &node,
                              ui::Block &block)
{
  const SpaceNode &snode = *CTX_wm_space_node(&C);
  const rctf &rct = node.runtime->draw_bounds;
  const View2D &v2d = region.v2d;

  /* Skip if out of view. */
  if (rct.xmax < v2d.cur.xmin || rct.xmin > v2d.cur.xmax || rct.ymax < v2d.cur.ymin ||
      node.runtime->draw_bounds.ymin > v2d.cur.ymax)
  {
    block_end_ex(&C,
                 tree_draw_ctx.bmain,
                 tree_draw_ctx.window,
                 tree_draw_ctx.scene,
                 tree_draw_ctx.region,
                 tree_draw_ctx.depsgraph,
                 &block);
    return;
  }

  node_draw_shadow(snode, node, BASIS_RAD, 1.0f);

  const bool is_edit = comment_node_is_edit(snode, node);

  if (!is_edit) {
    ColorTheme4f color;
    node_frame_get_color(node, color);
    ui::draw_roundbox_corner_set(ui::CNR_ALL);
    ui::draw_roundbox_4fv(&rct, true, BASIS_RAD, color);
  }

  block_end_ex(&C,
               tree_draw_ctx.bmain,
               tree_draw_ctx.window,
               tree_draw_ctx.scene,
               tree_draw_ctx.region,
               tree_draw_ctx.depsgraph,
               &block);
  block_draw(&C, &block);

  if (node.flag & SELECT && !is_edit) {
    ColorTheme4f outline_color;
    if (node.flag & NODE_ACTIVE) {
      ui::theme::get_color_shade_alpha_4fv(TH_ACTIVE, 0, -40, outline_color);
    }
    else {
      ui::theme::get_color_shade_alpha_4fv(TH_SELECT, 0, -40, outline_color);
    }
    ui::draw_roundbox_4fv(&rct, false, BASIS_RAD, outline_color);
  }
}

static void node_draw(const bContext &C,
                      TreeDrawContext &tree_draw_ctx,
                      ARegion &region,
                      const SpaceNode &snode,
                      bNodeTree &ntree,
                      bNode &node,
                      ui::Block &block)
{
  if (node.is_frame()) {
    /* Should have been drawn before already. */
    BLI_assert_unreachable();
  }
  else if (node.is_type("NodeComment"_ustr)) {
    node_draw_comment(C, tree_draw_ctx, region, node, block);
  }
  else if (node.is_reroute()) {
    reroute_node_draw(C, tree_draw_ctx, region, snode, ntree, node, block);
  }
  else {
    const View2D &v2d = region.v2d;
    if (node.flag & NODE_COLLAPSED) {
      node_draw_collapsed(C, tree_draw_ctx, v2d, snode, ntree, node, block);
    }
    else {
      node_draw_basis(C, tree_draw_ctx, v2d, snode, ntree, node, block);
    }
  }
}

static void add_rect_corner_positions(Vector<float2> &positions, const rctf &rect)
{
  positions.append({rect.xmin, rect.ymin});
  positions.append({rect.xmin, rect.ymax});
  positions.append({rect.xmax, rect.ymin});
  positions.append({rect.xmax, rect.ymax});
}

static void find_bounds_by_zone_recursive(const SpaceNode &snode,
                                          const bNodeTreeZone &zone,
                                          const Span<const bNodeTreeZone *> all_zones,
                                          MutableSpan<Vector<float2>> r_bounds_by_zone)
{
  const float node_padding = NODE_ZONE_PADDING;
  const float zone_padding = ZONE_ZONE_PADDING;

  Vector<float2> &bounds = r_bounds_by_zone[zone.index];
  if (!bounds.is_empty()) {
    return;
  }

  Vector<float2> possible_bounds;
  for (const bNodeTreeZone *child_zone : zone.child_zones) {
    find_bounds_by_zone_recursive(snode, *child_zone, all_zones, r_bounds_by_zone);
    const Span<float2> child_bounds = r_bounds_by_zone[child_zone->index];
    for (const float2 &pos : child_bounds) {
      rctf rect;
      BLI_rctf_init_pt_radius(&rect, pos, zone_padding);
      add_rect_corner_positions(possible_bounds, rect);
    }
  }
  for (const int child_node_id : zone.child_node_ids) {
    const bNode *child_node = snode.edittree->node_by_id(child_node_id);
    if (!child_node) {
      /* Can happen when drawing zone errors. */
      continue;
    }
    rctf rect = child_node->runtime->draw_bounds;
    BLI_rctf_pad(&rect, node_padding, node_padding);
    add_rect_corner_positions(possible_bounds, rect);
  }
  if (const bNode *input_node = zone.input_node()) {
    const rctf &draw_bounds = input_node->runtime->draw_bounds;
    rctf rect = draw_bounds;
    BLI_rctf_pad(&rect, node_padding, node_padding);
    rect.xmin = math::interpolate(draw_bounds.xmin, draw_bounds.xmax, 0.25f);
    add_rect_corner_positions(possible_bounds, rect);
  }
  if (const bNode *output_node = zone.output_node()) {
    const rctf &draw_bounds = output_node->runtime->draw_bounds;
    rctf rect = draw_bounds;
    BLI_rctf_pad(&rect, node_padding, node_padding);
    rect.xmax = math::interpolate(draw_bounds.xmin, draw_bounds.xmax, 0.75f);
    add_rect_corner_positions(possible_bounds, rect);
  }

  if (snode.runtime->linkdrag) {
    for (const bNodeLink &link : snode.runtime->linkdrag->links) {
      if (link.fromnode == nullptr) {
        continue;
      }
      if (zone.contains_node_recursively(*link.fromnode) &&
          zone.output_node_id != link.fromnode->identifier)
      {
        const float2 pos = node_link_bezier_points_dragged(snode, link)[3];
        rctf rect;
        BLI_rctf_init_pt_radius(&rect, pos, node_padding);
        add_rect_corner_positions(possible_bounds, rect);
      }
    }
  }

  Vector<int> convex_indices(possible_bounds.size());
  const int convex_positions_num = BLI_convexhull_2d(possible_bounds, convex_indices.data());
  convex_indices.resize(convex_positions_num);

  for (const int i : convex_indices) {
    bounds.append(possible_bounds[i]);
  }
}

static void node_draw_zones_and_frames(const ARegion &region,
                                       const SpaceNode &snode,
                                       const bNodeTree &ntree)
{
  const bNodeTreeZones *zones = ntree.zones();
  if (!zones) {
    /* Try use backup zones. */
    zones = ntree.runtime->last_valid_zones.get();
  }
  const int zones_num = zones ? zones->zones.size() : 0;

  Array<Vector<float2>> bounds_by_zone(zones_num);
  Array<std::optional<bke::CurvesGeometry>> fillet_curve_by_zone(zones_num);
  /* Bounding box area of zones is used to determine draw order. */
  Array<float> bounding_box_width_by_zone(zones_num);

  for (const int zone_i : IndexRange(zones_num)) {
    const bNodeTreeZone &zone = *zones->zones[zone_i];

    find_bounds_by_zone_recursive(snode, zone, zones->zones, bounds_by_zone);
    const Span<float2> boundary_positions = bounds_by_zone[zone_i];
    const int boundary_positions_num = boundary_positions.size();
    if (boundary_positions_num < 3) {
      /* Can happen when drawing zone errors. */
      continue;
    }

    const Bounds<float2> bounding_box = *bounds::min_max(boundary_positions);
    const float bounding_box_width = bounding_box.max.x - bounding_box.min.x;
    bounding_box_width_by_zone[zone_i] = bounding_box_width;

    bke::CurvesGeometry boundary_curve(boundary_positions_num, 1);
    boundary_curve.cyclic_for_write().first() = true;
    boundary_curve.fill_curve_types(CURVE_TYPE_POLY);
    MutableSpan<float3> boundary_curve_positions = boundary_curve.positions_for_write();
    boundary_curve.offsets_for_write().copy_from({0, boundary_positions_num});
    for (const int i : boundary_positions.index_range()) {
      boundary_curve_positions[i] = float3(boundary_positions[i], 0.0f);
    }

    fillet_curve_by_zone[zone_i] = geometry::fillet_curves_poly(
        boundary_curve,
        IndexRange(1),
        VArray<float>::from_single(BASIS_RAD, boundary_positions_num),
        VArray<int>::from_single(5, boundary_positions_num),
        true,
        {});
  }

  const View2D &v2d = region.v2d;
  float scale;
  ui::view2d_scale_get(&v2d, &scale, nullptr);
  float line_width = 1.0f * scale;
  float viewport[4] = {};
  GPU_viewport_size_get_f(viewport);

  const auto get_theme_id = [&](const int zone_i) {
    const bNode *node = zones->zones[zone_i]->output_node();
    if (!node) {
      return TH_REDALERT;
    }
    const bke::bNodeZoneType *zone_type = bke::zone_type_by_node_type(node->type_legacy);
    if (!zone_type) {
      return TH_REDALERT;
    }
    return ThemeColorID(zone_type->theme_id);
  };

  const uint pos = GPU_vertformat_attr_add(
      immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32_32);

  using ZoneOrNode = std::variant<const bNodeTreeZone *, const bNode *>;
  Vector<ZoneOrNode> draw_order;
  for (const int zone_i : IndexRange(zones_num)) {
    draw_order.append(zones->zones[zone_i]);
  }
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_frame()) {
      draw_order.append(node);
    }
  }
  auto get_zone_or_node_width = [&](const ZoneOrNode &zone_or_node) {
    if (const bNodeTreeZone *const *zone_p = std::get_if<const bNodeTreeZone *>(&zone_or_node)) {
      const bNodeTreeZone &zone = **zone_p;
      return bounding_box_width_by_zone[zone.index];
    }
    if (const bNode *const *node_p = std::get_if<const bNode *>(&zone_or_node)) {
      const bNode &node = **node_p;
      return BLI_rctf_size_x(&node.runtime->draw_bounds);
    }
    BLI_assert_unreachable();
    return 0.0f;
  };
  std::ranges::sort(draw_order, [&](const ZoneOrNode &a, const ZoneOrNode &b) {
    /* Draw zones with smaller bounding box on top to make them visible. */
    return get_zone_or_node_width(a) > get_zone_or_node_width(b);
  });

  for (const ZoneOrNode &zone_or_node : draw_order) {
    if (const bNodeTreeZone *const *zone_p = std::get_if<const bNodeTreeZone *>(&zone_or_node)) {
      const bNodeTreeZone &zone = **zone_p;
      const int zone_i = zone.index;
      float zone_color[4];
      ui::theme::get_color_4fv(get_theme_id(zone_i), zone_color);
      if (zone_color[3] == 0.0f) {
        continue;
      }
      if (!fillet_curve_by_zone[zone_i].has_value()) {
        /* Can happen when drawing zone errors. */
        continue;
      }
      const Span<float3> fillet_boundary_positions = fillet_curve_by_zone[zone_i]->positions();
      /* Draw the background. */
      immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);
      immUniformThemeColorBlend(TH_BACK, get_theme_id(zone_i), zone_color[3]);

      immBegin(GPU_PRIM_TRI_FAN, fillet_boundary_positions.size() + 1);
      for (const float3 &p : fillet_boundary_positions) {
        immVertex3fv(pos, p);
      }
      immVertex3fv(pos, fillet_boundary_positions[0]);
      immEnd();

      immUnbindProgram();
    }
    if (const bNode *const *node_p = std::get_if<const bNode *>(&zone_or_node)) {
      const bNode &node = **node_p;
      frame_node_draw_background(region, snode, node);
    }
  }

  GPU_blend(GPU_BLEND_ALPHA);

  /* Draw all the contour lines after to prevent them from getting hidden by overlapping zones. */
  for (const ZoneOrNode &zone_or_node : draw_order) {
    if (const bNodeTreeZone *const *zone_p = std::get_if<const bNodeTreeZone *>(&zone_or_node)) {
      const bNodeTreeZone &zone = **zone_p;
      const int zone_i = zone.index;
      if (!fillet_curve_by_zone[zone_i].has_value()) {
        /* Can happen when drawing zone errors. */
        continue;
      }
      const Span<float3> fillet_boundary_positions = fillet_curve_by_zone[zone_i]->positions();
      /* Draw the contour lines. */
      immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);

      immUniform2fv("viewportSize", &viewport[2]);
      immUniform1f("lineWidth", line_width * U.pixelsize);

      const ThemeColorID theme_id = ntree.runtime->invalid_zone_output_node_ids.contains(
                                        *zone.output_node_id) ?
                                        TH_REDALERT :
                                        get_theme_id(zone_i);

      immUniformThemeColorAlpha(theme_id, 1.0f);
      immBegin(GPU_PRIM_LINE_STRIP, fillet_boundary_positions.size() + 1);
      for (const float3 &p : fillet_boundary_positions) {
        immVertex3fv(pos, p);
      }
      immVertex3fv(pos, fillet_boundary_positions[0]);
      immEnd();

      immUnbindProgram();
    }
    if (const bNode *const *node_p = std::get_if<const bNode *>(&zone_or_node)) {
      const bNode &node = **node_p;
      frame_node_draw_outline(region, snode, node);
    }
  }

  GPU_blend(GPU_BLEND_NONE);
}

static void draw_frame_overlays(const bContext &C,
                                TreeDrawContext &tree_draw_ctx,
                                const ARegion &region,
                                const SpaceNode &snode,
                                const bNodeTree &ntree,
                                Span<ui::Block *> blocks)
{
  for (const bNode *node : ntree.nodes_by_type("NodeFrame"_ustr)) {
    frame_node_draw_overlay(C, tree_draw_ctx, region, snode, *node, *blocks[node->index()]);
  }
}

/**
 * Tries to find a position on the link where we can draw link information like an error icon. If
 * the link center is not visible, it finds the closest point to the link center that's still
 * visible with some padding if possible. If none such point is found, nullopt is returned.
 */
static std::optional<float2> find_visible_center_of_link(const View2D &v2d,
                                                         const SpaceNode &snode,
                                                         const bNodeLink &link,
                                                         const float radius,
                                                         const float region_padding)
{
  /* Compute center of the link because that's used as "ideal" position. */
  const float2 start = socket_link_connection_location(*link.fromnode, *link.fromsock, link);
  const float2 end = socket_link_connection_location(*link.tonode, *link.tosock, link);
  const float2 center = math::midpoint(start, end);

  /* The rectangle that we would like to stay within if possible. */
  rctf inner_rect = v2d.cur;
  BLI_rctf_pad(&inner_rect, -(region_padding + radius), -(region_padding + radius));

  if (BLI_rctf_isect_pt_v(&inner_rect, center)) {
    /* The center is visible. */
    return center;
  }

  /* The rectangle containing all points which are valid result positions. */
  rctf outer_rect = v2d.cur;
  BLI_rctf_pad(&outer_rect, radius, radius);

  /* Get the straight individual link segments. */
  std::array<float2, NODE_LINK_RESOL + 1> link_points;
  node_link_bezier_points_evaluated(snode, link, link_points);

  const float required_socket_distance = UI_UNIT_X;
  /* Define a cost function that returns a value that is larger the worse the given position is.
   * The point on the link with the lowest cost will be picked. */
  const auto cost_function = [&](const float2 &p) -> float {
    const float distance_to_inner_rect = std::max(BLI_rctf_length_x(&inner_rect, p.x),
                                                  BLI_rctf_length_y(&inner_rect, p.y));
    const float distance_to_center = math::distance(p, center);

    /* Set a high cost when the point is close to a socket. The distance to the center still has to
     * be taken account though. Otherwise there is bad behavior when both sockets are close to the
     * point. */
    const float distance_to_socket = std::min(math::distance(p, start), math::distance(p, end));
    if (distance_to_socket < required_socket_distance) {
      return 1e5f + distance_to_center;
    }
    return
        /* The larger the distance to the link center, the higher the cost.
         * The importance of this distance decreases the further the center is away. */
        std::sqrt(distance_to_center)
        /* The larger the distance to the inner rectangle, the higher the cost. Apply an additional
         * factor because it's more important that the position stays visible than that it is at
         * the center. */
        + 10.0f * distance_to_inner_rect;
  };

  /* Iterate over visible points on the link, compute the cost of each and pick the best one. A
   * more direct algorithm to find a good position would be nice. However, that seems to be
   * surprisingly tricky to achieve without resulting in very "jumpy" positions, especially when
   * the link is colinear to the region border. */
  float best_cost;
  std::optional<float2> best_position;
  for (const int i : IndexRange(link_points.size() - 1)) {
    float2 p0 = link_points[i];
    float2 p1 = link_points[i + 1];
    if (!BLI_rctf_clamp_segment(&outer_rect, p0, p1)) {
      continue;
    }
    const float length = math::distance(p0, p1);
    const float point_distance = 1.0f;
    /* Might be possible to do a smarter scan of the cost function using some sort of binary sort,
     * but it's not entirely straight forward because the cost function is not monotonic. */
    const int points_to_check = std::max(2, 1 + int(length / point_distance));
    for (const int j : IndexRange(points_to_check)) {
      const float t = float(j) / (points_to_check - 1);
      const float2 p = math::interpolate(p0, p1, t);
      const float cost = cost_function(p);
      if (!best_position.has_value() || cost < best_cost) {
        best_cost = cost;
        best_position = p;
      }
    }
  }
  return best_position;
}

static void draw_link_errors(const bContext &C,
                             SpaceNode &snode,
                             const bNodeLink &link,
                             const Span<bke::NodeLinkError> errors,
                             ui::Block &invalid_links_block)
{
  const ARegion &region = *CTX_wm_region(&C);
  if (errors.is_empty()) {
    return;
  }
  if (!link.fromsock || !link.tosock || !link.fromnode || !link.tonode) {
    /* Likely because the link is being dragged. */
    return;
  }

  /* Generate full tooltip from potentially multiple errors. */
  std::string error_tooltip;
  if (errors.size() == 1) {
    error_tooltip = errors[0].tooltip;
  }
  else {
    for (const bke::NodeLinkError &error : errors) {
      error_tooltip += fmt::format("\u2022 {}\n", error.tooltip);
    }
  }

  const float bg_radius = UI_UNIT_X * 0.5f;
  const float bg_corner_radius = UI_UNIT_X * 0.2f;
  const float icon_size = UI_UNIT_X;
  const float region_padding = UI_UNIT_X * 0.5f;

  /* Compute error icon location. */
  std::optional<float2> draw_position_opt = find_visible_center_of_link(
      region.v2d, snode, link, bg_radius, region_padding);
  if (!draw_position_opt.has_value()) {
    return;
  }
  const int2 draw_position = int2(draw_position_opt.value());

  /* Draw a background for the error icon. */
  rctf bg_rect;
  BLI_rctf_init_pt_radius(&bg_rect, float2(draw_position), bg_radius);
  ColorTheme4f bg_color, alert_color;
  ui::theme::get_color_4fv(TH_REDALERT, bg_color);
  ui::theme::get_color_4fv(TH_REDALERT, alert_color);
  alert_color.a = std::min(alert_color.a + 0.4f, 0.8f);
  ui::theme::get_color_blend_3f(TH_REDALERT, TH_NODE, 1.0f - alert_color.a, bg_color);
  bg_color.a = 1.0f;
  draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_dropshadow(&bg_rect, bg_corner_radius, UI_UNIT_X * 0.2f, snode.runtime->aspect, 0.5f);
  ui::draw_roundbox_4fv(&bg_rect, true, bg_corner_radius, bg_color);

  /* Draw the icon itself with a tooltip. */
  block_emboss_set(&invalid_links_block, ui::EmbossType::None);
  ui::Button *but = uiDefIconBut(&invalid_links_block,
                                 ui::ButtonType::But,
                                 ICON_STATUS_WARNING_FILLED,
                                 draw_position.x - icon_size / 2,
                                 draw_position.y - icon_size / 2,
                                 icon_size,
                                 icon_size,
                                 nullptr,
                                 0,
                                 0,
                                 std::nullopt);
  button_func_quick_tooltip_set(
      but, [tooltip = std::move(error_tooltip)](const ui::Button * /*but*/) { return tooltip; });
}

static ui::Block &invalid_links_uiblock_init(const bContext &C)
{
  Scene *scene = CTX_data_scene(&C);
  wmWindow *window = CTX_wm_window(&C);
  ARegion *region = CTX_wm_region(&C);
  return *block_begin(&C, scene, window, region, "invalid_links", ui::EmbossType::None);
}

#define USE_DRAW_TOT_UPDATE

static void node_draw_nodetree(const bContext &C,
                               TreeDrawContext &tree_draw_ctx,
                               ARegion &region,
                               SpaceNode &snode,
                               bNodeTree &ntree,
                               Span<bNode *> nodes,
                               Span<ui::Block *> blocks)
{
#ifdef USE_DRAW_TOT_UPDATE
  BLI_rctf_init_minmax(&region.v2d.tot);
#endif

  for (const int i : nodes.index_range()) {
#ifdef USE_DRAW_TOT_UPDATE
    /* Unrelated to background nodes, update the v2d->tot,
     * can be anywhere before we draw the scroll bars. */
    BLI_rctf_union(&region.v2d.tot, &nodes[i]->runtime->draw_bounds);
#endif
  }

  /* Node lines. */
  GPU_blend(GPU_BLEND_ALPHA);
  nodelink_batch_start(snode);

  for (const bNodeLink *link : ntree.all_links()) {
    if (!bke::node_link_is_hidden(*link) && !bke::node_link_is_selected(*link)) {
      node_draw_link(C, region.v2d, snode, *link, false);
    }
  }

  /* Draw selected node links after the unselected ones, so they are shown on top. */
  for (const bNodeLink *link : ntree.all_links()) {
    if (!bke::node_link_is_hidden(*link) && bke::node_link_is_selected(*link)) {
      node_draw_link(C, region.v2d, snode, *link, true);
    }
  }

  nodelink_batch_end(snode);

  node_draw_task_exec_link_highlights(snode, ntree);

  GPU_blend(GPU_BLEND_NONE);

  draw_frame_overlays(C, tree_draw_ctx, region, snode, ntree, blocks);

  /* Draw foreground nodes, last nodes in front. */
  for (const int i : nodes.index_range()) {
    bNode &node = *nodes[i];
    if (node.is_frame()) {
      /* Those nodes are drawn before already. */
      continue;
    }

    node_draw(C, tree_draw_ctx, region, snode, ntree, node, *blocks[node.index()]);
  }

  ui::Block &invalid_links_block = invalid_links_uiblock_init(C);
  for (auto &&item : ntree.runtime->link_errors.items()) {
    if (const bNodeLink *link = item.key.try_find(ntree)) {
      if (!bke::node_link_is_hidden(*link)) {
        draw_link_errors(C, snode, *link, item.value, invalid_links_block);
      }
    }
  }
  block_end(&C, &invalid_links_block);
  block_draw(&C, &invalid_links_block);
}

/* Draw the breadcrumb on the top of the editor. */
static void draw_tree_path(const bContext &C, ARegion &region)
{
  GPU_matrix_push_projection();
  wmOrtho2_region_pixelspace(&region);

  const rcti *rect = ED_region_visible_rect(&region);

  const uiStyle *style = ui::style_get_dpi();
  const float padding_x = 16 * UI_SCALE_FAC;
  const int x = rect->xmin + padding_x;
  const int y = region.winy - UI_UNIT_Y * 0.6f;
  const int width = BLI_rcti_size_x(rect) - 2 * padding_x;

  ui::Block *block = block_begin(&C, &region, __func__, ui::EmbossType::None);
  ui::Layout &layout = ui::block_layout(
      block, ui::LayoutDirection::Vertical, ui::LayoutType::Panel, x, y, width, 1, 0, style);

  const Vector<ui::ContextPathItem> context_path = ed::space_node::context_path_for_space_node(C);
  ui::template_breadcrumbs(layout, context_path);

  ui::block_layout_resolve(block);
  block_end(&C, block);
  block_draw(&C, block);

  GPU_matrix_pop_projection();
}

static void snode_setup_v2d(SpaceNode &snode,
                            ARegion &region,
                            const float2 &center,
                            const float size_x)
{
  View2D &v2d = region.v2d;
  BLI_assert(!BLI_rctf_is_empty(&v2d.cur));
  const float aspect = BLI_rctf_size_x(&v2d.cur) / BLI_rctf_size_y(&v2d.cur);
  BLI_rctf_resize(&v2d.cur, size_x, size_x / aspect);

  /* Shift view to node tree center. */
  ui::view2d_center_set(&v2d, center[0], center[1]);
  ui::view2d_view_ortho(&v2d);

  snode.runtime->aspect = BLI_rctf_size_x(&v2d.cur) / float(region.winx);
}

static Map<const bNode *, const bNode *> find_menu_switch_sources_for_index_switch_nodes(
    const SpaceNode &snode,
    const bNodeTree &ntree,
    bke::ComputeContextCache &compute_context_cache)
{
  Map<const bNode *, const bNode *> result;
  for (const bNode *index_switch_node : ntree.nodes_by_type("GeometryNodeIndexSwitch"_ustr)) {
    const bNodeSocket &index_socket = index_switch_node->input_socket(0);
    const ComputeContext *compute_context = ed::space_node::compute_context_for_edittree_socket(
        snode, compute_context_cache, index_socket);
    if (!compute_context) {
      continue;
    }
    const std::optional<nodes::NodeInContext> menu_switch = nodes::find_origin_index_menu_switch(
        {compute_context, &index_socket}, compute_context_cache);
    if (!menu_switch) {
      continue;
    }
    result.add(index_switch_node, menu_switch->node);
  }
  return result;
}

static void draw_nodetree(const bContext &C, ARegion &region, bNodeTree &ntree)
{
  SpaceNode *snode = CTX_wm_space_node(&C);
  ntree.ensure_topology_cache();

  Array<bNode *> nodes = tree_draw_order_calc_nodes(ntree);

  Array<ui::Block *> blocks = node_uiblocks_init(C, nodes);

  bke::ComputeContextCache compute_context_cache;

  TreeDrawContext tree_draw_ctx;
  tree_draw_ctx.bmain = CTX_data_main(&C);
  tree_draw_ctx.window = CTX_wm_window(&C);
  tree_draw_ctx.scene = CTX_data_scene(&C);
  tree_draw_ctx.region = CTX_wm_region(&C);
  tree_draw_ctx.depsgraph = CTX_data_depsgraph_pointer(&C);
  tree_draw_ctx.extra_info_rows_per_node.reinitialize(nodes.size());
  tree_draw_ctx.menu_switch_source_by_index_switch =
      find_menu_switch_sources_for_index_switch_nodes(*snode, ntree, compute_context_cache);

  if (ELEM(ntree.type, NTREE_GEOMETRY, NTREE_COMPOSIT, NTREE_IMAGE)) {
    tree_draw_ctx.tree_logs = nodes::eval_log::NodesEvalLog::get_contextual_tree_logs(C);
    tree_draw_ctx.tree_logs.foreach_tree_log([&](nodes::eval_log::NodeTreeLog &log) {
      log.ensure_node_warnings(*tree_draw_ctx.bmain);
      log.ensure_execution_times();
      log.ensure_node_image_previews();
    });
  }

  BLI_SCOPED_DEFER([&]() { ntree.runtime->sockets_on_active_gizmo_paths.clear(); });
  if (ntree.type == NTREE_GEOMETRY) {
    const WorkSpace *workspace = CTX_wm_workspace(&C);
    tree_draw_ctx.active_geometry_nodes_viewer = viewer_path::find_geometry_nodes_viewer(
        workspace->viewer_path, *snode);

    /* This set of socket is used when drawing links to determine which links should use the
     * special gizmo drawing. */
    ntree.runtime->sockets_on_active_gizmo_paths = find_sockets_on_active_gizmo_paths(
        C, *snode, compute_context_cache);
  }
  else if (ntree.type == NTREE_SHADER) {
    if (USER_EXPERIMENTAL_TEST(&U, use_shader_node_previews) &&
        BKE_scene_uses_shader_previews(CTX_data_scene(&C)) &&
        snode->overlay.flag & SN_OVERLAY_SHOW_OVERLAYS &&
        snode->overlay.flag & SN_OVERLAY_SHOW_PREVIEWS)
    {
      tree_draw_ctx.nested_group_infos = get_nested_previews(C, *snode);
    }
    {
      std::lock_guard lock(ntree.runtime->shader_node_errors_mutex);
      /* Make a local copy to avoid mutex access for each node. Typically, there are only very few
       * error message. */
      tree_draw_ctx.shader_node_errors = ntree.runtime->shader_node_errors;
    }
  }

  for (const int i : nodes.index_range()) {
    const bNode &node = *nodes[i];
    tree_draw_ctx.extra_info_rows_per_node[node.index()] = node_get_extra_info(
        C, tree_draw_ctx, *snode, node);
  }

  node_update_nodetree(C, tree_draw_ctx, ntree, nodes, blocks);
  node_draw_zones_and_frames(region, *snode, ntree);
  node_draw_nodetree(C, tree_draw_ctx, region, *snode, ntree, nodes, blocks);
}

static void draw_background_color()
{
  float color[3];
  ui::theme::get_color_3fv(TH_BACK, color);
  GPU_clear_color(color[0], color[1], color[2], 1.0);
}

/**
 * 1-2-5 sequence so labels stay on integer node-space coordinates as the view zooms.
 * \a target is the desired spacing in node units; the result is never below 1.
 */
static float node_coordinate_nice_step(const float target)
{
  const float t = math::max(target, 1.0f);
  const float exp = math::floor(std::log10(t));
  const float mag = std::pow(10.0f, exp);
  const float residual = t / mag;
  float nice;
  if (residual <= 1.0f) {
    nice = 1.0f;
  }
  else if (residual <= 2.0f) {
    nice = 2.0f;
  }
  else if (residual <= 5.0f) {
    nice = 5.0f;
  }
  else {
    nice = 10.0f;
  }
  return nice * mag;
}

/** Previous 1-2-5 step, or 0 when \a major is already 1 (no unlabeled subdivision). */
static float node_coordinate_minor_step(const float major)
{
  if (major <= 1.0f) {
    return 0.0f;
  }
  const float exp = math::floor(std::log10(major * 0.999f));
  const float mag = std::pow(10.0f, exp);
  const float residual = major / mag;
  /* major == mag * {2, 5, 10} → previous is {1, 1, 2} * mag. */
  if (residual > 5.0f) {
    return 2.0f * mag;
  }
  return mag;
}

struct NodeCoordTickRange {
  int first = 0;
  int last = -1;

  bool is_empty() const
  {
    return first > last;
  }
  int count() const
  {
    return is_empty() ? 0 : last - first + 1;
  }
};

static NodeCoordTickRange node_coord_ticks(const float min_v, const float max_v, const float step_v)
{
  NodeCoordTickRange range;
  if (!(step_v > 0.0f) || !(max_v > min_v)) {
    return range;
  }
  /* Guard against pathological zooms: more than this many lines is unreadable anyway. */
  constexpr int max_ticks = 256;
  if ((max_v - min_v) / step_v > float(max_ticks)) {
    return range;
  }
  range.first = int(std::ceil(double(min_v / step_v) - 1.0e-4));
  range.last = int(std::floor(double(max_v / step_v) + 1.0e-4));
  if (range.count() > max_ticks) {
    range.last = range.first - 1;
  }
  return range;
}

static void node_coord_bind_polyline(const float width)
{
  float viewport[4];
  GPU_viewport_size_get_f(viewport);
  immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
  immUniform2fv("viewportSize", &viewport[2]);
  immUniform1f("lineWidth", math::max(width, 1.0f));
  immUniform1i("lineSmooth", 1);
}

static void node_coord_draw_axis_lines(const uint pos,
                                       const rctf &cur,
                                       const NodeCoordTickRange &range,
                                       const float step_view,
                                       const char direction)
{
  const int n = range.count();
  if (n <= 0) {
    return;
  }
  immBegin(GPU_PRIM_LINES, uint(n) * 2);
  for (int i = range.first; i <= range.last; i++) {
    const float v = float(i) * step_view;
    if (direction == 'v') {
      immVertex2f(pos, v, cur.ymin);
      immVertex2f(pos, v, cur.ymax);
    }
    else {
      immVertex2f(pos, cur.xmin, v);
      immVertex2f(pos, cur.xmax, v);
    }
  }
  immEnd();
}

static void node_coord_format_label(const float node_value, char *r_str, const uint str_maxncpy)
{
  const double rounded = std::round(double(node_value));
  if (std::abs(rounded) < 0.5) {
    BLI_strncpy_utf8(r_str, "0", str_maxncpy);
    return;
  }
  BLI_snprintf_utf8(r_str, str_maxncpy, "%.0f", rounded);
}

/**
 * 3D-view-style coordinate overlay: colored X/Y axes, a zoom-adaptive integer grid,
 * and labels at integer multiples of the current modulus.
 */
static void draw_node_coordinate_overlay(ARegion &region, const SpaceNode &snode)
{
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) ||
      !(snode.overlay.flag & SN_OVERLAY_SHOW_COORDINATES))
  {
    return;
  }
  const float overlay_alpha = snode.overlay.coordinate_alpha;
  if (overlay_alpha <= 0.001f) {
    return;
  }

  const View2D &v2d = region.v2d;
  const float pixel_w = float(BLI_rcti_size_x(&v2d.mask) + 1);
  const float pixel_h = float(BLI_rcti_size_y(&v2d.mask) + 1);
  const float view_w = BLI_rctf_size_x(&v2d.cur);
  const float view_h = BLI_rctf_size_y(&v2d.cur);
  if (pixel_w <= 1.0f || pixel_h <= 1.0f || view_w <= 0.0f || view_h <= 0.0f) {
    return;
  }

  /* Aim for roughly 96px between labeled ticks, in node-space units. */
  const float target_px = 96.0f * UI_SCALE_FAC;
  const float target_node = math::max((view_w / pixel_w) * target_px,
                                      (view_h / pixel_h) * target_px) /
                            UI_SCALE_FAC;
  const float step_node = node_coordinate_nice_step(target_node);
  const float step_view = step_node * UI_SCALE_FAC;
  const float minor_node = node_coordinate_minor_step(step_node);
  const float minor_view = minor_node * UI_SCALE_FAC;

  /* Node editor theme grid has zero alpha (the dot-grid paints its own). Mix
   * background/text so the lines stay visible on both dark and light themes. */
  float color_minor[4];
  float color_major[4];
  float color_axis_x[4];
  float color_axis_y[4];
  ui::theme::get_color_blend_3f(TH_BACK, TH_TEXT, 0.22f, color_minor);
  ui::theme::get_color_blend_3f(TH_BACK, TH_TEXT, 0.40f, color_major);
  ui::theme::get_color_4fv(TH_AXIS_X, color_axis_x);
  ui::theme::get_color_4fv(TH_AXIS_Y, color_axis_y);
  color_minor[3] = overlay_alpha * 0.45f;
  color_major[3] = overlay_alpha * 0.75f;
  color_axis_x[3] *= overlay_alpha;
  color_axis_y[3] *= overlay_alpha;

  const NodeCoordTickRange major_x = node_coord_ticks(v2d.cur.xmin, v2d.cur.xmax, step_view);
  const NodeCoordTickRange major_y = node_coord_ticks(v2d.cur.ymin, v2d.cur.ymax, step_view);

  GPU_blend(GPU_BLEND_ALPHA);
  GPU_line_smooth(true);

  GPUVertFormat *format = immVertexFormat();
  const uint pos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  node_coord_bind_polyline(U.pixelsize);

  /* Unlabeled subdivision, only when ticks are still a few pixels apart. */
  const float minor_px = (minor_view > 0.0f) ? (minor_view * pixel_w / view_w) : 0.0f;
  if (minor_view > 0.0f && minor_px >= 12.0f) {
    const NodeCoordTickRange minor_x = node_coord_ticks(v2d.cur.xmin, v2d.cur.xmax, minor_view);
    const NodeCoordTickRange minor_y = node_coord_ticks(v2d.cur.ymin, v2d.cur.ymax, minor_view);
    immUniformColor4fv(color_minor);
    node_coord_draw_axis_lines(pos, v2d.cur, minor_x, minor_view, 'v');
    node_coord_draw_axis_lines(pos, v2d.cur, minor_y, minor_view, 'h');
  }

  immUniformColor4fv(color_major);
  node_coord_draw_axis_lines(pos, v2d.cur, major_x, step_view, 'v');
  node_coord_draw_axis_lines(pos, v2d.cur, major_y, step_view, 'h');
  immUnbindProgram();

  /* Colored origin axes on top of the grid, like the 3D viewport. */
  const bool show_axis_y = (v2d.cur.xmin <= 0.0f && v2d.cur.xmax >= 0.0f);
  const bool show_axis_x = (v2d.cur.ymin <= 0.0f && v2d.cur.ymax >= 0.0f);
  if (show_axis_x || show_axis_y) {
    format = immVertexFormat();
    const uint axis_pos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    node_coord_bind_polyline(2.0f * U.pixelsize);
    if (show_axis_x) {
      immUniformColor4fv(color_axis_x);
      immBegin(GPU_PRIM_LINES, 2);
      immVertex2f(axis_pos, v2d.cur.xmin, 0.0f);
      immVertex2f(axis_pos, v2d.cur.xmax, 0.0f);
      immEnd();
    }
    if (show_axis_y) {
      immUniformColor4fv(color_axis_y);
      immBegin(GPU_PRIM_LINES, 2);
      immVertex2f(axis_pos, 0.0f, v2d.cur.ymin);
      immVertex2f(axis_pos, 0.0f, v2d.cur.ymax);
      immEnd();
    }
    immUnbindProgram();
  }

  GPU_line_smooth(false);

  /* Integer labels at the current modulus. Follow the axes when they are on screen,
   * otherwise sit on the visible region edges so a far-panned tree still reads. */
  const rcti *vis = ED_region_visible_rect(&region);
  if (vis == nullptr || BLI_rcti_is_empty(vis) || (major_x.is_empty() && major_y.is_empty())) {
    return;
  }

  GPU_matrix_push_projection();
  wmOrtho2_region_pixelspace(&region);

  const BLFStyle style = BLF_default_style();
  BLFDrawParams params;
  float text_color[4];
  ui::theme::get_color_4fv(TH_TEXT, text_color);
  text_color[3] *= math::clamp(overlay_alpha * 1.25f, 0.0f, 1.0f);
  params.color = float4(text_color);

  float shadow_color[4];
  ui::theme::get_color_4fv(TH_BACK, shadow_color);
  shadow_color[3] = text_color[3];
  params.shadow = FontShadowType::Outline;
  params.shadow_offset = int2(0);
  params.shadow_color = float4(shadow_color);

  const float font_h = BLF_height(style, "0");
  const float pad = 4.0f * UI_SCALE_FAC;
  const float vis_xmin = float(vis->xmin);
  const float vis_xmax = float(vis->xmax);
  const float vis_ymin = float(vis->ymin);
  const float vis_ymax = float(vis->ymax);

  const float y0_region = ui::view2d_view_to_region_y(&v2d, 0.0f);
  const float x0_region = ui::view2d_view_to_region_x(&v2d, 0.0f);

  /* X labels sit just below the X axis (or the bottom edge if the axis is off-screen). */
  float x_label_y = (show_axis_x ? y0_region : vis_ymin) - font_h - pad;
  if (x_label_y < vis_ymin + pad) {
    x_label_y = math::min((show_axis_x ? y0_region : vis_ymin) + pad, vis_ymax - font_h - pad);
    x_label_y = math::max(x_label_y, vis_ymin + pad);
  }

  /* Y labels sit just left of the Y axis (or the left edge if the axis is off-screen). */
  const float y_gutter = 8.0f * UI_SCALE_FAC;
  float y_label_x = (show_axis_y ? x0_region : vis_xmin) + y_gutter;
  y_label_x = math::clamp(y_label_x, vis_xmin + pad, vis_xmax - 48.0f * UI_SCALE_FAC);

  BLF_batch_draw_begin();

  char text[32];
  /* Skip X labels that would collide with the Y-label column. */
  const float y_column_right = y_label_x + 40.0f * UI_SCALE_FAC;
  for (int i = major_x.first; i <= major_x.last; i++) {
    if (i == 0 && show_axis_y) {
      /* Origin is labeled with the Y pass so it is not drawn twice. */
      continue;
    }
    const float view_x = float(i) * step_view;
    const float region_x = ui::view2d_view_to_region_x(&v2d, view_x);
    node_coord_format_label(float(i) * step_node, text, sizeof(text));
    const float text_w = BLF_width(style, text);
    const float draw_x = region_x - std::trunc(text_w * 0.5f);
    if (draw_x + text_w < vis_xmin + pad || draw_x > vis_xmax - pad) {
      continue;
    }
    if (draw_x < y_column_right && x_label_y < vis_ymin + font_h + pad * 3.0f) {
      continue;
    }
    params.position = float3(draw_x, x_label_y, 0.0f);
    BLF_draw(style, params, text);
  }

  const float y_off = (font_h * 0.5f) - U.pixelsize;
  for (int i = major_y.first; i <= major_y.last; i++) {
    const float view_y = float(i) * step_view;
    const float region_y = ui::view2d_view_to_region_y(&v2d, view_y);
    if (region_y - y_off < vis_ymin + pad || region_y + y_off > vis_ymax - pad) {
      continue;
    }
    /* Keep Y labels off the X-label row. */
    if (std::abs((region_y - y_off) - x_label_y) < font_h) {
      if (i != 0) {
        continue;
      }
    }
    node_coord_format_label(float(i) * step_node, text, sizeof(text));
    params.position = float3(y_label_x, region_y - y_off, 0.0f);
    BLF_draw(style, params, text);
  }

  BLF_batch_draw_end();
  GPU_matrix_pop_projection();
}

static rctf node_minimap_node_bounds(const bNode &node)
{
  if (!BLI_rctf_is_empty(&node.runtime->draw_bounds)) {
    return node.runtime->draw_bounds;
  }
  rctf rect;
  node_to_updated_rect(node, rect);
  return rect;
}

static int node_minimap_colorid(const bNode &node)
{
  const int nclass = (node.typeinfo->ui_class == nullptr) ? node.typeinfo->nclass :
                                                            node.typeinfo->ui_class(&node);
  switch (nclass) {
    case NODE_CLASS_INPUT:
      return TH_NODE_INPUT;
    case NODE_CLASS_OUTPUT:
      return TH_NODE_OUTPUT;
    case NODE_CLASS_CONVERTER:
      return TH_NODE_CONVERTER;
    case NODE_CLASS_OP_COLOR:
      return TH_NODE_COLOR;
    case NODE_CLASS_OP_VECTOR:
      return TH_NODE_VECTOR;
    case NODE_CLASS_OP_FILTER:
      return TH_NODE_FILTER;
    case NODE_CLASS_GROUP:
      return TH_NODE_GROUP;
    case NODE_CLASS_INTERFACE:
      return TH_NODE_INTERFACE;
    case NODE_CLASS_MATTE:
      return TH_NODE_MATTE;
    case NODE_CLASS_DISTORT:
      return TH_NODE_DISTORT;
    case NODE_CLASS_TEXTURE:
      return TH_NODE_TEXTURE;
    case NODE_CLASS_SHADER:
      return TH_NODE_SHADER;
    case NODE_CLASS_SCRIPT:
      return TH_NODE_SCRIPT;
    case NODE_CLASS_GEOMETRY:
      return TH_NODE_GEOMETRY;
    case NODE_CLASS_ATTRIBUTE:
      return TH_NODE_ATTRIBUTE;
    case NODE_CLASS_LAYOUT:
      return node.is_frame() ? TH_NODE_FRAME : TH_NODE;
    default:
      return TH_NODE;
  }
}

static float2 node_minimap_world_to_pixel(const NodeMinimapLayout &layout, const float2 &world)
{
  const float world_w = math::max(BLI_rctf_size_x(&layout.world), 1e-4f);
  const float world_h = math::max(BLI_rctf_size_y(&layout.world), 1e-4f);
  const float u = (world.x - layout.world.xmin) / world_w;
  const float v = (world.y - layout.world.ymin) / world_h;
  return {layout.content.xmin + u * BLI_rctf_size_x(&layout.content),
          layout.content.ymin + v * BLI_rctf_size_y(&layout.content)};
}

NodeMinimapLayout node_minimap_layout_get(const ARegion &region, const SpaceNode &snode)
{
  NodeMinimapLayout layout;
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) ||
      !(snode.overlay.flag & SN_OVERLAY_SHOW_THUMBNAIL) || snode.edittree == nullptr)
  {
    return layout;
  }

  const View2D &v2d = region.v2d;
  const float mask_w = float(BLI_rcti_size_x(&v2d.mask) + 1);
  const float mask_h = float(BLI_rcti_size_y(&v2d.mask) + 1);
  if (mask_w < 80.0f || mask_h < 80.0f) {
    return layout;
  }

  const float pad = 10.0f * UI_SCALE_FAC;
  float widget_w = math::min(200.0f * UI_SCALE_FAC, mask_w * 0.32f);
  float widget_h = math::min(140.0f * UI_SCALE_FAC, mask_h * 0.28f);
  widget_w = math::max(widget_w, 96.0f * UI_SCALE_FAC);
  widget_h = math::max(widget_h, 72.0f * UI_SCALE_FAC);

  layout.widget.xmax = float(v2d.mask.xmax) - pad;
  layout.widget.ymax = float(v2d.mask.ymin) + pad + widget_h;
  layout.widget.xmin = layout.widget.xmax - widget_w;
  layout.widget.ymin = float(v2d.mask.ymin) + pad;
  if (layout.widget.xmin < float(v2d.mask.xmin) + pad) {
    return layout;
  }

  snode.edittree->ensure_topology_cache();

  BLI_rctf_init_minmax(&layout.fit);
  int tot = 0;
  for (const bNode *node : snode.edittree->all_nodes()) {
    if (node->is_frame()) {
      continue;
    }
    const rctf bounds = node_minimap_node_bounds(*node);
    BLI_rctf_union(&layout.fit, &bounds);
    tot++;
  }
  if (tot == 0) {
    layout.fit = v2d.cur;
  }
  const float fit_w = math::max(BLI_rctf_size_x(&layout.fit), 40.0f);
  const float fit_h = math::max(BLI_rctf_size_y(&layout.fit), 40.0f);
  BLI_rctf_pad(&layout.fit, fit_w * 0.08f, fit_h * 0.08f);

  SpaceNode_Runtime &runtime = *snode.runtime;
  const float zoom = math::max(runtime.thumbnail_zoom, 1.0f);
  if (!runtime.thumbnail_view_custom || zoom <= 1.001f) {
    layout.world = layout.fit;
  }
  else {
    const float view_w = BLI_rctf_size_x(&layout.fit) / zoom;
    const float view_h = BLI_rctf_size_y(&layout.fit) / zoom;
    float2 center = runtime.thumbnail_center;
    layout.world.xmin = center.x - view_w * 0.5f;
    layout.world.xmax = center.x + view_w * 0.5f;
    layout.world.ymin = center.y - view_h * 0.5f;
    layout.world.ymax = center.y + view_h * 0.5f;
    if (layout.world.xmin < layout.fit.xmin) {
      const float shift = layout.fit.xmin - layout.world.xmin;
      layout.world.xmin += shift;
      layout.world.xmax += shift;
    }
    if (layout.world.xmax > layout.fit.xmax) {
      const float shift = layout.world.xmax - layout.fit.xmax;
      layout.world.xmin -= shift;
      layout.world.xmax -= shift;
    }
    if (layout.world.ymin < layout.fit.ymin) {
      const float shift = layout.fit.ymin - layout.world.ymin;
      layout.world.ymin += shift;
      layout.world.ymax += shift;
    }
    if (layout.world.ymax > layout.fit.ymax) {
      const float shift = layout.world.ymax - layout.fit.ymax;
      layout.world.ymin -= shift;
      layout.world.ymax -= shift;
    }
  }

  const float inner = 4.0f * UI_SCALE_FAC;
  const float avail_w = math::max(BLI_rctf_size_x(&layout.widget) - inner * 2.0f, 1.0f);
  const float avail_h = math::max(BLI_rctf_size_y(&layout.widget) - inner * 2.0f, 1.0f);
  const float scale = math::min(avail_w / math::max(BLI_rctf_size_x(&layout.world), 1e-4f),
                                avail_h / math::max(BLI_rctf_size_y(&layout.world), 1e-4f));
  const float content_w = BLI_rctf_size_x(&layout.world) * scale;
  const float content_h = BLI_rctf_size_y(&layout.world) * scale;
  const float cx = BLI_rctf_cent_x(&layout.widget);
  const float cy = BLI_rctf_cent_y(&layout.widget);
  layout.content.xmin = cx - content_w * 0.5f;
  layout.content.xmax = cx + content_w * 0.5f;
  layout.content.ymin = cy - content_h * 0.5f;
  layout.content.ymax = cy + content_h * 0.5f;
  layout.visible = true;
  return layout;
}

bool node_minimap_mouse_to_world(const NodeMinimapLayout &layout,
                                 const int mval[2],
                                 const bool clamp_to_map,
                                 float2 &r_world)
{
  if (!layout.visible) {
    return false;
  }
  if (!clamp_to_map && !BLI_rctf_isect_pt(&layout.widget, float(mval[0]), float(mval[1]))) {
    return false;
  }
  const float content_w = math::max(BLI_rctf_size_x(&layout.content), 1e-4f);
  const float content_h = math::max(BLI_rctf_size_y(&layout.content), 1e-4f);
  float u = (float(mval[0]) - layout.content.xmin) / content_w;
  float v = (float(mval[1]) - layout.content.ymin) / content_h;
  if (clamp_to_map) {
    u = math::clamp(u, 0.0f, 1.0f);
    v = math::clamp(v, 0.0f, 1.0f);
  }
  r_world.x = layout.world.xmin + u * BLI_rctf_size_x(&layout.world);
  r_world.y = layout.world.ymin + v * BLI_rctf_size_y(&layout.world);
  return true;
}

static void draw_node_minimap(ARegion &region, const SpaceNode &snode)
{
  const NodeMinimapLayout layout = node_minimap_layout_get(region, snode);
  if (!layout.visible) {
    return;
  }

  GPU_blend(GPU_BLEND_ALPHA);
  GPU_matrix_push_projection();
  wmOrtho2_region_pixelspace(&region);

  GPUVertFormat *format = immVertexFormat();
  const uint pos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);

  float back[4];
  ui::theme::get_color_4fv(TH_BACK, back);
  back[3] = 0.82f;
  immUniformColor4fv(back);
  immRectf(pos, layout.widget.xmin, layout.widget.ymin, layout.widget.xmax, layout.widget.ymax);

  float border[4];
  ui::theme::get_color_4fv(TH_TEXT, border);
  border[3] = 0.35f;
  immUnbindProgram();

  format = immVertexFormat();
  const uint bpos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  node_coord_bind_polyline(U.pixelsize);
  immUniformColor4fv(border);
  immBegin(GPU_PRIM_LINES, 8);
  immVertex2f(bpos, layout.widget.xmin, layout.widget.ymin);
  immVertex2f(bpos, layout.widget.xmax, layout.widget.ymin);
  immVertex2f(bpos, layout.widget.xmax, layout.widget.ymin);
  immVertex2f(bpos, layout.widget.xmax, layout.widget.ymax);
  immVertex2f(bpos, layout.widget.xmax, layout.widget.ymax);
  immVertex2f(bpos, layout.widget.xmin, layout.widget.ymax);
  immVertex2f(bpos, layout.widget.xmin, layout.widget.ymax);
  immVertex2f(bpos, layout.widget.xmin, layout.widget.ymin);
  immEnd();
  immUnbindProgram();

  const bNodeTree &ntree = *snode.edittree;
  const float min_px = 3.0f * U.pixelsize;
  const auto pixel_rect_for_node = [&](const bNode &node, const float expand, rctf &r_pixel) {
    const rctf bounds = node_minimap_node_bounds(node);
    if (!BLI_rctf_isect(&layout.world, &bounds, nullptr)) {
      return false;
    }
    const float2 p0 = node_minimap_world_to_pixel(layout, {bounds.xmin, bounds.ymin});
    const float2 p1 = node_minimap_world_to_pixel(layout, {bounds.xmax, bounds.ymax});
    rctf pixel;
    pixel.xmin = math::min(p0.x, p1.x);
    pixel.xmax = math::max(p0.x, p1.x);
    pixel.ymin = math::min(p0.y, p1.y);
    pixel.ymax = math::max(p0.y, p1.y);
    const float min_size = min_px + expand * 2.0f;
    if (BLI_rctf_size_x(&pixel) < min_size) {
      const float c = BLI_rctf_cent_x(&pixel);
      pixel.xmin = c - min_size * 0.5f;
      pixel.xmax = c + min_size * 0.5f;
    }
    if (BLI_rctf_size_y(&pixel) < min_size) {
      const float c = BLI_rctf_cent_y(&pixel);
      pixel.ymin = c - min_size * 0.5f;
      pixel.ymax = c + min_size * 0.5f;
    }
    pixel.xmin -= expand;
    pixel.xmax += expand;
    pixel.ymin -= expand;
    pixel.ymax += expand;
    if (!BLI_rctf_isect(&layout.content, &pixel, &r_pixel)) {
      return false;
    }
    return BLI_rctf_size_x(&r_pixel) >= 0.5f && BLI_rctf_size_y(&r_pixel) >= 0.5f;
  };

  const auto draw_rect_outline = [](const rctf &rect, const float color[4], const float width) {
    if (BLI_rctf_is_empty(&rect) || BLI_rctf_size_x(&rect) < 0.5f ||
        BLI_rctf_size_y(&rect) < 0.5f)
    {
      return;
    }
    GPUVertFormat *line_format = immVertexFormat();
    const uint lpos = GPU_vertformat_attr_add(
        line_format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    node_coord_bind_polyline(width);
    immUniformColor4fv(color);
    immBegin(GPU_PRIM_LINES, 8);
    immVertex2f(lpos, rect.xmin, rect.ymin);
    immVertex2f(lpos, rect.xmax, rect.ymin);
    immVertex2f(lpos, rect.xmax, rect.ymin);
    immVertex2f(lpos, rect.xmax, rect.ymax);
    immVertex2f(lpos, rect.xmax, rect.ymax);
    immVertex2f(lpos, rect.xmin, rect.ymax);
    immVertex2f(lpos, rect.xmin, rect.ymax);
    immVertex2f(lpos, rect.xmin, rect.ymin);
    immEnd();
    immUnbindProgram();
  };

  int n_nodes = 0;
  int n_links = 0;
  for (const bNode *node : ntree.all_nodes()) {
    if (!node->is_frame()) {
      n_nodes++;
    }
  }
  for (const bNodeLink *link : ntree.all_links()) {
    if (link->fromnode && link->tonode && link->fromsock && link->tosock &&
        !(link->flag & NODE_LINK_MUTED) && !link->fromnode->is_frame() &&
        !link->tonode->is_frame())
    {
      n_links++;
    }
  }

  /* Links first, under node bodies — same layering as the node editor. */
  if (n_links > 0) {
    GPUVertFormat *link_format = immVertexFormat();
    const uint lpos = GPU_vertformat_attr_add(
        link_format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    const uint lcol = GPU_vertformat_attr_add(
        link_format, "color", gpu::VertAttrType::SFLOAT_32_32_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_FLAT_COLOR);
    immBeginAtMost(GPU_PRIM_LINES, uint(n_links) * 2);

    float color_wire[4];
    float color_sel[4];
    ui::theme::get_color_4fv(TH_WIRE, color_wire);
    ui::theme::get_color_4fv(TH_EDGE_SELECT, color_sel);
    color_wire[3] = 0.45f;
    color_sel[3] = 0.85f;

    for (const bNodeLink *link : ntree.all_links()) {
      if (!link->fromnode || !link->tonode || !link->fromsock || !link->tosock ||
          (link->flag & NODE_LINK_MUTED) || link->fromnode->is_frame() ||
          link->tonode->is_frame())
      {
        continue;
      }
      const rctf from_bounds = node_minimap_node_bounds(*link->fromnode);
      const rctf to_bounds = node_minimap_node_bounds(*link->tonode);
      if (!BLI_rctf_isect(&layout.world, &from_bounds, nullptr) &&
          !BLI_rctf_isect(&layout.world, &to_bounds, nullptr))
      {
        continue;
      }
      float2 from_p = link->fromsock->runtime->location;
      float2 to_p = link->tosock->runtime->location;
      if (from_p.x == 0.0f && from_p.y == 0.0f) {
        const rctf nb = node_minimap_node_bounds(*link->fromnode);
        from_p = {nb.xmax, BLI_rctf_cent_y(&nb)};
      }
      if (to_p.x == 0.0f && to_p.y == 0.0f) {
        const rctf nb = node_minimap_node_bounds(*link->tonode);
        to_p = {nb.xmin, BLI_rctf_cent_y(&nb)};
      }
      const float2 a = node_minimap_world_to_pixel(layout, from_p);
      const float2 b = node_minimap_world_to_pixel(layout, to_p);
      const bool selected = link->fromnode->is_selected() || link->tonode->is_selected();
      const float *color = selected ? color_sel : color_wire;
      immAttr4fv(lcol, color);
      immVertex2f(lpos, a.x, a.y);
      immAttr4fv(lcol, color);
      immVertex2f(lpos, b.x, b.y);
    }
    immEnd();
    immUnbindProgram();
  }

  /* Node bodies: class color, matching the editor. */
  if (n_nodes > 0) {
    GPUVertFormat *fill_format = immVertexFormat();
    const uint npos = GPU_vertformat_attr_add(
        fill_format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    const uint ncol = GPU_vertformat_attr_add(
        fill_format, "color", gpu::VertAttrType::SFLOAT_32_32_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_FLAT_COLOR);
    immBeginAtMost(GPU_PRIM_TRIS, uint(n_nodes) * 6);
    for (const bNode *node : ntree.all_nodes()) {
      if (node->is_frame()) {
        continue;
      }
      rctf pixel;
      if (!pixel_rect_for_node(*node, 0.0f, pixel)) {
        continue;
      }
      float color[4];
      ui::theme::get_color_4fv(node_minimap_colorid(*node), color);
      color[3] = node->is_muted() ? 0.35f : 0.9f;
      immRectf_fast_with_color(
          npos, ncol, pixel.xmin, pixel.ymin, pixel.xmax, pixel.ymax, color);
    }
    immEnd();
    immUnbindProgram();
  }

  /* Outlines: same rule as the node editor — only selected nodes highlight,
   * and active is TH_ACTIVE only while the node is still selected. */
  float color_outline[4];
  float color_select[4];
  float color_active[4];
  ui::theme::get_color_4fv(TH_NODE_OUTLINE, color_outline);
  ui::theme::get_color_4fv(TH_SELECT, color_select);
  ui::theme::get_color_4fv(TH_ACTIVE, color_active);
  color_outline[3] = 0.55f;
  const float outline_w = 1.0f * U.pixelsize;
  const float select_w = 1.5f * U.pixelsize;
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_frame()) {
      continue;
    }
    rctf pixel;
    const bool selected = node->is_selected();
    const bool active = selected && (node->flag & NODE_ACTIVE);
    if (!pixel_rect_for_node(*node, selected ? 0.5f * U.pixelsize : 0.0f, pixel)) {
      continue;
    }
    if (!selected) {
      draw_rect_outline(pixel, color_outline, outline_w);
      continue;
    }
    draw_rect_outline(pixel, active ? color_active : color_select, select_w);
  }

  /* Current viewport rectangle. */
  {
    const float2 v0 = node_minimap_world_to_pixel(layout, {region.v2d.cur.xmin, region.v2d.cur.ymin});
    const float2 v1 = node_minimap_world_to_pixel(layout, {region.v2d.cur.xmax, region.v2d.cur.ymax});
    rctf view_px;
    view_px.xmin = math::clamp(
        math::min(v0.x, v1.x), layout.content.xmin, layout.content.xmax);
    view_px.xmax = math::clamp(
        math::max(v0.x, v1.x), layout.content.xmin, layout.content.xmax);
    view_px.ymin = math::clamp(
        math::min(v0.y, v1.y), layout.content.ymin, layout.content.ymax);
    view_px.ymax = math::clamp(
        math::max(v0.y, v1.y), layout.content.ymin, layout.content.ymax);

    float view_fill[4];
    ui::theme::get_color_4fv(TH_TEXT, view_fill);
    view_fill[3] = 0.08f;
    format = immVertexFormat();
    const uint vpos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);
    immUniformColor4fv(view_fill);
    immRectf(vpos, view_px.xmin, view_px.ymin, view_px.xmax, view_px.ymax);
    immUnbindProgram();

    float view_line[4];
    ui::theme::get_color_4fv(TH_TEXT, view_line);
    view_line[3] = 0.7f;
    format = immVertexFormat();
    const uint lpos = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
    node_coord_bind_polyline(1.5f * U.pixelsize);
    immUniformColor4fv(view_line);
    immBegin(GPU_PRIM_LINES, 8);
    immVertex2f(lpos, view_px.xmin, view_px.ymin);
    immVertex2f(lpos, view_px.xmax, view_px.ymin);
    immVertex2f(lpos, view_px.xmax, view_px.ymin);
    immVertex2f(lpos, view_px.xmax, view_px.ymax);
    immVertex2f(lpos, view_px.xmax, view_px.ymax);
    immVertex2f(lpos, view_px.xmin, view_px.ymax);
    immVertex2f(lpos, view_px.xmin, view_px.ymax);
    immVertex2f(lpos, view_px.xmin, view_px.ymin);
    immEnd();
    immUnbindProgram();
  }

  GPU_matrix_pop_projection();
}

void node_draw_space(const bContext &C, ARegion &region)
{
  wmWindow *win = CTX_wm_window(&C);
  SpaceNode &snode = *CTX_wm_space_node(&C);
  View2D &v2d = region.v2d;
  Scene &scene = *CTX_data_scene(&C);
  Main &bmain = *CTX_data_main(&C);

  /* Setup off-screen buffers. */
  GPUViewport *viewport = WM_draw_region_get_viewport(&region);

  gpu::FrameBuffer *framebuffer_overlay = GPU_viewport_framebuffer_overlay_get(viewport);
  GPU_framebuffer_bind_no_srgb(framebuffer_overlay);

  ui::view2d_view_ortho(&v2d);
  draw_background_color();
  GPU_depth_test(GPU_DEPTH_NONE);

  /* XXX `snode->runtime->cursor` set in coordinate-space for placing new nodes,
   * used for drawing noodles too. */
  ui::view2d_region_to_view(&region.v2d,
                            win->runtime->eventstate->xy[0] - region.winrct.xmin,
                            win->runtime->eventstate->xy[1] - region.winrct.ymin,
                            &snode.runtime->cursor[0],
                            &snode.runtime->cursor[1]);
  snode.runtime->cursor[0] /= UI_SCALE_FAC;
  snode.runtime->cursor[1] /= UI_SCALE_FAC;

  ED_region_draw_cb_draw(&C, &region, REGION_DRAW_PRE_VIEW);

  /* Only set once. */
  GPU_blend(GPU_BLEND_ALPHA);

  /* Nodes. */
  snode_set_context(C);

  const int grid_levels = ui::theme::get_value_type(TH_NODE_GRID_LEVELS, SPACE_NODE);
  ui::view2d_dot_grid_draw(&v2d, TH_GRID, NODE_GRID_STEP_SIZE, grid_levels);

  /* Draw parent node trees. */
  if (snode.treepath.last()) {
    bNodeTreePath *path = snode.treepath.last();

    /* Update tree path name (drawn in the bottom left). */
    ID *name_id = (path->nodetree && path->nodetree != snode.nodetree) ? &path->nodetree->id :
                                                                         snode.id;

    if (name_id && UNLIKELY(!STREQ(path->display_name, name_id->name + 2))) {
      STRNCPY_UTF8(path->display_name, name_id->name + 2);
    }

    /* Current View2D center, will be set temporarily for parent node trees. */
    float2 center;
    ui::view2d_center_get(&v2d, &center.x, &center.y);
    const float size_x = BLI_rctf_size_x(&v2d.cur);

    /* Store new view center in path and current edit tree. */
    copy_v2_v2(path->view_center, center);
    path->view_width = size_x;
    if (snode.edittree) {
      copy_v2_v2(snode.edittree->view_center, center);
      snode.edittree->view_width = size_x;
    }

    /* Top-level edit tree. */
    bNodeTree *ntree = path->nodetree;
    if (ntree) {
      snode_setup_v2d(snode, region, center, size_x);

      /* Backdrop. */
      draw_nodespace_back_pix(C, region, snode, path->parent_key);

      /* Coordinate overlay sits on the background (after the backdrop, under nodes). */
      ui::view2d_view_ortho(&v2d);
      GPU_blend(GPU_BLEND_ALPHA);
      draw_node_coordinate_overlay(region, snode);

      {
        GPU_matrix_push_projection();
        wmOrtho2_region_pixelspace(&region);

        const bool show_render_region = ED_node_is_compositor(&snode) &&
                                        snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS &&
                                        snode.overlay.flag & SN_OVERLAY_SHOW_RENDER_REGION &&
                                        snode.flag & SNODE_BACKDRAW;
        if (show_render_region) {
          int render_size_x, render_size_y;
          BKE_render_resolution(&scene.r, true, &render_size_x, &render_size_y);
          rcti render_region;
          BLI_rcti_init(&render_region, 0, render_size_x, 0, render_size_y);

          ED_region_render_region_draw(region.winx / 2 + snode.xof,
                                       region.winy / 2 + snode.yof,
                                       &render_region,
                                       snode.zoom,
                                       snode.zoom,
                                       snode.overlay.passepartout_alpha);
        }
        GPU_matrix_pop_projection();
      }

      {
        float original_proj[4][4];
        GPU_matrix_projection_get(original_proj);

        GPU_matrix_push();
        GPU_matrix_identity_set();

        wmOrtho2_pixelspace(region.winx, region.winy);

        WM_gizmomap_draw(region.runtime->gizmo_map, &C, WM_GIZMOMAP_DRAWSTEP_2D);

        GPU_matrix_pop();
        GPU_matrix_projection_set(original_proj);
      }

      draw_nodetree(C, region, *ntree);
    }

    /* Temporary links. */
    GPU_blend(GPU_BLEND_ALPHA);
    GPU_line_smooth(true);
    if (snode.runtime->linkdrag) {
      for (const bNodeLink &link : snode.runtime->linkdrag->links) {
        node_draw_link_dragged(C, v2d, snode, link);
      }
    }
    GPU_line_smooth(false);
    GPU_blend(GPU_BLEND_NONE);

    if (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS && snode.flag & SNODE_SHOW_GPENCIL) {
      /* Draw grease-pencil annotations. */
      ED_annotation_draw_view2d(&C, true);
    }
  }
  else {

    /* Backdrop. */
    draw_nodespace_back_pix(C, region, snode, bke::NODE_INSTANCE_KEY_NONE);
    ui::view2d_view_ortho(&v2d);
    GPU_blend(GPU_BLEND_ALPHA);
    draw_node_coordinate_overlay(region, snode);
  }

  ED_region_draw_cb_draw(&C, &region, REGION_DRAW_POST_VIEW);

  /* Reset view matrix. */
  ui::view2d_view_restore(&C);

  int text_info_y_offset = 0;
  if (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) {
    if (snode.flag & SNODE_SHOW_GPENCIL && snode.treepath.last()) {
      /* Draw grease-pencil (screen strokes, and also paint-buffer). */
      ED_annotation_draw_view2d(&C, false);
    }

    /* Draw context path. */
    if (snode.overlay.flag & SN_OVERLAY_SHOW_PATH) {
      text_info_y_offset += UI_UNIT_Y;
      draw_tree_path(C, region);
    }
  }

  nodes::eval_log::NodeTreeLog *image_tree_log = nullptr;
  if (snode.edittree && snode.edittree->type == NTREE_IMAGE && ED_node_is_image(&snode) &&
      (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) &&
      (snode.overlay.flag & SN_OVERLAY_SHOW_TIMINGS))
  {
    image_tree_log = nodes::eval_log::NodesEvalLog::get_contextual_tree_logs(C).get_main_tree_log(
        nullptr);
    if (image_tree_log) {
      image_tree_log->ensure_execution_times();
    }
  }
  if (image_tree_log && image_tree_log->execution_time.count() > 0) {
    const double seconds = std::chrono::duration<double>(image_tree_log->execution_time).count();
    const std::string text = seconds < 1.0 ?
                                 fmt::format(fmt::runtime(IFACE_("Evaluation {:.1f} ms")),
                                             seconds * 1000.0) :
                                 fmt::format(fmt::runtime(IFACE_("Evaluation {:.2f} s")), seconds);
    GPU_matrix_push_projection();
    wmOrtho2_region_pixelspace(&region);
    const rcti *rect = ED_region_visible_rect(&region);
    const uiStyle *style = ui::style_get_dpi();
    const int width = std::min(BLI_rcti_size_x(rect) - int(32 * UI_SCALE_FAC),
                               ui::fontstyle_string_width(&style->widget, text.c_str()) +
                                   int(2.5f * UI_UNIT_X));
    ui::Block *block = block_begin(&C, &region, "image_eval_time", ui::EmbossType::None);
    ui::Layout &layout = ui::block_layout(block,
                                         ui::LayoutDirection::Vertical,
                                         ui::LayoutType::Panel,
                                         rect->xmin + 16 * UI_SCALE_FAC,
                                         region.winy - UI_UNIT_Y * 0.6f - text_info_y_offset,
                                         width,
                                         1,
                                         0,
                                         style);
    layout.box().label(text, ICON_PREVIEW_RANGE);
    ui::block_layout_resolve(block);
    block_end(&C, block);
    block_draw(&C, block);
    GPU_matrix_pop_projection();
  }

  const bool show_text_info = ED_node_is_compositor(&snode) &&
                              (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS &&
                               snode.overlay.flag & SN_OVERLAY_SHOW_TEXT_INFO &&
                               snode.flag & SNODE_BACKDRAW);

  if (show_text_info) {
    int render_size_x, render_size_y;
    BKE_render_resolution(&scene.r, true, &render_size_x, &render_size_y);

    /* Use same padding as path tree. */
    const rcti *rect = ED_region_visible_rect(&region);
    int xoffset = rect->xmin + 16 * UI_SCALE_FAC;
    int yoffset = rect->ymax - (0.4f * UI_UNIT_Y) - text_info_y_offset;

    int viewer_size_x = 0;
    int viewer_size_y = 0;
    void *lock;

    Image *ima = BKE_image_ensure_viewer(&bmain, IMA_TYPE_COMPOSITE, "Viewer Node");
    ImBuf *ibuf = BKE_image_acquire_ibuf(ima, nullptr, &lock);
    if (ibuf) {
      viewer_size_x = ibuf->x;
      viewer_size_y = ibuf->y;
    }
    BKE_image_release_ibuf(ima, ibuf, lock);

    ED_region_overlay_info_text_draw(
        render_size_x, render_size_y, viewer_size_x, viewer_size_y, xoffset, yoffset);
  }

  /* Scrollers. */

  /* Hide the right scrollbar while a right-aligned region
   * is open. Otherwise we can have two scroll bars. #141225 */
  ScrArea *area = CTX_wm_area(&C);
  bool sidebar = false;
  for (ARegion &region : area->regionbase) {
    if (region.alignment == RGN_ALIGN_RIGHT && region.overlap && !(region.flag & RGN_FLAG_HIDDEN))
    {
      sidebar = true;
      break;
    }
  }

  if (sidebar) {
    v2d.scroll &= ~V2D_SCROLL_RIGHT;
  }
  else {
    v2d.scroll |= V2D_SCROLL_RIGHT;
  }

  ui::view2d_scrollers_draw(&v2d, nullptr);

  draw_node_minimap(region, snode);
}

}  // namespace ed::space_node

}  // namespace blender
