/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 * \brief lower level node drawing for nodes (boarders, headers etc), also node layout.
 */

#include "BLI_color_types.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_span.hh"
#include "BLI_string_utf8.hh"
#include "BLI_threads.hh"

#include "DNA_node_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_userdef_types.h"

#include "BKE_context.hh"
#include "BKE_curve.hh"
#include "BKE_image.hh"
#include "BKE_image_render.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_scene.hh"

#include "BLT_translation.hh"

#include "BIF_glutil.hh"

#include "GPU_batch.hh"
#include "GPU_batch_presets.hh"
#include "GPU_framebuffer.hh"
#include "GPU_immediate.hh"
#include "GPU_matrix.hh"
#include "GPU_shader_shared.hh"
#include "GPU_state.hh"
#include "GPU_uniform_buffer.hh"
#include "GPU_viewport.hh"

#include "DRW_engine.hh"

#include "RNA_access.hh"
#include "RNA_builder.hh"
#include "RNA_define.hh"
#include "RNA_prototypes.hh"

#include "ED_node.hh"
#include "ED_space_api.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "MEM_guardedalloc.h"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

/* Popup buttons write Block/Button fields that live in the interface module. */
#include "../interface/interface_intern.hh"
#include "UI_view2d.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf_types.hh"

#include "NOD_caller_ui.hh"
#include "NOD_geometry.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_gizmos.hh"
#include "NOD_image_preview.hh"
#include "NOD_node_declaration.hh"
#include "NOD_socket.hh"
#include "NOD_socket_declarations.hh"
#include "node_intern.hh" /* own include */

namespace blender {

namespace ed::space_node {

/* Default flags for Layout::prop(). Name is kept short since this is used a lot in this file. */
#define DEFAULT_FLAGS ui::ITEM_R_SPLIT_EMPTY_NAME

/* -------------------------------------------------------------------- */
/** \name Socket Button Draw Callbacks
 * \{ */

static void node_socket_button_label(bContext * /*C*/,
                                     ui::Layout *layout,
                                     PointerRNA * /*ptr*/,
                                     PointerRNA * /*node_ptr*/,
                                     const StringRef text)
{
  layout->label(text, ICON_NONE);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Button Callbacks for All Trees
 * \{ */

static void node_buts_mix_rgb(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNodeTree *ntree = id_cast<bNodeTree *>(ptr->owner_id);

  ui::Layout &col = layout.column(false);
  ui::Layout &row = col.row(true);
  row.prop(ptr, "blend_type", DEFAULT_FLAGS, "", ICON_NONE);
  if (ELEM(ntree->type, NTREE_COMPOSIT, NTREE_TEXTURE)) {
    row.prop(ptr, "use_alpha", DEFAULT_FLAGS, "", ICON_IMAGE_RGB_ALPHA);
  }

  col.prop(ptr, "use_clamp", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
}

static void node_buts_time(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  template_curve_mapping(
      &layout, ptr, "curve", ui::CurveMappingLabels::None, false, false, false, false, false);
}

static bool node_input_type_is_linked(const bNode &node, const eNodeSocketDatatype type)
{
  for (const bNodeSocket *sock : node.input_sockets()) {
    if (sock->type == type && sock->is_directly_linked()) {
      return true;
    }
  }
  return false;
}

static void node_buts_colorramp(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  /* A connected Color Ramp socket replaces the built-in ramp. */
  if (node_input_type_is_linked(node, SOCK_COLOR_RAMP)) {
    return;
  }
  template_color_ramp(&layout, ptr, "color_ramp", false, false);
}

static void node_buts_colorramp_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  /* A connected Color Ramp socket replaces the built-in ramp. */
  if (node_input_type_is_linked(node, SOCK_COLOR_RAMP)) {
    return;
  }
  template_color_ramp(&layout, ptr, "color_ramp", false, true);
}

static void node_buts_curvevec(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  /* A connected Curve socket replaces the built-in curve. */
  if (node_input_type_is_linked(node, SOCK_CURVE)) {
    return;
  }
  template_curve_mapping(
      &layout, ptr, "mapping", ui::CurveMappingLabels::XYZ, false, false, false, false, true);
}

static void node_buts_curvefloat(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  /* A connected Curve socket replaces the built-in curve. */
  if (node_input_type_is_linked(node, SOCK_CURVE)) {
    return;
  }
  template_curve_mapping(
      &layout, ptr, "mapping", ui::CurveMappingLabels::None, false, false, false, false, true);
}

}  // namespace ed::space_node

#define SAMPLE_FLT_ISNONE FLT_MAX
/* Bad! 2.5 will do better? ... no it won't! */
static float _sample_col[4] = {SAMPLE_FLT_ISNONE};
void ED_node_sample_set(const float col[4])
{
  if (col) {
    copy_v4_v4(_sample_col, col);
  }
  else {
    copy_v4_fl(_sample_col, SAMPLE_FLT_ISNONE);
  }
}

namespace ed::space_node {

static void node_buts_curvecol(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  CurveMapping *cumap = static_cast<CurveMapping *>(node->storage);

  if (_sample_col[0] != SAMPLE_FLT_ISNONE) {
    cumap->flag |= CUMA_DRAW_SAMPLE;
    copy_v3_v3(cumap->sample, _sample_col);
  }
  else {
    cumap->flag &= ~CUMA_DRAW_SAMPLE;
  }

  /* A connected Curve socket replaces the built-in curve. */
  if (node_input_type_is_linked(*node, SOCK_CURVE)) {
    return;
  }

  /* "Tone" (Standard/Film-like) only used in the Compositor. */
  bNodeTree *ntree = id_cast<bNodeTree *>(ptr->owner_id);
  template_curve_mapping(&layout,
                         ptr,
                         "mapping",
                         ui::CurveMappingLabels::CRGB,
                         false,
                         false,
                         false,
                         (ntree->type == NTREE_COMPOSIT),
                         true);
}

static void node_buts_normal(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  /* first output stores normal */
  bNodeSocket *output = node->outputs.first();
  PointerRNA sockptr = RNA_pointer_create_discrete(ptr->owner_id, RNA_NodeSocket, output);

  layout.prop(&sockptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_buts_texture(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);

  short multi = (node->id && (id_cast<Tex *>(node->id))->use_nodes &&
                 (node->type_legacy != TEX_NODE_TEXTURE));

  template_id(&layout, C, ptr, "texture", "texture.new", nullptr, nullptr);

  if (multi) {
    /* Number Drawing not optimal here, better have a list. */
    layout.prop(ptr, "node_output", DEFAULT_FLAGS, "", ICON_NONE);
  }
}

static void node_buts_math(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "operation", DEFAULT_FLAGS, "", ICON_NONE);
  layout.prop(ptr, "use_clamp", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
}

static void node_buts_combsep_color(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "mode", DEFAULT_FLAGS, "", ICON_NONE);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node Resize Direction
 * \{ */

NodeResizeDirection node_get_resize_direction(const SpaceNode &snode,
                                              const bNode *node,
                                              const int x,
                                              const int y)
{
  const bool node_is_collapsed = node->flag & NODE_COLLAPSED;
  const float size = NODE_RESIZE_MARGIN * math::max(snode.runtime->aspect, 1.0f) *
                     (node_is_collapsed ? 3.0f : 1.0f);

  if (node->is_frame()) {
    NodeFrame *data = static_cast<NodeFrame *>(node->storage);

    /* shrinking frame size is determined by child nodes */
    if (!(data->flag & NODE_FRAME_RESIZEABLE)) {
      return NODE_RESIZE_NONE;
    }

    NodeResizeDirection dir = NODE_RESIZE_NONE;

    const rctf &bounds = node->runtime->draw_bounds;

    if (x > bounds.xmax - size && x <= bounds.xmax && y >= bounds.ymin && y < bounds.ymax) {
      dir |= NODE_RESIZE_RIGHT;
    }
    if (x >= bounds.xmin && x < bounds.xmin + size && y >= bounds.ymin && y < bounds.ymax) {
      dir |= NODE_RESIZE_LEFT;
    }
    if (x >= bounds.xmin && x < bounds.xmax && y >= bounds.ymax - size && y < bounds.ymax) {
      dir |= NODE_RESIZE_TOP;
    }
    if (x >= bounds.xmin && x < bounds.xmax && y >= bounds.ymin && y < bounds.ymin + size) {
      dir |= NODE_RESIZE_BOTTOM;
    }

    return dir;
  }

  const rctf &bounds = node->runtime->draw_bounds;
  NodeResizeDirection dir = NODE_RESIZE_NONE;

  if (x >= bounds.xmax - size && x < bounds.xmax && y >= bounds.ymin && y < bounds.ymax) {
    dir |= NODE_RESIZE_RIGHT;
  }
  if (x >= bounds.xmin && x < bounds.xmin + size && y >= bounds.ymin && y < bounds.ymax) {
    dir |= NODE_RESIZE_LEFT;

    if (node_is_collapsed) {
      /* Prevent conflict with the collapse/expand icon. */
      if ((abs(y - BLI_rctf_cent_y(&bounds)) < 0.4f * U.widget_unit) &&
          (x > (bounds.xmin + 0.4f * U.widget_unit)))
      {
        dir = NODE_RESIZE_NONE;
      }
    }
  }
  return dir;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Button Callbacks for Common Nodes
 * \{ */

static void node_draw_buttons_group(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  template_id_browse(&layout, C, ptr, "node_tree", nullptr, nullptr, nullptr);
}

static void node_buts_frame_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "label_size", DEFAULT_FLAGS, IFACE_("Label Size"), ICON_NONE);
  layout.prop(ptr, "shrink", DEFAULT_FLAGS, IFACE_("Shrink"), ICON_NONE);
  layout.prop(ptr, "text", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
}

static void node_common_set_butfunc(bke::bNodeType *ntype)
{
  switch (ntype->type_legacy) {
    case NODE_GROUP:
      ntype->draw_buttons = node_draw_buttons_group;
      break;
    case NODE_FRAME:
      ntype->draw_buttons_ex = node_buts_frame_ex;
      break;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Button Callbacks for Shader Nodes
 * \{ */

static void node_buts_image_user(ui::Layout &layout,
                                 bContext *C,
                                 PointerRNA *ptr,
                                 PointerRNA *imaptr,
                                 PointerRNA *iuserptr,
                                 const bool show_layer_selection,
                                 const bool show_color_management)
{
  Image *image = static_cast<Image *>(imaptr->data);
  if (!image) {
    return;
  }
  ImageUser *iuser = static_cast<ImageUser *>(iuserptr->data);

  ui::Layout &source_col = layout.column(false);

  source_col.prop(imaptr, "source", DEFAULT_FLAGS, "", ICON_NONE);

  const int source = RNA_enum_get(imaptr, "source");

  if (source == IMA_SRC_SEQUENCE) {
    /* don't use iuser->framenr directly
     * because it may not be updated if auto-refresh is off */
    Scene *scene = CTX_data_scene(C);

    char numstr[32];
    const int framenr = BKE_image_user_frame_get(iuser, scene->r.cfra, nullptr);
    SNPRINTF_UTF8(numstr, IFACE_("Frame: %d"), framenr);
    layout.label(numstr, ICON_NONE);
  }

  if (ELEM(source, IMA_SRC_SEQUENCE, IMA_SRC_MOVIE)) {
    ui::Layout &col = layout.column(true);
    col.prop(ptr, "frame_duration", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    col.prop(ptr, "frame_start", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    col.prop(ptr, "frame_offset", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    col.prop(ptr, "use_cyclic", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    col.prop(ptr, "use_auto_refresh", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
  }

  if (show_layer_selection && RNA_enum_get(imaptr, "type") == IMA_TYPE_MULTILAYER &&
      RNA_boolean_get(ptr, "has_layers"))
  {
    ui::Layout &col = layout.column(false);
    col.prop(ptr, "layer", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
  }

  if (show_color_management) {
    ui::Layout &split = layout.split(0.33f, true);
    PointerRNA colorspace_settings_ptr = RNA_pointer_get(imaptr, "colorspace_settings");
    split.label(IFACE_("Color Space"), ICON_NONE);
    split.prop_with_menu(&colorspace_settings_ptr,
                         "name",
                         DEFAULT_FLAGS,
                         "",
                         ICON_NONE,
                         "UI_MT_color_space_select");

    if (image->source != IMA_SRC_GENERATED) {
      ui::Layout &split_2 = layout.split(0.33f, true);
      split_2.label(IFACE_("Alpha"), ICON_NONE);
      split_2.prop(imaptr, "alpha_mode", DEFAULT_FLAGS, "", ICON_NONE);

      bool is_data = IMB_colormanagement_space_name_is_data(image->colorspace_settings.name);
      split_2.active_set(!is_data);
    }

    /* Avoid losing changes image is painted. */
    if (BKE_image_is_dirty(static_cast<Image *>(imaptr->data))) {
      split.enabled_set(false);
    }
  }
}

static void node_shader_buts_tex_image(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  PointerRNA imaptr = RNA_pointer_get(ptr, "image");
  PointerRNA iuserptr = RNA_pointer_get(ptr, "image_user");

  layout.context_ptr_set("image_user", &iuserptr);
  /* Image datablock lives on the Image socket (not a second ID picker on the node body). */
  layout.prop(ptr, "interpolation", DEFAULT_FLAGS, "", ICON_NONE);
  layout.prop(ptr, "projection", DEFAULT_FLAGS, "", ICON_NONE);

  if (RNA_enum_get(ptr, "projection") == SHD_PROJ_BOX) {
    layout.prop(ptr, "projection_blend", DEFAULT_FLAGS, IFACE_("Blend"), ICON_NONE);
  }

  layout.prop(ptr, "extension", DEFAULT_FLAGS, "", ICON_NONE);

  /* NOTE: image user properties used directly here, unlike compositor image node,
   * which redefines them in the node struct RNA to get proper updates.
   */
  node_buts_image_user(layout, C, &iuserptr, &imaptr, &iuserptr, false, true);
}

static void node_shader_buts_tex_image_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  PointerRNA iuserptr = RNA_pointer_get(ptr, "image_user");
  uiTemplateImage(&layout, C, ptr, "image", &iuserptr, false, false);
}

static void node_shader_buts_tex_environment(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  PointerRNA imaptr = RNA_pointer_get(ptr, "image");
  PointerRNA iuserptr = RNA_pointer_get(ptr, "image_user");

  layout.context_ptr_set("image_user", &iuserptr);
  template_id(&layout, C, ptr, "image", "IMAGE_OT_new", "IMAGE_OT_open", nullptr);

  layout.prop(ptr, "interpolation", DEFAULT_FLAGS, "", ICON_NONE);
  layout.prop(ptr, "projection", DEFAULT_FLAGS, "", ICON_NONE);

  node_buts_image_user(layout, C, &iuserptr, &imaptr, &iuserptr, false, true);
}

static void node_shader_buts_tex_environment_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  PointerRNA iuserptr = RNA_pointer_get(ptr, "image_user");
  uiTemplateImage(&layout, C, ptr, "image", &iuserptr, false, false);

  layout.prop(ptr, "interpolation", DEFAULT_FLAGS, IFACE_("Interpolation"), ICON_NONE);
  layout.prop(ptr, "projection", DEFAULT_FLAGS, IFACE_("Projection"), ICON_NONE);
}

static void node_shader_buts_displacement(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "space", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_shader_buts_glossy(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "distribution", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_buts_output_shader(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "target", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_shader_buts_scatter(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "phase", DEFAULT_FLAGS, "", ICON_NONE);
}

/* only once called */
static void node_shader_set_butfunc(bke::bNodeType *ntype)
{
  switch (ntype->type_legacy) {
    case SH_NODE_NORMAL:
      ntype->draw_buttons = node_buts_normal;
      break;
    case SH_NODE_CURVE_VEC:
      ntype->draw_buttons = node_buts_curvevec;
      break;
    case SH_NODE_CURVE_RGB:
      ntype->draw_buttons = node_buts_curvecol;
      break;
    case SH_NODE_CURVE_FLOAT:
      ntype->draw_buttons = node_buts_curvefloat;
      break;
    case SH_NODE_MIX_RGB_LEGACY:
      ntype->draw_buttons = node_buts_mix_rgb;
      break;
    case SH_NODE_VALTORGB:
      ntype->draw_buttons = node_buts_colorramp;
      ntype->draw_buttons_ex = node_buts_colorramp_ex;
      break;
    case SH_NODE_MATH:
      ntype->draw_buttons = node_buts_math;
      break;
    case SH_NODE_COMBINE_COLOR:
    case SH_NODE_SEPARATE_COLOR:
      ntype->draw_buttons = node_buts_combsep_color;
      break;
    case SH_NODE_TEX_IMAGE:
      ntype->draw_buttons = node_shader_buts_tex_image;
      ntype->draw_buttons_ex = node_shader_buts_tex_image_ex;
      break;
    case SH_NODE_TEX_ENVIRONMENT:
      ntype->draw_buttons = node_shader_buts_tex_environment;
      ntype->draw_buttons_ex = node_shader_buts_tex_environment_ex;
      break;
    case SH_NODE_DISPLACEMENT:
    case SH_NODE_VECTOR_DISPLACEMENT:
      ntype->draw_buttons = node_shader_buts_displacement;
      break;
    case SH_NODE_BSDF_REFRACTION:
      ntype->draw_buttons = node_shader_buts_glossy;
      break;
    case SH_NODE_OUTPUT_MATERIAL:
    case SH_NODE_OUTPUT_LIGHT:
    case SH_NODE_OUTPUT_WORLD:
      ntype->draw_buttons = node_buts_output_shader;
      break;
    case SH_NODE_VOLUME_SCATTER:
      ntype->draw_buttons = node_shader_buts_scatter;
      break;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Button Callbacks for Composite Nodes
 * \{ */

static void node_buts_image_views(ui::Layout &layout,
                                  bContext * /*C*/,
                                  PointerRNA *ptr,
                                  PointerRNA *imaptr)
{
  if (!*imaptr) {
    return;
  }

  ui::Layout &col = layout.column(false);

  if (RNA_boolean_get(ptr, "has_views")) {
    if (RNA_enum_get(ptr, "view") == 0) {
      col.prop(ptr, "view", DEFAULT_FLAGS, std::nullopt, ICON_CAMERA_STEREO);
    }
    else {
      col.prop(ptr, "view", DEFAULT_FLAGS, std::nullopt, ICON_SCENE);
    }
  }
}

static void node_composit_buts_image(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);

  PointerRNA iuserptr = RNA_pointer_create_discrete(ptr->owner_id, RNA_ImageUser, node->storage);
  layout.context_ptr_set("image_user", &iuserptr);
  template_id(&layout, C, ptr, "image", "IMAGE_OT_new", "IMAGE_OT_open", nullptr);
  if (!node->id) {
    return;
  }

  PointerRNA imaptr = RNA_pointer_get(ptr, "image");

  node_buts_image_user(layout, C, ptr, &imaptr, &iuserptr, true, true);

  node_buts_image_views(layout, C, ptr, &imaptr);
}

static void node_composit_buts_image_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);

  PointerRNA iuserptr = RNA_pointer_create_discrete(ptr->owner_id, RNA_ImageUser, node->storage);
  layout.context_ptr_set("image_user", &iuserptr);
  uiTemplateImage(&layout, C, ptr, "image", &iuserptr, false, true);
}

static void node_composit_buts_huecorrect(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  CurveMapping *cumap = static_cast<CurveMapping *>(node->storage);

  if (_sample_col[0] != SAMPLE_FLT_ISNONE) {
    cumap->flag |= CUMA_DRAW_SAMPLE;
    copy_v3_v3(cumap->sample, _sample_col);
  }
  else {
    cumap->flag &= ~CUMA_DRAW_SAMPLE;
  }

  template_curve_mapping(
      &layout, ptr, "mapping", ui::CurveMappingLabels::HSV, false, false, false, false, false);
}

static void node_composit_buts_combsep_color(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  NodeCMPCombSepColor *storage = static_cast<NodeCMPCombSepColor *>(node->storage);

  layout.prop(ptr, "mode", DEFAULT_FLAGS, "", ICON_NONE);
  if (storage->mode == CMP_NODE_COMBSEP_COLOR_YCC) {
    layout.prop(ptr, "ycc_mode", DEFAULT_FLAGS, "", ICON_NONE);
  }
}

static void node_composit_buts_cryptomatte_legacy(ui::Layout &layout,
                                                  bContext * /*C*/,
                                                  PointerRNA *ptr)
{
  ui::Layout &col = layout.column(true);

  col.label(IFACE_("Matte Objects:"), ICON_NONE);

  ui::Layout &row = col.row(true);
  template_crypto_picker(&row, ptr, "add", ICON_ADD);
  template_crypto_picker(&row, ptr, "remove", ICON_REMOVE);

  col.prop(ptr, "matte_id", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_composit_buts_cryptomatte_legacy_ex(ui::Layout &layout,
                                                     bContext * /*C*/,
                                                     PointerRNA * /*ptr*/)
{
  layout.op("NODE_OT_cryptomatte_layer_add", IFACE_("Add Crypto Layer"), ICON_ADD);
  layout.op("NODE_OT_cryptomatte_layer_remove", IFACE_("Remove Crypto Layer"), ICON_REMOVE);
}

static void node_composit_buts_cryptomatte(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);

  ui::Layout &row = layout.row(true);
  row.prop(ptr, "source", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  ui::Layout &col = layout.column(false);
  if (node->custom1 == CMP_NODE_CRYPTOMATTE_SOURCE_RENDER) {
    template_id(&col, C, ptr, "scene", nullptr, nullptr, nullptr);
  }
  else {
    template_id(&col, C, ptr, "image", nullptr, "IMAGE_OT_open", nullptr);

    NodeCryptomatte *crypto = static_cast<NodeCryptomatte *>(node->storage);
    PointerRNA imaptr = RNA_pointer_get(ptr, "image");
    PointerRNA iuserptr = RNA_pointer_create_discrete(
        ptr->owner_id, RNA_ImageUser, &crypto->iuser);
    layout.context_ptr_set("image_user", &iuserptr);

    node_buts_image_user(col, C, ptr, &imaptr, &iuserptr, false, false);
    node_buts_image_views(col, C, ptr, &imaptr);
  }

  ui::Layout &col_2 = layout.column(true);
  col_2.prop(ptr, "layer_name", UI_ITEM_NONE, "", ICON_NONE);
  col_2.label(IFACE_("Matte ID:"), ICON_NONE);

  ui::Layout &row_2 = col_2.row(true);
  row_2.prop(ptr, "matte_id", DEFAULT_FLAGS, "", ICON_NONE);
  template_crypto_picker(&row_2, ptr, "add", ICON_ADD);
  template_crypto_picker(&row_2, ptr, "remove", ICON_REMOVE);
}

/* only once called */
static void node_composit_set_butfunc(bke::bNodeType *ntype)
{
  switch (ntype->type_legacy) {
    case CMP_NODE_IMAGE:
      ntype->draw_buttons = node_composit_buts_image;
      ntype->draw_buttons_ex = node_composit_buts_image_ex;
      break;
    case CMP_NODE_NORMAL:
      ntype->draw_buttons = node_buts_normal;
      break;
    case CMP_NODE_CURVE_RGB:
      ntype->draw_buttons = node_buts_curvecol;
      break;
    case CMP_NODE_TIME:
      ntype->draw_buttons = node_buts_time;
      break;
    case CMP_NODE_HUECORRECT:
      ntype->draw_buttons = node_composit_buts_huecorrect;
      break;
    case CMP_NODE_COMBINE_COLOR:
    case CMP_NODE_SEPARATE_COLOR:
      ntype->draw_buttons = node_composit_buts_combsep_color;
      break;
    case CMP_NODE_CRYPTOMATTE:
      ntype->draw_buttons = node_composit_buts_cryptomatte;
      break;
    case CMP_NODE_CRYPTOMATTE_LEGACY:
      ntype->draw_buttons = node_composit_buts_cryptomatte_legacy;
      ntype->draw_buttons_ex = node_composit_buts_cryptomatte_legacy_ex;
      break;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Button Callbacks for Texture Nodes
 * \{ */

static void node_texture_buts_bricks(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  {
    ui::Layout &col = layout.column(true);
    col.prop(ptr, "offset", DEFAULT_FLAGS | ui::ITEM_R_SLIDER, IFACE_("Offset"), ICON_NONE);
    col.prop(ptr, "offset_frequency", DEFAULT_FLAGS, IFACE_("Frequency"), ICON_NONE);
  }
  {
    ui::Layout &col = layout.column(true);
    col.prop(ptr, "squash", DEFAULT_FLAGS, IFACE_("Squash"), ICON_NONE);
    col.prop(ptr, "squash_frequency", DEFAULT_FLAGS, IFACE_("Frequency"), ICON_NONE);
  }
}

static void node_texture_buts_proc(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  ID *id = ptr->owner_id;
  Tex *tex = static_cast<Tex *>(node->storage);

  PointerRNA tex_ptr = RNA_pointer_create_discrete(id, RNA_Texture, tex);

  ui::Layout &col = layout.column(false);

  switch (tex->type) {
    case TEX_BLEND: {
      col.prop(&tex_ptr, "progression", DEFAULT_FLAGS, "", ICON_NONE);
      ui::Layout &row = col.row(false);
      row.prop(
          &tex_ptr, "use_flip_axis", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      break;
    }
    case TEX_MARBLE: {
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "marble_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "noise_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "noise_basis_2", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      break;
    }
    case TEX_MAGIC: {
      col.prop(&tex_ptr, "noise_depth", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
      break;
    }
    case TEX_STUCCI: {
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "stucci_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "noise_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
        col.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      }
      break;
    }
    case TEX_WOOD: {
      col.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      col.prop(&tex_ptr, "wood_type", DEFAULT_FLAGS, "", ICON_NONE);
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "noise_basis_2", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.active_set(!ELEM(tex->stype, TEX_BAND, TEX_RING));
        row.prop(
            &tex_ptr, "noise_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      break;
    }
    case TEX_CLOUDS: {
      col.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "cloud_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
      }
      {
        ui::Layout &row = col.row(false);
        row.prop(
            &tex_ptr, "noise_type", DEFAULT_FLAGS | ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
        col.prop(&tex_ptr,
                 "noise_depth",
                 DEFAULT_FLAGS | ui::ITEM_R_EXPAND,
                 IFACE_("Depth"),
                 ICON_NONE);
      }
      break;
    }
    case TEX_DISTNOISE: {
      col.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      col.prop(&tex_ptr, "noise_distortion", DEFAULT_FLAGS, "", ICON_NONE);
      break;
    }
    case TEX_MUSGRAVE: {
      col.prop(&tex_ptr, "musgrave_type", DEFAULT_FLAGS, "", ICON_NONE);
      col.prop(&tex_ptr, "noise_basis", DEFAULT_FLAGS, "", ICON_NONE);
      break;
    }
    case TEX_VORONOI: {
      col.prop(&tex_ptr, "distance_metric", DEFAULT_FLAGS, "", ICON_NONE);
      if (tex->vn_distm == TEX_MINKOVSKY) {
        col.prop(&tex_ptr, "minkovsky_exponent", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
      }
      col.prop(&tex_ptr, "color_mode", DEFAULT_FLAGS, "", ICON_NONE);
      break;
    }
    case TEX_NOISE:
    case TEX_IMAGE:
      break;
  }
}

static void node_texture_buts_image(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  template_id(&layout, C, ptr, "image", "IMAGE_OT_new", "IMAGE_OT_open", nullptr);
}

static void node_texture_buts_image_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  PointerRNA iuserptr = RNA_pointer_create_discrete(ptr->owner_id, RNA_ImageUser, node->storage);
  uiTemplateImage(&layout, C, ptr, "image", &iuserptr, false, false);
}

static void node_texture_buts_output(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "filepath", DEFAULT_FLAGS, "", ICON_NONE);
}

static void node_texture_buts_combsep_color(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "mode", DEFAULT_FLAGS, "", ICON_NONE);
}

/* only once called */
static void node_texture_set_butfunc(bke::bNodeType *ntype)
{
  if (ntype->type_legacy >= TEX_NODE_PROC && ntype->type_legacy < TEX_NODE_PROC_MAX) {
    ntype->draw_buttons = node_texture_buts_proc;
  }
  else {
    switch (ntype->type_legacy) {

      case TEX_NODE_MATH:
        ntype->draw_buttons = node_buts_math;
        break;

      case TEX_NODE_MIX_RGB:
        ntype->draw_buttons = node_buts_mix_rgb;
        break;

      case TEX_NODE_VALTORGB:
        ntype->draw_buttons = node_buts_colorramp;
        ntype->draw_buttons_ex = node_buts_colorramp_ex;
        break;

      case TEX_NODE_CURVE_RGB:
        ntype->draw_buttons = node_buts_curvecol;
        break;

      case TEX_NODE_CURVE_TIME:
        ntype->draw_buttons = node_buts_time;
        break;

      case TEX_NODE_TEXTURE:
        ntype->draw_buttons = node_buts_texture;
        break;

      case TEX_NODE_BRICKS:
        ntype->draw_buttons = node_texture_buts_bricks;
        break;

      case TEX_NODE_IMAGE:
        ntype->draw_buttons = node_texture_buts_image;
        ntype->draw_buttons_ex = node_texture_buts_image_ex;
        break;

      case TEX_NODE_OUTPUT:
        ntype->draw_buttons = node_texture_buts_output;
        break;

      case TEX_NODE_COMBINE_COLOR:
      case TEX_NODE_SEPARATE_COLOR:
        ntype->draw_buttons = node_texture_buts_combsep_color;
        break;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Init Draw Callbacks For All Tree Types
 *
 * Only called on node initialization, once.
 * \{ */

static void node_property_update_default(Main *bmain, Scene * /*scene*/, PointerRNA *ptr)
{
  bNodeTree *ntree = id_cast<bNodeTree *>(ptr->owner_id);
  bNode *node = static_cast<bNode *>(ptr->data);
  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain);
}

static void node_socket_template_properties_update(bke::bNodeType *ntype,
                                                   bke::bNodeSocketTemplate *stemp)
{
  StructRNA *srna = ntype->rna_ext.srna;
  PropertyRNA *prop = RNA_struct_type_find_property(srna, stemp->identifier);

  if (prop) {
    rna::PropertyBuilder(prop).update(node_property_update_default);
  }
}

static void node_template_properties_update(bke::bNodeType *ntype)
{
  bke::bNodeSocketTemplate *stemp;

  if (ntype->inputs) {
    for (stemp = ntype->inputs; stemp->type >= 0; stemp++) {
      node_socket_template_properties_update(ntype, stemp);
    }
  }
  if (ntype->outputs) {
    for (stemp = ntype->outputs; stemp->type >= 0; stemp++) {
      node_socket_template_properties_update(ntype, stemp);
    }
  }
}

static void node_socket_undefined_draw(bContext * /*C*/,
                                       ui::Layout *layout,
                                       PointerRNA * /*ptr*/,
                                       PointerRNA * /*node_ptr*/,
                                       StringRef /*text*/)
{
  layout->label(IFACE_("Undefined Socket Type"), ICON_STATUS_ERROR);
}

static void node_socket_undefined_draw_color(bContext * /*C*/,
                                             PointerRNA * /*ptr*/,
                                             PointerRNA * /*node_ptr*/,
                                             float *r_color)
{
  r_color[0] = 1.0f;
  r_color[1] = 0.0f;
  r_color[2] = 0.0f;
  r_color[3] = 1.0f;
}

static void node_socket_undefined_draw_color_simple(const bke::bNodeSocketType * /*type*/,
                                                    float *r_color)
{
  r_color[0] = 1.0f;
  r_color[1] = 0.0f;
  r_color[2] = 0.0f;
  r_color[3] = 1.0f;
}

static void node_socket_undefined_interface_draw(ID * /*id*/,
                                                 bNodeTreeInterfaceSocket * /*interface_socket*/,
                                                 bContext * /*C*/,
                                                 ui::Layout *layout)
{
  layout->label(IFACE_("Undefined Socket Type"), ICON_STATUS_ERROR);
}

/** \} */

}  // namespace ed::space_node

/* -------------------------------------------------------------------- */
/** \name Init Draw Callbacks
 * \{ */

void ED_node_init_butfuncs()
{
  using namespace blender::ed::space_node;

  /* Fallback types for undefined tree, nodes, sockets
   * Defined in blenkernel, but not registered in type hashes.
   */

  using bke::NodeSocketTypeUndefined;
  using bke::NodeTypeUndefined;

  NodeTypeUndefined.draw_buttons = nullptr;
  NodeTypeUndefined.draw_buttons_ex = nullptr;

  NodeSocketTypeUndefined.draw = node_socket_undefined_draw;
  NodeSocketTypeUndefined.draw_color = node_socket_undefined_draw_color;
  NodeSocketTypeUndefined.draw_color_simple = node_socket_undefined_draw_color_simple;
  NodeSocketTypeUndefined.interface_draw = node_socket_undefined_interface_draw;

  /* node type ui functions */
  for (bke::bNodeType *ntype : bke::node_types_get()) {
    node_common_set_butfunc(ntype);

    node_composit_set_butfunc(ntype);
    node_shader_set_butfunc(ntype);
    node_texture_set_butfunc(ntype);

    /* define update callbacks for socket properties */
    node_template_properties_update(ntype);
  }
}

void ED_init_custom_node_type(bke::bNodeType * /*ntype*/) {}

void ED_init_custom_node_socket_type(bke::bNodeSocketType *stype)
{
  stype->draw = ed::space_node::node_socket_button_label;
}

/** \} */

namespace ed::space_node {

/* -------------------------------------------------------------------- */
/** \name Standard Socket Colors
 * \{ */

static const float virtual_node_socket_color[4] = {0.2, 0.2, 0.2, 1.0};

/* maps standard socket integer type to a color */
static const float std_node_socket_colors[][4] = {
    {0.63, 0.63, 0.63, 1.0}, /* SOCK_FLOAT */
    {0.39, 0.39, 0.78, 1.0}, /* SOCK_VECTOR */
    {0.78, 0.78, 0.16, 1.0}, /* SOCK_RGBA */
    {0.39, 0.78, 0.39, 1.0}, /* SOCK_SHADER */
    {0.80, 0.65, 0.84, 1.0}, /* SOCK_BOOLEAN */
    {0.0, 0.0, 0.0, 0.0},    /* UNUSED */
    {0.35, 0.55, 0.36, 1.0}, /* SOCK_INT */
    {0.44, 0.70, 1.00, 1.0}, /* SOCK_STRING */
    {0.93, 0.62, 0.36, 1.0}, /* SOCK_OBJECT */
    {0.39, 0.22, 0.39, 1.0}, /* SOCK_IMAGE */
    {0.00, 0.84, 0.64, 1.0}, /* SOCK_GEOMETRY */
    {0.96, 0.96, 0.96, 1.0}, /* SOCK_COLLECTION */
    {0.62, 0.31, 0.64, 1.0}, /* SOCK_TEXTURE */
    {0.92, 0.46, 0.51, 1.0}, /* SOCK_MATERIAL */
    {0.65, 0.39, 0.78, 1.0}, /* SOCK_ROTATION */
    {0.40, 0.40, 0.40, 1.0}, /* SOCK_MENU */
    {0.72, 0.20, 0.52, 1.0}, /* SOCK_MATRIX */
    {0.30, 0.50, 0.50, 1.0}, /* SOCK_BUNDLE */
    {0.49, 0.49, 0.23, 1.0}, /* SOCK_CLOSURE */
    {0.39, 0.34, 0.26, 1},   /* SOCK_FONT */
    {0, 0, 0, 1},            /* SOCK_SCENE */
    {0.88, 0.48, 0.62, 1},   /* SOCK_TEXT_ID */
    {0, 0, 0, 1},            /* SOCK_MASK */
    {0.39, 0.34, 0.26, 1},   /* SOCK_SOUND */
    {0.36, 0.47, 0.61, 1.0}, /* SOCK_INT_VECTOR */
    {0.86, 0.08, 0.16, 1.0}, /* SOCK_COLOR_RAMP */
    {0.05, 0.78, 0.92, 1.0}, /* SOCK_CURVE */
    {0.2, 0.2, 0.2, 1.0},    /* SOCK_DYNAMIC */
};

void std_node_socket_colors_get(int socket_type, float *r_color)
{
  BLI_assert(socket_type >= 0);
  BLI_assert(socket_type < std::size(std_node_socket_colors));

  copy_v4_v4(r_color, std_node_socket_colors[socket_type]);
}

/* Callback for colors that does not depend on the socket pointer argument to get the type. */
template<int socket_type>
void std_node_socket_color_fn(bContext * /*C*/,
                              PointerRNA * /*ptr*/,
                              PointerRNA * /*node_ptr*/,
                              float *r_color)
{
  copy_v4_v4(r_color, std_node_socket_colors[socket_type]);
};
static void std_node_socket_color_simple_fn(const bke::bNodeSocketType *type, float *r_color)
{
  copy_v4_v4(r_color, std_node_socket_colors[type->type]);
};

using SocketColorFn = void (*)(bContext *C, PointerRNA *ptr, PointerRNA *node_ptr, float *r_color);
/* Callbacks for all built-in socket types. */
static const SocketColorFn std_node_socket_color_funcs[] = {
    std_node_socket_color_fn<SOCK_FLOAT>,      std_node_socket_color_fn<SOCK_VECTOR>,
    std_node_socket_color_fn<SOCK_RGBA>,       std_node_socket_color_fn<SOCK_SHADER>,
    std_node_socket_color_fn<SOCK_BOOLEAN>,    nullptr /* UNUSED. */,
    std_node_socket_color_fn<SOCK_INT>,        std_node_socket_color_fn<SOCK_STRING>,
    std_node_socket_color_fn<SOCK_OBJECT>,     std_node_socket_color_fn<SOCK_IMAGE>,
    std_node_socket_color_fn<SOCK_GEOMETRY>,   std_node_socket_color_fn<SOCK_COLLECTION>,
    std_node_socket_color_fn<SOCK_TEXTURE>,    std_node_socket_color_fn<SOCK_MATERIAL>,
    std_node_socket_color_fn<SOCK_ROTATION>,   std_node_socket_color_fn<SOCK_MENU>,
    std_node_socket_color_fn<SOCK_MATRIX>,     std_node_socket_color_fn<SOCK_BUNDLE>,
    std_node_socket_color_fn<SOCK_CLOSURE>,    std_node_socket_color_fn<SOCK_FONT>,
    std_node_socket_color_fn<SOCK_SCENE>,      std_node_socket_color_fn<SOCK_TEXT_ID>,
    std_node_socket_color_fn<SOCK_MASK>,       std_node_socket_color_fn<SOCK_SOUND>,
    std_node_socket_color_fn<SOCK_INT_VECTOR>, std_node_socket_color_fn<SOCK_COLOR_RAMP>,
    std_node_socket_color_fn<SOCK_CURVE>,      std_node_socket_color_fn<SOCK_DYNAMIC>,
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Standard Socket Drawing
 * \{ */

static bool socket_needs_attribute_search(bNode &node, bNodeSocket &socket)
{
  const nodes::NodeDeclaration *node_decl = node.declaration();
  if (node_decl == nullptr) {
    return false;
  }
  if (node_decl->skip_updating_sockets) {
    return false;
  }
  if (socket.in_out == SOCK_OUT) {
    return false;
  }
  return socket.runtime->declaration->is_attribute_name;
}

static bool socket_needs_layer_search(const bNode &node, const bNodeSocket &socket)
{
  const nodes::NodeDeclaration *node_decl = node.declaration();
  if (node_decl == nullptr) {
    return false;
  }
  if (node_decl->skip_updating_sockets) {
    return false;
  }
  if (socket.in_out == SOCK_OUT) {
    return false;
  }
  return socket.runtime->declaration->is_layer_name;
}

static bool socket_needs_volume_grid_search(const bNode &node, const bNodeSocket &socket)
{
  const nodes::NodeDeclaration *node_decl = node.declaration();
  if (node_decl == nullptr) {
    return false;
  }
  if (node_decl->skip_updating_sockets) {
    return false;
  }
  if (socket.in_out == SOCK_OUT) {
    return false;
  }
  return socket.runtime->declaration->is_volume_grid_name;
}

static bool socket_needs_bundle_type_search(const bNode &node, const bNodeSocket &socket)
{
  if (node.type_legacy == NODE_COMBINE_BUNDLE) {
    return socket.name == nodes::Bundle::type_item_name().ustr();
  }
  if (node.is_type("NodeGetNestedBundlePaths"_ustr)) {
    return socket.name == StringRef("Bundle Type");
  }
  return false;
}

static void draw_gizmo_pin_icon(ui::Layout *layout, PointerRNA *socket_ptr)
{
  layout->prop(socket_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
}

static bool socket_name_is_editable(const bNodeSocket *sock)
{
  return sock->runtime && sock->runtime->declaration &&
         sock->runtime->declaration->socket_name_rna != nullptr;
}

static void draw_node_socket_name_editable(ui::Layout *layout,
                                           bNodeSocket *sock,
                                           const StringRef text)
{
  if (socket_name_is_editable(sock)) {
    layout->alignment_set(ui::LayoutAlign::Expand);
    layout->emboss_set(ui::EmbossType::None);
    layout->prop((&sock->runtime->declaration->socket_name_rna->owner),
                 sock->runtime->declaration->socket_name_rna->property_name,
                 ui::ITEM_R_TEXT_BUT_LABEL_STYLE |
                     (sock->in_out == SOCK_OUT ? ui::ITEM_R_TEXT_RIGHT : UI_ITEM_NONE),
                 "",
                 ICON_NONE);
    return;
  }
  layout->label(text, ICON_NONE);
}

/**
 * Draw the socket name into its own column of \a row.
 *
 * The name is styled like a label: #draw_node_socket_name_editable() sets
 * #ui::EmbossType::None and expands the layout it draws into. Widgets added to that same layout
 * afterwards (a value field, a search button, ...) inherit both, so they lose their backdrop - an
 * empty string value then draws nothing at all and the row looks like it has no value widget.
 * Giving the name a sibling column keeps those settings local to it.
 */
static void draw_node_socket_name_column(ui::Layout *row, bNodeSocket *sock, const StringRef text)
{
  ui::Layout *name_col = &row->column(true);
  draw_node_socket_name_editable(name_col, sock, text);
}

/**
 * Draw a socket row that has no value widget: the name is all the row has, so it is always drawn.
 *
 * Optional Label only drops the name where a value widget takes its place (see the
 * `if (optional_label)` branches in #std_node_socket_draw). On a row without a value - an output,
 * a linked socket, a socket with #SOCK_HIDE_VALUE, geometry/matrix/... sockets - skipping the name
 * would leave an unlabeled socket, e.g. every socket of a Group Input node.
 */
static void draw_node_socket_without_value(ui::Layout *layout,
                                           bNodeSocket *sock,
                                           const StringRef text)
{
  draw_node_socket_name_editable(layout, sock, text);
}

struct NodeSocketWidgetPopup {
  PointerRNA ptr;
  bool is_ramp;
  int curve_type;
};

/** Popup with the full ramp or curve editor. The node row itself stays one socket tall. */
static ui::Block *node_socket_widget_popup_create(bContext *C, ARegion *region, void *arg)
{
  NodeSocketWidgetPopup *data = static_cast<NodeSocketWidgetPopup *>(arg);
  ui::Block *block = block_begin(C, region, "NODE_SOCKET_WIDGET_POPUP", ui::EmbossType::Emboss);
  /* Inherit the node editor zoom (block aspect), same as other node popups.
   * fontstyle_set still multiplies by UI_SCALE_FAC, so resolution scale keeps applying.
   * BLOCK_FIXED_UI_SCALE froze aspect at 1 and left this popup at a constant pixel size. */
  block->flag = ui::BLOCK_LOOP | ui::BLOCK_KEEP_OPEN | ui::BLOCK_OUT_1 | ui::BLOCK_MOVEMOUSE_QUIT;
  block_theme_style_set(block, ui::BLOCK_THEME_STYLE_POPUP);

  const uiStyle *style = ui::style_get_dpi();
  ui::Layout &layout = ui::block_layout(block,
                                        ui::LayoutDirection::Vertical,
                                        ui::LayoutType::Panel,
                                        0,
                                        0,
                                        14 * UI_UNIT_X,
                                        0,
                                        int(0.3f * UI_UNIT_Y),
                                        style);
  ui::block_layout_set_current(block, &layout);
  if (data->is_ramp) {
    template_color_ramp(&layout, &data->ptr, "default_value", false, true);
  }
  else {
    const ui::CurveMappingLabels labels = data->curve_type == 'v' ? ui::CurveMappingLabels::XYZ :
                                          data->curve_type == 'c' ? ui::CurveMappingLabels::CRGB :
                                                                    ui::CurveMappingLabels::None;
    template_curve_mapping(
        &layout, &data->ptr, "default_value", labels, false, false, false, false, true);
  }
  ui::block_layout_resolve(block);
  block_bounds_set_normal(block, int(0.3f * UI_UNIT_X));
  block_direction_set(block, ui::UI_DIR_DOWN);
  return block;
}

static void draw_ramp_curve_preview(ui::Layout *layout,
                                    PointerRNA *ptr,
                                    void *poin,
                                    bool is_ramp,
                                    const int curve_type = 0)
{
  ui::Block *block = layout->block();
  ui::block_layout_set_current(block, layout);
  ui::Button *but = uiDefBut(block,
                             is_ramp ? ui::ButtonType::ColorBand : ui::ButtonType::Curve,
                             "",
                             0,
                             0,
                             short(UI_UNIT_X * 8),
                             short(UI_UNIT_Y),
                             poin,
                             0.0f,
                             1.0f,
                             is_ramp ? TIP_("Edit color ramp") : TIP_("Edit curve"));
  /* The socket name sets the row to no emboss, which skips ColorBand/Curve drawing. */
  but->emboss = ui::EmbossType::Emboss;
  but->block_create_func = node_socket_widget_popup_create;
  but->menu_no_hover_open = true;
  auto *popup = MEM_new<NodeSocketWidgetPopup>(__func__);
  popup->ptr = *ptr;
  popup->is_ramp = is_ramp;
  popup->curve_type = curve_type;
  /* button_funcN_set frees with MEM_delete_void by default, which aborts on MEM_new. */
  button_funcN_set(but,
                   [](bContext * /*C*/, void * /*argN*/, void * /*arg2*/) {},
                   popup,
                   nullptr,
                   ui::but_func_argN_free<NodeSocketWidgetPopup>,
                   ui::but_func_argN_copy<NodeSocketWidgetPopup>);
}

static void std_node_socket_draw(
    bContext *C, ui::Layout *layout, PointerRNA *ptr, PointerRNA *node_ptr, StringRef label)
{
  bNode *node = static_cast<bNode *>(node_ptr->data);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeTree *tree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  int type = sock->typeinfo->type;
  // int subtype = sock->typeinfo->subtype;

  const nodes::SocketDeclaration *socket_decl = sock->runtime->declaration;

  if (sock->is_inactive()) {
    layout->active_set(false);
  }

  const bool task_auto_optional_label =
      (tree->type == NTREE_TASK && sock->in_out == SOCK_IN &&
       !(STREQ(node->idname, "TaskNodeMakeBundle") && sock->type == SOCK_STRING) &&
       ELEM(sock->type, SOCK_STRING, SOCK_OBJECT, SOCK_COLLECTION, SOCK_MATERIAL, SOCK_TEXT_ID));
  const bool optional_label = task_auto_optional_label ||
                              (socket_decl && socket_decl->optional_label) || label.is_empty();
  const StringRef label_or_empty = optional_label ? "" : label;

  if (tree->type == NTREE_TASK) {
    const bNodeSocket *source = bke::node_find_socket(*node, SOCK_IN, "Settings Bundle"_ustr);
    if (source && source->is_logically_linked()) {
      const StringRef id(sock->identifier);
      if (ELEM(id, "Modifier Type", "Operator", "Format", "Engine", "Resolution X",
               "Resolution Y", "Bake Type", "Selected To Active", "Margin", "Extrusion")) {
        layout->active_set(false);
      }
    }
  }

  const bool has_gizmo = tree->runtime->gizmo_propagation ?
                             tree->runtime->gizmo_propagation->gizmo_endpoint_sockets.contains(
                                 sock) :
                             false;

  if (has_gizmo) {
    if (sock->in_out == SOCK_OUT && node->is_group_input()) {
      ui::Layout &row = layout->row(false);
      row.alignment_set(ui::LayoutAlign::Right);
      if (!optional_label) {
        draw_node_socket_name_editable(&row, sock, label);
      }
      row.label("", ICON_GIZMO);
      return;
    }
    if (sock->in_out == SOCK_IN && sock->index() == 0 &&
        nodes::gizmos::is_builtin_gizmo_node(*node))
    {
      ui::Layout *row = &layout->row(false);
      node_socket_button_label(C, row, ptr, node_ptr, label);
      draw_gizmo_pin_icon(row, ptr);
      return;
    }
  }

  /* Edit the value on an input socket. Outputs, including Group Input, stay plain sockets. */
  const bool ramp_or_curve_preview = ELEM(type, SOCK_COLOR_RAMP, SOCK_CURVE) &&
                                     sock->in_out == SOCK_IN &&
                                     (sock->flag & SOCK_HIDE_VALUE) == 0 &&
                                     !sock->is_logically_linked();
  if (((sock->in_out == SOCK_OUT) && !ramp_or_curve_preview) || (sock->flag & SOCK_HIDE_VALUE) ||
      sock->is_logically_linked())
  {
    draw_node_socket_without_value(layout, sock, label);
    return;
  }
  if (tree->type == NTREE_GEOMETRY &&
      ELEM(sock->display_shape, SOCK_DISPLAY_SHAPE_LIST, SOCK_DISPLAY_SHAPE_VOLUME_GRID))
  {
    draw_node_socket_without_value(layout, sock, label);
    return;
  }

  /* Some socket types draw the gizmo icon in a special way to look better. All others use a
   * fallback default code path. */
  bool gizmo_handled = false;

  switch (type) {
    case SOCK_FLOAT:
    case SOCK_INT:
    case SOCK_BOOLEAN:
      layout->prop(ptr, "default_value", DEFAULT_FLAGS, label_or_empty, ICON_NONE);
      break;
    case SOCK_VECTOR:
      if (socket_decl && socket_decl->compact) {
        template_component_menu(layout, ptr, "default_value", label_or_empty);
      }
      else {
        if (sock->typeinfo->subtype == PROP_DIRECTION) {
          layout->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
        }
        else {
          ui::Layout *column = &layout->column(false);
          {
            ui::Layout *row = &column->row(true);
            if (!optional_label) {
              draw_node_socket_name_editable(row, sock, label_or_empty);
            }
            if (has_gizmo) {
              draw_gizmo_pin_icon(row, ptr);
              gizmo_handled = true;
            }
          }
          column->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
        }
      }
      break;
    case SOCK_INT_VECTOR:
      if (socket_decl && socket_decl->compact) {
        template_component_menu(layout, ptr, "default_value", label_or_empty);
      }
      else {
        ui::Layout *column = &layout->column(false);
        {
          ui::Layout *row = &column->row(true);
          if (!optional_label) {
            draw_node_socket_name_editable(row, sock, label_or_empty);
          }
        }
        column->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
      }
      break;
    case SOCK_ROTATION: {
      ui::Layout *column = &layout->column(false);
      {
        ui::Layout *row = &column->row(true);
        if (!optional_label) {
          draw_node_socket_name_editable(row, sock, label_or_empty);
        }
        if (has_gizmo) {
          draw_gizmo_pin_icon(row, ptr);
          gizmo_handled = true;
        }
      }
      column->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
      break;
    }
    case SOCK_MATRIX:
    case SOCK_GEOMETRY:
    case SOCK_SHADER:
    case SOCK_BUNDLE:
      /* No default-value widget, so the name is kept even with Optional Label. It stays a text
       * field so group sockets can be renamed in the node. */
      draw_node_socket_without_value(layout, sock, label);
      break;
    case SOCK_RGBA: {
      if (optional_label) {
        layout->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
      }
      else {
        ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
        ui::Layout *label_layout = &row->column(true);
        draw_node_socket_name_editable(label_layout, sock, label);
        ui::Layout *color_layout = &row->column(true);
        color_layout->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
        /* Keep color layout active to avoid darkened color appearance when inactive. */
        if (sock->is_inactive()) {
          layout->active_set(true);
          label_layout->active_set(false);
          color_layout->active_set(true);
        }
      }
      break;
    }
    case SOCK_STRING: {
      if (socket_needs_attribute_search(*node, *sock)) {
        if (optional_label) {
          node_geometry_add_attribute_search_button(*C, *node, *ptr, *layout, label);
        }
        else {
          ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
          draw_node_socket_name_column(row, sock, label);
          node_geometry_add_attribute_search_button(*C, *node, *ptr, *row);
        }
      }
      else if (socket_needs_layer_search(*node, *sock)) {
        if (optional_label) {
          node_geometry_add_layer_search_button(*C, *node, *ptr, *layout, label);
        }
        else {
          ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
          draw_node_socket_name_column(row, sock, label);
          node_geometry_add_layer_search_button(*C, *node, *ptr, *row);
        }
      }
      else if (socket_needs_volume_grid_search(*node, *sock)) {
        if (optional_label) {
          node_geometry_add_volume_grid_search_button(*C, *node, *ptr, *layout, label);
        }
        else {
          ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
          draw_node_socket_name_column(row, sock, label);
          node_geometry_add_volume_grid_search_button(*C, *node, *ptr, *row);
        }
      }
      else if (socket_needs_bundle_type_search(*node, *sock)) {
        if (optional_label) {
          node_bundle_type_add_string_search_button(*C, *node, *ptr, *layout, label);
        }
        else {
          ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
          draw_node_socket_name_column(row, sock, label);
          node_bundle_type_add_string_search_button(*C, *node, *ptr, *row);
        }
      }
      else {
        if (optional_label) {
          layout->prop(ptr,
                       RNA_struct_find_property(ptr, "default_value"),
                       -1,
                       0,
                       UI_ITEM_NONE,
                       "",
                       ICON_NONE,
                       label);
        }
        else {
          ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
          draw_node_socket_name_column(row, sock, label);
          row->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
        }
      }
      break;
    }
    case SOCK_MENU: {
      const bNodeSocketValueMenu *default_value =
          sock->default_value_typed<bNodeSocketValueMenu>();
      if (default_value->enum_items) {
        if (default_value->enum_items->items.is_empty()) {
          if (optional_label) {
            layout->label(IFACE_("No Items"), ICON_NONE);
          }
          else {
            ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
            draw_node_socket_name_column(row, sock, label);
            row->label(IFACE_("No Items"), ICON_NONE);
          }
        }
        else {
          bool expanded = false;
          bool multi_selection = (default_value->runtime_flag & bke::NODE_MENU_MULTI_SELECTION) !=
                                 0;
          if (const auto *menu_decl = dynamic_cast<const nodes::decl::Menu *>(socket_decl)) {
            expanded = menu_decl->is_expanded;
            multi_selection = multi_selection || menu_decl->is_multi_selection;
          }
          if (multi_selection) {
            /* PROP_ENUM_FLAG + layout.prop() always expands into inline buttons. Use
             * prop_menu_enum for a drop-down checklist with ✓. Empty name shows selection summary
             * and expands to full control width (matches single-select menu). */
            PropertyRNA *multi_prop = RNA_struct_find_property(ptr, "default_value_multi");
            if (expanded) {
              /* Expanded multi: horizontal toggles (Mirror-axis style), never a tall column. */
              if (optional_label) {
                layout->row(true).prop(ptr, "default_value_multi", ui::ITEM_R_EXPAND, " ", ICON_NONE);
              }
              else {
                ui::Layout &row = layout->split(0.4f, false);
                draw_node_socket_name_column(&row, sock, label);
                row.row(true).prop(
                    ptr, "default_value_multi", ui::ITEM_R_EXPAND, " ", ICON_NONE);
              }
            }
            else if (multi_prop) {
              if (optional_label) {
                layout->prop_menu_enum(ptr, multi_prop, "", ICON_NONE);
              }
              else {
                ui::Layout &row = layout->split(0.4f, false);
                draw_node_socket_name_column(&row, sock, label);
                row.prop_menu_enum(ptr, multi_prop, "", ICON_NONE);
              }
            }
          }
          else if (optional_label) {
            if (expanded) {
              /* Use a single space for the name to work around a bug. Also see
               * #item_enum_expand_exec. */
              layout->prop(ptr, "default_value", ui::ITEM_R_EXPAND, " ", ICON_NONE);
            }
            else {
              layout->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
            }
          }
          else {
            ui::Layout &row = layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
            draw_node_socket_name_column(&row, sock, label);
            if (expanded) {
              /* Use a single space for the name to work around a bug. Also see
               * #item_enum_expand_exec. */
              row.row(true).prop(ptr, "default_value", ui::ITEM_R_EXPAND, " ", ICON_NONE);
            }
            else {
              row.prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
            }
          }
        }
      }
      else if (default_value->has_conflict()) {
        layout->label(IFACE_("Menu Error"), ICON_STATUS_ERROR);
      }
      else {
        layout->label(IFACE_("Menu Undefined"), ICON_QUESTION);
      }
      break;
    }
    case SOCK_COLLECTION:
    case SOCK_OBJECT:
    case SOCK_MATERIAL:
    case SOCK_SCENE:
    case SOCK_TEXT_ID:
    case SOCK_MASK: {
      /* Optional Label keeps the ID picker as the whole row, including group
       * interface sockets. The name stays editable in the interface list. */
      if (optional_label) {
        layout->prop(ptr,
                     RNA_struct_find_property(ptr, "default_value"),
                     -1,
                     0,
                     DEFAULT_FLAGS,
                     "",
                     ICON_NONE,
                     std::optional(label));
      }
      else {
        ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
        draw_node_socket_name_column(row, sock, label);
        row->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
      }
      break;
    }
    case SOCK_SOUND: {
      if (optional_label) {
        template_id(layout, C, ptr, "default_value", nullptr, "SOUND_OT_open", nullptr);
      }
      else {
        /* 0.3 is consistent with image sockets. */
        ui::Layout *row = &layout->split(0.3f, false);
        draw_node_socket_name_column(row, sock, label);
        template_id(row, C, ptr, "default_value", nullptr, "SOUND_OT_open", nullptr);
      }
      break;
    }
    case SOCK_FONT: {
      if (optional_label) {
        template_id(layout, C, ptr, "default_value", nullptr, "FONT_OT_open", "FONT_OT_unlink");
      }
      else {
        /* 0.3 is consistent with image sockets. */
        ui::Layout *row = &layout->split(0.3f, false);
        draw_node_socket_name_column(row, sock, label);
        template_id(row, C, ptr, "default_value", nullptr, "FONT_OT_open", "FONT_OT_unlink");
      }
      break;
    }
    case SOCK_IMAGE: {
      const bNodeTree *node_tree = id_cast<const bNodeTree *>(node_ptr->owner_id);
      if (node_tree && ELEM(node_tree->type, NTREE_GEOMETRY, NTREE_SHADER)) {
        if (optional_label) {
          template_id(layout, C, ptr, "default_value", "image.new", "image.open", nullptr);
        }
        else {
          /* 0.3 split ratio is inconsistent, but use it here because the "New" button is large. */
          ui::Layout *row = &layout->split(0.3f, false);
          draw_node_socket_name_column(row, sock, label);
          template_id(row, C, ptr, "default_value", "image.new", "image.open", nullptr);
        }
      }
      else if (socket_name_is_editable(sock)) {
        ui::Layout *row = &layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
        draw_node_socket_name_column(row, sock, label);
        row->prop(ptr, "default_value", DEFAULT_FLAGS, "", ICON_NONE);
      }
      else {
        layout->prop(ptr, "default_value", DEFAULT_FLAGS, label_or_empty, ICON_NONE);
      }
      break;
    }
    case SOCK_TEXTURE: {
      if (optional_label) {
        template_id(layout, C, ptr, "default_value", "texture.new", nullptr, nullptr);
      }
      else {
        /* 0.3 split ratio is inconsistent, but use it here because the "New" button is large. */
        ui::Layout *row = &layout->split(0.3f, false);
        draw_node_socket_name_column(row, sock, label);
        template_id(row, C, ptr, "default_value", "texture.new", nullptr, nullptr);
      }

      break;
    }
    case SOCK_COLOR_RAMP:
    case SOCK_CURVE: {
      const bool is_ramp = type == SOCK_COLOR_RAMP;
      void *poin = nullptr;
      int curve_type = 0;
      if (is_ramp) {
        if (auto *value = sock->default_value_typed<bNodeSocketValueColorRamp>()) {
          poin = value->band;
        }
      }
      else if (auto *value = sock->default_value_typed<bNodeSocketValueCurve>()) {
        poin = value->curve;
        curve_type = value->curve_subtype == NODE_SOCKET_CURVE_VECTOR ? 'v' :
                     value->curve_subtype == NODE_SOCKET_CURVE_COLOR  ? 'c' :
                                                                        0;
      }
      if (poin == nullptr) {
        draw_node_socket_without_value(layout, sock, label);
        break;
      }
      /* The name button sets emboss to None. A ColorBand/Curve button on that same
       * layout is then drawn as an empty icon, so the preview has to be a sibling. */
      if (optional_label) {
        layout->emboss_set(ui::EmbossType::Emboss);
        draw_ramp_curve_preview(layout, ptr, poin, is_ramp, curve_type);
      }
      else {
        ui::Layout &row = layout->split(ui::Layout::PROPERTY_SPLIT_FACTOR, false);
        ui::Layout &name_col = row.column(true);
        draw_node_socket_name_editable(&name_col, sock, label);
        ui::Layout &preview_col = row.column(true);
        preview_col.use_property_split_set(false);
        preview_col.emboss_set(ui::EmbossType::Emboss);
        draw_ramp_curve_preview(&preview_col, ptr, poin, is_ramp, curve_type);
      }
      break;
    }
    case SOCK_CLOSURE: {
      const bNodeSocketValueClosure *default_value =
          sock->default_value_typed<bNodeSocketValueClosure>();
      const ClosureSocketValueType closure_type = ClosureSocketValueType(default_value->type);
      const bool has_widget_value = (closure_type == ClosureSocketValueType::ColorRamp &&
                                     default_value->color_ramp) ||
                                    (ELEM(closure_type,
                                          ClosureSocketValueType::FloatCurve,
                                          ClosureSocketValueType::VectorCurves,
                                          ClosureSocketValueType::RGBCurves) &&
                                     default_value->curve_mapping);
      if (!has_widget_value) {
        draw_node_socket_without_value(layout, sock, label_or_empty);
        break;
      }
      ui::Layout &col = layout->column(false);
      const auto *closure_decl = dynamic_cast<const nodes::decl::Closure *>(socket_decl);
      if (closure_decl && closure_decl->always_expanded) {
        if (!optional_label) {
          col.label(label, ICON_NONE);
        }
        nodes::draw_builtin_closure_value(col, *ptr, closure_type, false, "show_expanded");
        break;
      }
      const bool is_open = !(sock->flag & SOCK_COLLAPSED);
      const int icon = is_open ? ICON_DOWNARROW_HLT : ICON_RIGHTARROW;
      ui::Layout &header = is_open ? col.row(false) : col.split(0.5f, false);
      ui::Layout &toggle = header.row(false);
      toggle.alignment_set(ui::LayoutAlign::Left);
      toggle.emboss_set(ui::EmbossType::None);
      toggle.prop(ptr, "show_expanded", UI_ITEM_NONE, label, icon);
      nodes::draw_builtin_closure_value(
          is_open ? col : header, *ptr, closure_type, !is_open, "show_expanded");
      break;
    }
    default:
      draw_node_socket_without_value(layout, sock, label);
      break;
  }

  if (has_gizmo && !gizmo_handled) {
    draw_gizmo_pin_icon(layout, ptr);
  }
}

static void std_node_socket_interface_draw(ID *id,
                                           bNodeTreeInterfaceSocket *interface_socket,
                                           bContext *C,
                                           ui::Layout *layout)
{
  PointerRNA ptr = RNA_pointer_create_discrete(id, RNA_NodeTreeInterfaceSocket, interface_socket);

  eNodeSocketDatatype type = interface_socket->socket_typeinfo().type;

  ui::Layout *col = &layout->column(false);

  switch (type) {
    case SOCK_FLOAT: {
      col->prop(&ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr, "default_value", DEFAULT_FLAGS, IFACE_("Default"), ICON_NONE);
      ui::Layout *sub = &col->column(true);
      sub->prop(&ptr, "min_value", DEFAULT_FLAGS, IFACE_("Min"), ICON_NONE);
      sub->prop(&ptr, "max_value", DEFAULT_FLAGS, IFACE_("Max"), ICON_NONE);
      sub = &col->column(true);
      sub->prop(&ptr, "step", DEFAULT_FLAGS, IFACE_("Step"), ICON_NONE);
      sub->prop(&ptr, "precision", DEFAULT_FLAGS, IFACE_("Precision"), ICON_NONE);
      break;
    }
    case SOCK_INT: {
      col->prop(&ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr, "default_value", DEFAULT_FLAGS, IFACE_("Default"), ICON_NONE);
      ui::Layout *sub = &col->column(true);
      sub->prop(&ptr, "min_value", DEFAULT_FLAGS, IFACE_("Min"), ICON_NONE);
      sub->prop(&ptr, "max_value", DEFAULT_FLAGS, IFACE_("Max"), ICON_NONE);
      break;
    }
    case SOCK_VECTOR: {
      col->prop(&ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr,
                "dimensions",
                DEFAULT_FLAGS,
                CTX_IFACE_(BLT_I18NCONTEXT_ID_TEXTURE, "Dimensions"),
                ICON_NONE);
      col->prop(&ptr, "default_value", ui::ITEM_R_EXPAND, IFACE_("Default"), ICON_NONE);
      ui::Layout *sub = &col->column(true);
      sub->prop(&ptr, "min_value", DEFAULT_FLAGS, IFACE_("Min"), ICON_NONE);
      sub->prop(&ptr, "max_value", DEFAULT_FLAGS, IFACE_("Max"), ICON_NONE);
      break;
    }
    case SOCK_INT_VECTOR: {
      col->prop(&ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr,
                "dimensions",
                DEFAULT_FLAGS,
                CTX_IFACE_(BLT_I18NCONTEXT_ID_TEXTURE, "Dimensions"),
                ICON_NONE);
      col->prop(&ptr, "default_value", ui::ITEM_R_EXPAND, IFACE_("Default"), ICON_NONE);
      ui::Layout *sub = &col->column(true);
      sub->prop(&ptr, "min_value", DEFAULT_FLAGS, IFACE_("Min"), ICON_NONE);
      sub->prop(&ptr, "max_value", DEFAULT_FLAGS, IFACE_("Max"), ICON_NONE);
      break;
    }
    case SOCK_STRING: {
      col->prop(&ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr, "default_value", DEFAULT_FLAGS, IFACE_("Default"), ICON_NONE);
      break;
    }
    case SOCK_BOOLEAN:
    case SOCK_ROTATION:
    case SOCK_RGBA:
    case SOCK_OBJECT:
    case SOCK_COLLECTION:
    case SOCK_IMAGE:
    case SOCK_TEXTURE:
    case SOCK_MATERIAL:
    case SOCK_FONT:
    case SOCK_SCENE:
    case SOCK_TEXT_ID:
    case SOCK_MASK:
    case SOCK_SOUND: {
      col->prop(&ptr, "default_value", DEFAULT_FLAGS, IFACE_("Default"), ICON_NONE);
      break;
    }
    case SOCK_MENU: {
      const bool multi_selection = (interface_socket->flag &
                                    NODE_INTERFACE_SOCKET_MENU_MULTI_SELECTION) != 0;
      const bool expanded = (interface_socket->flag & NODE_INTERFACE_SOCKET_MENU_EXPANDED) != 0;
      if (multi_selection) {
        PropertyRNA *multi_prop = RNA_struct_find_property(&ptr, "default_value_multi");
        if (expanded) {
          col->row(true).prop(
              &ptr, "default_value_multi", ui::ITEM_R_EXPAND, IFACE_("Default"), ICON_NONE);
        }
        else if (multi_prop) {
          /* Label + full-width checklist drop-down (selection summary on the button). */
          const bool restore_split = col->use_property_split();
          col->use_property_split_set(false);
          ui::Layout &split = col->split(0.4f, false);
          ui::Layout &name_row = split.row(false);
          name_row.alignment_set(ui::LayoutAlign::Right);
          name_row.label(IFACE_("Default"), ICON_NONE);
          split.prop_menu_enum(&ptr, multi_prop, "", ICON_NONE);
          col->use_property_split_set(restore_split);
        }
      }
      else {
        col->prop(&ptr, "default_value", DEFAULT_FLAGS, IFACE_("Default"), ICON_NONE);
      }
      col->prop(&ptr, "menu_expanded", DEFAULT_FLAGS, IFACE_("Expanded"), ICON_NONE);
      col->prop(&ptr, "menu_multi_selection", DEFAULT_FLAGS, IFACE_("Multi Selection"), ICON_NONE);
      break;
    }
    case SOCK_COLOR_RAMP:
    case SOCK_CURVE: {
      const bool is_ramp = type == SOCK_COLOR_RAMP;
      PointerRNA typed_ptr = RNA_pointer_create_discrete(
          id, interface_socket->socket_typeinfo().ext_interface.srna, interface_socket);
      void *poin = nullptr;
      int curve_type = 0;
      if (is_ramp) {
        if (auto *value = static_cast<bNodeSocketValueColorRamp *>(interface_socket->socket_data))
        {
          poin = value->band;
        }
      }
      else if (auto *value = static_cast<bNodeSocketValueCurve *>(interface_socket->socket_data)) {
        poin = value->curve;
        curve_type = value->curve_subtype == NODE_SOCKET_CURVE_VECTOR ? 'v' :
                     value->curve_subtype == NODE_SOCKET_CURVE_COLOR  ? 'c' :
                                                                        0;
        col->prop(&typed_ptr, "subtype", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      }
      /* Property split puts a raw button in the label column, so the preview disappears. */
      const bool restore_split = col->use_property_split();
      col->use_property_split_set(false);
      col->label(IFACE_("Default"), ICON_NONE);
      if (poin) {
        draw_ramp_curve_preview(col, &typed_ptr, poin, is_ramp, curve_type);
      }
      col->use_property_split_set(restore_split);
      break;
    }
    case SOCK_CLOSURE: {
      col->prop(&ptr, "closure_type", DEFAULT_FLAGS, IFACE_("Subtype"), ICON_NONE);
      col->prop(&ptr, "always_expanded", DEFAULT_FLAGS, IFACE_("Always Expanded"), ICON_NONE);
      const bNodeSocketValueClosure &socket_data = *static_cast<bNodeSocketValueClosure *>(
          interface_socket->socket_data);
      nodes::draw_builtin_closure_value(
          layout->column(false), ptr, ClosureSocketValueType(socket_data.type), false, "");
      break;
    }
    case SOCK_SHADER:
    case SOCK_GEOMETRY:
    case SOCK_MATRIX:
    case SOCK_BUNDLE:
    case SOCK_DYNAMIC:
      break;

    case SOCK_CUSTOM:
      BLI_assert_unreachable();
      break;
  }

  col = &layout->column(false);

  const bNodeTree *node_tree = reinterpret_cast<const bNodeTree *>(id);
  const bool is_input = interface_socket->flag & NODE_INTERFACE_SOCKET_INPUT;
  if (is_input) {
    /* Only show when there are other choices than the input value. */
    PropertyRNA *prop = RNA_struct_find_property(&ptr, "default_input");
    Vector<EnumPropertyItem> items_buffer;
    if (RNA_property_enum_items(C, &ptr, prop, items_buffer).size() > 1) {
      col->prop(&ptr, prop, -1, 0, DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    }
  }

  if (is_input) {
    col->prop(&ptr, "optional_label", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
  }
  /* Hide value is the same as the automatic default input where supported. */
  if (!(is_input &&
        nodes::default_input_auto_supported(node_tree->type, interface_socket->socket_typeinfo())))
  {
    ui::Layout *sub = &col->column(false);
    bool has_next_socket = false;
    if (const bNodeTreeInterfacePanel *parent =
            const_cast<bNodeTreeInterface &>(node_tree->tree_interface)
                .find_item_parent(interface_socket->item, true))
    {
      const int position = parent->item_position(interface_socket->item);
      if (position >= 0 && position + 1 < parent->items_num) {
        has_next_socket = parent->items()[position + 1]->item_type ==
                          NodeTreeInterfaceItemType::Socket;
      }
    }
    sub->active_set(has_next_socket);
    sub->prop(&ptr,
              "join_to_next_parameter",
              DEFAULT_FLAGS,
              IFACE_("Horizontally Join to Next Parameter"),
              ICON_NONE);
  }

  if (interface_socket->flag & NODE_INTERFACE_SOCKET_INPUT) {
    if (node_tree->type == NTREE_GEOMETRY) {
      if (type == SOCK_BOOLEAN) {
        col->prop(&ptr, "layer_selection_field", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
      }
      ui::Layout *sub = &col->column(false);
      sub->active_set(!is_layer_selection_field(*interface_socket));
      sub->prop(&ptr, "hide_in_modifier", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
      sub->prop(&ptr, "structure_type", DEFAULT_FLAGS, IFACE_("Shape"), ICON_NONE);
    }
    else if (node_tree->type == NTREE_COMPOSIT) {
      col->prop(&ptr, "hide_in_modifier", DEFAULT_FLAGS, std::nullopt, ICON_NONE);
    }
  }
}

static void node_socket_virtual_draw_color(bContext * /*C*/,
                                           PointerRNA * /*ptr*/,
                                           PointerRNA * /*node_ptr*/,
                                           float *r_color)
{
  copy_v4_v4(r_color, virtual_node_socket_color);
}

static void node_socket_virtual_draw_color_simple(const bke::bNodeSocketType * /*type*/,
                                                  float *r_color)
{
  copy_v4_v4(r_color, virtual_node_socket_color);
}

/** \} */

}  // namespace ed::space_node

/* -------------------------------------------------------------------- */
/** \name Socket Type Init
 * \{ */

void ED_init_standard_node_socket_type(bke::bNodeSocketType *stype)
{
  using namespace blender::ed::space_node;
  stype->draw = std_node_socket_draw;
  stype->draw_color = std_node_socket_color_funcs[stype->type];
  stype->draw_color_simple = std_node_socket_color_simple_fn;
  stype->interface_draw = std_node_socket_interface_draw;
}

void ED_init_node_socket_type_virtual(bke::bNodeSocketType *stype)
{
  using namespace blender::ed::space_node;
  stype->draw = std_node_socket_draw;
  stype->draw_color = node_socket_virtual_draw_color;
  stype->draw_color_simple = node_socket_virtual_draw_color_simple;
}

void ED_node_type_draw_color(const char *idname, float *r_color)
{
  using namespace blender::ed::space_node;

  const bke::bNodeSocketType *typeinfo = bke::node_socket_type_find(idname);
  if (!typeinfo || typeinfo->type == SOCK_CUSTOM) {
    r_color[0] = 0.0f;
    r_color[1] = 0.0f;
    r_color[2] = 0.0f;
    r_color[3] = 0.0f;
    return;
  }

  BLI_assert(typeinfo->type < ARRAY_SIZE(std_node_socket_colors));
  copy_v4_v4(r_color, std_node_socket_colors[typeinfo->type]);
}

/** \} */

namespace ed::space_node {

/* -------------------------------------------------------------------- */
/** \name Generic Drawing
 * \{ */

static rctf backdrop_image_rect(const ARegion &region, const SpaceNode &snode, const ImBuf &buffer)
{
  const float2 offset = flag_is_set(buffer.flags, ImBufFlags::HasDisplayWindow) ?
                            float2(buffer.display_offset) :
                            float2(0.0f);
  const float width = snode.zoom * buffer.x;
  const float height = snode.zoom * buffer.y;
  const float x = (region.winx - width) * 0.5f + snode.xof + offset.x * snode.zoom;
  const float y = (region.winy - height) * 0.5f + snode.yof + offset.y * snode.zoom;
  return {x, x + width, y, y + height};
}

void draw_image_preview_outline(const ImBuf &buffer, const rctf &rect)
{
  const Span<float> coordinates = nodes::image_preview_outline(buffer);
  if (coordinates.size() < 6) {
    return;
  }

  float viewport[4];
  GPU_viewport_size_get_f(viewport);
  const uint pos = GPU_vertformat_attr_add(
      immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32);
  const GPUBlend previous_blend = GPU_blend_get();
  GPU_blend(GPU_BLEND_ALPHA);
  immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
  immUniform2fv("viewportSize", &viewport[2]);

  const auto draw_contour = [&](const float width, const float shade, const float alpha) {
    immUniform1f("lineWidth", width);
    immUniformColor4f(shade, shade, shade, alpha);
    const int vertices = int(coordinates.size() / 2);
    immBegin(GPU_PRIM_LINE_STRIP, vertices + 1);
    for (const int index : IndexRange(vertices + 1)) {
      const int offset = (index % vertices) * 2;
      immVertex2f(pos,
                  rect.xmin + BLI_rctf_size_x(&rect) * coordinates[offset],
                  rect.ymin + BLI_rctf_size_y(&rect) * coordinates[offset + 1]);
    }
    immEnd();
  };
  draw_contour(3.0f, 0.08f, 0.8f);
  draw_contour(1.0f, 0.82f, 0.95f);
  immUnbindProgram();
  GPU_blend(previous_blend);
}

static void draw_gte_backdrop_canvas(const ARegion &region,
                                     const SpaceNode &snode,
                                     const ImBuf &buffer)
{
  const rctf rect = backdrop_image_rect(region, snode, buffer);
  const GPUBlend previous_blend = GPU_blend_get();
  GPU_blend(GPU_BLEND_NONE);
  GPU_depth_test(GPU_DEPTH_NONE);
  wmOrtho2_region_pixelspace(&region);
  GPU_matrix_identity_set();

  GPUVertFormat *format = immVertexFormat();
  const uint position = GPU_vertformat_attr_add(format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  immBindBuiltinProgram(GPU_SHADER_2D_CHECKER);
  immUniform4f("color1", 0.20f, 0.20f, 0.20f, 1.0f);
  immUniform4f("color2", 0.25f, 0.25f, 0.25f, 1.0f);
  immUniform1i("size", 10);
  immRectf(position, rect.xmin, rect.ymin, rect.xmax, rect.ymax);
  immUnbindProgram();
  GPU_blend(previous_blend);
}

void draw_nodespace_back_pix(const bContext &C,
                             ARegion &region,
                             SpaceNode &snode,
                             bNodeInstanceKey parent_key)
{
  Scene *scene = CTX_data_scene(&C);
  bNodeInstanceKey active_viewer_key = (snode.nodetree ? snode.nodetree->active_viewer_key :
                                                         bke::NODE_INSTANCE_KEY_NONE);
  if (ED_node_is_image(&snode) && active_viewer_key.value == bke::NODE_INSTANCE_KEY_NONE.value) {
    active_viewer_key = bke::NODE_INSTANCE_KEY_BASE;
  }

  /* Only the backdrop is color managed, which the draw manager enables when drawing it. */
  if (GPUViewport *viewport = WM_draw_region_get_bound_viewport(&region)) {
    GPU_viewport_colorspace_clear(viewport);
  }

  GPU_matrix_push_projection();
  GPU_matrix_push();
  wmOrtho2_region_pixelspace(&region);
  GPU_matrix_identity_set();
  ED_region_draw_cb_draw(&C, &region, REGION_DRAW_BACKDROP);
  GPU_matrix_pop_projection();
  GPU_matrix_pop();

  /* Compositor scene backdrop and Image node editor Viewer backdrop. */
  if (!ED_node_uses_viewer_backdrop(&snode)) {
    return;
  }

  if (parent_key.value != active_viewer_key.value) {
    return;
  }

  GPU_matrix_push_projection();
  GPU_matrix_push();

  Image *ima = BKE_image_scene_viewer_get(scene);
  if (ED_node_is_image(&snode) && (snode.flag & SNODE_USE_ALPHA)) {
    /* Draw behind the Viewer in the node overlay buffer. The draw manager masks this
     * buffer with the Viewer alpha, leaving the checker only where the canvas is transparent. */
    void *lock = nullptr;
    BLI_thread_lock(LOCK_DRAW_IMAGE);
    ImBuf *ibuf = BKE_image_acquire_ibuf_gpu(ima, nullptr, &lock);
    if (ibuf && ibuf->x > 0 && ibuf->y > 0) {
      draw_gte_backdrop_canvas(region, snode, *ibuf);
    }
    BKE_image_release_ibuf(ima, ibuf, lock);
    BLI_thread_unlock(LOCK_DRAW_IMAGE);
  }

  /* The draw manager is used to draw the backdrop image. */
  gpu::FrameBuffer *old_fb = GPU_framebuffer_active_get();
  GPU_framebuffer_restore();
  BLI_thread_lock(LOCK_DRAW_IMAGE);
  DRW_draw_view(&C);
  BLI_thread_unlock(LOCK_DRAW_IMAGE);
  GPU_framebuffer_bind_no_srgb(old_fb);
  /* Draw manager changes the depth state. Set it back to NONE. Without this the
   * node preview images aren't drawn correctly. */
  GPU_depth_test(GPU_DEPTH_NONE);

  void *lock;
  ImBuf *ibuf = BKE_image_acquire_ibuf_gpu(ima, nullptr, &lock);
  if (ibuf) {
    wmOrtho2_region_pixelspace(&region);
    const rctf rect = backdrop_image_rect(region, snode, *ibuf);
    if (ED_node_is_image(&snode)) {
      GPU_matrix_identity_set();
      draw_image_preview_outline(*ibuf, rect);
    }

    /** \note draw selected info on backdrop
     */
    if (snode.edittree) {
      bNode *node = snode.edittree->nodes.first();
      while (node) {
        if (node->is_selected()) {
          if (node->typeinfo->draw_backdrop) {
            node->typeinfo->draw_backdrop(&snode, ibuf, node, rect.xmin, rect.ymin);
          }
        }
        node = node->next;
      }
    }
  }

  BKE_image_release_ibuf(ima, ibuf, lock);
  GPU_matrix_pop_projection();
  GPU_matrix_pop();
}

float2 socket_link_connection_location(const bNode &node,
                                       const bNodeSocket &socket,
                                       const bNodeLink &link)
{
  const float2 socket_location = socket.runtime->location;
  if (socket.is_multi_input() && socket.is_input() && !(node.flag & NODE_COLLAPSED)) {
    /* For internal link case, handle number of links as at least 1. */
    const int clamped_total_inputs = math::max<int>(1, socket.runtime->total_inputs);
    return node_link_calculate_multi_input_position(
        socket_location, link.multi_input_sort_id, clamped_total_inputs);
  }
  return socket_location;
}

static bool node_link_use_angled(const SpaceNode &snode)
{
  return snode.overlay.link_style == SN_OVERLAY_LINK_ANGLED;
}

static void calculate_inner_link_bezier_points(std::array<float2, 4> &points)
{
  const int curving = U.noodle_curving;
  if (curving == 0) {
    /* Straight line: align all points. */
    points[1] = math::interpolate(points[0], points[3], 1.0f / 3.0f);
    points[2] = math::interpolate(points[0], points[3], 2.0f / 3.0f);
  }
  else {
    const float dist_x = math::distance(points[0].x, points[3].x);
    const float dist_y = math::distance(points[0].y, points[3].y);

    /* Reduce the handle offset when the link endpoints are close to horizontal. */
    const float slope = math::safe_divide(dist_y, dist_x);
    const float clamp_factor = math::min(1.0f, slope * (4.5f - 0.25f * float(curving)));

    const float handle_offset = curving * 0.1f * dist_x * clamp_factor;

    points[1].x = points[0].x + handle_offset;
    points[1].y = points[0].y;

    points[2].x = points[3].x - handle_offset;
    points[2].y = points[3].y;
  }
}

static std::array<float2, 4> node_link_bezier_points(const bNodeLink &link)
{
  std::array<float2, 4> points;
  points[0] = socket_link_connection_location(*link.fromnode, *link.fromsock, link);
  points[3] = socket_link_connection_location(*link.tonode, *link.tosock, link);
  calculate_inner_link_bezier_points(points);
  return points;
}

static float angled_corner_radius()
{
  const int curving = U.noodle_curving;
  if (curving <= 0) {
    return 0.0f;
  }
  /* Default theme curving is 4 → ~32px circular fillets, close to Houdini. */
  return float(curving) * 8.0f * UI_SCALE_FAC;
}

static float angled_keep_straight()
{
  /* Terminal straight "padding" before any fillet starts. */
  return 8.0f * UI_SCALE_FAC;
}

static float angled_end_lead(const float radius)
{
  /* Short stub: keep-straight + one 90° fillet. Never a fraction of the span. */
  return angled_keep_straight() + math::max(radius, 16.0f * UI_SCALE_FAC);
}

static void append_straight_bezier_segment(Vector<std::array<float2, 4>> &segments,
                                           const float2 a,
                                           const float2 b)
{
  if (math::distance_squared(a, b) < 0.01f) {
    return;
  }
  std::array<float2, 4> points;
  points[0] = a;
  points[3] = b;
  points[1] = math::interpolate(a, b, 1.0f / 3.0f);
  points[2] = math::interpolate(a, b, 2.0f / 3.0f);
  segments.append(points);
}

static void angled_path_straight(Vector<float2> &pts, const float2 p0, const float2 p3)
{
  pts.append(p0);
  pts.append(p3);
}

static void angled_path_single_corner_start(Vector<float2> &pts,
                                            const float2 p0,
                                            const float2 p3,
                                            const float lead)
{
  /* J at the output, then a horizontal into the input. */
  const float out_x = p0.x + lead;
  pts.append(p0);
  pts.append(float2(out_x, p0.y));
  pts.append(float2(out_x, p3.y));
  pts.append(p3);
}

static void angled_path_single_corner_end(Vector<float2> &pts,
                                          const float2 p0,
                                          const float2 p3,
                                          const float lead)
{
  /* Horizontal out of the output, J at the input. */
  const float in_x = p3.x - lead;
  pts.append(p0);
  pts.append(float2(in_x, p0.y));
  pts.append(float2(in_x, p3.y));
  pts.append(p3);
}

static void angled_path_double_corner(Vector<float2> &pts,
                                      const float2 p0,
                                      const float2 p3,
                                      const float lead,
                                      const float radius)
{
  /* 凸: left goes up, right goes down. */
  const float bump = math::max(radius, 0.8f * U.widget_unit);
  const float rail_y = math::max(p0.y, p3.y) + bump;
  const float out_x = p0.x + lead;
  const float in_x = p3.x - lead;
  pts.append(p0);
  pts.append(float2(out_x, p0.y));
  pts.append(float2(out_x, rail_y));
  pts.append(float2(in_x, rail_y));
  pts.append(float2(in_x, p3.y));
  pts.append(p3);
}

static bool angled_nodes_same_column(const bNodeLink &link, const float align)
{
  const bNode *from = link.fromnode;
  const bNode *to = link.tonode;
  if (from == nullptr || to == nullptr || from->is_reroute() || to->is_reroute()) {
    return false;
  }
  if (from->runtime == nullptr || to->runtime == nullptr) {
    return math::abs(from->location[0] - to->location[0]) * UI_SCALE_FAC <= align;
  }
  return math::abs(from->runtime->draw_bounds.xmin - to->runtime->draw_bounds.xmin) <= align;
}

static Vector<float2> calculate_angled_link_waypoints(const float2 p0,
                                                      const float2 p3,
                                                      const bNodeLink &link,
                                                      const float radius)
{
  Vector<float2> pts;
  const float dx = p3.x - p0.x;
  const float dy = p3.y - p0.y;
  const float lead = angled_end_lead(radius);
  const float unit = U.widget_unit;
  const float grid = NODE_GRID_STEP_SIZE;
  /* At least one snap cell so unsnapped nodes on the same row stay straight. */
  const float align = math::max(grid, 0.75f * unit);
  const float min_rail = math::max(2.0f * math::max(radius, 1.0f), unit);
  const float dual_need_x = 2.0f * lead + min_rail;
  const bool from_reroute = link.fromnode && link.fromnode->is_reroute();
  const bool to_reroute = link.tonode && link.tonode->is_reroute();

  /* 1) Straight. */
  if (math::abs(dy) <= align) {
    angled_path_straight(pts, p0, p3);
    return pts;
  }
  if (from_reroute && to_reroute && math::abs(dx) <= align) {
    angled_path_straight(pts, p0, p3);
    return pts;
  }
  if (dx >= 0.0f && dx < lead) {
    angled_path_straight(pts, p0, p3);
    return pts;
  }
  if (dx < 0.0f && math::abs(dx) < lead && math::abs(dy) < 3.0f * unit) {
    angled_path_straight(pts, p0, p3);
    return pts;
  }
  /* Same origin X (Group Input stacked above Mix, etc.): do not 凸-loop the column. */
  if (angled_nodes_same_column(link, align)) {
    angled_path_straight(pts, p0, p3);
    return pts;
  }

  /* First/last reroute: enter/leave on a horizontal. Never 凹凸. */
  if (from_reroute != to_reroute) {
    if (to_reroute) {
      angled_path_single_corner_start(pts, p0, p3, lead);
    }
    else {
      angled_path_single_corner_end(pts, p0, p3, lead);
    }
    return pts;
  }

  /* Dual 凹凸 is a detour (rail above both sockets). Only worth it when the
   * target is behind the source so the wire must loop. Ordinary left-to-right
   * offsets look cleaner as a single L. */
  const bool target_behind = dx < -lead;
  const bool room_for_dual = (math::abs(dx) >= dual_need_x) && (math::abs(dy) > 2.0f * grid);
  if (target_behind && room_for_dual) {
    angled_path_double_corner(pts, p0, p3, lead, radius);
    return pts;
  }

  /* 2) Single L for all forward links (and reverse that cannot loop cleanly). */
  if (dx >= 0.0f) {
    angled_path_single_corner_start(pts, p0, p3, lead);
  }
  else {
    angled_path_straight(pts, p0, p3);
  }
  return pts;
}

static Vector<std::array<float2, 4>> angled_waypoints_to_bezier_segments(const Span<float2> wps,
                                                                         const float radius)
{
  Vector<std::array<float2, 4>> segments;
  if (wps.size() < 2) {
    return segments;
  }
  if (wps.size() == 2) {
    append_straight_bezier_segment(segments, wps[0], wps[1]);
    return segments;
  }

  const int n = int(wps.size());
  const float keep = angled_keep_straight();
  const float min_round = 3.0f * UI_SCALE_FAC;
  constexpr float circle_k = 0.5522847498f;

  Vector<float> corner_r(n);
  for (int i = 1; i < n - 1; i++) {
    const float lin = math::distance(wps[i - 1], wps[i]);
    const float lout = math::distance(wps[i], wps[i + 1]);
    const bool share_in = (i - 1) >= 1;
    const bool share_out = (i + 1) <= (n - 2);
    const float keep_in = (i == 1) ? keep : 0.0f;
    const float keep_out = (i == n - 2) ? keep : 0.0f;
    const float max_in = (share_in ? 0.5f * lin : lin) - keep_in;
    const float max_out = (share_out ? 0.5f * lout : lout) - keep_out;
    const float r = math::min(radius, math::min(max_in, max_out));
    corner_r[i] = (r >= min_round) ? r : 0.0f;
  }

  float2 cursor = wps[0];
  for (int i = 1; i < n - 1; i++) {
    const float2 prev = wps[i - 1];
    const float2 cur = wps[i];
    const float2 next = wps[i + 1];
    const float2 vin = cur - prev;
    const float2 vout = next - cur;
    const float lin = math::length(vin);
    const float lout = math::length(vout);
    if (lin < 1.0e-4f || lout < 1.0e-4f) {
      continue;
    }
    const float2 tin = vin / lin;
    const float2 tout = vout / lout;
    const float r = corner_r[i];
    if (r < min_round) {
      append_straight_bezier_segment(segments, cursor, cur);
      cursor = cur;
      continue;
    }
    const float2 fillet_start = cur - tin * r;
    const float2 fillet_end = cur + tout * r;
    append_straight_bezier_segment(segments, cursor, fillet_start);

    const float k = r * circle_k;
    std::array<float2, 4> corner;
    corner[0] = fillet_start;
    corner[1] = fillet_start + tin * k;
    corner[2] = fillet_end - tout * k;
    corner[3] = fillet_end;
    segments.append(corner);
    cursor = fillet_end;
  }
  append_straight_bezier_segment(segments, cursor, wps.last());
  return segments;
}

static Vector<std::array<float2, 4>> node_link_angled_segments(const float2 p0,
                                                               const float2 p3,
                                                               const bNodeLink &link)
{
  const float radius = angled_corner_radius();
  const Vector<float2> waypoints = calculate_angled_link_waypoints(p0, p3, link, radius);
  return angled_waypoints_to_bezier_segments(waypoints, radius);
}

static void evaluate_bezier_segment(const std::array<float2, 4> &points,
                                    const int resol,
                                    float2 *r_coords)
{
  BKE_curve_forward_diff_bezier(points[0].x,
                                points[1].x,
                                points[2].x,
                                points[3].x,
                                &r_coords[0].x,
                                resol,
                                sizeof(float2));
  BKE_curve_forward_diff_bezier(points[0].y,
                                points[1].y,
                                points[2].y,
                                points[3].y,
                                &r_coords[0].y,
                                resol,
                                sizeof(float2));
}

static void sample_polyline_arc_length(const Span<float2> src,
                                       std::array<float2, NODE_LINK_RESOL + 1> &dst)
{
  if (src.is_empty()) {
    dst.fill(float2(0.0f));
    return;
  }
  if (src.size() == 1) {
    dst.fill(src[0]);
    return;
  }

  Vector<float> accum;
  accum.reserve(src.size());
  accum.append(0.0f);
  for (const int i : IndexRange(src.size() - 1)) {
    accum.append(accum.last() + math::distance(src[i], src[i + 1]));
  }
  const float total = accum.last();
  if (total < 1.0e-5f) {
    dst.fill(src[0]);
    return;
  }

  int seg = 0;
  for (const int i : IndexRange(dst.size())) {
    const float t = total * float(i) / float(dst.size() - 1);
    while (seg < accum.size() - 2 && accum[seg + 1] < t) {
      seg++;
    }
    const float seg_len = accum[seg + 1] - accum[seg];
    const float fac = (seg_len > 1.0e-8f) ? (t - accum[seg]) / seg_len : 0.0f;
    dst[i] = math::interpolate(src[seg], src[seg + 1], fac);
  }
}

static void node_link_points_evaluated_angled(const std::array<float2, 4> &endpoints,
                                              const bNodeLink &link,
                                              std::array<float2, NODE_LINK_RESOL + 1> &coords)
{
  const Vector<std::array<float2, 4>> segments = node_link_angled_segments(
      endpoints[0], endpoints[3], link);
  if (segments.is_empty()) {
    coords.fill(endpoints[0]);
    return;
  }

  Vector<float2> dense;
  dense.reserve(segments.size() * 5);
  for (const int i : segments.index_range()) {
    std::array<float2, 5> tmp;
    evaluate_bezier_segment(segments[i], 4, tmp.data());
    const int start = (i == 0) ? 0 : 1;
    for (int j = start; j < tmp.size(); j++) {
      dense.append(tmp[j]);
    }
  }
  sample_polyline_arc_length(dense, coords);
}

static bool node_link_draw_is_visible(const View2D &v2d, const std::array<float2, 4> &points)
{
  if (std::min({points[0].x, points[1].x, points[2].x, points[3].x}) > v2d.cur.xmax) {
    return false;
  }
  if (std::max({points[0].x, points[1].x, points[2].x, points[3].x}) < v2d.cur.xmin) {
    return false;
  }
  return true;
}

static bool node_link_draw_is_visible(const View2D &v2d, const Span<std::array<float2, 4>> segments)
{
  for (const std::array<float2, 4> &points : segments) {
    if (node_link_draw_is_visible(v2d, points)) {
      return true;
    }
  }
  return false;
}

void node_link_bezier_points_evaluated(const SpaceNode &snode,
                                       const bNodeLink &link,
                                       std::array<float2, NODE_LINK_RESOL + 1> &coords)
{
  if (link.fromsock == nullptr || link.tosock == nullptr || link.fromnode == nullptr ||
      link.tonode == nullptr)
  {
    coords.fill(float2(0.0f));
    return;
  }

  std::array<float2, 4> points;
  points[0] = socket_link_connection_location(*link.fromnode, *link.fromsock, link);
  points[3] = socket_link_connection_location(*link.tonode, *link.tosock, link);

  if (node_link_use_angled(snode)) {
    node_link_points_evaluated_angled(points, link, coords);
    return;
  }

  calculate_inner_link_bezier_points(points);
  evaluate_bezier_segment(points, NODE_LINK_RESOL, coords.data());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node Socket Drawing
 * \{ */

/* Keep in sync with node socket shader. */
#define MAX_SOCKET_PARAMETERS 4
#define MAX_SOCKET_INSTANCE 32

struct GBatchNodesocket {
  gpu::Batch *batch;
  Vector<NodeSocketShaderParameters, MAX_SOCKET_INSTANCE> params;
  bool enabled;
};

static GBatchNodesocket &g_batch_nodesocket()
{
  static GBatchNodesocket nodesocket_batch;
  return nodesocket_batch;
}

static gpu::Batch *nodesocket_batch_init()
{
  if (g_batch_nodesocket().batch == nullptr) {
    GPUIndexBufBuilder ibuf;
    GPU_indexbuf_init(&ibuf, GPU_PRIM_TRIS, 2, 4);
    /* Quad to draw the node socket in. */
    GPU_indexbuf_add_tri_verts(&ibuf, 0, 1, 2);
    GPU_indexbuf_add_tri_verts(&ibuf, 2, 1, 3);

    g_batch_nodesocket().batch = GPU_batch_create_ex(
        GPU_PRIM_TRIS, nullptr, GPU_indexbuf_build(&ibuf), GPU_BATCH_OWNS_INDEX);
    gpu_batch_presets_register(g_batch_nodesocket().batch);
  }
  return g_batch_nodesocket().batch;
}

static void nodesocket_cache_flush()
{
  if (g_batch_nodesocket().params.is_empty()) {
    return;
  }

  gpu::Batch *batch = nodesocket_batch_init();
  if (g_batch_nodesocket().params.size() == 1) {
    /* draw single */
    GPU_batch_program_set_builtin(batch, GPU_SHADER_2D_NODE_SOCKET);
    GPU_batch_uniform_4fv_array(
        batch,
        "parameters",
        4,
        reinterpret_cast<const float (*)[4]>(g_batch_nodesocket().params.data()));
    GPU_batch_draw(batch);
  }
  else {
    GPU_batch_program_set_builtin(batch, GPU_SHADER_2D_NODE_SOCKET_INST);
    GPU_batch_uniform_4fv_array(
        batch,
        "parameters",
        MAX_SOCKET_PARAMETERS * MAX_SOCKET_INSTANCE,
        reinterpret_cast<const float (*)[4]>(g_batch_nodesocket().params.data()));
    GPU_batch_draw_instance_range(batch, 0, g_batch_nodesocket().params.size());
  }
  g_batch_nodesocket().params.clear();
}

void nodesocket_batch_start()
{
  BLI_assert(g_batch_nodesocket().enabled == false);
  g_batch_nodesocket().enabled = true;
}

void nodesocket_batch_end()
{
  BLI_assert(g_batch_nodesocket().enabled == true);
  g_batch_nodesocket().enabled = false;

  GPU_blend(GPU_BLEND_ALPHA);
  nodesocket_cache_flush();
  GPU_blend(GPU_BLEND_NONE);
}

static void draw_node_socket_batch(const NodeSocketShaderParameters &socket_params)
{
  if (g_batch_nodesocket().enabled) {
    g_batch_nodesocket().params.append(socket_params);

    if (g_batch_nodesocket().params.size() >= MAX_SOCKET_INSTANCE) {
      nodesocket_cache_flush();
    }
  }
  else {
    /* Draw single instead of batch. */
    gpu::Batch *batch = nodesocket_batch_init();
    GPU_batch_program_set_builtin(batch, GPU_SHADER_2D_NODE_SOCKET);
    GPU_batch_uniform_4fv_array(
        batch, "parameters", MAX_SOCKET_PARAMETERS, (const float (*)[4])(&socket_params));
    GPU_batch_draw(batch);
  }
}

void node_draw_nodesocket(const rctf *rect,
                          const float color_inner[4],
                          const float color_outline[4],
                          const float outline_thickness,
                          const int shape,
                          const float aspect)
{
  /* WATCH: This is assuming the ModelViewProjectionMatrix is area pixel space.
   * If it has been scaled, then it's no longer valid. */
  BLI_assert((color_inner != nullptr) && (color_outline != nullptr));

  NodeSocketShaderParameters socket_params = {};
  socket_params.rect[0] = rect->xmin;
  socket_params.rect[1] = rect->xmax;
  socket_params.rect[2] = rect->ymin;
  socket_params.rect[3] = rect->ymax;
  socket_params.color_inner[0] = color_inner[0];
  socket_params.color_inner[1] = color_inner[1];
  socket_params.color_inner[2] = color_inner[2];
  socket_params.color_inner[3] = color_inner[3];
  socket_params.color_outline[0] = color_outline[0];
  socket_params.color_outline[1] = color_outline[1];
  socket_params.color_outline[2] = color_outline[2];
  socket_params.color_outline[3] = color_outline[3];
  socket_params.outline_thickness = outline_thickness;
  socket_params.outline_offset = 0.0;
  socket_params.shape = float(shape) + 0.1f;
  socket_params.aspect = aspect;

  GPU_blend(GPU_BLEND_ALPHA);
  draw_node_socket_batch(socket_params);
  GPU_blend(GPU_BLEND_NONE);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node Link Drawing
 * \{ */

#define NODELINK_GROUP_SIZE 256
#define LINK_RESOL 24
#define LINK_WIDTH 2.5f
#define ARROW_SIZE (7 * UI_SCALE_FAC)

/* Reroute arrow shape and mute bar. These are expanded here and shrunk in the GLSL code.
 * See: `gpu_shader_nodelink.bsl.hh`. */
static float arrow_verts[3][2] = {{-1.0f, 1.0f}, {0.0f, 0.0f}, {-1.0f, -1.0f}};
static float arrow_expand_axis[3][2] = {{0.7071f, 0.7071f}, {M_SQRT2, 0.0f}, {0.7071f, -0.7071f}};
static float mute_verts[3][2] = {{0.7071f, 1.0f}, {0.7071f, 0.0f}, {0.7071f, -1.0f}};
static float mute_expand_axis[3][2] = {{1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, -0.0f}};

/* Is zero initialized because it is static data. */
static struct {
  gpu::Batch *batch;
  gpu::StorageBuf *link_buf;
  uint count;
  bool enabled;
  NodeLinkData data[NODELINK_GROUP_SIZE];
} g_batch_link;

static void nodelink_batch_reset()
{
  g_batch_link.count = 0;
}

static void set_nodelink_vertex(gpu::VertBuf *vbo,
                                uint uv_id,
                                uint pos_id,
                                uint exp_id,
                                uint v,
                                const float uv[2],
                                const float pos[2],
                                const float exp[2])
{
  GPU_vertbuf_attr_set(vbo, uv_id, v, uv);
  GPU_vertbuf_attr_set(vbo, pos_id, v, pos);
  GPU_vertbuf_attr_set(vbo, exp_id, v, exp);
}

static void nodelink_batch_init()
{
  GPUVertFormat format = {0};
  uint uv_id = GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32);
  uint pos_id = GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32);
  uint expand_id = GPU_vertformat_attr_add(&format, "expand", gpu::VertAttrType::SFLOAT_32_32);
  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format_ex(format, GPU_USAGE_STATIC);
  int vcount = LINK_RESOL * 2; /* curve */
  vcount += 2;                 /* restart strip */
  vcount += 3 * 2;             /* arrow */
  vcount += 2;                 /* restart strip */
  vcount += 3 * 2;             /* mute */
  vcount *= 2;                 /* shadow */
  vcount += 2;                 /* restart strip */
  GPU_vertbuf_data_alloc(*vbo, vcount);
  int v = 0;

  for (int k = 0; k < 2; k++) {
    float uv[2] = {0.0f, 0.0f};
    float pos[2] = {0.0f, 0.0f};
    float exp[2] = {0.0f, 1.0f};

    /* restart */
    if (k == 1) {
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    }

    /* curve strip */
    for (int i = 0; i < LINK_RESOL; i++) {
      uv[0] = (i / float(LINK_RESOL - 1));
      uv[1] = 0.0f;
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
      uv[1] = 1.0f;
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    }
    /* restart */
    set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);

    uv[0] = 0.5f;
    uv[1] = 0.0f;
    copy_v2_v2(pos, arrow_verts[0]);
    copy_v2_v2(exp, arrow_expand_axis[0]);
    set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    /* arrow */
    for (int i = 0; i < 3; i++) {
      uv[1] = 0.0f;
      copy_v2_v2(pos, arrow_verts[i]);
      copy_v2_v2(exp, arrow_expand_axis[i]);
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);

      uv[1] = 1.0f;
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    }

    /* restart */
    set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);

    uv[0] = 0.5f;
    uv[1] = 0.0f;
    copy_v2_v2(pos, mute_verts[0]);
    copy_v2_v2(exp, mute_expand_axis[0]);
    set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    /* bar */
    for (int i = 0; i < 3; ++i) {
      uv[1] = 0.0f;
      copy_v2_v2(pos, mute_verts[i]);
      copy_v2_v2(exp, mute_expand_axis[i]);
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);

      uv[1] = 1.0f;
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    }

    /* restart */
    if (k == 0) {
      set_nodelink_vertex(vbo, uv_id, pos_id, expand_id, v++, uv, pos, exp);
    }
  }

  g_batch_link.batch = GPU_batch_create_ex(GPU_PRIM_TRI_STRIP, vbo, nullptr, GPU_BATCH_OWNS_VBO);
  gpu_batch_presets_register(g_batch_link.batch);

  /* Instances data */
  g_batch_link.link_buf = GPU_storagebuf_create(sizeof(NodeLinkData) * NODELINK_GROUP_SIZE);
  gpu_batch_storage_buffer_register(g_batch_link.link_buf);

  nodelink_batch_reset();
}

static char nodelink_get_color_id(int th_col)
{
  switch (th_col) {
    case TH_WIRE:
      return 1;
    case TH_WIRE_INNER:
      return 2;
    case TH_ACTIVE:
      return 3;
    case TH_EDGE_SELECT:
      return 4;
    case TH_REDALERT:
      return 5;
  }
  return 0;
}

static void nodelink_batch_draw(const SpaceNode &snode)
{
  if (g_batch_link.count == 0) {
    return;
  }

  GPU_blend(GPU_BLEND_ALPHA);
  NodeLinkUniformData node_link_data;

  ui::theme::get_color_4fv(TH_WIRE_INNER,
                           node_link_data.colors[nodelink_get_color_id(TH_WIRE_INNER)]);
  ui::theme::get_color_4fv(TH_WIRE, node_link_data.colors[nodelink_get_color_id(TH_WIRE)]);
  ui::theme::get_color_4fv(TH_ACTIVE, node_link_data.colors[nodelink_get_color_id(TH_ACTIVE)]);
  ui::theme::get_color_4fv(TH_EDGE_SELECT,
                           node_link_data.colors[nodelink_get_color_id(TH_EDGE_SELECT)]);

  /* Ensure alert wires are visible regardless of alert's alpha. */
  float alert_color[4];
  ui::theme::get_color_4fv(TH_REDALERT, alert_color);
  alert_color[3] = std::min(alert_color[3] + 0.6f, 0.8f);
  ui::theme::get_color_blend_3f(TH_WIRE_INNER, TH_REDALERT, alert_color[3], alert_color);
  copy_v4_v4(node_link_data.colors[nodelink_get_color_id(TH_REDALERT)], alert_color);

  node_link_data.aspect = snode.runtime->aspect;
  node_link_data.arrow_size = ARROW_SIZE;

  gpu::UniformBuf *ubo = GPU_uniformbuf_create_ex(
      sizeof(node_link_data), &node_link_data, __func__);

  /* TODO(fclem): Update sub. */
  GPU_storagebuf_update(g_batch_link.link_buf, g_batch_link.data);

  GPU_batch_program_set_builtin(g_batch_link.batch, GPU_SHADER_2D_NODELINK);
  GPU_batch_uniformbuf_bind(g_batch_link.batch, "link_uniforms", ubo);
  GPU_storagebuf_bind(g_batch_link.link_buf, 0);
  GPU_batch_draw_instance_range(g_batch_link.batch, 0, g_batch_link.count);

  GPU_uniformbuf_unbind(ubo);
  GPU_uniformbuf_free(ubo);

  nodelink_batch_reset();

  GPU_blend(GPU_BLEND_NONE);
}

void nodelink_batch_start(const SpaceNode & /*snode*/)
{
  g_batch_link.enabled = true;
}

void nodelink_batch_end(const SpaceNode &snode)
{
  nodelink_batch_draw(snode);
  g_batch_link.enabled = false;
}

struct NodeLinkDrawConfig {
  int th_col1;
  int th_col2;
  int th_col3;

  ColorTheme4f start_color;
  ColorTheme4f end_color;
  ColorTheme4f outline_color;

  bool draw_arrow;
  bool draw_muted;
  bool highlighted;
  bool has_back_link;

  float dim_factor;
  float thickness;
  float dash_length;
  float dash_factor;
  float dash_alpha;
};

static void nodelink_batch_add_link(const SpaceNode &snode,
                                    const std::array<float2, 4> &points,
                                    const NodeLinkDrawConfig &draw_config)
{
  /* Only allow these colors. If more is needed, you need to modify the shader accordingly. */
  BLI_assert(
      ELEM(draw_config.th_col1, TH_WIRE_INNER, TH_WIRE, TH_ACTIVE, TH_EDGE_SELECT, TH_REDALERT));
  BLI_assert(
      ELEM(draw_config.th_col2, TH_WIRE_INNER, TH_WIRE, TH_ACTIVE, TH_EDGE_SELECT, TH_REDALERT));
  BLI_assert(ELEM(draw_config.th_col3, TH_WIRE, TH_REDALERT, -1));

  NodeLinkData &data = g_batch_link.data[g_batch_link.count++];
  data.bezier_P0 = points[0];
  data.bezier_P1 = points[1];
  data.bezier_P2 = points[2];
  data.bezier_P3 = points[3];

  char *colid = reinterpret_cast<char *>(&data.color_ids);
  colid[0] = nodelink_get_color_id(draw_config.th_col1);
  colid[1] = nodelink_get_color_id(draw_config.th_col2);
  colid[2] = nodelink_get_color_id(draw_config.th_col3);

  data.do_muted = draw_config.draw_muted;
  data.do_arrow = draw_config.draw_arrow;
  data.start_color = float4(draw_config.start_color);
  data.end_color = float4(draw_config.end_color);
  data.dim_factor = draw_config.dim_factor;
  data.thickness = draw_config.thickness;
  data.dash_length = draw_config.dash_length;
  data.dash_factor = draw_config.dash_factor;
  data.dash_alpha = draw_config.dash_alpha;
  data.has_back_link = draw_config.has_back_link;

  if (g_batch_link.count == NODELINK_GROUP_SIZE) {
    nodelink_batch_draw(snode);
  }
}

static void node_draw_link_end_marker(const float2 center,
                                      const float radius,
                                      const ColorTheme4f &color)
{
  rctf rect;
  BLI_rctf_init(&rect, center.x - radius, center.x + radius, center.y - radius, center.y + radius);

  ui::draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_roundbox_4fv(&rect, true, radius, color);
  /* Round-box disables alpha. Re-enable it for node links that are drawn after this one. */
  GPU_blend(GPU_BLEND_ALPHA);
}

static void node_draw_link_end_markers(const bNodeLink &link,
                                       const NodeLinkDrawConfig &draw_config,
                                       const std::array<float2, 4> &points,
                                       const bool outline)
{
  const float radius = (outline ? 0.65f : 0.45f) * NODE_SOCKSIZE;
  if (link.fromsock) {
    node_draw_link_end_marker(
        points[0], radius, outline ? draw_config.outline_color : draw_config.start_color);
  }
  if (link.tosock) {
    node_draw_link_end_marker(
        points[3], radius, outline ? draw_config.outline_color : draw_config.end_color);
  }
}

static bool node_link_is_field_link(const SpaceNode &snode, const bNodeLink &link)
{
  const bNodeTree &tree = *snode.edittree;
  if (tree.type != NTREE_GEOMETRY) {
    return false;
  }
  if (!link.fromsock) {
    return false;
  }
  if (!nodes::socket_type_supports_fields(link.fromsock->type) &&
      link.fromsock->type != SOCK_DYNAMIC)
  {
    /* Normally, StructureType::Dynamic would result in dashed links. We override that for socket
     * types we know currently can't be used as fields. */
    return false;
  }
  if (!link.fromsock->may_be_field()) {
    return false;
  }
  return true;
}

static bool node_link_is_gizmo_link(const SpaceNode &snode, const bNodeLink &link)
{
  if (snode.edittree->type != NTREE_GEOMETRY) {
    return false;
  }
  if (!link.fromsock || !link.tosock) {
    return false;
  }
  const bNodeTree &tree = *snode.edittree;
  return tree.runtime->sockets_on_active_gizmo_paths.contains(link.fromsock) &&
         tree.runtime->sockets_on_active_gizmo_paths.contains(link.tosock);
}

static NodeLinkDrawConfig nodelink_get_draw_config(const bContext &C,
                                                   const View2D &v2d,
                                                   const SpaceNode &snode,
                                                   const bNodeLink &link,
                                                   const int th_col1,
                                                   const int th_col2,
                                                   const int th_col3,
                                                   const bool selected)
{
  NodeLinkDrawConfig draw_config;

  draw_config.th_col1 = th_col1;
  draw_config.th_col2 = th_col2;
  draw_config.th_col3 = th_col3;

  draw_config.dim_factor = selected ? 1.0f : node_link_dim_factor(v2d, link);

  const bTheme *btheme = ui::theme::theme_get();
  draw_config.dash_alpha = btheme->space_node.dash_alpha;

  const bool field_link = node_link_is_field_link(snode, link);
  const bool gizmo_link = node_link_is_gizmo_link(snode, link);

  draw_config.dash_factor = field_link ? 0.75f : 1.0f;
  draw_config.dash_length = 10.0f * UI_SCALE_FAC;

  const float scale = ui::view2d_scale_get_x(&v2d);
  /* Clamp the thickness to make the links more readable when zooming out. */
  draw_config.thickness = LINK_WIDTH * max_ff(UI_SCALE_FAC * scale, 1.0f) *
                          (field_link ? 0.7f : 1.0f);
  draw_config.has_back_link = gizmo_link;
  draw_config.highlighted = link.flag & NODE_LINK_TEMP_HIGHLIGHT;
  draw_config.draw_arrow = ((link.tonode && link.tonode->is_reroute()) &&
                            (link.fromnode && link.fromnode->is_reroute()));
  draw_config.draw_muted = (link.flag & NODE_LINK_MUTED);

  ui::theme::get_color_4fv(th_col3, draw_config.outline_color);

  if (snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS &&
      snode.overlay.flag & SN_OVERLAY_SHOW_WIRE_COLORS)
  {
    const bNodeTree &node_tree = *snode.edittree;
    PointerRNA from_node_ptr = RNA_pointer_create_discrete(
        &const_cast<ID &>(node_tree.id), RNA_Node, link.fromnode);
    PointerRNA to_node_ptr = RNA_pointer_create_discrete(
        &const_cast<ID &>(node_tree.id), RNA_Node, link.tonode);

    if (link.fromsock) {
      node_socket_color_get(C, node_tree, from_node_ptr, *link.fromsock, draw_config.start_color);
    }
    else {
      node_socket_color_get(C, node_tree, to_node_ptr, *link.tosock, draw_config.start_color);
    }

    if (link.tosock) {
      node_socket_color_get(C, node_tree, to_node_ptr, *link.tosock, draw_config.end_color);
    }
    else {
      node_socket_color_get(C, node_tree, from_node_ptr, *link.fromsock, draw_config.end_color);
    }
  }
  else {
    ui::theme::get_color_4fv(th_col1, draw_config.start_color);
    ui::theme::get_color_4fv(th_col2, draw_config.end_color);
  }

  draw_config.outline_color.a = 1.0f;

  /* Highlight links connected to selected nodes. */
  if (selected) {
    ColorTheme4f color_selected;
    ui::theme::get_color_4fv(TH_EDGE_SELECT, color_selected);
    const float alpha = color_selected.a;

    /* Interpolate color if highlight color is not fully transparent. */
    if (alpha != 0.0) {
      if (link.fromsock) {
        interp_v3_v3v3(draw_config.start_color, draw_config.start_color, color_selected, alpha);
      }
      if (link.tosock) {
        interp_v3_v3v3(draw_config.end_color, draw_config.end_color, color_selected, alpha);
      }
    }
  }

  if (draw_config.highlighted) {
    ColorTheme4f link_preselection_highlight_color;
    ui::theme::get_color_4fv(TH_SELECT, link_preselection_highlight_color);
    /* Multi sockets can only be inputs. So we only have to highlight the end of the link. */
    copy_v4_v4(draw_config.end_color, link_preselection_highlight_color);
  }

  return draw_config;
}

static void node_draw_link_bezier_ex(const SpaceNode &snode,
                                     const NodeLinkDrawConfig &draw_config,
                                     const std::array<float2, 4> &points)
{
  if (g_batch_link.batch == nullptr) {
    nodelink_batch_init();
  }

  if (g_batch_link.enabled && !draw_config.highlighted) {
    /* Add link to batch. */
    nodelink_batch_add_link(snode, points, draw_config);
  }
  else {
    /* Slow path but should eventually not be the majority of them. */
    nodelink_batch_start(snode);
    nodelink_batch_add_link(snode, points, draw_config);
    nodelink_batch_end(snode);
  }
}

/**
 * Draw an angled polyline as several cubic instances of the existing nodelink shader.
 * Color is distributed by approximate segment length. Mute bars and reroute arrows are
 * only emitted on the middle piece so they appear once per visual link.
 */
static void node_draw_link_bezier_segments(const SpaceNode &snode,
                                           const NodeLinkDrawConfig &draw_config,
                                           const Span<std::array<float2, 4>> segments)
{
  if (segments.is_empty()) {
    return;
  }

  const int special_i = int(segments.size()) / 2;

  Vector<float> lengths;
  lengths.reserve(segments.size());
  float total = 0.0f;
  for (const std::array<float2, 4> &points : segments) {
    const float len = math::distance(points[0], points[3]);
    lengths.append(len);
    total += len;
  }

  const float4 col_start = float4(draw_config.start_color);
  const float4 col_end = float4(draw_config.end_color);

  float accum = 0.0f;
  for (const int i : segments.index_range()) {
    NodeLinkDrawConfig cfg = draw_config;
    if (total > 1.0e-6f) {
      const float t0 = accum / total;
      const float t1 = (accum + lengths[i]) / total;
      const float4 seg_start = math::interpolate(col_start, col_end, t0);
      const float4 seg_end = math::interpolate(col_start, col_end, t1);
      cfg.start_color = ColorTheme4f(seg_start.x, seg_start.y, seg_start.z, seg_start.w);
      cfg.end_color = ColorTheme4f(seg_end.x, seg_end.y, seg_end.z, seg_end.w);
    }
    cfg.draw_arrow = draw_config.draw_arrow && (i == special_i);
    cfg.draw_muted = draw_config.draw_muted && (i == special_i);
    node_draw_link_bezier_ex(snode, cfg, segments[i]);
    accum += lengths[i];
  }
}

void node_draw_link_bezier(const bContext &C,
                           const View2D &v2d,
                           const SpaceNode &snode,
                           const bNodeLink &link,
                           const int th_col1,
                           const int th_col2,
                           const int th_col3,
                           const bool selected)
{
  if (link.fromsock == nullptr || link.tosock == nullptr || link.fromnode == nullptr ||
      link.tonode == nullptr)
  {
    return;
  }

  const NodeLinkDrawConfig draw_config = nodelink_get_draw_config(
      C, v2d, snode, link, th_col1, th_col2, th_col3, selected);

  if (node_link_use_angled(snode)) {
    const float2 p0 = socket_link_connection_location(*link.fromnode, *link.fromsock, link);
    const float2 p3 = socket_link_connection_location(*link.tonode, *link.tosock, link);
    const Vector<std::array<float2, 4>> segments = node_link_angled_segments(p0, p3, link);
    if (!node_link_draw_is_visible(v2d, segments)) {
      return;
    }
    node_draw_link_bezier_segments(snode, draw_config, segments);
    return;
  }

  const std::array<float2, 4> points = node_link_bezier_points(link);
  if (!node_link_draw_is_visible(v2d, points)) {
    return;
  }
  node_draw_link_bezier_ex(snode, draw_config, points);
}

void node_draw_link(const bContext &C,
                    const View2D &v2d,
                    const SpaceNode &snode,
                    const bNodeLink &link,
                    const bool selected)
{
  int th_col1 = TH_WIRE_INNER, th_col2 = TH_WIRE_INNER, th_col3 = TH_WIRE;

  if (link.fromsock == nullptr && link.tosock == nullptr) {
    return;
  }

  /* going to give issues once... */
  if (link.tosock->flag & SOCK_UNAVAIL) {
    return;
  }
  if (link.fromsock->flag & SOCK_UNAVAIL) {
    return;
  }

  if (link.flag & NODE_LINK_VALID) {
    /* special indicated link, on drop-node */
    if (link.flag & NODE_LINK_INSERT_TARGET && !(link.flag & NODE_LINK_INSERT_TARGET_INVALID)) {
      th_col1 = th_col2 = TH_ACTIVE;
    }
    else if (link.flag & NODE_LINK_MUTED) {
      th_col1 = th_col2 = TH_REDALERT;
    }
  }
  else {
    /* Invalid link. */
    th_col1 = th_col2 = th_col3 = TH_REDALERT;
    // th_col3 = -1; /* no shadow */
  }

  node_draw_link_bezier(C, v2d, snode, link, th_col1, th_col2, th_col3, selected);
}

std::array<float2, 4> node_link_bezier_points_dragged(const SpaceNode &snode,
                                                      const bNodeLink &link)
{
  const float2 cursor = snode.runtime->cursor * UI_SCALE_FAC;
  std::array<float2, 4> points;
  points[0] = link.fromsock ?
                  socket_link_connection_location(*link.fromnode, *link.fromsock, link) :
                  cursor;
  points[3] = link.tosock ? socket_link_connection_location(*link.tonode, *link.tosock, link) :
                            cursor;
  if (node_link_use_angled(snode)) {
    points[1] = math::interpolate(points[0], points[3], 1.0f / 3.0f);
    points[2] = math::interpolate(points[0], points[3], 2.0f / 3.0f);
    return points;
  }
  calculate_inner_link_bezier_points(points);
  return points;
}

void node_draw_link_dragged(const bContext &C,
                            const View2D &v2d,
                            const SpaceNode &snode,
                            const bNodeLink &link)
{
  if (link.fromsock == nullptr && link.tosock == nullptr) {
    return;
  }

  const std::array<float2, 4> endpoints = node_link_bezier_points_dragged(snode, link);

  const NodeLinkDrawConfig draw_config = nodelink_get_draw_config(
      C, v2d, snode, link, TH_WIRE_INNER, TH_WIRE_INNER, TH_WIRE, true);
  /* End marker outline. */
  node_draw_link_end_markers(link, draw_config, endpoints, true);
  if (node_link_use_angled(snode)) {
    const Vector<std::array<float2, 4>> segments = node_link_angled_segments(
        endpoints[0], endpoints[3], link);
    node_draw_link_bezier_segments(snode, draw_config, segments);
  }
  else {
    node_draw_link_bezier_ex(snode, draw_config, endpoints);
  }
  /* End marker fill. */
  node_draw_link_end_markers(link, draw_config, endpoints, false);
}

/** \} */

}  // namespace ed::space_node

}  // namespace blender
