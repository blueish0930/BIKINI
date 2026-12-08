/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_define.hh"
#include "RNA_enum_types.hh"
#include "RNA_types.hh"

#include "rna_internal.hh"

#include "UI_interface_c.hh"

#include "WM_api.hh"

#include "CLG_log.h"
#include "MEM_guardedalloc.h"

namespace blender {

const EnumPropertyItem rna_enum_node_socket_type_items[] = {
    {SOCK_CUSTOM, "CUSTOM", 0, "Custom", ""},
    {SOCK_FLOAT, "VALUE", ICON_NODE_SOCKET_FLOAT, "Value", ""},
    {SOCK_INT, "INT", ICON_NODE_SOCKET_INT, "Integer", ""},
    {SOCK_BOOLEAN, "BOOLEAN", ICON_NODE_SOCKET_BOOLEAN, "Boolean", ""},
    {SOCK_VECTOR, "VECTOR", ICON_NODE_SOCKET_VECTOR, "Vector", ""},
    {SOCK_ROTATION, "ROTATION", ICON_NODE_SOCKET_ROTATION, "Rotation", ""},
    {SOCK_MATRIX, "MATRIX", ICON_NODE_SOCKET_MATRIX, "Matrix", ""},
    {SOCK_STRING, "STRING", ICON_NODE_SOCKET_STRING, "String", ""},
    {SOCK_RGBA, "RGBA", ICON_NODE_SOCKET_RGBA, "RGBA", ""},
    {SOCK_SHADER, "SHADER", ICON_NODE_SOCKET_SHADER, "Shader", ""},
    {SOCK_OBJECT, "OBJECT", ICON_NODE_SOCKET_OBJECT, "Object", ""},
    {SOCK_IMAGE, "IMAGE", ICON_NODE_SOCKET_IMAGE, "Image", ""},
    {SOCK_GEOMETRY, "GEOMETRY", ICON_NODE_SOCKET_GEOMETRY, "Geometry", ""},
    {SOCK_COLLECTION, "COLLECTION", ICON_NODE_SOCKET_COLLECTION, "Collection", ""},
    {SOCK_TEXTURE, "TEXTURE", ICON_NODE_SOCKET_TEXTURE, "Texture", ""},
    {SOCK_MATERIAL, "MATERIAL", ICON_NODE_SOCKET_MATERIAL, "Material", ""},
    {SOCK_MENU, "MENU", ICON_NODE_SOCKET_MENU, "Menu", ""},
    {SOCK_BUNDLE, "BUNDLE", ICON_NODE_SOCKET_BUNDLE, "Bundle", ""},
    {SOCK_CLOSURE, "CLOSURE", ICON_NODE_SOCKET_CLOSURE, "Closure", ""},
    {SOCK_FONT, "FONT", ICON_NODE_SOCKET_FONT, "Font", ""},
    {SOCK_SCENE, "SCENE", ICON_NODE_SOCKET_SCENE, "Scene", ""},
    {SOCK_TEXT_ID, "TEXT", ICON_NODE_SOCKET_TEXT, "Text", ""},
    {SOCK_MASK, "MASK", ICON_NODE_SOCKET_MASK, "Mask", ""},
    {SOCK_SOUND, "SOUND", ICON_NODE_SOCKET_SOUND, "Sound", ""},
    {SOCK_INT_VECTOR, "INT_VECTOR", ICON_NODE_SOCKET_INT_VECTOR, "Integer Vector", ""},
    {SOCK_COLOR_RAMP, "COLOR_RAMP", ICON_COLOR, "Color Ramp", ""},
    {SOCK_CURVE, "CURVE", ICON_LINCURVE, "Curve", ""},
    {SOCK_DYNAMIC, "DYNAMIC", ICON_NODE_SOCKET_DYNAMIC, "Dynamic", ""},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem rna_enum_node_socket_curve_subtype_items[] = {
    {NODE_SOCKET_CURVE_FLOAT,
     "FLOAT",
     ICON_NODE_SOCKET_FLOAT,
     "Float Curve",
     "A single curve for scalar values"},
    {NODE_SOCKET_CURVE_VECTOR,
     "VECTOR",
     ICON_NODE_SOCKET_VECTOR,
     "Vector Curve",
     "Three curves for vector components"},
    {NODE_SOCKET_CURVE_COLOR,
     "COLOR",
     ICON_COLOR,
     "Color Curve",
     "RGB curves plus a combined curve"},
    {0, nullptr, 0, nullptr, nullptr},
};

}

#ifdef RNA_RUNTIME

#  include <fmt/format.h>
#  include <map>
#  include <cctype>

#  include "DNA_collection_types.h"
#  include "DNA_material_types.h"
#  include "DNA_world_types.h"
#  include "DNA_action_types.h"
#  include "DNA_anim_types.h"
#  include "DNA_constraint_types.h"
#  include "DNA_key_types.h"
#  include "DNA_layer_types.h"
#  include "DNA_modifier_types.h"
#  include "DNA_object_types.h"
#  include "DNA_scene_types.h"

#  include "BLI_listbase.hh"
#  include "BLI_math_vector_c.hh"
#  include "BLI_set.hh"
#  include "BLI_string.hh"
#  include "BLI_string_ref.hh"

#  include "ANIM_action.hh"
#  include "BKE_action.hh"
#  include "BKE_anim_data.hh"
#  include "BKE_context.hh"
#  include "BKE_key.hh"
#  include "BKE_layer.hh"
#  include "BKE_lib_id.hh"
#  include "BKE_main.hh"
#  include "BKE_main_invariants.hh"
#  include "BKE_modifier.hh"
#  include "BKE_node.hh"
#  include "BKE_node_enum.hh"
#  include "BKE_node_runtime.hh"
#  include "BKE_node_tree_interface.hh"
#  include "BKE_node_tree_update.hh"

#  include "DEG_depsgraph_build.hh"

#  include "NOD_menu_value.hh"
#  include "NOD_socket_declarations.hh"

#  include "ED_node.hh"
#  include "IMB_colormanagement.hh"

namespace blender {

static CLG_LogRef LOG = {"rna.node"};

extern FunctionRNA *rna_NodeSocket_draw_func;
extern FunctionRNA *rna_NodeSocket_draw_color_func;
extern FunctionRNA *rna_NodeSocket_draw_color_simple_func;

/* ******** Node Socket ******** */

static void rna_NodeSocket_draw(
    bContext *C, ui::Layout *layout, PointerRNA *ptr, PointerRNA *node_ptr, const StringRef text)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  ParameterList list;
  FunctionRNA *func;

  func = rna_NodeSocket_draw_func; /* RNA_struct_find_function(&ptr, "draw"); */

  RNA_parameter_list_create(&list, ptr, func);
  RNA_parameter_set_lookup(&list, "context", &C);
  RNA_parameter_set_lookup(&list, "layout", &layout);
  RNA_parameter_set_lookup(&list, "node", node_ptr);
  const std::string text_str = text;
  const char *text_c_str = text_str.c_str();
  RNA_parameter_set_lookup(&list, "text", &text_c_str);
  sock->typeinfo->ext_socket.call(C, ptr, func, &list);

  RNA_parameter_list_free(&list);
}

static void rna_NodeSocket_draw_color(bContext *C,
                                      PointerRNA *ptr,
                                      PointerRNA *node_ptr,
                                      float *r_color)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  ParameterList list;
  FunctionRNA *func;
  void *ret;

  func = rna_NodeSocket_draw_color_func; /* RNA_struct_find_function(&ptr, "draw_color"); */

  RNA_parameter_list_create(&list, ptr, func);
  RNA_parameter_set_lookup(&list, "context", &C);
  RNA_parameter_set_lookup(&list, "node", node_ptr);
  sock->typeinfo->ext_socket.call(C, ptr, func, &list);

  RNA_parameter_get_lookup(&list, "color", &ret);
  copy_v4_v4(r_color, static_cast<float *>(ret));

  RNA_parameter_list_free(&list);
}

static void rna_NodeSocket_draw_color_simple(const bke::bNodeSocketType *socket_type,
                                             float *r_color)
{
  ParameterList list;
  FunctionRNA *func;
  void *ret;

  func = rna_NodeSocket_draw_color_simple_func; /* RNA_struct_find_function(&ptr,
                                                 * "draw_color_simple"); */

  PointerRNA ptr = RNA_pointer_create_discrete(nullptr, socket_type->ext_socket.srna, nullptr);
  RNA_parameter_list_create(&list, &ptr, func);
  RNA_parameter_set_lookup(&list, "type", socket_type);
  socket_type->ext_socket.call(nullptr, &ptr, func, &list);

  RNA_parameter_get_lookup(&list, "color", &ret);
  copy_v4_v4(r_color, static_cast<float *>(ret));

  RNA_parameter_list_free(&list);
}

static bool rna_NodeSocket_unregister(Main *bmain, StructRNA *type)
{
  bke::bNodeSocketType *st = static_cast<bke::bNodeSocketType *>(
      RNA_struct_blender_type_get(type));
  if (!st) {
    return false;
  }
  ui::refresh_for_srna_unregister(bmain, type);
  ui::refresh_for_srna_unregister(bmain, st->ext_interface.srna);
  ui::refresh_for_srna_unregister(bmain, st->ext_socket.srna);
  RNA_struct_free_extension(type, &st->ext_socket);
  RNA_struct_free(&RNA_blender_rna_get(), type);

  bke::node_unregister_socket_type(*st);

  /* update while blender is running */
  WM_main_add_notifier(NC_NODE | NA_EDITED, nullptr);
  BKE_main_ensure_invariants(*bmain);
  return true;
}

static StructRNA *rna_NodeSocket_register(Main *bmain,
                                          ReportList *reports,
                                          void *data,
                                          const char *identifier,
                                          StructValidateFunc validate,
                                          StructCallbackFunc call,
                                          StructFreeFunc free)
{
  bke::bNodeSocketType *st;
  bNodeSocket dummy_sock = {};
  bool have_function[3];

  /* setup dummy socket & socket type to store static properties in */
  bke::bNodeSocketType dummy_st = {};
  dummy_st.type = SOCK_CUSTOM;

  dummy_sock.typeinfo = &dummy_st;
  PointerRNA dummy_sock_ptr = RNA_pointer_create_discrete(nullptr, RNA_NodeSocket, &dummy_sock);

  /* validate the python class */
  if (validate(&dummy_sock_ptr, data, have_function) != 0) {
    return nullptr;
  }

  if (strlen(identifier) >= sizeof(dummy_sock.idname)) {
    BKE_reportf(reports,
                RPT_ERROR,
                "Registering node socket class: '%s' is too long, maximum length is %d",
                identifier,
                int(sizeof(dummy_sock.idname)));
    return nullptr;
  }

  /* check if we have registered this socket type before */
  st = bke::node_socket_type_find(dummy_st.idname);
  if (!st) {
    /* create a new node socket type */
    st = MEM_new<bke::bNodeSocketType>(__func__, dummy_st);
    bke::node_register_socket_type(*st);
  }

  st->free_self = [](bke::bNodeSocketType *stype) { MEM_delete(stype); };

  /* if RNA type is already registered, unregister first */
  if (st->ext_socket.srna) {
    StructRNA *srna = st->ext_socket.srna;
    RNA_struct_free_extension(srna, &st->ext_socket);
    RNA_struct_free(&RNA_blender_rna_get(), srna);
  }
  st->ext_socket.srna = RNA_def_struct_ptr(
      &RNA_blender_rna_get(), st->idname.c_str(), RNA_NodeSocket);
  st->ext_socket.data = data;
  st->ext_socket.call = call;
  st->ext_socket.free = free;
  RNA_struct_blender_type_set(st->ext_socket.srna, st);

  /* XXX bad level call! needed to initialize the basic draw functions ... */
  ED_init_custom_node_socket_type(st);

  st->draw = (have_function[0]) ? rna_NodeSocket_draw : nullptr;
  st->draw_color = (have_function[1]) ? rna_NodeSocket_draw_color : nullptr;
  st->draw_color_simple = (have_function[2]) ? rna_NodeSocket_draw_color_simple : nullptr;

  /* update while blender is running */
  WM_main_add_notifier(NC_NODE | NA_EDITED, nullptr);
  BKE_main_ensure_invariants(*bmain);
  return st->ext_socket.srna;
}

static StructRNA *rna_NodeSocket_refine(PointerRNA *ptr)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);

  if (sock->typeinfo->ext_socket.srna) {
    return sock->typeinfo->ext_socket.srna;
  }
  else {
    return RNA_NodeSocket;
  }
}

static std::optional<std::string> rna_NodeSocket_path(const PointerRNA *ptr)
{
  const bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  const bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);

  const bNode &node = bke::node_find_node(*ntree, *sock);
  const ListBaseT<bNodeSocket> *sockets = (sock->in_out == SOCK_IN) ? &node.inputs : &node.outputs;
  const int socketindex = BLI_findindex(sockets, sock);

  char name_esc[sizeof(node.name) * 2];
  BLI_str_escape(name_esc, node.name);

  if (sock->in_out == SOCK_IN) {
    return fmt::format("nodes[\"{}\"].inputs[{}]", name_esc, socketindex);
  }
  return fmt::format("nodes[\"{}\"].outputs[{}]", name_esc, socketindex);
}

static IDProperty **rna_NodeSocket_idprops(PointerRNA *ptr)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  return &sock->prop;
}

static PointerRNA rna_NodeSocket_node_get(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNode &node = bke::node_find_node(*ntree, *sock);
  return RNA_pointer_create_discrete(&ntree->id, RNA_Node, &node);
}

static void rna_NodeSocket_type_set(PointerRNA *ptr, int value)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNode &node = bke::node_find_node(*ntree, *sock);
  if (node.type_legacy != NODE_CUSTOM) {
    /* Can't change the socket type on built-in nodes like this. */
    return;
  }
  bke::node_modify_socket_type_static(ntree, &node, sock, value, 0);
}

static int rna_NodeSocket_inferred_structure_type_get(PointerRNA *ptr)
{
  bNodeSocket *socket = ptr->data_as<bNodeSocket>();
  return int(socket->runtime->inferred_structure_type);
}

static void rna_NodeSocket_bl_idname_get(PointerRNA *ptr, char *value)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  ntype->idname.ref().copy_unsafe(value);
}

static int rna_NodeSocket_bl_idname_length(PointerRNA *ptr)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  return ntype->idname.size();
}

static void rna_NodeSocket_bl_idname_set(PointerRNA *ptr, const char *value)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bke::bNodeSocketType *ntype = sock->typeinfo;

  if (ntype->type != SOCK_CUSTOM) {
    CLOG_ERROR(
        &LOG, "Cannot modify 'bl_idname' of built-in socket type '%s'", ntype->idname.c_str());
    return;
  }

  ntype->idname = UString(value);
}

static void rna_NodeSocket_bl_label_get(PointerRNA *ptr, char *value)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  StringRef(ntype->label).copy_unsafe(value);
}

static int rna_NodeSocket_bl_label_length(PointerRNA *ptr)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  return ntype->label.size();
}

static void rna_NodeSocket_bl_label_set(PointerRNA *ptr, const char *value)
{
  bNodeSocket *node = static_cast<bNodeSocket *>(ptr->data);
  bke::bNodeSocketType *ntype = node->typeinfo;
  ntype->label = value;
}

static void rna_NodeSocket_bl_subtype_label_get(PointerRNA *ptr, char *value)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  StringRef(ntype->subtype_label).copy_unsafe(value);
}

static int rna_NodeSocket_bl_subtype_label_length(PointerRNA *ptr)
{
  const bNodeSocket *node = static_cast<const bNodeSocket *>(ptr->data);
  const bke::bNodeSocketType *ntype = node->typeinfo;
  return ntype->subtype_label.size();
}

static void rna_NodeSocket_bl_subtype_label_set(PointerRNA *ptr, const char *value)
{
  bNodeSocket *node = static_cast<bNodeSocket *>(ptr->data);
  bke::bNodeSocketType *ntype = node->typeinfo;
  ntype->subtype_label = value;
}

static bool rna_NodeSocket_is_linked_get(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (ntree == nullptr || sock == nullptr) {
    return false;
  }
  ntree->ensure_topology_cache();
  return sock->is_directly_linked();
}

static bool rna_NodeSocket_is_inactive_get(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = ptr->data_as<bNodeSocket>();
  if (ntree == nullptr || sock == nullptr) {
    return false;
  }
  ntree->ensure_topology_cache();
  return sock->is_inactive();
}

static bool rna_NodeSocket_is_visible_get(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = ptr->data_as<bNodeSocket>();
  if (ntree == nullptr || sock == nullptr) {
    return false;
  }
  ntree->ensure_topology_cache();
  return sock->is_visible();
}

static bool rna_NodeSocket_is_icon_visible_get(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = ptr->data_as<bNodeSocket>();
  if (ntree == nullptr || sock == nullptr) {
    return false;
  }
  ntree->ensure_topology_cache();
  return sock->is_icon_visible();
}

static void rna_NodeSocket_update(Main *bmain, Scene * /*scene*/, PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (ntree == nullptr || sock == nullptr || bmain == nullptr) {
    return;
  }

  BKE_ntree_update_tag_socket_property(ntree, sock);
  BKE_main_ensure_invariants(*bmain, ntree->id);
}

static void rna_NodeSocket_enabled_update(Main *bmain, Scene * /*scene*/, PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (ntree == nullptr || sock == nullptr || bmain == nullptr) {
    return;
  }

  BKE_ntree_update_tag_socket_availability(ntree, sock);
  BKE_main_ensure_invariants(*bmain, ntree->id);
}

static void rna_NodeSocket_label_get(PointerRNA *ptr, char *value)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  strcpy(value, bke::node_socket_label(*sock).c_str());
}

static int rna_NodeSocket_label_length(PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (ntree == nullptr || sock == nullptr) {
    return 0;
  }
  /* Socket label may require the owner_node pointer. */
  ntree->ensure_topology_cache();
  return bke::node_socket_label(*sock).size();
}

static bool rna_NodeSocket_is_output_get(PointerRNA *ptr)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  return sock->in_out == SOCK_OUT;
}

static bool rna_NodeSocket_select_get(PointerRNA *ptr)
{
  const bNodeSocket *socket = ptr->data_as<bNodeSocket>();

  return (socket->flag & SELECT) != 0;
}

static int rna_NodeSocket_link_limit_get(PointerRNA *ptr)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  return bke::node_socket_link_limit(*sock);
}

static void rna_NodeSocket_link_limit_set(PointerRNA *ptr, int value)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  sock->limit = (value == 0 ? 0xFFF : value);
}

static void rna_NodeSocket_hide_set(PointerRNA *ptr, bool value)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);

  /* don't hide linked sockets */
  if (sock->flag & SOCK_IS_LINKED) {
    return;
  }

  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = bke::node_find_node(*ntree, *sock);

  /* The Reroute node is the socket itself, do not hide this. */
  if (node.is_reroute()) {
    return;
  }

  if (value) {
    sock->flag |= SOCK_HIDDEN;
    sock->flag &= ~SOCK_SELECT;
  }
  else {
    sock->flag &= ~SOCK_HIDDEN;
  }
}

/* ******** Standard Node Socket Base Types ******** */

static void rna_NodeSocketStandard_draw(ID *id,
                                        bNodeSocket *sock,
                                        bContext *C,
                                        ui::Layout *layout,
                                        PointerRNA *nodeptr,
                                        const char *text)
{
  PointerRNA ptr = RNA_pointer_create_discrete(id, RNA_NodeSocket, sock);
  sock->typeinfo->draw(C, layout, &ptr, nodeptr, text);
}

static void rna_NodeSocketStandard_draw_color(
    ID *id, bNodeSocket *sock, bContext *C, PointerRNA *nodeptr, float r_color[4])
{
  PointerRNA ptr = RNA_pointer_create_discrete(id, RNA_NodeSocket, sock);
  sock->typeinfo->draw_color(C, &ptr, nodeptr, r_color);
}

static void rna_NodeSocketStandard_draw_color_simple(StructRNA *type, float r_color[4])
{
  const bke::bNodeSocketType *typeinfo = static_cast<const bke::bNodeSocketType *>(
      RNA_struct_blender_type_get(type));
  typeinfo->draw_color_simple(typeinfo, r_color);
}

static const char *rna_NodeSocketStandard_name_func(const PointerRNA *ptr,
                                                    const PropertyRNA * /*prop*/,
                                                    const bool do_translate)
{
  const bNodeSocket *socket = ptr->data_as<bNodeSocket>();
  if (do_translate) {
    return ed::space_node::node_socket_get_label(socket);
  }
  return socket->name;
}

static const char *rna_NodeSocketStandard_description_func(const PointerRNA *ptr,
                                                           const PropertyRNA * /*prop*/,
                                                           const bool do_translate)
{
  const bNodeSocket *socket = ptr->data_as<bNodeSocket>();
  if (do_translate) {
    return ed::space_node::node_socket_get_description(socket);
  }
  return socket->description;
}

/* ******** Node Socket Subtypes ******** */

void rna_NodeSocketStandard_float_range(
    PointerRNA *ptr, float *min, float *max, float *softmin, float *softmax)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeSocketValueFloat *dval = static_cast<bNodeSocketValueFloat *>(sock->default_value);
  int subtype = sock->typeinfo->subtype;

  if (dval->max < dval->min) {
    dval->max = dval->min;
  }

  *min = (subtype == PROP_UNSIGNED ? 0.0f : -FLT_MAX);
  *max = FLT_MAX;
  *softmin = dval->min;
  *softmax = dval->max;
}

void rna_NodeSocketStandard_float_precision(PointerRNA *ptr, float *step, float *precision)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeSocketValueFloat *dval = static_cast<bNodeSocketValueFloat *>(sock->default_value);
  *step = dval->step / UI_PRECISION_FLOAT_SCALE;
  *precision = dval->precision;
}

void rna_NodeSocketStandard_int_range(
    PointerRNA *ptr, int *min, int *max, int *softmin, int *softmax)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeSocketValueInt *dval = static_cast<bNodeSocketValueInt *>(sock->default_value);
  int subtype = sock->typeinfo->subtype;

  if (dval->max < dval->min) {
    dval->max = dval->min;
  }

  *min = (subtype == PROP_UNSIGNED ? 0 : INT_MIN);
  *max = INT_MAX;
  *softmin = dval->min;
  *softmax = dval->max;
}

void rna_NodeSocketStandard_vector_range(
    PointerRNA *ptr, float *min, float *max, float *softmin, float *softmax)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeSocketValueVector *dval = static_cast<bNodeSocketValueVector *>(sock->default_value);

  if (dval->max < dval->min) {
    dval->max = dval->min;
  }

  *min = -FLT_MAX;
  *max = FLT_MAX;
  *softmin = dval->min;
  *softmax = dval->max;
}

void rna_NodeSocketStandard_int_vector_range(
    PointerRNA *ptr, int *min, int *max, int *softmin, int *softmax)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  bNodeSocketValueIntVector *dval = static_cast<bNodeSocketValueIntVector *>(sock->default_value);
  int subtype = sock->typeinfo->subtype;

  if (dval->max < dval->min) {
    dval->max = dval->min;
  }

  *min = (subtype == PROP_UNSIGNED ? 0 : INT_MIN);
  *max = INT_MAX;
  *softmin = dval->min;
  *softmax = dval->max;
}

float rna_NodeSocketStandard_float_default(PointerRNA *ptr, PropertyRNA * /*prop*/)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    return 0.0f;
  }
  auto *decl = static_cast<const nodes::decl::Float *>(sock->runtime->declaration);
  return decl->default_value;
}

int rna_NodeSocketStandard_int_default(PointerRNA *ptr, PropertyRNA * /*prop*/)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    return 0;
  }
  auto *decl = static_cast<const nodes::decl::Int *>(sock->runtime->declaration);
  return decl->default_value;
}

bool rna_NodeSocketStandard_boolean_default(PointerRNA *ptr, PropertyRNA * /*prop*/)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    return false;
  }
  auto *decl = static_cast<const nodes::decl::Bool *>(sock->runtime->declaration);
  return decl->default_value;
}

void rna_NodeSocketStandard_vector_default(PointerRNA *ptr,
                                           PropertyRNA * /*prop*/,
                                           float *r_values)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    const int dimensions = sock->default_value_typed<bNodeSocketValueVector>()->dimensions;
    std::fill_n(r_values, dimensions, 0.0f);
    return;
  }
  auto *decl = static_cast<const nodes::decl::Vector *>(sock->runtime->declaration);
  std::copy_n(&decl->default_value[0], decl->dimensions, r_values);
}

void rna_NodeSocketStandard_int_vector_default(PointerRNA *ptr,
                                               PropertyRNA * /*prop*/,
                                               int *r_values)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    const int dimensions = sock->default_value_typed<bNodeSocketValueIntVector>()->dimensions;
    std::fill_n(r_values, dimensions, 0);
    return;
  }
  auto *decl = static_cast<const nodes::decl::IntVector *>(sock->runtime->declaration);
  std::copy_n(&decl->default_value[0], decl->dimensions, r_values);
}

void rna_NodeSocketStandard_color_default(PointerRNA *ptr, PropertyRNA * /*prop*/, float *r_values)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    std::fill_n(r_values, 4, 0.0f);
    return;
  }
  auto *decl = static_cast<const nodes::decl::Color *>(sock->runtime->declaration);

#  if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Warray-bounds"
#  endif

  std::copy_n(&decl->default_value[0], 4, r_values);

#  if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic pop
#  endif
}

static const char *rna_task_prop_type_label(PropertyRNA *prop)
{
  const PropertyType ptype = RNA_property_type(prop);
  const PropertySubType psub = RNA_property_subtype(prop);
  switch (ptype) {
    case PROP_BOOLEAN:
      return "Bool";
    case PROP_INT:
      return RNA_property_array_check(prop) ? "Vector" : "Int";
    case PROP_FLOAT:
      if (ELEM(psub, PROP_COLOR, PROP_COLOR_GAMMA)) {
        return "Color";
      }
      return RNA_property_array_check(prop) ? "Vector" : "Float";
    case PROP_STRING:
      return "String";
    case PROP_ENUM:
      return "Enum";
    case PROP_POINTER:
      return "Pointer";
    case PROP_COLLECTION:
      return "Collection";
    default:
      return "Property";
  }
}

static void rna_TaskSocket_string_search(
    const bContext *C,
    PointerRNA *ptr,
    PropertyRNA *prop,
    const char *edit_text,
    FunctionRef<void(StringPropertySearchVisitParams)> visit_fn)
{
  if (ptr == nullptr || ptr->data == nullptr) {
    return;
  }
  const bNodeSocket &socket = *static_cast<const bNodeSocket *>(ptr->data);
  if (socket.runtime == nullptr || socket.runtime->owner_node == nullptr) {
    return;
  }
  const bNode &node = *socket.runtime->owner_node;

  if (C && STREQ(RNA_property_identifier(prop), "task_target_name")) {
    const StringRef field = socket.identifier;
    Main *bmain = CTX_data_main(C);
    Set<std::string> offered;
    auto offer = [&](const char *name) {
      if (name[0] && offered.add(name)) {
        StringPropertySearchVisitParams item{};
        item.text = name;
        visit_fn(std::move(item));
      }
    };
    if (bmain && ELEM(field, "Action Name", "Target Name", "Scene Name", "World Name",
                      "Material Name", "Library Name")) {
      const short id_type = field == "Scene Name" ? ID_SCE :
                            field == "World Name" ? ID_WO :
                            field == "Material Name" ? ID_MA :
                            field == "Library Name" ? ID_LI : ID_AC;
      ID *id;
      FOREACH_MAIN_ID_BEGIN (bmain, id) {
        if (GS(id->name) == id_type) {
          offer(id->name + 2);
          if (id_type == ID_LI) {
            offer(reinterpret_cast<const Library *>(id)->filepath);
          }
        }
      }
      FOREACH_MAIN_ID_END;
      return;
    }
    auto input = [&](UString name) { return bke::node_find_socket(node, SOCK_IN, name); };
    auto input_text = [&](UString name) -> const char * {
      const bNodeSocket *s = input(name);
      return s ? s->default_value_typed<bNodeSocketValueString>()->value : "";
    };
    auto input_object = [&](UString name) -> Object * {
      const bNodeSocket *s = input(name);
      return s ? s->default_value_typed<bNodeSocketValueObject>()->value : nullptr;
    };
    auto offer_collection = [&](PointerRNA owner, const char *property) {
      if (owner.data) {
        if (PropertyRNA *prop = RNA_struct_find_property(&owner, property)) {
          CollectionPropertyIterator iter;
          for (RNA_property_collection_begin(&owner, prop, &iter); iter.valid;
               RNA_property_collection_next(&iter))
          {
            if (PropertyRNA *name = RNA_struct_name_property(iter.ptr.type)) {
              char text[256];
              if (RNA_property_string_length(&iter.ptr, name) < int(sizeof(text))) {
                RNA_property_string_get(&iter.ptr, name, text);
                offer(text);
              }
            }
          }
          RNA_property_collection_end(&iter);
        }
      }
    };
    if (STREQ(node.idname, "TaskNodeEditShaderNodes")) {
      const bNodeTree *shader = nullptr;
      if (const bNodeSocket *s = input("Material"_ustr)) {
        if (const Material *mat = s->default_value_typed<bNodeSocketValueMaterial>()->value) {
          shader = mat->nodetree;
        }
      }
      if (bmain && input_text("World Name"_ustr)[0]) {
        for (const World &world : bmain->worlds) {
          if (STREQ(world.id.name + 2, input_text("World Name"_ustr))) {
            shader = world.nodetree;
            break;
          }
        }
      }
      if (field == "Node Type") {
        for (const bke::bNodeType *type : bke::node_types_get()) {
          if (type->idname.ref().startswith("ShaderNode") || ELEM(type->idname.ref(), "NodeFrame", "NodeReroute")) {
            offer(type->idname.c_str());
          }
        }
        return;
      }
      if (ELEM(field, "Node Name", "From Node", "To Node", "Socket Name", "From Socket", "To Socket")) {
        if (shader) {
          for (const bNode &candidate : shader->nodes) {
            if (ELEM(field, "Node Name", "From Node", "To Node")) {
              offer(candidate.name);
            }
            else {
              const bool output = field == "From Socket";
              const char *wanted = input_text(output ? "From Node"_ustr :
                                              field == "To Socket" ? "To Node"_ustr : "Node Name"_ustr);
              if (!wanted[0] || STREQ(candidate.name, wanted)) {
                for (const bNodeSocket &port : output ? candidate.outputs : candidate.inputs) {
                  offer(port.name);
                  offer(port.identifier);
                }
              }
            }
          }
        }
        return;
      }
    }
    if (ELEM(field, "Target Bone", "Second Bone")) {
      if (const Object *object = input_object(field == "Target Bone" ? "Target Object"_ustr :
                                                                  "Second Target"_ustr))
      {
        if (object->pose) {
          for (const bPoseChannel &bone : object->pose->chanbase) {
            offer(bone.name);
          }
        }
      }
      return;
    }
    if (field == "Property Name" && STREQ(node.idname, "TaskNodeCustomProperties")) {
      const bNodeSocket *target = input("Target Type"_ustr);
      const int type = target ? target->default_value_typed<bNodeSocketValueMenu>()->value : 0;
      PointerRNA owner = {};
      if (type == 2) {
        if (const bNodeSocket *socket = input("Collection"_ustr)) {
          if (Collection *collection = socket->default_value_typed<bNodeSocketValueCollection>()->value) {
            owner = RNA_id_pointer_create(&collection->id);
          }
        }
      }
      else if (type == 3) {
        if (const bNodeSocket *socket = input("Material"_ustr)) {
          if (Material *material = socket->default_value_typed<bNodeSocketValueMaterial>()->value) {
            owner = RNA_id_pointer_create(&material->id);
          }
        }
      }
      else if (type == 4) {
        Scene *scene = CTX_data_scene(C);
        if (const char *name = input_text("Scene Name"_ustr); bmain && name[0]) {
          scene = nullptr;
          for (Scene &candidate : bmain->scenes) {
            if (STREQ(candidate.id.name + 2, name)) {
              scene = &candidate;
              break;
            }
          }
        }
        if (scene) {
          owner = RNA_id_pointer_create(&scene->id);
        }
      }
      else {
        Object *object = input_object("Objects"_ustr);
        if (!object) {
          object = CTX_data_active_object(C);
        }
        if (object && type == 0) {
          owner = RNA_id_pointer_create(&object->id);
        }
        else if (object && object->pose) {
          for (bPoseChannel &bone : object->pose->chanbase) {
            if (STREQ(bone.name, input_text("Bone Name"_ustr))) {
              owner = RNA_pointer_create_discrete(&object->id, RNA_PoseBone, &bone);
              break;
            }
          }
        }
      }
      if (owner.data) {
        if (const IDProperty *group = RNA_struct_idprops(&owner, false)) {
          for (const IDProperty &property : group->data.group) {
            offer(property.name);
          }
        }
      }
      return;
    }
    if (field == "Layer Name") {
      Object *object = input_object(STREQ(node.idname, "TaskNodeGreasePencil") ? "GP Object"_ustr :
                                                                            "Objects"_ustr);
      if (!object) {
        object = CTX_data_active_object(C);
      }
      if (object && object->data) {
        if (STREQ(node.idname, "TaskNodeGreasePencil") && object->type == OB_GREASE_PENCIL) {
          offer_collection(RNA_id_pointer_create(object->data), "layers");
        }
        else if (object->type == OB_MESH) {
          offer_collection(RNA_id_pointer_create(&object->id), "vertex_groups");
          for (const char *name : {"uv_layers", "color_attributes", "attributes"}) {
            offer_collection(RNA_id_pointer_create(object->data), name);
          }
        }
      }
      return;
    }
    if (Scene *scene = CTX_data_scene(C)) {
      PointerRNA scene_ptr = RNA_id_pointer_create(&scene->id);
      if (ELEM(field, "Strip Name", "From Strip", "To Strip")) {
        offer_collection(RNA_pointer_get(&scene_ptr, "sequence_editor"), "strips");
        return;
      }
      if (field == "Name" && STREQ(node.idname, "TaskNodeColorRenderSetup")) {
        ViewLayer *layer = CTX_data_view_layer(C);
        if (const char *name = input_text("View Layer Name"_ustr); name[0]) {
          layer = static_cast<ViewLayer *>(
              BLI_findstring(&scene->view_layers, name, offsetof(ViewLayer, name)));
        }
        if (layer) {
          PointerRNA layer_ptr = RNA_pointer_create_discrete(&scene->id, RNA_ViewLayer, layer);
          offer_collection(layer_ptr, "aovs");
          offer_collection(layer_ptr, "lightgroups");
        }
        return;
      }
    }
    if (field == "View Layer Name") {
      if (const Scene *scene = CTX_data_scene(C)) {
        for (const ViewLayer &layer : scene->view_layers) {
          offer(layer.name);
        }
      }
      if (bmain) {
        for (const Scene &scene : bmain->scenes) {
          for (const ViewLayer &layer : scene.view_layers) {
            offer(layer.name);
          }
        }
      }
      return;
    }
    if (ELEM(field, "Track Name", "Key Name", "Bone Name", "Parent Bone", "Data Path Filter", "Constraint Name", "Node Name") ||
        (field == "Modifier Name" && STREQ(node.idname, "TaskNodeBakeGeometryNodes")))
    {
      auto string_input = [&](UString name) -> const char * {
        const bNodeSocket *input = bke::node_find_socket(node, SOCK_IN, name);
        return input ? input->default_value_typed<bNodeSocketValueString>()->value : "";
      };
      auto visit_object = [&](Object *object) {
        if (!object) {
          return;
        }
        if (field == "Track Name") {
          if (const AnimData *adt = BKE_animdata_from_id(&object->id)) {
            for (const NlaTrack &track : adt->nla_tracks) {
              offer(track.name);
            }
          }
        }
        else if (field == "Key Name") {
          if (const Key *key = BKE_key_from_object(object)) {
            for (const KeyBlock &block : key->block) {
              offer(block.name);
            }
          }
        }
        else if (ELEM(field, "Bone Name", "Parent Bone")) {
          if (object->pose) {
            for (const bPoseChannel &channel : object->pose->chanbase) {
              offer(channel.name);
            }
          }
        }
        else if (field == "Data Path Filter") {
          const AnimData *animation = BKE_animdata_from_id(&object->id);
          if (animation && animation->action) {
            for (const FCurve *curve : animrig::fcurves_for_action_slot(
                     animation->action->wrap(), animation->slot_handle))
            {
              if (!curve->rna_path().is_empty()) {
                offer(curve->rna_path().c_str());
              }
            }
          }
        }
        else if (field == "Constraint Name") {
          const bNodeSocket *owner = bke::node_find_socket(node, SOCK_IN, "Owner"_ustr);
          if (owner && owner->default_value_typed<bNodeSocketValueMenu>()->value == 1) {
            if (const bPoseChannel *bone = BKE_pose_channel_find_name(
                    object->pose, string_input("Bone Name"_ustr)))
            {
              for (const bConstraint &constraint : bone->constraints) {
                offer(constraint.name);
              }
            }
          }
          else {
            for (const bConstraint &constraint : object->constraints) {
              offer(constraint.name);
            }
          }
        }
        else {
          for (const ModifierData &modifier : object->modifiers) {
            if (modifier.type != eModifierType_Nodes) {
              continue;
            }
            if (field == "Modifier Name") {
              offer(modifier.name);
              continue;
            }
            const char *name = string_input("Modifier Name"_ustr);
            if (name[0] && !STREQ(name, modifier.name)) {
              continue;
            }
            const auto &nodes = reinterpret_cast<const NodesModifierData &>(modifier);
            if (nodes.node_group) {
              for (const NodesModifierBake &bake : Span(nodes.bakes, nodes.bakes_num)) {
                const bNodeTree *tree;
                if (const bNode *bake_node = nodes.node_group->find_nested_node(bake.id, &tree)) {
                  offer(bake_node->name);
                }
              }
            }
          }
        }
      };
      const bNodeSocket *objects = bke::node_find_socket(node, SOCK_IN, "Objects"_ustr);
      Object *object = objects ? objects->default_value_typed<bNodeSocketValueObject>()->value :
                                 nullptr;
      if (object) {
        visit_object(object);
      }
      else {
        visit_object(CTX_data_active_object(C));
        Vector<PointerRNA> selected;
        if (CTX_data_selected_objects(C, &selected)) {
          for (const PointerRNA &item : selected) {
            visit_object(static_cast<Object *>(item.data));
          }
        }
      }
      return;
    }
  }

  if (C && STREQ(node.idname, "TaskNodeManageAsset") &&
      STREQ(socket.identifier, "Asset Datablock"))
  {
    Main *bmain = CTX_data_main(C);
    if (!bmain) {
      return;
    }
    ID *id;
    FOREACH_MAIN_ID_BEGIN (bmain, id) {
      const char *kind;
      if (BKE_id_can_be_asset(id) &&
          RNA_enum_id_from_value(rna_enum_id_type_items, GS(id->name), &kind))
      {
        StringPropertySearchVisitParams item{};
        item.text = fmt::format("{}:{}", kind, id->name + 2);
        visit_fn(std::move(item));
      }
    }
    FOREACH_MAIN_ID_END;
    return;
  }

  if (C && STREQ(node.idname, "TaskNodeRunCompositor")) {
    if (STREQ(socket.identifier, "Effect Name")) {
      if (const Scene *scene = CTX_data_scene(C)) {
        for (const SceneCompositorEffect &effect : scene->compositor_effects) {
          StringPropertySearchVisitParams item{};
          item.text = effect.name;
          visit_fn(std::move(item));
        }
      }
    }
    else if (STREQ(socket.identifier, "Compositor Group")) {
      if (const Main *bmain = CTX_data_main(C)) {
        for (const bNodeTree &tree : bmain->nodetrees) {
          if (tree.type == NTREE_COMPOSIT) {
            StringPropertySearchVisitParams item{};
            item.text = tree.id.name + 2;
            visit_fn(std::move(item));
          }
        }
      }
    }
    return;
  }

  if (STREQ(node.idname, "TaskNodeCallEvent") && STREQ(socket.identifier, "Event Name")) {
    const bNodeTree *ntree = reinterpret_cast<const bNodeTree *>(ptr->owner_id);
    if (ntree != nullptr) {
      Set<std::string> seen;
      for (const bNode &candidate : ntree->nodes) {
        if (STREQ(candidate.idname, "TaskNodeCustomEvent") && candidate.storage != nullptr) {
          const auto &ev = *static_cast<const NodeTaskCustomEvent *>(candidate.storage);
          if (ev.event_name[0] != '\0' && seen.add(ev.event_name)) {
            StringPropertySearchVisitParams item{};
            item.text = ev.event_name;
            item.info = TIP_("Custom Event");
            visit_fn(std::move(item));
          }
        }
      }
    }
    return;
  }

  if (STREQ(node.idname, "TaskNodeRunOperator") && STREQ(socket.identifier, "Operator")) {
    const StringRef needle = edit_text ? StringRef(edit_text) : StringRef("");
    int emitted = 0;
    constexpr int kMaxResults = 150;
    WM_operatortype_idname_visit_for_search(
        C, ptr, prop, edit_text, [&](StringPropertySearchVisitParams item) {
          if (emitted >= kMaxResults) {
            return;
          }
          if (!needle.is_empty()) {
            const bool match_id = BLI_strcasestr(item.text.c_str(), needle.data()) != nullptr;
            const bool match_info = item.info &&
                                    BLI_strcasestr(item.info->c_str(), needle.data()) != nullptr;
            if (!match_id && !match_info) {
              return;
            }
          }
          if (item.info) {
            item.info = CTX_IFACE_(BLT_I18NCONTEXT_OPERATOR_DEFAULT, item.info->c_str());
          }
          emitted++;
          visit_fn(std::move(item));
        });
    return;
  }

  if ((ELEM(StringRef(node.idname), "TaskNodeGetProperty", "TaskNodeSetProperty", "TaskNodeKeyframe") &&
       STREQ(socket.identifier, "Data Path")) ||
      (STREQ(node.idname, "TaskNodeManageDrivers") &&
       ELEM(StringRef(socket.identifier), "Data Path", "Target Path")))
  {
    const bool writable_only = STREQ(node.idname, "TaskNodeSetProperty");
    int target_type = 0;
    if (const bNodeSocket *target_sock = bke::node_find_socket(node, SOCK_IN, "Target Type"_ustr))
    {
      if (const auto *menu_val = target_sock->default_value_typed<bNodeSocketValueMenu>()) {
        target_type = menu_val->value;
      }
    }

    StructRNA *base_srna = nullptr;
    switch (target_type) {
      case 0:
        base_srna = RNA_Object;
        break;
      case 1:
        base_srna = RNA_Scene;
        break;
      case 2:
        base_srna = RNA_Material;
        break;
      case 3:
        base_srna = RNA_Collection;
        break;
      case 4:
        base_srna = RNA_Image;
        break;
      default:
        base_srna = RNA_Object;
        break;
    }

    Set<std::string> seen_paths;
    auto visit_struct_props = [&](StructRNA *srna, const StringRef prefix) {
      for (StructRNA *cur = srna; cur != nullptr; cur = RNA_struct_base(cur)) {
        const ListBaseT<PropertyRNA> *props = RNA_struct_type_properties(cur);
        if (props == nullptr) {
          continue;
        }
        for (PropertyRNA &rna_prop : *props) {
          const char *ident = RNA_property_identifier(&rna_prop);
          if (ident == nullptr || ident[0] == '\0' || STREQ(ident, "rna_type")) {
            continue;
          }
          if (writable_only && (RNA_property_flag(&rna_prop) & PROP_EDITABLE) == 0) {
            continue;
          }
          std::string full_path = std::string(prefix) + ident;
          if (!seen_paths.add(full_path)) {
            continue;
          }
          const char *ui_name = RNA_property_ui_name(&rna_prop);
          const char *display_name = (ui_name && ui_name[0] != '\0') ? IFACE_(ui_name) : ident;
          StringPropertySearchVisitParams item{};
          item.text = std::move(full_path);
          item.info = fmt::format("{} [{}]", display_name, rna_task_prop_type_label(&rna_prop));
          visit_fn(std::move(item));
        }
      }
    };

    visit_struct_props(base_srna, "");

    if (target_type == 1) {
      visit_struct_props(RNA_RenderSettings, "render.");
      visit_struct_props(RNA_ColorManagedViewSettings, "view_settings.");
      visit_struct_props(RNA_SceneEEVEE, "eevee.");
    }
    else if (target_type == 0) {
      Object *ob = nullptr;
      const bNodeSocket *ob_sock = bke::node_find_socket(
          node, SOCK_IN, STREQ(socket.identifier, "Target Path") ? "Target Object"_ustr : "Object"_ustr);
      if (ob_sock == nullptr) {
        ob_sock = bke::node_find_socket(node, SOCK_IN, "Objects"_ustr);
      }
      if (ob_sock != nullptr && ob_sock->default_value != nullptr) {
        if (const auto *ob_val = ob_sock->default_value_typed<bNodeSocketValueObject>()) {
          ob = ob_val->value;
        }
      }
      if (ob == nullptr && C != nullptr) {
        ob = CTX_data_active_object(C);
      }
      if (ob != nullptr) {
        if (STREQ(node.idname, "TaskNodeManageDrivers")) {
          PointerRNA object_ptr = RNA_id_pointer_create(&ob->id);
          if (const IDProperty *group = RNA_struct_idprops(&object_ptr, false)) {
            for (const IDProperty &property : group->data.group) {
              char escaped[sizeof(property.name) * 2];
              BLI_str_escape(escaped, property.name);
              StringPropertySearchVisitParams item{};
              item.text = fmt::format("[\"{}\"]", escaped);
              item.info = IFACE_("Custom Property");
              visit_fn(std::move(item));
            }
          }
        }
        if (ob->data != nullptr) {
          PointerRNA data_ptr = RNA_id_pointer_create(ob->data);
          if (data_ptr.type != nullptr) {
            visit_struct_props(data_ptr.type, "data.");
          }
        }
        for (ModifierData &md : ob->modifiers) {
          if (md.name[0] == '\0') {
            continue;
          }
          PointerRNA mod_ptr = RNA_pointer_create_discrete(&ob->id, RNA_Modifier, &md);
          if (mod_ptr.type == nullptr) {
            continue;
          }
          char name_esc[sizeof(md.name) * 2];
          BLI_str_escape(name_esc, md.name);
          visit_struct_props(mod_ptr.type, fmt::format("modifiers[\"{}\"].", name_esc));
        }
      }
    }
    return;
  }

  if (STREQ(node.idname, "TaskNodeModifyModifiers") && STREQ(socket.identifier, "Modifier Name")) {
    Vector<Object *> objects;
    Set<Object *> seen_objects;
    auto add_object = [&](Object *ob) {
      if (ob != nullptr && seen_objects.add(ob)) {
        objects.append(ob);
      }
    };

    if (const bNodeSocket *objs_sock = bke::node_find_socket(node, SOCK_IN, "Objects"_ustr)) {
      if (objs_sock->default_value != nullptr) {
        if (const auto *ob_val = objs_sock->default_value_typed<bNodeSocketValueObject>()) {
          add_object(ob_val->value);
        }
      }
    }

    if (objects.is_empty() && C != nullptr) {
      add_object(CTX_data_active_object(C));
      Vector<PointerRNA> selected;
      if (CTX_data_selected_objects(C, &selected)) {
        for (const PointerRNA &ob_ptr : selected) {
          add_object(static_cast<Object *>(ob_ptr.data));
        }
      }
      if (objects.is_empty()) {
        Main *bmain = CTX_data_main(C);
        Scene *scene = CTX_data_scene(C);
        ViewLayer *view_layer = CTX_data_view_layer(C);
        if (bmain != nullptr && scene != nullptr && view_layer != nullptr) {
          BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
          for (Base &base : *BKE_view_layer_object_bases_get(view_layer)) {
            add_object(base.object);
          }
        }
      }
    }

    Set<std::string> seen_names;
    for (Object *ob : objects) {
      for (ModifierData &md : ob->modifiers) {
        if (md.name[0] == '\0' || !seen_names.add(md.name)) {
          continue;
        }
        const ModifierTypeInfo *mti = BKE_modifier_get_info(ModifierType(md.type));
        const char *mod_type_name = (mti && mti->name) ? IFACE_(mti->name) : IFACE_("Modifier");
        StringPropertySearchVisitParams item{};
        item.text = md.name;
        item.info = fmt::format("{} ({})", mod_type_name, ob->id.name + 2);
        visit_fn(std::move(item));
      }
    }
  }
}

std::string rna_NodeSocketStandard_string_default(PointerRNA *ptr, PropertyRNA * /*prop*/)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    return "";
  }
  auto *decl = static_cast<const nodes::decl::String *>(sock->runtime->declaration);
  return decl->default_value;
}

int rna_NodeSocketStandard_menu_default(PointerRNA *ptr, PropertyRNA * /*prop*/)
{
  bNodeSocket *sock = static_cast<bNodeSocket *>(ptr->data);
  if (!sock->runtime->declaration) {
    return 0;
  }
  auto *decl = static_cast<const nodes::decl::Menu *>(sock->runtime->declaration);
  return decl->default_value.value;
}

/* using a context update function here, to avoid searching the node if possible */
static void rna_NodeSocketStandard_value_update(bContext *C, PointerRNA *ptr)
{
  Main *bmain = CTX_data_main(C);
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNodeSocket *socket = static_cast<bNodeSocket *>(ptr->data);
  if (bmain != nullptr && ntree != nullptr && socket != nullptr && socket->in_out == SOCK_OUT &&
      ELEM(socket->type, SOCK_COLOR_RAMP, SOCK_CURVE))
  {
    bNode &node = bke::node_find_node(*ntree, *socket);
    if (node.is_group_input()) {
      bke::node_interface::sync_group_input_ramp_curve_socket_data(*bmain, *ntree, *socket);
    }
  }
  /* default update */
  rna_NodeSocket_update(bmain, CTX_data_scene(C), ptr);
}

/* The OCIO menu edits the existing string value so saved sockets and links retain
 * their identifiers and continue to accept string values from the graph. */
constexpr int task_color_keep_scene = -2;

static auto *task_color_socket_value(auto &node, UString identifier)
{
  auto *socket = bke::node_find_socket(node, SOCK_IN, identifier);
  return socket ? socket->template default_value_typed<bNodeSocketValueString>() : nullptr;
}

static const char *task_color_menu_name(const bNodeSocket &socket, int value)
{
  if (value == task_color_keep_scene) {
    return "";
  }
  if (STREQ(socket.identifier, "Display Device")) {
    return IMB_colormanagement_display_get_indexed_name(value);
  }
  if (STREQ(socket.identifier, "View Transform")) {
    return IMB_colormanagement_view_get_name_by_id(value);
  }
  if (STREQ(socket.identifier, "Look")) {
    return IMB_colormanagement_look_get_indexed_name(value);
  }
  return nullptr;
}

static int rna_TaskSocket_color_choice_get(PointerRNA *ptr)
{
  const bNodeSocket &socket = *ptr->data_as<bNodeSocket>();
  const char *name = socket.default_value_typed<bNodeSocketValueString>()->value;
  if (name[0]) {
    if (STREQ(socket.identifier, "Display Device")) {
      return IMB_colormanagement_display_get_named_index(name);
    }
    if (STREQ(socket.identifier, "View Transform")) {
      return IMB_colormanagement_view_get_id_by_name(name);
    }
    if (STREQ(socket.identifier, "Look")) {
      return IMB_colormanagement_look_get_named_index(name);
    }
  }
  return task_color_keep_scene;
}

static void rna_TaskSocket_color_choice_set(PointerRNA *ptr, int value)
{
  bNodeSocket &socket = *ptr->data_as<bNodeSocket>();
  const char *name = task_color_menu_name(socket, value);
  if (!name) {
    return;
  }
  STRNCPY_UTF8(socket.default_value_typed<bNodeSocketValueString>()->value, name);
  if (!name[0]) {
    return;
  }

  bNodeTree &tree = *reinterpret_cast<bNodeTree *>(ptr->owner_id);
  bNode &node = bke::node_find_node(tree, socket);
  const char *view = name;
  if (STREQ(socket.identifier, "Display Device")) {
    view = IMB_colormanagement_view_get_default_name(name);
    if (auto *view_socket = task_color_socket_value(node, "View Transform"_ustr)) {
      if (view_socket->value[0]) {
        EnumPropertyItem *items = nullptr;
        int count = 0;
        IMB_colormanagement_view_items_add(&items, &count, name);
        const Span<EnumPropertyItem> candidates(items, count);
        const bool compatible = std::ranges::any_of(candidates, [&](const EnumPropertyItem &item) {
          return STREQ(item.identifier, view_socket->value);
        });
        MEM_delete(items);
        if (compatible) {
          view = view_socket->value;
        }
        else {
          view_socket->value[0] = '\0';
        }
      }
    }
  }
  else if (!STREQ(socket.identifier, "View Transform")) {
    return;
  }

  if (auto *look_socket = task_color_socket_value(node, "Look"_ustr)) {
    if (look_socket->value[0] &&
        !STREQ(look_socket->value, IMB_colormanagement_look_validate_for_view(view, look_socket->value)))
    {
      look_socket->value[0] = '\0';
    }
  }
}

static const EnumPropertyItem *rna_TaskSocket_color_choice_itemf(
    bContext *C, PointerRNA *ptr, PropertyRNA * /*prop*/, bool *r_free)
{
  const bNodeSocket &socket = *ptr->data_as<bNodeSocket>();
  const bNodeTree &tree = *reinterpret_cast<const bNodeTree *>(ptr->owner_id);
  const bNode &node = bke::node_find_node(tree, socket);
  const Scene *scene = C ? CTX_data_scene(C) : nullptr;

  EnumPropertyItem *items = nullptr;
  int count = 0;
  const EnumPropertyItem keep_scene = {
      task_color_keep_scene, "KEEP_SCENE", 0, N_("Keep Scene"), N_("Keep the scene's current setting.")};
  RNA_enum_item_add(&items, &count, &keep_scene);
  if (STREQ(socket.identifier, "Display Device")) {
    IMB_colormanagement_display_items_add(&items, &count);
  }
  else if (STREQ(socket.identifier, "View Transform") || STREQ(socket.identifier, "Look")) {
    const auto *display_socket = task_color_socket_value(node, "Display Device"_ustr);
    const char *display = display_socket && display_socket->value[0] ?
                              display_socket->value :
                              scene ? scene->display_settings.display_device :
                                      IMB_colormanagement_display_get_default_name();
    if (STREQ(socket.identifier, "View Transform")) {
      IMB_colormanagement_view_items_add(&items, &count, display);
    }
    else {
      const auto *view_socket = task_color_socket_value(node, "View Transform"_ustr);
      const char *view = view_socket && view_socket->value[0] ?
                             view_socket->value :
                             scene && STREQ(display, scene->display_settings.display_device) ?
                                 scene->view_settings.view_transform :
                                 IMB_colormanagement_view_get_default_name(display);
      IMB_colormanagement_look_items_add(&items, &count, view ? view : "");
    }
  }
  RNA_enum_item_end(&items, &count);
  *r_free = true;
  return items;
}

static void rna_NodeSocketStandard_value_and_relation_update(bContext *C, PointerRNA *ptr)
{
  rna_NodeSocketStandard_value_update(C, ptr);
  Main *bmain = CTX_data_main(C);
  DEG_relations_tag_update(bmain);
}

const EnumPropertyItem *RNA_node_enum_definition_itemf(const bke::RuntimeNodeEnumItems &enum_items,
                                                       bool *r_free,
                                                       const bool multi_selection)
{
  EnumPropertyItem tmp = {0};
  EnumPropertyItem *result = nullptr;
  int totitem = 0;

  for (const bke::RuntimeNodeEnumItem &item : enum_items.items) {
    if (multi_selection) {
      tmp.value = nodes::MenuValue::multi_bit_for_identifier(item.identifier);
      if (tmp.value == 0) {
        /* Identifier out of multi-selection bit range; skip. */
        continue;
      }
    }
    else {
      tmp.value = item.identifier;
    }
    /* Item name is unique and used as the RNA identifier as well.
     * The integer value is persistent and unique and should be used
     * when storing the enum value. */
    tmp.identifier = item.name.c_str();
    tmp.icon = item.icon;
    tmp.name = item.name.c_str();
    tmp.description = item.description.c_str();

    RNA_enum_item_add(&result, &totitem, &tmp);
  }

  if (totitem == 0) {
    *r_free = false;
    return rna_enum_dummy_NULL_items;
  }

  RNA_enum_item_end(&result, &totitem);
  *r_free = true;

  return result;
}

static void task_menu_display_labels(PointerRNA *ptr, PropertyRNA *prop,
                                     const EnumPropertyItem *result, const bool allocated)
{
  const bNodeSocket *socket = ptr->data_as<bNodeSocket>();
  if (allocated && ptr->owner_id && GS(ptr->owner_id->name) == ID_NT &&
      reinterpret_cast<const bNodeTree *>(ptr->owner_id)->type == NTREE_TASK)
  {
    RNA_def_property_translation_context(prop, "TaskNode");
    /* Keep the persistent RNA identifiers used by scripts; only change display labels.
     * Node-based storage keeps name pointers valid while search popups are alive. */
    static thread_local std::map<std::string, std::string> labels;
    for (EnumPropertyItem *item = const_cast<EnumPropertyItem *>(result); item->identifier; item++) {
      const std::string key = item->identifier;
      if (STREQ(socket->identifier, "Settings Mode") && ELEM(key, "BUNDLE", "TEXT")) {
        item->name = key == "BUNDLE" ? "Settings" : "Dictionary";
        continue;
      }
      auto [it, inserted] = labels.try_emplace(key, key);
      if (inserted && key.find_first_of("abcdefghijklmnopqrstuvwxyz") == std::string::npos) {
        std::string &label = it->second;
        bool first = true;
        for (char &ch : label) {
          if (ch == '_') {
            ch = ' ';
            first = true;
          }
          else {
            ch = first ? std::toupper(static_cast<unsigned char>(ch)) :
                         std::tolower(static_cast<unsigned char>(ch));
            first = false;
          }
        }
        if (key == "INT") label = "Integer";
        if (key == "BOOL") label = "Boolean";
        if (key == "JSON" || key == "CSV" || key == "OBJ" || key == "FBX" ||
            key == "USD" || key == "STL" || key == "PLY" || key == "GLB" ||
            key == "GET" || key == "POST" || key == "PUT" || key == "AO") label = key;
        if (key == "GLTF") label = "glTF";
        if (key == "GLTF_SEPARATE") label = "glTF Separate";
        if (key == "MKDIR") label = "Create Directory";
        if (key == "OVERRIDE_OBJECTS") label = "Object Context";
        if (key == "TEXT") label = "Text";
        if (key == "FILTER_PATTERN") label = "Filter";
        if (key == "UV_SPHERE") label = "UV Sphere";
        if (key == "ICO_SPHERE") label = "Ico Sphere";
        if (key == "SMART_UV_PROJECT") label = "Smart UV Project";
        if (key == "RESET_UV") label = "Reset UV";
        if (key == "ADD_UV_MAP") label = "Add UV Map";
        if (key == "REMOVE_UV_MAP") label = "Remove UV Map";
        if (key == "ORIGIN_TO_BOUNDS") label = "Origin to Bounds Center";
        if (key == "ORIGIN_TO_BOTTOM") label = "Origin to Bottom Center";
        if (key == "ORIGIN_TO_CURSOR") label = "Origin to 3D Cursor";
        if (key == "ALL_IN_MODIFIER") label = "All in Modifier";
        if (key == "LOC_ROT_SCALE") label = "Location, Rotation & Scale";
        if (key == "PUSH_DOWN_TO_NLA") label = "Push Down to NLA";
        if (key == "CLEAR_NLA_TRACKS") label = "Clear NLA Tracks";
        if (key == "APPLY_AS_REST_POSE") label = "Apply as Rest Pose";
        if (key == "ARMATURE_AUTO") label = "Automatic Weights";
        if (key == "ARMATURE_NAME") label = "Empty Groups";
        if (key == "ARMATURE_ENVELOPE") label = "Envelope Weights";
        if (key == "POLYINTERP_NEAREST") label = "Nearest Face Interpolated";
        if (key == "ENABLE_DISABLE") label = "Enable or Disable";
        if (key == "PERC_LOSSLESS") label = "Perceptually Lossless";
        if (key == "H264") label = "H.264";
        if (key == "MPEG4") label = "MPEG-4";
        if (key == "QUICKTIME") label = "QuickTime";
        if (key == "MKV") label = "Matroska";
        if (key == "PRORES") label = "ProRes";
        if (key == "WEBM") label = "WebM";
        if (key == "OPEN_EXR") label = "OpenEXR";
        if (ELEM(key, "PNG", "JPEG", "TIFF")) label = key;
        if (key == "WEBP") label = "WebP";
        if (ELEM(key, "HDRI", "UV", "CPU", "GPU")) label = key;
        if (key == "UV_MAP") label = "UV Map";
        if (key == "SET_DOF") label = "Set DOF";
        if (key == "ADD_AOV") label = "Add AOV";
        if (key == "REMOVE_AOV") label = "Remove AOV";
        if (key == "CREATE_GP_OBJECT") label = "Create GP Object";
        if (key == "BLENDER_EEVEE") label = "EEVEE";
        if (key == "PERSP") label = "Perspective";
        if (key == "ORTHO") label = "Orthographic";
        if (key == "SINGLE_PROP") label = "Single Property";
        if (key == "LOC_DIFF") label = "Location Difference";
        if (key == "ROTATION_DIFF") label = "Rotation Difference";
        if (key == "LENNARDJ") label = "Lennard-Jones";
      }
      item->name = it->second.c_str();
      if (STREQ(socket->identifier, "Modifier Type")) {
        for (const EnumPropertyItem *type = rna_enum_object_modifier_type_items;
             type->identifier; type++)
        {
          if (key == type->identifier) {
            item->name = type->name;
            break;
          }
        }
      }
    }
  }
}

const EnumPropertyItem *RNA_node_socket_menu_itemf(bContext * /*C*/,
                                                   PointerRNA *ptr,
                                                   PropertyRNA *prop,
                                                   bool *r_free)
{
  const bNodeSocket *socket = static_cast<bNodeSocket *>(ptr->data);
  if (!socket) {
    *r_free = false;
    return rna_enum_dummy_NULL_items;
  }
  const bNodeSocketValueMenu *data = static_cast<bNodeSocketValueMenu *>(socket->default_value);
  if (!data->enum_items) {
    *r_free = false;
    return rna_enum_dummy_NULL_items;
  }
  const char *socket_translation_context = bke::node_socket_translation_context(*socket);
  RNA_def_property_translation_context(prop, socket_translation_context);
  const EnumPropertyItem *result = RNA_node_enum_definition_itemf(*data->enum_items, r_free, false);
  if (*r_free && data->value < 2 && STREQ(socket->identifier, "Operation") &&
      socket->runtime && socket->runtime->owner_node &&
      STREQ(socket->runtime->owner_node->idname, "TaskNodeBakeGeometryNodes"))
  {
    /* Retain the identifiers for existing graphs. New operations choose storage inside Bake. */
    EnumPropertyItem *write_item = const_cast<EnumPropertyItem *>(result);
    for (const EnumPropertyItem *item = result; item->identifier; item++) {
      if (item->value < 2) {
        *write_item++ = *item;
      }
    }
    *write_item = {};
  }
  task_menu_display_labels(ptr, prop, result, *r_free);
  return result;
}

static bool rna_NodeSocketMenu_is_multi_get(PointerRNA *ptr)
{
  const auto *socket = ptr->data_as<bNodeSocket>();
  const auto *value = socket->default_value_typed<bNodeSocketValueMenu>();
  return value && (value->runtime_flag & bke::NODE_MENU_MULTI_SELECTION);
}

const EnumPropertyItem *RNA_node_socket_menu_multi_itemf(bContext * /*C*/,
                                                         PointerRNA *ptr,
                                                         PropertyRNA *prop,
                                                         bool *r_free)
{
  const bNodeSocket *socket = static_cast<bNodeSocket *>(ptr->data);
  if (!socket) {
    *r_free = false;
    return rna_enum_dummy_NULL_items;
  }
  const bNodeSocketValueMenu *data = static_cast<bNodeSocketValueMenu *>(socket->default_value);
  if (!data->enum_items) {
    *r_free = false;
    return rna_enum_dummy_NULL_items;
  }
  const char *socket_translation_context = bke::node_socket_translation_context(*socket);
  RNA_def_property_translation_context(prop, socket_translation_context);
  const EnumPropertyItem *result = RNA_node_enum_definition_itemf(*data->enum_items, r_free, true);
  task_menu_display_labels(ptr, prop, result, *r_free);
  return result;
}

std::optional<std::string> rna_NodeSocketString_filepath_filter(const bContext * /*C*/,
                                                                PointerRNA *ptr,
                                                                PropertyRNA * /*prop*/)
{
  bNodeSocket *socket = static_cast<bNodeSocket *>(ptr->data);
  BLI_assert(socket->type == SOCK_STRING);
  if (const auto *decl = dynamic_cast<const nodes::decl::String *>(socket->runtime->declaration)) {
    return decl->path_filter;
  }
  return std::nullopt;
}

}  // namespace blender

#else

namespace blender {

static void rna_def_node_socket(BlenderRNA *brna)
{
  StructRNA *srna;
  PropertyRNA *prop;
  PropertyRNA *parm;
  FunctionRNA *func;

  static const EnumPropertyItem rna_enum_node_socket_display_shape_items[] = {
      {SOCK_DISPLAY_SHAPE_CIRCLE, "CIRCLE", 0, "Circle", ""},
      {SOCK_DISPLAY_SHAPE_SQUARE, "SQUARE", 0, "Square", ""},
      {SOCK_DISPLAY_SHAPE_DIAMOND, "DIAMOND", 0, "Diamond", ""},
      {SOCK_DISPLAY_SHAPE_CIRCLE_DOT, "CIRCLE_DOT", 0, "Circle with inner dot", ""},
      {SOCK_DISPLAY_SHAPE_SQUARE_DOT, "SQUARE_DOT", 0, "Square with inner dot", ""},
      {SOCK_DISPLAY_SHAPE_DIAMOND_DOT, "DIAMOND_DOT", 0, "Diamond with inner dot", ""},
      {SOCK_DISPLAY_SHAPE_LINE, "LINE", 0, "Line", ""},
      {SOCK_DISPLAY_SHAPE_VOLUME_GRID, "VOLUME_GRID", 0, "Volume Grid", ""},
      {SOCK_DISPLAY_SHAPE_LIST, "LIST", 0, "List", ""},
      {0, nullptr, 0, nullptr, nullptr}};

  static const float default_draw_color[] = {0.0f, 0.0f, 0.0f, 1.0f};

  srna = RNA_def_struct(brna, "NodeSocket", nullptr);
  RNA_def_struct_ui_text(srna, "Node Socket", "Input or output socket of a node");
  RNA_def_struct_sdna(srna, "bNodeSocket");
  RNA_def_struct_refine_func(srna, "rna_NodeSocket_refine");
  RNA_def_struct_ui_icon(srna, ICON_NONE);
  RNA_def_struct_path_func(srna, "rna_NodeSocket_path");
  RNA_def_struct_register_funcs(
      srna, "rna_NodeSocket_register", "rna_NodeSocket_unregister", nullptr);
  RNA_def_struct_system_idprops_func(srna, "rna_NodeSocket_idprops");

  prop = RNA_def_property(srna, "name", PROP_STRING, PROP_NONE);
  RNA_def_property_ui_text(prop, "Name", "Socket name");
  RNA_def_struct_name_property(srna, prop);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocket_update");

  prop = RNA_def_property(srna, "label", PROP_STRING, PROP_NONE);
  RNA_def_property_string_funcs(
      prop, "rna_NodeSocket_label_get", "rna_NodeSocket_label_length", nullptr);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop,
                           "Label",
                           "Custom dynamic defined UI label for the socket. Can be translated if "
                           "translation is enabled in the preferences");

  prop = RNA_def_property(srna, "identifier", PROP_STRING, PROP_NONE);
  RNA_def_property_string_sdna(prop, nullptr, "identifier");
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Identifier", "Unique identifier for mapping sockets");

  prop = RNA_def_property(srna, "description", PROP_STRING, PROP_NONE);
  RNA_def_property_string_sdna(prop, nullptr, "description");
  RNA_def_property_ui_text(prop, "Tooltip", "Socket tooltip");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocket_update");

  prop = RNA_def_property(srna, "is_output", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_is_output_get", nullptr);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Is Output", "True if the socket is an output, otherwise input");

  prop = RNA_def_property(srna, "select", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_select_get", nullptr);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Select", "True if the socket is selected");

  prop = RNA_def_property(srna, "hide", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", SOCK_HIDDEN);
  RNA_def_property_boolean_funcs(prop, nullptr, "rna_NodeSocket_hide_set");
  RNA_def_property_ui_text(prop, "Hide", "Hide the socket");
  RNA_def_property_update(prop, NC_NODE | ND_DISPLAY, nullptr);

  prop = RNA_def_property(srna, "enabled", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "flag", SOCK_UNAVAIL);
  RNA_def_property_ui_text(prop, "Enabled", "Enable the socket");
  RNA_def_property_update(prop, NC_NODE | ND_DISPLAY, "rna_NodeSocket_enabled_update");

  prop = RNA_def_property(srna, "link_limit", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "limit");
  RNA_def_property_int_funcs(
      prop, "rna_NodeSocket_link_limit_get", "rna_NodeSocket_link_limit_set", nullptr);
  RNA_def_property_range(prop, 1, 0xFFF);
  RNA_def_property_ui_text(prop, "Link Limit", "Max number of links allowed for this socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, nullptr);

  prop = RNA_def_property(srna, "is_linked", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_is_linked_get", nullptr);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Linked", "True if the socket is connected");

  prop = RNA_def_property(srna, "is_unavailable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", SOCK_UNAVAIL);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Unavailable", "True if the socket is unavailable");

  prop = RNA_def_property(srna, "is_multi_input", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", SOCK_MULTI_INPUT);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(
      prop, "Multi Input", "True if the socket can accept multiple ordered input links");

  prop = RNA_def_property(srna, "show_expanded", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_flag(prop, PROP_NO_DEG_UPDATE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "flag", SOCK_COLLAPSED);
  RNA_def_property_ui_text(prop, "Expanded", "Socket links are expanded in the user interface");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, nullptr);

  prop = RNA_def_property(srna, "is_inactive", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_is_inactive_get", nullptr);
  RNA_def_property_ui_text(
      prop,
      "Inactive",
      "Socket is grayed out because it has been detected to not have any effect on the output");

  prop = RNA_def_property(srna, "is_visible", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_is_visible_get", nullptr);
  RNA_def_property_ui_text(
      prop, "Visible", "Socket is currently visible after dynamic visibility inference");

  prop = RNA_def_property(srna, "is_icon_visible", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocket_is_icon_visible_get", nullptr);
  RNA_def_property_ui_text(
      prop, "Icon Visible", "Socket is drawn as interactive icon in the node editor");

  prop = RNA_def_property(srna, "hide_value", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", SOCK_HIDE_VALUE);
  RNA_def_property_ui_text(prop, "Hide Value", "Hide the socket input value");
  RNA_def_property_update(prop, NC_NODE | ND_DISPLAY, nullptr);

  prop = RNA_def_property(srna, "pin_gizmo", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", SOCK_GIZMO_PIN);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(
      prop, "Pin Gizmo", "Keep gizmo visible even when the node is not selected");
  RNA_def_property_update(prop, NC_NODE | ND_NODE_GIZMO, nullptr);

  prop = RNA_def_property(srna, "node", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_funcs(prop, "rna_NodeSocket_node_get", nullptr, nullptr, nullptr);
  RNA_def_property_struct_type(prop, "Node");
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_flag(prop, PROP_PTR_NO_OWNERSHIP);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_NO_COMPARISON);
  RNA_def_property_ui_text(prop, "Node", "Node owning this socket");

  /* NOTE: The type property is used by standard sockets.
   * Ideally should be defined only for the registered subclass,
   * but to use the existing DNA is added in the base type here.
   * Future socket types can ignore or override this if needed. */

  prop = RNA_def_property(srna, "type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "type");
  RNA_def_property_enum_items(prop, rna_enum_node_socket_type_items);
  RNA_def_property_enum_default(prop, SOCK_FLOAT);
  RNA_def_property_enum_funcs(prop, nullptr, "rna_NodeSocket_type_set", nullptr);
  RNA_def_property_ui_text(prop, "Type", "Data type");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocket_update");

  prop = RNA_def_property(srna, "display_shape", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "display_shape");
  RNA_def_property_enum_items(prop, rna_enum_node_socket_display_shape_items);
  RNA_def_property_enum_default(prop, SOCK_DISPLAY_SHAPE_CIRCLE);
  RNA_def_property_ui_text(prop, "Shape", "Socket shape");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocket_update");

  prop = RNA_def_property(srna, "inferred_structure_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_node_socket_structure_type_items);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_enum_funcs(
      prop, "rna_NodeSocket_inferred_structure_type_get", nullptr, nullptr);
  RNA_def_property_ui_text(prop,
                           "Inferred Structure Type",
                           "Best known structure type of the socket. This may not match the "
                           "socket shape, e.g. for unlinked input sockets");

  /* registration */
  prop = RNA_def_property(srna, "bl_idname", PROP_STRING, PROP_NONE);
  RNA_def_property_string_funcs(prop,
                                "rna_NodeSocket_bl_idname_get",
                                "rna_NodeSocket_bl_idname_length",
                                "rna_NodeSocket_bl_idname_set");
  RNA_def_property_flag(prop, PROP_REGISTER);
  RNA_def_property_ui_text(prop, "ID Name", "");

  prop = RNA_def_property(srna, "bl_label", PROP_STRING, PROP_NONE);
  RNA_def_property_string_funcs(prop,
                                "rna_NodeSocket_bl_label_get",
                                "rna_NodeSocket_bl_label_length",
                                "rna_NodeSocket_bl_label_set");
  RNA_def_property_flag(prop, PROP_REGISTER_OPTIONAL);
  RNA_def_property_ui_text(prop, "Type Label", "Label to display for the socket type in the UI");

  prop = RNA_def_property(srna, "bl_subtype_label", PROP_STRING, PROP_NONE);
  RNA_def_property_string_funcs(prop,
                                "rna_NodeSocket_bl_subtype_label_get",
                                "rna_NodeSocket_bl_subtype_label_length",
                                "rna_NodeSocket_bl_subtype_label_set");
  RNA_def_property_flag(prop, PROP_REGISTER_OPTIONAL);
  RNA_def_property_ui_text(
      prop, "Subtype Label", "Label to display for the socket subtype in the UI");

  /* draw socket */
  func = RNA_def_function(srna, "draw", nullptr);
  RNA_def_function_ui_description(func, "Draw socket");
  RNA_def_function_flag(func, FUNC_REGISTER);
  parm = RNA_def_pointer(func, "context", "Context", "", "");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "layout", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "UILayout");
  RNA_def_property_ui_text(parm, "Layout", "Layout in the UI");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "node", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "Node");
  RNA_def_property_ui_text(parm, "Node", "Node the socket belongs to");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED | PARM_RNAPTR);
  parm = RNA_def_property(func, "text", PROP_STRING, PROP_NONE);
  RNA_def_property_ui_text(parm, "Text", "Text label to draw alongside properties");
  // RNA_def_property_string_default(parm, "");
  RNA_def_parameter_flags(parm, PropertyFlag(0), PARM_REQUIRED);

  func = RNA_def_function(srna, "draw_color", nullptr);
  RNA_def_function_ui_description(func, "Color of the socket icon");
  RNA_def_function_flag(func, FUNC_REGISTER_OPTIONAL);
  parm = RNA_def_pointer(func, "context", "Context", "", "");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "node", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "Node");
  RNA_def_property_ui_text(parm, "Node", "Node the socket belongs to");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED | PARM_RNAPTR);
  parm = RNA_def_float_array(
      func, "color", 4, default_draw_color, 0.0f, 1.0f, "Color", "", 0.0f, 1.0f);
  RNA_def_function_output(func, parm);

  func = RNA_def_function(srna, "draw_color_simple", nullptr);
  RNA_def_function_ui_description(
      func,
      "Color of the socket icon. Used to draw sockets in places where the socket does not belong "
      "to a node, like the node interface panel. Also used to draw node sockets if draw_color is "
      "not defined.");
  RNA_def_function_flag(func, FUNC_NO_SELF | FUNC_REGISTER_OPTIONAL);
  parm = RNA_def_float_array(
      func, "color", 4, default_draw_color, 0.0f, 1.0f, "Color", "", 0.0f, 1.0f);
  RNA_def_function_output(func, parm);
}

static void rna_def_node_socket_standard(BlenderRNA *brna)
{
  /* XXX Workaround: Registered functions are not exposed in python by bpy,
   * it expects them to be registered from python and use the native implementation.
   * However, the standard socket types below are not registering these functions from python,
   * so in order to call them in py scripts we need to overload and
   * replace them with plain C callbacks.
   * These types provide a usable basis for socket types defined in C.
   */

  StructRNA *srna;
  PropertyRNA *parm;
  FunctionRNA *func;

  static const float default_draw_color[] = {0.0f, 0.0f, 0.0f, 1.0f};

  srna = RNA_def_struct(brna, "NodeSocketStandard", "NodeSocket");
  RNA_def_struct_sdna(srna, "bNodeSocket");

  /* draw socket */
  func = RNA_def_function(srna, "draw", "rna_NodeSocketStandard_draw");
  RNA_def_function_flag(func, FUNC_USE_SELF_ID);
  RNA_def_function_ui_description(func, "Draw socket");
  parm = RNA_def_pointer(func, "context", "Context", "", "");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "layout", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "UILayout");
  RNA_def_property_ui_text(parm, "Layout", "Layout in the UI");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "node", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "Node");
  RNA_def_property_ui_text(parm, "Node", "Node the socket belongs to");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED | PARM_RNAPTR);
  parm = RNA_def_property(func, "text", PROP_STRING, PROP_NONE);
  RNA_def_property_ui_text(parm, "Text", "Text label to draw alongside properties");
  // RNA_def_property_string_default(parm, "");
  RNA_def_parameter_flags(parm, PropertyFlag(0), PARM_REQUIRED);

  func = RNA_def_function(srna, "draw_color", "rna_NodeSocketStandard_draw_color");
  RNA_def_function_flag(func, FUNC_USE_SELF_ID);
  RNA_def_function_ui_description(func, "Color of the socket icon");
  parm = RNA_def_pointer(func, "context", "Context", "", "");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "node", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "Node");
  RNA_def_property_ui_text(parm, "Node", "Node the socket belongs to");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED | PARM_RNAPTR);
  parm = RNA_def_float_array(
      func, "color", 4, default_draw_color, 0.0f, 1.0f, "Color", "", 0.0f, 1.0f);
  RNA_def_function_output(func, parm);

  func = RNA_def_function(srna, "draw_color_simple", "rna_NodeSocketStandard_draw_color_simple");
  RNA_def_function_ui_description(func, "Color of the socket icon");
  RNA_def_function_flag(func, FUNC_NO_SELF | FUNC_USE_SELF_TYPE | FUNC_REGISTER_OPTIONAL);
  parm = RNA_def_float_array(
      func, "color", 4, default_draw_color, 0.0f, 1.0f, "Color", "", 0.0f, 1.0f);
  RNA_def_function_output(func, parm);
}

/* Common functions for all builtin socket interface types. */
static void rna_def_node_tree_interface_socket_builtin(StructRNA *srna)
{
  FunctionRNA *func;
  PropertyRNA *parm;

  /* Override for functions, invoking the typeinfo callback directly
   * instead of expecting an existing RNA registered function implementation.
   */

  func = RNA_def_function(srna, "draw", "rna_NodeTreeInterfaceSocket_draw_builtin");
  RNA_def_function_flag(func, FUNC_USE_SELF_ID);
  RNA_def_function_ui_description(func, "Draw interface socket settings");
  parm = RNA_def_pointer(func, "context", "Context", "", "");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_property(func, "layout", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(parm, "UILayout");
  RNA_def_property_ui_text(parm, "Layout", "Layout in the UI");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);

  func = RNA_def_function(srna, "init_socket", "rna_NodeTreeInterfaceSocket_init_socket_builtin");
  RNA_def_function_ui_description(func, "Initialize a node socket instance");
  RNA_def_function_flag(func, FUNC_USE_SELF_ID | FUNC_ALLOW_WRITE);
  parm = RNA_def_pointer(func, "node", "Node", "Node", "Node of the socket to initialize");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_pointer(func, "socket", "NodeSocket", "Socket", "Socket to initialize");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_string(
      func, "data_path", nullptr, 0, "Data Path", "Path to specialized socket data");
  RNA_def_parameter_flags(parm, PropertyFlag(0), PARM_REQUIRED);

  func = RNA_def_function(srna, "from_socket", "rna_NodeTreeInterfaceSocket_from_socket_builtin");
  RNA_def_function_ui_description(func, "Setup template parameters from an existing socket");
  RNA_def_function_flag(func, FUNC_USE_SELF_ID | FUNC_ALLOW_WRITE);
  parm = RNA_def_pointer(func, "node", "Node", "Node", "Node of the original socket");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
  parm = RNA_def_pointer(func, "socket", "NodeSocket", "Socket", "Original socket");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED);
}

static void rna_def_node_socket_float(BlenderRNA *brna,
                                      const char *identifier,
                                      PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Float Node Socket", "Floating-point number socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_FLOAT);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueFloat", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, subtype);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_float_funcs(prop,
                               nullptr,
                               nullptr,
                               "rna_NodeSocketStandard_float_range",
                               "rna_NodeSocketStandard_float_precision");
  RNA_def_property_float_default_func(prop, "rna_NodeSocketStandard_float_default");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_float(BlenderRNA *brna,
                                                const char *identifier,
                                                PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;
  float value_default;

  /* choose sensible common default based on subtype */
  switch (subtype) {
    case PROP_FACTOR:
      value_default = 1.0f;
      break;
    case PROP_PERCENTAGE:
      value_default = 100.0f;
      break;
    default:
      value_default = 0.0f;
      break;
  }

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(
      srna, "Float Node Socket Interface", "Floating-point number socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueFloat", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
  RNA_def_property_enum_sdna(prop, nullptr, "subtype");
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketFloat_subtype_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Subtype of the default value");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_UNIT);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, subtype);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_float_default(prop, value_default);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_float_funcs(prop,
                               nullptr,
                               nullptr,
                               "rna_NodeTreeInterfaceSocketFloat_default_value_range",
                               "rna_NodeTreeInterfaceSocketFloat_default_value_precision");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "min_value", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "min");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Minimum Value", "Minimum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "max_value", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "max");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Maximum Value", "Maximum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "precision", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "precision");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Precision", "Number of decimal places to display");
  RNA_def_property_range(prop, 0, 6);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "step", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "step");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_range(prop, UI_PRECISION_FLOAT_STEP_MIN, UI_PRECISION_FLOAT_STEP_MAX);
  RNA_def_property_ui_text(prop, "Step", "Step size for incrementing/decrementing the value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_int(BlenderRNA *brna,
                                    const char *identifier,
                                    PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;
  int value_default;

  /* choose sensible common default based on subtype */
  switch (subtype) {
    case PROP_FACTOR:
      value_default = 1;
      break;
    case PROP_PERCENTAGE:
      value_default = 100;
      break;
    default:
      value_default = 0;
      break;
  }

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Integer Node Socket", "Integer number socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_INT);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueInt", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_INT, subtype);
  RNA_def_property_int_sdna(prop, nullptr, "value");
  RNA_def_property_int_default(prop, value_default);
  RNA_def_property_int_funcs(prop, nullptr, nullptr, "rna_NodeSocketStandard_int_range");
  RNA_def_property_int_default_func(prop, "rna_NodeSocketStandard_int_default");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_int(BlenderRNA *brna,
                                              const char *identifier,
                                              PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Integer Node Socket Interface", "Integer number socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueInt", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
  RNA_def_property_enum_sdna(prop, nullptr, "subtype");
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketInt_subtype_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Subtype of the default value");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_UNIT);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "default_value", PROP_INT, subtype);
  RNA_def_property_int_sdna(prop, nullptr, "value");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_int_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketInt_default_value_range");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "min_value", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "min");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Minimum Value", "Minimum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "max_value", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "max");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Maximum Value", "Maximum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_bool(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Boolean Node Socket", "Boolean value socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_BOOLEAN);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueBoolean", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "value", 1);
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_boolean_default_func(prop, "rna_NodeSocketStandard_boolean_default");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_bool(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Boolean Node Socket Interface", "Boolean value socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueBoolean", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "value", 1);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_rotation(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Rotation Node Socket", "Rotation value socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_ROTATION);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueRotation", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, PROP_EULER);
  RNA_def_property_float_sdna(prop, nullptr, "value_euler");
  // RNA_def_property_array(prop, 3);
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_rotation(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(
      srna, "Rotation Node Socket Interface", "Rotation value socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueRotation", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, PROP_EULER);
  RNA_def_property_float_sdna(prop, nullptr, "value_euler");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_matrix(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Matrix Node Socket", "Matrix value socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_MATRIX);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_matrix(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Matrix Node Socket Interface", "Matrix value socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_vector(BlenderRNA *brna,
                                       const char *identifier,
                                       PropertySubType subtype,
                                       int dimensions)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Vector Node Socket", "3D vector socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_VECTOR);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueVector", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, subtype);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_array(prop, dimensions);
  RNA_def_property_float_default_func(prop, "rna_NodeSocketStandard_vector_default");
  RNA_def_property_float_funcs(prop, nullptr, nullptr, "rna_NodeSocketStandard_vector_range");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_vector(BlenderRNA *brna,
                                                 const char *identifier,
                                                 PropertySubType subtype,
                                                 int dimensions)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Vector Node Socket Interface", "3D vector socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueVector", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
  RNA_def_property_enum_sdna(prop, nullptr, "subtype");
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketVector_subtype_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Subtype of the default value");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_UNIT);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "dimensions", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "dimensions");
  RNA_def_property_range(prop, 2, 4);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Dimensions", "Dimensions of the vector socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, subtype);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_array(prop, dimensions);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_float_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketVector_default_value_range");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "min_value", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "min");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Minimum Value", "Minimum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "max_value", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "max");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Maximum Value", "Maximum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_int_vector(BlenderRNA *brna,
                                           const char *identifier,
                                           PropertySubType subtype,
                                           int dimensions)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Integer Vector Node Socket", "Integer vector socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_INT_VECTOR);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueIntVector", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_INT, subtype);
  RNA_def_property_int_sdna(prop, nullptr, "value");
  RNA_def_property_array(prop, dimensions);
  RNA_def_property_int_default_func(prop, "rna_NodeSocketStandard_int_vector_default");
  RNA_def_property_int_funcs(prop, nullptr, nullptr, "rna_NodeSocketStandard_int_vector_range");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_int_vector(BlenderRNA *brna,
                                                     const char *identifier,
                                                     PropertySubType subtype,
                                                     int dimensions)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(
      srna, "Integer Vector Node Socket Interface", "Integer vector socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueIntVector", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
  RNA_def_property_enum_sdna(prop, nullptr, "subtype");
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketIntVector_subtype_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Subtype of the default value");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_UNIT);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "dimensions", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "dimensions");
  RNA_def_property_range(prop, 2, 3);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Dimensions", "Dimensions of the integer vector socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "default_value", PROP_INT, subtype);
  RNA_def_property_int_sdna(prop, nullptr, "value");
  RNA_def_property_array(prop, dimensions);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_int_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketIntVector_default_value_range");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "min_value", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "min");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Minimum Value", "Minimum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "max_value", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "max");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Maximum Value", "Maximum value");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_color(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Color Node Socket", "RGBA color socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_RGBA);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueRGBA", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, PROP_COLOR);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_float_default_func(prop, "rna_NodeSocketStandard_color_default");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_color(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Color Node Socket Interface", "RGBA color socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueRGBA", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_FLOAT, PROP_COLOR);
  RNA_def_property_float_sdna(prop, nullptr, "value");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_string(BlenderRNA *brna,
                                       const char *identifier,
                                       PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "String Node Socket", "String socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_STRING);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueString", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_STRING, subtype);
  RNA_def_property_string_sdna(prop, nullptr, "value");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_string_default_func(prop, "rna_NodeSocketStandard_string_default");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  if (subtype == PROP_NONE) {
    prop = RNA_def_property(srna, "directory_path", PROP_STRING, PROP_DIRPATH);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_flag(prop, PROP_PATH_SUPPORTS_BLEND_RELATIVE | PROP_CONTEXT_UPDATE);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");

    prop = RNA_def_property(srna, "task_target_name", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_string_search_func(
        prop, "rna_TaskSocket_string_search", PROP_STRING_SEARCH_SORT | PROP_STRING_SEARCH_SUGGESTION);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

    prop = RNA_def_property(srna, "task_color_choice", PROP_ENUM, PROP_NONE);
    RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
    RNA_def_property_enum_funcs(prop,
                                "rna_TaskSocket_color_choice_get",
                                "rna_TaskSocket_color_choice_set",
                                "rna_TaskSocket_color_choice_itemf");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_translation_context(prop, "TaskNode");
    RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");

    prop = RNA_def_property(srna, "task_operator", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_ui_text(
        prop, "Operator", "Search all registered operators by identifier or name");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_string_search_func(
        prop, "rna_TaskSocket_string_search", PROP_STRING_SEARCH_SORT | PROP_STRING_SEARCH_SUGGESTION);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

    prop = RNA_def_property(srna, "task_property_path", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_ui_text(prop, "Data Path", "RNA property path on the target datablock");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_string_search_func(
        prop, "rna_TaskSocket_string_search", PROP_STRING_SEARCH_SORT | PROP_STRING_SEARCH_SUGGESTION);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

    prop = RNA_def_property(srna, "task_modifier_name", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_ui_text(prop, "Modifier Name", "Modifier name on the target object");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_string_search_func(
        prop, "rna_TaskSocket_string_search", PROP_STRING_SEARCH_SORT | PROP_STRING_SEARCH_SUGGESTION);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

    prop = RNA_def_property(srna, "task_event_name", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "value");
    RNA_def_property_ui_text(prop, "Event Name", "Name of the Custom Event node in this tree to invoke");
    RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
    RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
    RNA_def_property_string_search_func(
        prop, "rna_TaskSocket_string_search", PROP_STRING_SEARCH_SORT | PROP_STRING_SEARCH_SUGGESTION);
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
    RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);
  }

  if (subtype == PROP_FILEPATH) {
    RNA_def_property_flag(prop, PROP_PATH_SUPPORTS_BLEND_RELATIVE);
    RNA_def_property_string_filepath_filter_func(prop, "rna_NodeSocketString_filepath_filter");
  }

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_string(BlenderRNA *brna,
                                                 const char *identifier,
                                                 PropertySubType subtype)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "String Node Socket Interface", "String socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueString", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, rna_enum_dummy_DEFAULT_items);
  RNA_def_property_enum_sdna(prop, nullptr, "subtype");
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "rna_NodeTreeInterfaceSocketString_subtype_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Subtype of the default value");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_UNIT);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_subtype_update");

  prop = RNA_def_property(srna, "default_value", PROP_STRING, subtype);
  RNA_def_property_string_sdna(prop, nullptr, "value");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  // TODO: Do I need to call RNA_def_property_string_funcs() ?
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  if (subtype == PROP_FILEPATH) {
    RNA_def_property_flag(prop, PROP_PATH_SUPPORTS_BLEND_RELATIVE);
  }

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_menu(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Menu Node Socket", "Menu socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_MENU);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMenu", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "value");
  RNA_def_property_enum_items(prop, rna_enum_dummy_NULL_items);
  RNA_def_property_enum_funcs(prop, nullptr, nullptr, "RNA_node_socket_menu_itemf");
  RNA_def_property_enum_default_func(prop, "rna_NodeSocketStandard_menu_default");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  prop = RNA_def_property(srna, "is_multi_selection", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_funcs(prop, "rna_NodeSocketMenu_is_multi_get", nullptr);
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_ui_text(prop, "Multi Selection", "The menu stores a set of selected items");

  /* Multi-selection checklist / multi-toggle; same DNA as default_value, bit-field encoding. */
  prop = RNA_def_property(srna, "default_value_multi", PROP_ENUM, PROP_NONE);
  RNA_def_property_flag(prop, PROP_ENUM_FLAG);
  RNA_def_property_enum_sdna(prop, nullptr, "value");
  RNA_def_property_enum_items(prop, rna_enum_dummy_NULL_items);
  RNA_def_property_enum_funcs(prop, nullptr, nullptr, "RNA_node_socket_menu_multi_itemf");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_menu(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Menu Node Socket Interface", "Menu socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMenu", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "value");
  RNA_def_property_enum_items(prop, rna_enum_dummy_NULL_items);
  RNA_def_property_enum_funcs(prop, nullptr, nullptr, "RNA_node_tree_interface_socket_menu_itemf");
  RNA_def_property_enum_default_func(prop, "RNA_node_tree_interface_socket_menu_default");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "default_value_multi", PROP_ENUM, PROP_NONE);
  RNA_def_property_flag(prop, PROP_ENUM_FLAG);
  RNA_def_property_enum_sdna(prop, nullptr, "value");
  RNA_def_property_enum_items(prop, rna_enum_dummy_NULL_items);
  RNA_def_property_enum_funcs(
      prop, nullptr, nullptr, "RNA_node_tree_interface_socket_menu_multi_itemf");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(
      prop, "Default Value", "Selected menu items used for the unconnected multi-selection menu");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_shader(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Shader Node Socket", "Shader socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_SHADER);
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_interface_shader(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Shader Node Socket Interface", "Shader socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_object(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Object Node Socket", "Object socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_OBJECT);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueObject", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Object");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_object(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Object Node Socket Interface", "Object socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueObject", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Object");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_image(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Image Node Socket", "Image socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_IMAGE);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueImage", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Image");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_pointer_funcs(
      prop, nullptr, nullptr, nullptr, "rna_Image_no_renderresult_or_viewer_poll");
}

static void rna_def_node_socket_interface_image(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Image Node Socket Interface", "Image socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueImage", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Image");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_pointer_funcs(
      prop, nullptr, nullptr, nullptr, "rna_Image_no_renderresult_or_viewer_poll");

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_geometry(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Geometry Node Socket", "Geometry socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_GEOMETRY);
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_interface_geometry(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Geometry Node Socket Interface", "Geometry socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_bundle(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Bundle Node Socket", "Bundle socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_BUNDLE);
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_interface_bundle(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Bundle Node Socket Interface", "Bundle socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_closure(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Closure Node Socket", "Closure socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_CLOSURE);
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_interface_closure(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Closure Node Socket Interface", "Closure socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_collection(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Collection Node Socket", "Collection socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_COLLECTION);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueCollection", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Collection");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_collection(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Collection Node Socket Interface", "Collection socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueCollection", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Collection");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_texture(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Texture Node Socket", "Texture socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_TEXTURE);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueTexture", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Texture");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_texture(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Texture Node Socket Interface", "Texture socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueTexture", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Texture");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_material(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Material Node Socket", "Material socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_MATERIAL);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMaterial", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Material");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_material(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Material Node Socket Interface", "Material socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMaterial", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Material");
  RNA_def_property_pointer_funcs(
      prop, nullptr, nullptr, nullptr, "rna_NodeTreeInterfaceSocketMaterial_default_value_poll");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_font(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Font Node Socket", "Font socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_FONT);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueFont", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "VectorFont");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_font(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Font Node Socket Interface", "Font socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueFont", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "VectorFont");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_scene(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Scene Node Socket", "Scene socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_SCENE);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueScene", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Scene");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_scene(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Scene Node Socket Interface", "Scene socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueScene", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Scene");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_text(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Text Node Socket", "Text socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_TEXT);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueText", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Text");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_text(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Text Node Socket Interface", "Text socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueText", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Text");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_mask(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Mask Node Socket", "Mask socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_MASK);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMask", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Mask");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_mask(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Mask Node Socket Interface", "Mask socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueMask", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Mask");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_sound(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Sound Node Socket", "Sound socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_SOUND);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueSound", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Sound");
  RNA_def_property_ui_name_func(prop, "rna_NodeSocketStandard_name_func");
  RNA_def_property_ui_description_func(prop, "rna_NodeSocketStandard_description_func");
  RNA_def_property_update(
      prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_and_relation_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT | PROP_CONTEXT_UPDATE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_interface_sound(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Sound Node Socket Interface", "Sound socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueSound", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "value");
  RNA_def_property_struct_type(prop, "Sound");
  RNA_def_property_ui_text(prop, "Default Value", "Input value used for unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
}

static void rna_def_node_socket_dynamic(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_DYNAMIC);
  RNA_def_struct_ui_text(srna, "Dynamic Node Socket", "Dynamic socket of a node");
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_interface_dynamic(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_icon(srna, ICON_NODE_SOCKET_DYNAMIC);
  RNA_def_struct_ui_text(srna, "Dynamic Node Socket Interface", "Dynamic socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");
}

static void rna_def_node_socket_virtual(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Virtual Node Socket", "Virtual socket of a node");
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

static void rna_def_node_socket_task_exec(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;

  srna = RNA_def_struct(brna, identifier, "NodeSocket");
  RNA_def_struct_ui_text(srna, "Exec", "Task execution flow socket");
  RNA_def_struct_ui_icon(srna, ICON_PLAY);
  RNA_def_struct_sdna(srna, "bNodeSocket");
}

/* Info for generating static subtypes. */
struct bNodeSocketStaticTypeInfo {
  const char *socket_identifier;
  const char *interface_identifier;
  eNodeSocketDatatype type;
  PropertySubType subtype;
  const char *label;
};

/* NOTE: Socket and interface subtypes could be defined from a single central list,
 * but makesrna cannot have a dependency on BKE, so this list would have to live in RNA itself,
 * with BKE etc. accessing the RNA API to get the subtypes info. */
static const bNodeSocketStaticTypeInfo node_socket_subtypes[] = {
    {"NodeSocketFloat", "NodeTreeInterfaceSocketFloat", SOCK_FLOAT, PROP_NONE},
    {"NodeSocketFloatUnsigned", "NodeTreeInterfaceSocketFloatUnsigned", SOCK_FLOAT, PROP_UNSIGNED},
    {"NodeSocketFloatPercentage",
     "NodeTreeInterfaceSocketFloatPercentage",
     SOCK_FLOAT,
     PROP_PERCENTAGE},
    {"NodeSocketFloatFactor", "NodeTreeInterfaceSocketFloatFactor", SOCK_FLOAT, PROP_FACTOR},
    {"NodeSocketFloatMass", "NodeTreeInterfaceSocketFloatMass", SOCK_FLOAT, PROP_MASS},
    {"NodeSocketFloatAngle", "NodeTreeInterfaceSocketFloatAngle", SOCK_FLOAT, PROP_ANGLE},
    {"NodeSocketFloatTime", "NodeTreeInterfaceSocketFloatTime", SOCK_FLOAT, PROP_TIME},
    {"NodeSocketFloatTimeAbsolute",
     "NodeTreeInterfaceSocketFloatTimeAbsolute",
     SOCK_FLOAT,
     PROP_TIME_ABSOLUTE},
    {"NodeSocketFloatDistance", "NodeTreeInterfaceSocketFloatDistance", SOCK_FLOAT, PROP_DISTANCE},
    {"NodeSocketFloatWavelength",
     "NodeTreeInterfaceSocketFloatWavelength",
     SOCK_FLOAT,
     PROP_WAVELENGTH},
    {"NodeSocketFloatColorTemperature",
     "NodeTreeInterfaceSocketFloatColorTemperature",
     SOCK_FLOAT,
     PROP_COLOR_TEMPERATURE},
    {"NodeSocketFloatFrequency",
     "NodeTreeInterfaceSocketFloatFrequency",
     SOCK_FLOAT,
     PROP_FREQUENCY},
    {"NodeSocketFloatPixel", "NodeTreeInterfaceSocketFloatPixel", SOCK_FLOAT, PROP_PIXEL},
    {"NodeSocketFloatWavelengthUm",
     "NodeTreeInterfaceSocketFloatWavelengthUm",
     SOCK_FLOAT,
     PROP_WAVELENGTH_UM},

    {"NodeSocketInt", "NodeTreeInterfaceSocketInt", SOCK_INT, PROP_NONE},
    {"NodeSocketIntUnsigned", "NodeTreeInterfaceSocketIntUnsigned", SOCK_INT, PROP_UNSIGNED},
    {"NodeSocketIntPercentage", "NodeTreeInterfaceSocketIntPercentage", SOCK_INT, PROP_PERCENTAGE},
    {"NodeSocketIntFactor", "NodeTreeInterfaceSocketIntFactor", SOCK_INT, PROP_FACTOR},
    {"NodeSocketIntPixel", "NodeTreeInterfaceSocketIntPixel", SOCK_INT, PROP_PIXEL},

    {"NodeSocketBool", "NodeTreeInterfaceSocketBool", SOCK_BOOLEAN, PROP_NONE},

    {"NodeSocketVector", "NodeTreeInterfaceSocketVector", SOCK_VECTOR, PROP_NONE},
    {"NodeSocketVectorFactor", "NodeTreeInterfaceSocketVectorFactor", SOCK_VECTOR, PROP_FACTOR},
    {"NodeSocketVectorPercentage",
     "NodeTreeInterfaceSocketVectorPercentage",
     SOCK_VECTOR,
     PROP_PERCENTAGE},
    {"NodeSocketVectorTranslation",
     "NodeTreeInterfaceSocketVectorTranslation",
     SOCK_VECTOR,
     PROP_TRANSLATION},
    {"NodeSocketVectorDirection",
     "NodeTreeInterfaceSocketVectorDirection",
     SOCK_VECTOR,
     PROP_DIRECTION},
    {"NodeSocketVectorVelocity",
     "NodeTreeInterfaceSocketVectorVelocity",
     SOCK_VECTOR,
     PROP_VELOCITY},
    {"NodeSocketVectorAcceleration",
     "NodeTreeInterfaceSocketVectorAcceleration",
     SOCK_VECTOR,
     PROP_ACCELERATION},
    {"NodeSocketVectorEuler", "NodeTreeInterfaceSocketVectorEuler", SOCK_VECTOR, PROP_EULER},
    {"NodeSocketVectorXYZ", "NodeTreeInterfaceSocketVectorXYZ", SOCK_VECTOR, PROP_XYZ},
    {"NodeSocketVectorPixel", "NodeTreeInterfaceSocketVectorPixel", SOCK_VECTOR, PROP_PIXEL},

    {"NodeSocketVector2D", "NodeTreeInterfaceSocketVector2D", SOCK_VECTOR, PROP_NONE},
    {"NodeSocketVectorFactor2D",
     "NodeTreeInterfaceSocketVectorFactor2D",
     SOCK_VECTOR,
     PROP_FACTOR},
    {"NodeSocketVectorPercentage2D",
     "NodeTreeInterfaceSocketVectorPercentage2D",
     SOCK_VECTOR,
     PROP_PERCENTAGE},
    {"NodeSocketVectorTranslation2D",
     "NodeTreeInterfaceSocketVectorTranslation2D",
     SOCK_VECTOR,
     PROP_TRANSLATION},
    {"NodeSocketVectorDirection2D",
     "NodeTreeInterfaceSocketVectorDirection2D",
     SOCK_VECTOR,
     PROP_DIRECTION},
    {"NodeSocketVectorVelocity2D",
     "NodeTreeInterfaceSocketVectorVelocity2D",
     SOCK_VECTOR,
     PROP_VELOCITY},
    {"NodeSocketVectorAcceleration2D",
     "NodeTreeInterfaceSocketVectorAcceleration2D",
     SOCK_VECTOR,
     PROP_ACCELERATION},
    {"NodeSocketVectorEuler2D", "NodeTreeInterfaceSocketVectorEuler2D", SOCK_VECTOR, PROP_EULER},
    {"NodeSocketVectorXYZ2D", "NodeTreeInterfaceSocketVectorXYZ2D", SOCK_VECTOR, PROP_XYZ},
    {"NodeSocketVectorPixel2D", "NodeTreeInterfaceSocketVectorPixel2D", SOCK_VECTOR, PROP_PIXEL},

    {"NodeSocketVector4D", "NodeTreeInterfaceSocketVector4D", SOCK_VECTOR, PROP_NONE},
    {"NodeSocketVectorFactor4D",
     "NodeTreeInterfaceSocketVectorFactor4D",
     SOCK_VECTOR,
     PROP_FACTOR},
    {"NodeSocketVectorPercentage4D",
     "NodeTreeInterfaceSocketVectorPercentage4D",
     SOCK_VECTOR,
     PROP_PERCENTAGE},
    {"NodeSocketVectorTranslation4D",
     "NodeTreeInterfaceSocketVectorTranslation4D",
     SOCK_VECTOR,
     PROP_TRANSLATION},
    {"NodeSocketVectorDirection4D",
     "NodeTreeInterfaceSocketVectorDirection4D",
     SOCK_VECTOR,
     PROP_DIRECTION},
    {"NodeSocketVectorVelocity4D",
     "NodeTreeInterfaceSocketVectorVelocity4D",
     SOCK_VECTOR,
     PROP_VELOCITY},
    {"NodeSocketVectorAcceleration4D",
     "NodeTreeInterfaceSocketVectorAcceleration4D",
     SOCK_VECTOR,
     PROP_ACCELERATION},
    {"NodeSocketVectorEuler4D", "NodeTreeInterfaceSocketVectorEuler4D", SOCK_VECTOR, PROP_EULER},
    {"NodeSocketVectorXYZ4D", "NodeTreeInterfaceSocketVectorXYZ4D", SOCK_VECTOR, PROP_XYZ},
    {"NodeSocketVectorPixel4D", "NodeTreeInterfaceSocketVectorPixel4D", SOCK_VECTOR, PROP_PIXEL},

    /* 2D Integer Vector types. */
    {"NodeSocketIntVector2D", "NodeTreeInterfaceSocketIntVector2D", SOCK_INT_VECTOR, PROP_NONE},
    {"NodeSocketIntVectorUnsigned2D",
     "NodeTreeInterfaceSocketIntVectorUnsigned2D",
     SOCK_INT_VECTOR,
     PROP_UNSIGNED},
    {"NodeSocketIntVectorPercentage2D",
     "NodeTreeInterfaceSocketIntVectorPercentage2D",
     SOCK_INT_VECTOR,
     PROP_PERCENTAGE},
    {"NodeSocketIntVectorFactor2D",
     "NodeTreeInterfaceSocketIntVectorFactor2D",
     SOCK_INT_VECTOR,
     PROP_FACTOR},
    {"NodeSocketIntVectorPixel2D",
     "NodeTreeInterfaceSocketIntVectorPixel2D",
     SOCK_INT_VECTOR,
     PROP_PIXEL},

    /* 3D Integer Vector types. */
    {"NodeSocketIntVector3D", "NodeTreeInterfaceSocketIntVector3D", SOCK_INT_VECTOR, PROP_NONE},
    {"NodeSocketIntVectorUnsigned3D",
     "NodeTreeInterfaceSocketIntVectorUnsigned3D",
     SOCK_INT_VECTOR,
     PROP_UNSIGNED},
    {"NodeSocketIntVectorPercentage3D",
     "NodeTreeInterfaceSocketIntVectorPercentage3D",
     SOCK_INT_VECTOR,
     PROP_PERCENTAGE},
    {"NodeSocketIntVectorFactor3D",
     "NodeTreeInterfaceSocketIntVectorFactor3D",
     SOCK_INT_VECTOR,
     PROP_FACTOR},
    {"NodeSocketIntVectorPixel3D",
     "NodeTreeInterfaceSocketIntVectorPixel3D",
     SOCK_INT_VECTOR,
     PROP_PIXEL},

    {"NodeSocketRotation", "NodeTreeInterfaceSocketRotation", SOCK_ROTATION, PROP_NONE},
    {"NodeSocketMatrix", "NodeTreeInterfaceSocketMatrix", SOCK_MATRIX, PROP_NONE},

    {"NodeSocketColor", "NodeTreeInterfaceSocketColor", SOCK_RGBA, PROP_NONE},
    {"NodeSocketString", "NodeTreeInterfaceSocketString", SOCK_STRING, PROP_NONE},
    {"NodeSocketStringFilePath",
     "NodeTreeInterfaceSocketStringFilePath",
     SOCK_STRING,
     PROP_FILEPATH},
    {"NodeSocketShader", "NodeTreeInterfaceSocketShader", SOCK_SHADER, PROP_NONE},
    {"NodeSocketObject", "NodeTreeInterfaceSocketObject", SOCK_OBJECT, PROP_NONE},
    {"NodeSocketImage", "NodeTreeInterfaceSocketImage", SOCK_IMAGE, PROP_NONE},
    {"NodeSocketGeometry", "NodeTreeInterfaceSocketGeometry", SOCK_GEOMETRY, PROP_NONE},
    {"NodeSocketCollection", "NodeTreeInterfaceSocketCollection", SOCK_COLLECTION, PROP_NONE},
    {"NodeSocketTexture", "NodeTreeInterfaceSocketTexture", SOCK_TEXTURE, PROP_NONE},
    {"NodeSocketMaterial", "NodeTreeInterfaceSocketMaterial", SOCK_MATERIAL, PROP_NONE},
    {"NodeSocketMenu", "NodeTreeInterfaceSocketMenu", SOCK_MENU, PROP_NONE},
    {"NodeSocketBundle", "NodeTreeInterfaceSocketBundle", SOCK_BUNDLE, PROP_NONE},
    {"NodeSocketClosure", "NodeTreeInterfaceSocketClosure", SOCK_CLOSURE, PROP_NONE},
    {"NodeSocketFont", "NodeTreeInterfaceSocketFont", SOCK_FONT, PROP_NONE},
    {"NodeSocketScene", "NodeTreeInterfaceSocketScene", SOCK_SCENE, PROP_NONE},
    {"NodeSocketText", "NodeTreeInterfaceSocketText", SOCK_TEXT_ID, PROP_NONE},
    {"NodeSocketMask", "NodeTreeInterfaceSocketMask", SOCK_MASK, PROP_NONE},
    {"NodeSocketSound", "NodeTreeInterfaceSocketSound", SOCK_SOUND, PROP_NONE},
    {"NodeSocketColorRamp", "NodeTreeInterfaceSocketColorRamp", SOCK_COLOR_RAMP, PROP_NONE},
    {"NodeSocketCurve", "NodeTreeInterfaceSocketCurve", SOCK_CURVE, PROP_NONE},
    {"NodeSocketDynamic", "NodeTreeInterfaceSocketDynamic", SOCK_DYNAMIC, PROP_NONE},
};

static void rna_def_node_socket_color_ramp(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Color Ramp Node Socket", "Color ramp socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_COLOR);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueColorRamp", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "band");
  RNA_def_property_struct_type(prop, "ColorRamp");
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_ui_text(prop, "Default", "Color ramp used for an unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_color_ramp(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Color Ramp Node Socket Interface", "Color ramp socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueColorRamp", "socket_data");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "band");
  RNA_def_property_struct_type(prop, "ColorRamp");
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default", "Color ramp used for an unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_curve(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeSocketStandard");
  RNA_def_struct_ui_text(srna, "Curve Node Socket", "Curve mapping socket of a node");
  RNA_def_struct_ui_icon(srna, ICON_LINCURVE);
  RNA_def_struct_sdna(srna, "bNodeSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueCurve", "default_value");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "curve");
  RNA_def_property_struct_type(prop, "CurveMapping");
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_ui_text(prop, "Default", "Curve used for an unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeSocketStandard_value_update");
  RNA_def_property_flag(prop, PROP_CONTEXT_UPDATE);

  RNA_def_struct_sdna_from(srna, "bNodeSocket", nullptr);
}

static void rna_def_node_socket_interface_curve(BlenderRNA *brna, const char *identifier)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, identifier, "NodeTreeInterfaceSocket");
  RNA_def_struct_ui_text(srna, "Curve Node Socket Interface", "Curve mapping socket of a node");
  RNA_def_struct_sdna(srna, "bNodeTreeInterfaceSocket");

  RNA_def_struct_sdna_from(srna, "bNodeSocketValueCurve", "socket_data");

  prop = RNA_def_property(srna, "subtype", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "curve_subtype");
  RNA_def_property_enum_items(prop, rna_enum_node_socket_curve_subtype_items);
  RNA_def_property_enum_funcs(
      prop, nullptr, "rna_NodeTreeInterfaceSocket_curve_subtype_set", nullptr);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Subtype", "Kind of curve data accepted by this interface");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  prop = RNA_def_property(srna, "default_value", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "curve");
  RNA_def_property_struct_type(prop, "CurveMapping");
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Default", "Curve used for an unconnected socket");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_NodeTreeInterfaceItem_update");

  RNA_def_struct_sdna_from(srna, "bNodeTreeInterfaceSocket", nullptr);

  rna_def_node_tree_interface_socket_builtin(srna);
}

static void rna_def_node_socket_subtypes(BlenderRNA *brna)
{
  for (const bNodeSocketStaticTypeInfo &info : node_socket_subtypes) {
    const char *identifier = info.socket_identifier;

    switch (info.type) {
      case SOCK_FLOAT:
        rna_def_node_socket_float(brna, identifier, info.subtype);
        break;
      case SOCK_INT:
        rna_def_node_socket_int(brna, identifier, info.subtype);
        break;
      case SOCK_BOOLEAN:
        rna_def_node_socket_bool(brna, identifier);
        break;
      case SOCK_ROTATION:
        rna_def_node_socket_rotation(brna, identifier);
        break;
      case SOCK_MATRIX:
        rna_def_node_socket_matrix(brna, identifier);
        break;
      case SOCK_VECTOR:
        if (StringRef(identifier).endswith("2D")) {
          rna_def_node_socket_vector(brna, identifier, info.subtype, 2);
        }
        else if (StringRef(identifier).endswith("4D")) {
          rna_def_node_socket_vector(brna, identifier, info.subtype, 4);
        }
        else {
          rna_def_node_socket_vector(brna, identifier, info.subtype, 3);
        }
        break;
      case SOCK_INT_VECTOR:
        if (StringRef(identifier).endswith("2D")) {
          rna_def_node_socket_int_vector(brna, identifier, info.subtype, 2);
        }
        else {
          rna_def_node_socket_int_vector(brna, identifier, info.subtype, 3);
        }
        break;
      case SOCK_RGBA:
        rna_def_node_socket_color(brna, identifier);
        break;
      case SOCK_STRING:
        rna_def_node_socket_string(brna, identifier, info.subtype);
        break;
      case SOCK_SHADER:
        rna_def_node_socket_shader(brna, identifier);
        break;
      case SOCK_OBJECT:
        rna_def_node_socket_object(brna, identifier);
        break;
      case SOCK_IMAGE:
        rna_def_node_socket_image(brna, identifier);
        break;
      case SOCK_GEOMETRY:
        rna_def_node_socket_geometry(brna, identifier);
        break;
      case SOCK_COLLECTION:
        rna_def_node_socket_collection(brna, identifier);
        break;
      case SOCK_TEXTURE:
        rna_def_node_socket_texture(brna, identifier);
        break;
      case SOCK_MATERIAL:
        rna_def_node_socket_material(brna, identifier);
        break;
      case SOCK_MENU:
        rna_def_node_socket_menu(brna, identifier);
        break;
      case SOCK_BUNDLE:
        rna_def_node_socket_bundle(brna, identifier);
        break;
      case SOCK_CLOSURE:
        rna_def_node_socket_closure(brna, identifier);
        break;
      case SOCK_FONT:
        rna_def_node_socket_font(brna, identifier);
        break;
      case SOCK_SCENE:
        rna_def_node_socket_scene(brna, identifier);
        break;
      case SOCK_TEXT_ID:
        rna_def_node_socket_text(brna, identifier);
        break;
      case SOCK_MASK:
        rna_def_node_socket_mask(brna, identifier);
        break;
      case SOCK_SOUND:
        rna_def_node_socket_sound(brna, identifier);
        break;
      case SOCK_COLOR_RAMP:
        rna_def_node_socket_color_ramp(brna, identifier);
        break;
      case SOCK_CURVE:
        rna_def_node_socket_curve(brna, identifier);
        break;
      case SOCK_DYNAMIC:
        rna_def_node_socket_dynamic(brna, identifier);
        break;

      case SOCK_CUSTOM:
        break;
    }
  }

  rna_def_node_socket_virtual(brna, "NodeSocketVirtual");
  rna_def_node_socket_task_exec(brna, "NodeSocketTaskExec");
  StructRNA *settings = RNA_def_struct(brna, "NodeSocketTaskSettings", "NodeSocket");
  RNA_def_struct_ui_text(settings, "Settings", "Typed parameters for Task actions");
  RNA_def_struct_ui_icon(settings, ICON_PREFERENCES);
  RNA_def_struct_sdna(settings, "bNodeSocket");
}

void rna_def_node_socket_interface_subtypes(BlenderRNA *brna)
{
  /* NOTE: interface items are defined outside this file.
   * The subtypes must be defined after the base type, so this function
   * is called from the interface rna file to ensure correct order. */

  for (const bNodeSocketStaticTypeInfo &info : node_socket_subtypes) {
    const char *identifier = info.interface_identifier;

    switch (info.type) {
      case SOCK_FLOAT:
        rna_def_node_socket_interface_float(brna, identifier, info.subtype);
        break;
      case SOCK_INT:
        rna_def_node_socket_interface_int(brna, identifier, info.subtype);
        break;
      case SOCK_BOOLEAN:
        rna_def_node_socket_interface_bool(brna, identifier);
        break;
      case SOCK_ROTATION:
        rna_def_node_socket_interface_rotation(brna, identifier);
        break;
      case SOCK_MATRIX:
        rna_def_node_socket_interface_matrix(brna, identifier);
        break;
      case SOCK_VECTOR:
        if (StringRef(identifier).endswith("2D")) {
          rna_def_node_socket_interface_vector(brna, identifier, info.subtype, 2);
        }
        else if (StringRef(identifier).endswith("4D")) {
          rna_def_node_socket_interface_vector(brna, identifier, info.subtype, 4);
        }
        else {
          rna_def_node_socket_interface_vector(brna, identifier, info.subtype, 3);
        }
        break;
      case SOCK_INT_VECTOR:
        if (StringRef(identifier).endswith("2D")) {
          rna_def_node_socket_interface_int_vector(brna, identifier, info.subtype, 2);
        }
        else {
          rna_def_node_socket_interface_int_vector(brna, identifier, info.subtype, 3);
        }
        break;
      case SOCK_RGBA:
        rna_def_node_socket_interface_color(brna, identifier);
        break;
      case SOCK_STRING:
        rna_def_node_socket_interface_string(brna, identifier, info.subtype);
        break;
      case SOCK_MENU:
        rna_def_node_socket_interface_menu(brna, identifier);
        break;
      case SOCK_SHADER:
        rna_def_node_socket_interface_shader(brna, identifier);
        break;
      case SOCK_OBJECT:
        rna_def_node_socket_interface_object(brna, identifier);
        break;
      case SOCK_IMAGE:
        rna_def_node_socket_interface_image(brna, identifier);
        break;
      case SOCK_GEOMETRY:
        rna_def_node_socket_interface_geometry(brna, identifier);
        break;
      case SOCK_COLLECTION:
        rna_def_node_socket_interface_collection(brna, identifier);
        break;
      case SOCK_TEXTURE:
        rna_def_node_socket_interface_texture(brna, identifier);
        break;
      case SOCK_MATERIAL:
        rna_def_node_socket_interface_material(brna, identifier);
        break;
      case SOCK_BUNDLE:
        rna_def_node_socket_interface_bundle(brna, identifier);
        break;
      case SOCK_CLOSURE:
        rna_def_node_socket_interface_closure(brna, identifier);
        break;
      case SOCK_FONT:
        rna_def_node_socket_interface_font(brna, identifier);
        break;
      case SOCK_SCENE:
        rna_def_node_socket_interface_scene(brna, identifier);
        break;
      case SOCK_TEXT_ID:
        rna_def_node_socket_interface_text(brna, identifier);
        break;
      case SOCK_MASK:
        rna_def_node_socket_interface_mask(brna, identifier);
        break;
      case SOCK_SOUND:
        rna_def_node_socket_interface_sound(brna, identifier);
        break;
      case SOCK_COLOR_RAMP:
        rna_def_node_socket_interface_color_ramp(brna, identifier);
        break;
      case SOCK_CURVE:
        rna_def_node_socket_interface_curve(brna, identifier);
        break;
      case SOCK_DYNAMIC:
        rna_def_node_socket_interface_dynamic(brna, identifier);
        break;

      case SOCK_CUSTOM:
        break;
    }
  }
}

void RNA_def_node_socket_subtypes(BlenderRNA *brna)
{
  rna_def_node_socket(brna);

  rna_def_node_socket_standard(brna);
  rna_def_node_socket_subtypes(brna);
}

}  // namespace blender

#endif
