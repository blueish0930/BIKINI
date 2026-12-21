/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include <algorithm>
#include <cctype>
#include <map>
#include "BKE_global.hh"
#include "BKE_idprop.hh"
#include "BKE_constraint.h"
#include "DNA_constraint_types.h"
#include "BKE_main.hh"
#include "DNA_scene_types.h"
#include <memory>
#include <mutex>
#include <vector>
#include "BLI_string.hh"
#include "BKE_context.hh"
#include "BKE_lib_id.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_tree_update.hh"
#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "RNA_access.hh"
#include "RNA_prototypes.hh"
#include "RNA_enum_types.hh"
#include "UI_interface_layout.hh"
#include "UI_interface_c.hh"
#include "UI_resources.hh"
#include "WM_api.hh"
#include "WM_types.hh"
#include "node_task_util.hh"
#include "ED_node.hh"

namespace blender::nodes::node_task_settings_cc {
NODE_STORAGE_FUNCS(NodeTaskSettings)

static const char *io_ops[2][7] = {
  {"export_scene.gltf", "export_scene.fbx", "wm.obj_export", "wm.usd_export",
   "wm.alembic_export", "wm.stl_export", "wm.ply_export"},
  {"import_scene.gltf", "wm.fbx_import", "wm.obj_import", "wm.usd_import",
   "wm.alembic_import", "wm.stl_import", "wm.ply_import"},
};
static const char *operator_id(const NodeTaskSettings &storage)
{
  if (ELEM(storage.target, 2, 3)) {
    return io_ops[storage.target - 2][std::clamp(storage.file_format, 0, 6)];
  }
  return storage.operator_id;
}
static StructRNA *schema(const NodeTaskSettings &storage)
{
  if (storage.target == 4) {
    return RNA_RenderSettings;
  }
  if (storage.target == 5) {
    /* Bake options share the same RNA as bpy.ops.object.bake. */
    wmOperatorType *ot = WM_operatortype_find("OBJECT_OT_bake", true);
    return ot ? ot->srna : nullptr;
  }
  char idname[128];
  WM_operator_bl_idname(idname, operator_id(storage));
  wmOperatorType *ot = WM_operatortype_find(idname, true);
  return ot ? ot->srna : nullptr;
}
/* Menu sockets use the enum name as the Python identifier. Keep the RNA identifier there,
 * and let the common Task socket renderer translate the human display text. Own all strings
 * because Python operators may be unregistered and registered again. */
static const EnumPropertyItem *socket_enum_items(PointerRNA &ptr, PropertyRNA &prop)
{
  static std::mutex mutex;
  struct OwnedItems {
    std::vector<std::string> strings;
    std::unique_ptr<EnumPropertyItem[]> items;
  };
  static std::map<std::string, std::unique_ptr<OwnedItems>> cache;
  const EnumPropertyItem *items = nullptr;
  int count = 0;
  bool free_items = false;
  RNA_property_enum_items_ex(nullptr, &ptr, &prop, true, &items, &count, &free_items);
  if (items == nullptr || count <= 0) {
    if (free_items && items != nullptr) {
      MEM_delete(items);
    }
    return nullptr;
  }
  Vector<EnumPropertyItem> valid_items;
  valid_items.reserve(count);
  for (int i = 0; i < count; i++) {
    if (items[i].identifier != nullptr && items[i].identifier[0] != '\0') {
      valid_items.append(items[i]);
    }
  }
  if (valid_items.is_empty()) {
    if (free_items) {
      MEM_delete(items);
    }
    return nullptr;
  }
  std::string key = RNA_struct_identifier(ptr.type);
  key += ":";
  key += RNA_property_identifier(&prop);
  for (const EnumPropertyItem &it : valid_items) {
    key += ":" + std::string(it.identifier) + "=" + std::to_string(it.value);
  }
  std::lock_guard lock(mutex);
  auto &owned = cache[key];
  if (!owned) {
    owned = std::make_unique<OwnedItems>();
    owned->strings.reserve(valid_items.size() * 2);
    owned->items = std::make_unique<EnumPropertyItem[]>(valid_items.size() + 1);
    for (int i = 0; i < valid_items.size(); i++) {
      EnumPropertyItem &item = owned->items[i];
      item = valid_items[i];
      owned->strings.emplace_back(valid_items[i].identifier);
      item.identifier = owned->strings.back().c_str();
      item.name = item.identifier;
      if (RNA_property_flag(&prop) & PROP_ENUM_FLAG) item.value = i;
      const char *item_desc = (valid_items[i].description && valid_items[i].description[0] != '\0') ?
                                  valid_items[i].description :
                                  (valid_items[i].name && valid_items[i].name[0] != '\0' ?
                                       valid_items[i].name :
                                       valid_items[i].identifier);
      owned->strings.emplace_back(item_desc);
      item.description = owned->strings.back().c_str();
    }
    owned->items[valid_items.size()] = {0, nullptr, 0, nullptr, nullptr};
  }
  if (free_items) {
    MEM_delete(items);
  }
  return owned->items.get();
}
static bool excluded(const PropertyRNA &prop, const bool own_file_path)
{
  const char *id = RNA_property_identifier(const_cast<PropertyRNA *>(&prop));
  return STREQ(id, "rna_type") ||
      (own_file_path && (STREQ(id, "filepath") || STREQ(id, "directory") || STREQ(id, "filename"))) || STREQ(id, "files") || STREQ(id, "filter_glob") ||
      STREQ(id, "check_existing") || STREQ(id, "sort_method") || STREQ(id, "display_type") ||
      STRPREFIX(id, "filter_") || STRPREFIX(id, "show_region_") ||
      !(RNA_property_flag(const_cast<PropertyRNA *>(&prop)) & PROP_EDITABLE) ||
      (RNA_property_flag(const_cast<PropertyRNA *>(&prop)) & PROP_HIDDEN);
}
static std::vector<std::string> parameter_panel_path(const NodeTaskSettings &storage,
                                                     StructRNA &type,
                                                     const StringRef id)
{
  auto has = [&](const char *word) { return id.find(word) != StringRef::not_found; };
  if (storage.target == 6) return {RNA_struct_ui_name(&type)};
  if (storage.target == 0) {
    const StringRef schema_id = RNA_struct_identifier(&type);
    if (schema_id == "BevelModifier") {
      if (has("profile")) return {"Bevel", "Profile"};
      if (has("miter") || has("overlap") || has("spread") || has("loop_slide")) return {"Bevel", "Geometry"};
      if (has("normal") || has("seam") || has("sharp") || has("strength") || has("material")) return {"Bevel", "Shading"};
      return {"Bevel"};
    }
    if (schema_id == "SubsurfModifier") {
      if (id == "subdivision_type" || id == "levels" || id == "render_levels") return {"Subdivision"};
      return {"Subdivision", "Advanced"};
    }
    return {RNA_struct_ui_name(&type)};
  }
  if (ELEM(storage.target, 2, 3)) {
    if (has("draco") || has("gltfpack") || has("ktx") || has("compression")) return {"Compression"};
    if (has("anim") || has("frame") || has("nla") || has("action")) return {"Animation"};
    if (has("morph") || has("shape")) return {"Animation", "Shape Keys"};
    if (has("material") || has("texture") || has("image")) return {"Materials", "Textures"};
    if (has("mesh") || has("normal") || has("tangent") || has("texcoord") || has("color") || has("attribute")) return {"Geometry", "Attributes"};
    if (has("axis") || has("scale") || has("transform")) return {"Transform"};
    if (has("selection") || has("visible") || has("collection") || has("active") || has("object")) return {"Include"};
    return {"General"};
  }
  if (storage.target == 4) {
    const StringRef schema_id = RNA_struct_identifier(&type);
    if (&type == RNA_ImageFormatSettings) return {"Output", "File Format"};
    if (has("resolution") || has("pixel_aspect") || id == "fps" || id == "fps_base") return {"Output", "Resolution"};
    if (has("filepath") || has("file_extension") || has("overwrite") || has("placeholder")) return {"Output", "Files"};
    if (has("denois")) return {"Sampling", has("preview") ? "Viewport Denoising" : "Render Denoising"};
    if (has("sample") || has("adaptive") || has("seed")) return {"Sampling", has("preview") ? "Viewport" : "Render"};
    if (has("bounce") || has("caustic") || has("transparent") || has("clamp")) return {"Light Paths"};
    if (has("film") || has("filter")) return {"Film"};
    if (has("motion") || has("shutter")) return {"Motion Blur"};
    if (id == "device" || id == "feature_set" || id == "shading_system") return {"Device"};
    if (has("simplify")) return {"Performance", "Simplify"};
    if (has("thread") || has("tile") || has("persistent") || has("spatial") || has("bvh")) return {"Performance"};
    if (has("composit") || has("sequenc")) return {"Post Processing"};
    if (has("stamp")) return {"Output", "Metadata"};
    if (schema_id == "CyclesRenderSettings") return {"Advanced", "Cycles"};
    return {"Advanced", "Render Options"};
  }
  return {"Parameters"};
}
static void reflect(NodeDeclarationBuilder &b, StructRNA &type, const char *prefix,
                    int &panel_index, std::map<std::string, PanelDeclarationBuilder *> &panels)
{
  PointerRNA ptr = RNA_pointer_create_discrete(nullptr, &type, nullptr);
  bool own_properties = false;
  if (RNA_struct_is_a(&type, RNA_OperatorProperties)) {
    if (wmOperatorType *ot = WM_operatortype_find(RNA_struct_identifier(&type), true)) {
      ptr = WM_operator_properties_create_ptr(ot);
      own_properties = true;
    }
  }
  else if (Scene *scene = G_MAIN ? G_MAIN->scenes.first() : nullptr) {
    if (&type == RNA_RenderSettings) ptr = RNA_pointer_create_discrete(&scene->id, &type, &scene->r);
    else if (&type == RNA_ImageFormatSettings) ptr = RNA_pointer_create_discrete(&scene->id, &type, &scene->r.im_format);
    else if (STREQ(RNA_struct_identifier(&type), "CyclesRenderSettings")) {
      PointerRNA scene_ptr = RNA_id_pointer_create(&scene->id);
      ptr = RNA_pointer_get(&scene_ptr, "cycles");
    }
  }
  DeclarationListBuilder *group = &b;
  const auto &storage = node_storage(*b.node_or_null());
  if (storage.target == 0 && b.node_or_null()->id) {
    Object *object = reinterpret_cast<Object *>(b.node_or_null()->id);
    if (ModifierData *modifier = object->modifiers.first()) {
      ptr = RNA_pointer_create_discrete(&object->id, RNA_Modifier, modifier);
    }
  }
  if (storage.target == 6 && b.node_or_null()->id) {
    Object *object = reinterpret_cast<Object *>(b.node_or_null()->id);
    if (bConstraint *constraint = object->constraints.first()) ptr=RNA_pointer_create_discrete(&object->id,RNA_Constraint,constraint);
  }
  RNA_STRUCT_BEGIN (&ptr, prop) {
    if (excluded(*prop, !ELEM(node_storage(*b.node_or_null()).target, 1, 5)) || (&type == RNA_RenderSettings && STREQ(RNA_property_identifier(prop), "engine"))) {
      continue;
    }
    const PropertyType ptype = RNA_property_type(prop);
    if (ptype == PROP_COLLECTION || ptype == PROP_POINTER) {
      /* ID pointers are supported; nested runtime/collection state belongs to the operator. */
      if (ptype != PROP_POINTER) continue;
      StructRNA *idtype = RNA_property_pointer_type(&ptr, prop);
      if (!RNA_struct_is_ID(idtype)) continue;
    }
    const char *raw_id = RNA_property_identifier(prop);
    if (storage.target==6 && ELEM(StringRef(raw_id),"name","type","influence","mute","active","is_override_data")) continue;
    /* Keep implementation/debug switches and dormant legacy output codecs out of
     * the artist-facing render schema. Common settings remain directly wireable. */
    if (storage.target == 4 && (STRPREFIX(raw_id, "debug_") ||
        STRPREFIX(raw_id, "preview_pixel_size") || STRPREFIX(raw_id, "ffmpeg") ||
        STRPREFIX(raw_id, "bake_") || STRPREFIX(raw_id, "use_bake") ||
        STREQ(raw_id, "metadata_input"))) continue;
    if (storage.target == 0 && ELEM(StringRef(raw_id), "name", "type", "show_viewport", "show_render", "show_expanded", "show_in_editmode", "show_on_cage", "is_active", "use_apply_on_spline")) continue;
    const char *raw_label = RNA_property_ui_name(prop);
    const char *raw_desc = RNA_property_ui_description(prop);
    const std::string id = std::string(prefix) + (raw_id ? raw_id : "");
    const std::string label = (raw_label && raw_label[0] != '\0') ? raw_label : (raw_id ? raw_id : "");
    std::string description = raw_desc ? raw_desc : "";
    if (description.empty()) description = "Value assigned to this parameter when the task executes";
    const char *context = RNA_property_translation_context(prop);
    const int len = RNA_property_array_length(&ptr, prop);
    auto prepare = [&]() {
      group = &b;
      std::string key;
      const auto path = parameter_panel_path(storage, type, raw_id);
      for (int depth = 0; depth < int(path.size()); depth++) {
        key += "/" + path[depth];
        auto found = panels.find(key);
        if (found == panels.end()) {
          auto &panel = group->add_panel(UString(path[depth]), panel_index++)
                            .default_closed(depth > 0 || !panels.empty())
                            .description(path[depth] + " settings");
          panels[key] = &panel;
          group = &panel;
        }
        else group = found->second;
      }
    };
    /* Scalar arrays stay exact: expose each component instead of silently dropping
     * 2D/4D/int/bool arrays or interpreting arbitrary float arrays as colors. */
    if (len) {
      if (ptype == PROP_FLOAT && len >= 2 && len <= 4) {
        prepare();
        float4 value(0.0f);
        if (ELEM(storage.target, 0, 6)) RNA_property_float_get_array(&ptr, prop, value);
        else RNA_property_float_get_default_array(&ptr, prop, value);
        group->add_input<decl::Vector>(UString(label), UString(id)).dimensions(len)
            .default_value(value).subtype(RNA_property_subtype(prop))
            .description(description).translation_context(context);
        continue;
      }
      if (ptype == PROP_INT && len >= 2 && len <= 3) {
        prepare();
        int3 value(0);
        if (ELEM(storage.target, 0, 6)) RNA_property_int_get_array(&ptr, prop, value);
        else RNA_property_int_get_default_array(&ptr, prop, value);
        group->add_input<decl::IntVector>(UString(label), UString(id)).dimensions(len)
            .default_value(value).description(description).translation_context(context);
        continue;
      }
      if (!ELEM(ptype, PROP_BOOLEAN, PROP_INT, PROP_FLOAT)) continue;
      for (int i = 0; i < len; i++) {
        prepare();
        const UString sid(id + "[" + std::to_string(i) + "]");
        const UString name(label + " " + std::to_string(i + 1));
        if (ptype == PROP_BOOLEAN) {
          group->add_input<decl::Bool>(name, sid)
              .default_value((ELEM(storage.target, 0, 6) ? RNA_property_boolean_get_index(&ptr, prop, i) : RNA_property_boolean_get_default_index(&ptr, prop, i))).description(description).translation_context(context);
        }
        else if (ptype == PROP_INT) {
          int min, max; RNA_property_int_range(&ptr, prop, &min, &max);
          group->add_input<decl::Int>(name, sid).min(min).max(max)
              .default_value((ELEM(storage.target, 0, 6) ? RNA_property_int_get_index(&ptr, prop, i) : RNA_property_int_get_default_index(&ptr, prop, i))).description(description).translation_context(context);
        }
        else {
          float min, max; RNA_property_float_range(&ptr, prop, &min, &max);
          group->add_input<decl::Float>(name, sid).min(min).max(max)
              .default_value((ELEM(storage.target, 0, 6) ? RNA_property_float_get_index(&ptr, prop, i) : RNA_property_float_get_default_index(&ptr, prop, i))).description(description).translation_context(context);
        }
      }
      continue;
    }
    prepare();
    if (ptype == PROP_BOOLEAN) {
      group->add_input<decl::Bool>(UString(label), UString(id))
          .default_value((ELEM(storage.target, 0, 6) ? RNA_property_boolean_get(&ptr, prop) : RNA_property_boolean_get_default(&ptr, prop))).description(description).translation_context(context);
    }
    else if (ptype == PROP_INT) {
      int min, max; RNA_property_int_range(&ptr, prop, &min, &max);
      group->add_input<decl::Int>(UString(label), UString(id)).min(min).max(max)
          .default_value((ELEM(storage.target, 0, 6) ? RNA_property_int_get(&ptr, prop) : RNA_property_int_get_default(&ptr, prop))).description(description).translation_context(context);
    }
    else if (ptype == PROP_FLOAT) {
      float min, max; RNA_property_float_range(&ptr, prop, &min, &max);
      auto &socket = group->add_input<decl::Float>(UString(label), UString(id)).min(min).max(max)
          .default_value((ELEM(storage.target, 0, 6) ? RNA_property_float_get(&ptr, prop) : RNA_property_float_get_default(&ptr, prop)))
          .subtype(RNA_property_subtype(prop)).description(description).translation_context(context);
      if (storage.target == 0 && STREQ(RNA_struct_identifier(&type), "BevelModifier")) {
        if (id == "width") socket.usage_by_menu("offset_type"_ustr, {0, 1, 2, 4});
        if (id == "width_pct") socket.usage_by_menu("offset_type"_ustr, 3);
      }
    }
    else if (ptype == PROP_STRING) {
      char *value = (ELEM(storage.target, 0, 6) ? RNA_property_string_get_alloc : RNA_property_string_get_default_alloc)(&ptr, prop, std::nullopt, nullptr);
      group->add_input<decl::String>(UString(label), UString(id)).default_value(value ? value : "")
          .subtype(RNA_property_subtype(prop)).description(description).translation_context(context);
      MEM_SAFE_DELETE(value);
    }
    else if (ptype == PROP_ENUM) {
      const EnumPropertyItem *items = socket_enum_items(ptr, *prop);
      if (items && items[0].identifier) {
        group->add_input<decl::Menu>(UString(label), UString(id)).static_items(items)
            .default_value([&]() {
              const int value = (ELEM(storage.target, 0, 6) ? RNA_property_enum_get(&ptr, prop) : RNA_property_enum_get_default(&ptr, prop));
              const bool flags = RNA_property_flag(prop) & PROP_ENUM_FLAG;
              int bits = 0;
              if (flags) {
                const EnumPropertyItem *original = nullptr;
                int num = 0;
                bool free_items = false;
                RNA_property_enum_items_ex(nullptr, &ptr, prop, true, &original, &num, &free_items);
                if (original != nullptr) {
                  for (int i = 0; i < num && i < 31; i++) {
                    if (value & original[i].value) bits |= 1 << i;
                  }
                }
                if (free_items && original != nullptr) MEM_delete(original);
              }
              return MenuValue(flags ? bits : value, flags);
            }())
            .multi_selection(RNA_property_flag(prop) & PROP_ENUM_FLAG).description(description).translation_context(context);
      }
    }
    else if (ptype == PROP_POINTER) {
      StructRNA *idtype = RNA_property_pointer_type(&ptr, prop);
      eNodeSocketDatatype socket_type;
      if (RNA_struct_is_a(idtype, RNA_Object)) socket_type = SOCK_OBJECT;
      else if (RNA_struct_is_a(idtype, RNA_Collection)) socket_type = SOCK_COLLECTION;
      else if (RNA_struct_is_a(idtype, RNA_Material)) socket_type = SOCK_MATERIAL;
      else if (RNA_struct_is_a(idtype, RNA_Image)) socket_type = SOCK_IMAGE;
      else if (RNA_struct_is_a(idtype, RNA_Text)) socket_type = SOCK_TEXT_ID;
      else continue;
      group->add_input(socket_type, UString(label), UString(id)).description(description).translation_context(context);
    }
  }
  RNA_STRUCT_END;
  if (storage.target == 0 && STREQ(RNA_struct_identifier(&type), "BevelModifier")) {
    auto found = panels.find("/Bevel/Profile");
    if (found != panels.end()) {
      found->second->add_input<decl::Curve>("Custom Profile"_ustr, "custom_profile"_ustr)
          .subtype(NODE_SOCKET_CURVE_FLOAT)
          .description("Curve mapping used as the custom bevel profile when Profile Type is Custom");
    }
  }
  if (own_properties) WM_operator_properties_free(&ptr);
}
static void declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.add_output<decl::Custom>("Settings"_ustr).idname("NodeSocketTaskSettings"_ustr).description("Typed settings for the connected task action");
  b.add_default_layout();
  const bNode *node = b.node_or_null();
  if (!node || !node->storage) return;
  const auto &storage = node_storage(*node);
  if (storage.target == 6) {
    Object *object=reinterpret_cast<Object *>(node->id);
    if (bConstraint *constraint=object ? object->constraints.first() : nullptr) {
      PointerRNA ptr=RNA_pointer_create_discrete(&object->id,RNA_Constraint,constraint);
      int index=0;std::map<std::string,PanelDeclarationBuilder *> panels;
      reflect(b,*ptr.type,"",index,panels);
    }
    return;
  }
  if (storage.target == 0) {
    Object *object = reinterpret_cast<Object *>(node->id);
    if (ModifierData *modifier = object ? object->modifiers.first() : nullptr) {
      PointerRNA ptr = RNA_pointer_create_discrete(&object->id, RNA_Modifier, modifier);
      int index = 0;
      std::map<std::string, PanelDeclarationBuilder *> panels;
      reflect(b, *ptr.type, "", index, panels);
    }
    return;
  }
  StructRNA *type = schema(storage);
  if (storage.target == 1) {
    /* Keep the last registered schema while the editable operator name is incomplete
     * or not registered yet. Skipping socket updates with a shorter declaration leaves
     * dangling socket declarations in usage inference and can crash the editor. */
    bNode &editable_node = *const_cast<bNode *>(node);
    IDProperty *saved = editable_node.prop ?
        IDP_GetPropertyFromGroup(editable_node.prop, "_task_operator_schema") : nullptr;
    if (type) {
      if (!editable_node.prop) editable_node.prop = IDP_New(IDP_GROUP, nullptr, "properties");
      if (saved && saved->type == IDP_STRING) IDP_AssignString(saved, RNA_struct_identifier(type));
      else if (!saved) IDP_AddToGroup(editable_node.prop,
          IDP_NewString(RNA_struct_identifier(type), "_task_operator_schema"));
    }
    else if (saved && saved->type == IDP_STRING) {
      if (wmOperatorType *previous = WM_operatortype_find(IDP_string_get(saved), true)) type = previous->srna;
    }
  }
  if (type) {
    int index = 0;
    std::map<std::string, PanelDeclarationBuilder *> panels;
    reflect(b, *type, "", index, panels);
    if (storage.target == 4) reflect(b, *RNA_ImageFormatSettings, "image_settings.", index, panels);
    if (storage.target == 4) {
      if (STREQ(storage.render_engine, "CYCLES") && G_MAIN && G_MAIN->scenes.first()) {
        PointerRNA scene_ptr = RNA_id_pointer_create(&G_MAIN->scenes.first()->id);
        if (RNA_struct_find_property(&scene_ptr, "cycles")) {
          PointerRNA cycles = RNA_pointer_get(&scene_ptr, "cycles");
          if (cycles.type) reflect(b, *cycles.type, "cycles.", index, panels);
        }
      }
    }
  }
  else {
    /* Missing optional import/export add-ons must not discard saved parameter values/links. */
    if (storage.target != 1) b.declaration().skip_updating_sockets = true;
  }
}
static void init(bNodeTree *, bNode *node)
{
  node->storage = MEM_new<NodeTaskSettings>(__func__);
  node->custom1 = eModifierType_Subsurf;
  node->width = 360;
}
static void init_api(const bContext *C, PointerRNA *ptr)
{
  bNode &node = *ptr->data_as<bNode>();
  task_modifier_settings_ensure(*CTX_data_main(C), node);
  id_us_min(node.id);
}
static void copy(bNodeTree *, bNode *dst, const bNode *src)
{
  dst->storage = MEM_new<NodeTaskSettings>(__func__, dna::shallow_copy(node_storage(*src)));
  if (src->id) {
    dst->id = BKE_id_copy(G_MAIN, src->id);
    if (dst->id) id_us_min(dst->id);
  }
}
static void free(bNode *node) { MEM_delete(static_cast<NodeTaskSettings *>(node->storage)); }
static void layout(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  const auto &storage = node_storage(*ptr->data_as<bNode>());
  layout.prop(ptr, "target", UI_ITEM_NONE, "", ICON_NONE);
  if (storage.target == 6) {layout.prop(ptr,"constraint_type",UI_ITEM_NONE,"",ICON_NONE);return;}
  if (storage.target == 0) {
    layout.prop(ptr, "modifier_type", UI_ITEM_NONE, "", ICON_NONE);
    return;
  }
  if (ELEM(storage.target, 2, 3)) layout.prop(ptr, "file_format", UI_ITEM_NONE, "", ICON_NONE);
  else if (storage.target == 1) ed::space_node::node_task_add_string_search_button(
      *ptr->data_as<bNode>(), *ptr, "operator_id", "operator_id", layout, IFACE_("Operator"));
  else if (storage.target == 4) layout.prop(ptr, "render_engine", UI_ITEM_NONE, "", ICON_NONE);
  if (!schema(storage)) layout.label(IFACE_("Register the target operator to display its parameters"), ICON_INFO);
}
static std::string menu_id(const bNode &node, const char *name)
{
  const bNodeSocket *sock = bke::node_find_socket(node, SOCK_IN, UString(name));
  if (!sock) return "";
  const auto *value = sock->default_value_typed<bNodeSocketValueMenu>();
  if (value && value->enum_items) {
    for (const auto &item : value->enum_items->items) {
      if (item.identifier == value->value) return item.name;
    }
  }
  return "";
}
static void bind(bNode &settings, const bNode &action, Main &bmain)
{
  auto &storage = node_storage(settings);
  if (STREQ(action.idname,"TaskNodeModifyConstraints")) {
    storage.target=6;task_constraint_settings_ensure(bmain,settings);
  }
  else if (STREQ(action.idname, "TaskNodeModifyModifiers")) {
    storage.target = 0;
    const std::string id = menu_id(action, "Modifier Type");
    int value;
    if (RNA_enum_value_from_id(rna_enum_object_modifier_type_items, id.c_str(), &value)) settings.custom1 = value;
    task_modifier_settings_ensure(bmain, settings);
  }
  else if (STREQ(action.idname, "TaskNodeRunOperator")) {
    storage.target = 1;
    if (const bNodeSocket *socket = bke::node_find_socket(action, SOCK_IN, "Operator"_ustr)) {
      STRNCPY(storage.operator_id, socket->default_value_typed<bNodeSocketValueString>()->value);
    }
  }
  else if (STREQ(action.idname, "TaskNodeRender")) {
    storage.target = 4;
    const std::string engine = menu_id(action, "Engine");
    if (!engine.empty()) STRNCPY(storage.render_engine, engine.c_str());
  }
  else if (STREQ(action.idname, "TaskNodeBakeTexture")) {
    storage.target = 5;
  }
  else {
    storage.target = STREQ(action.idname, "TaskNodeImportAsset") ? 3 : 2;
    std::string format = menu_id(action, "Format");
    if (format == "AUTO") {
      if (const bNodeSocket *path_socket = bke::node_find_socket(action, SOCK_IN, "File Path"_ustr)) {
        std::string path = path_socket->default_value_typed<bNodeSocketValueString>()->value;
        const size_t dot = path.find_last_of('.');
        if (dot != std::string::npos) {
          std::string extension = path.substr(dot + 1);
          for (char &ch : extension) ch = std::toupper(static_cast<unsigned char>(ch));
          if (extension == "GLB") extension = "GLTF";
          if (extension == "USDA" || extension == "USDC") extension = "USD";
          if (extension == "ABC") extension = "ALEMBIC";
          format = extension;
        }
      }
    }
    const char *formats[] = {"GLTF", "FBX", "OBJ", "USD", "ALEMBIC", "STL", "PLY"};
    for (int i = 0; i < 7; i++) if (format == formats[i]) storage.file_format = i;
  }
}
static void search(GatherLinkSearchOpParams &params)
{
  const bNodeSocket &socket = params.other_socket();
  const bNode &action = socket.owner_node();
  const bool is_settings_socket = STREQ(socket.idname, "NodeSocketTaskSettings");
  if (socket.in_out == SOCK_IN && is_settings_socket &&
      ELEM(StringRef(action.idname), "TaskNodeModifyModifiers", "TaskNodeRunOperator",
           "TaskNodeImportAsset", "TaskNodeExportAsset", "TaskNodeRender", "TaskNodeBakeTexture", "TaskNodeModifyConstraints")) {
    params.add_item_full_name(IFACE_("Settings"), [](LinkSearchOpParams &params) {
      bNode &node = params.add_node("TaskNodeSettings"_ustr);
      task_settings_bind(*CTX_data_main(&params.C), node, params.node);
      BKE_ntree_update_tag_node_property(&params.node_tree, &node);
      params.update_and_connect_available_socket(node, "Settings"_ustr);
    }, 100);
  }
  else search_link_ops_for_basic_node(params);
}
static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSettings"_ustr);
  ntype.ui_name = "Settings";
  ntype.ui_description = "Configure typed settings for modifiers, constraints, operators, import, export, rendering, or baking.";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = declare;
  ntype.initfunc = init;
  ntype.initfunc_api = init_api;
  ntype.copyfunc = copy;
  ntype.draw_buttons = layout;
  ntype.gather_link_search_ops = search;
  bke::node_type_storage(ntype, "NodeTaskSettings", free, copy);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)
}  // namespace blender::nodes::node_task_settings_cc

namespace blender {
void task_constraint_settings_ensure(Main &bmain, bNode &node)
{
  if (!node.storage || static_cast<NodeTaskSettings *>(node.storage)->target!=6) return;
  task_modifier_settings_ensure(bmain,node);
  IDProperty *type=node.prop ? IDP_GetPropertyFromGroup(node.prop,"_task_constraint_type") : nullptr;
  const int code=type && type->type==IDP_INT ? IDP_int_get(type) : CONSTRAINT_TYPE_TRANSLIKE;
  Object *object=reinterpret_cast<Object *>(node.id);
  bConstraint *constraint=object->constraints.first();
  if (!constraint || constraint->type!=code) {
    BKE_constraints_free(&object->constraints);
    BKE_constraint_add_for_object(object,"Task Constraint Settings",eBConstraint_Types(code));
  }
}
void task_settings_bind(Main &bmain, bNode &settings, const bNode &action)
{
  nodes::node_task_settings_cc::bind(settings, action, bmain);
}
}  // namespace blender
