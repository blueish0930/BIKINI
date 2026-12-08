/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include "BLI_listbase.hh"
#include "BLI_string_utf8.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_idprop.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_modifier.hh"
#include "BKE_object.hh"
#include "BKE_screen.hh"
#include "DNA_modifier_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"
#include "RNA_access.hh"
#include "RNA_prototypes.hh"
#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"
#include "node_task_util.hh"

namespace blender {
void task_modifier_settings_ensure(Main &bmain, bNode &node)
{
  Object *object = reinterpret_cast<Object *>(node.id);
  if (!object) {
    object = BKE_object_add_only_object(&bmain, OB_MESH, ".Task Modifier Settings");
    object->data = &BKE_mesh_add(&bmain, ".Task Modifier Settings")->id;
    node.id = &object->id;
    id_us_plus(node.id);
  }
  ModifierData *md = object->modifiers.first();
  if (!md || md->type != node.custom1) {
    BKE_object_free_modifiers(object, 0);
    md = BKE_modifier_new(node.custom1);
    BLI_addtail(&object->modifiers, md);
    node.custom2 = 0;
  }
}

bool task_modifier_settings_copy_to(Main &bmain, bNode &node, Object &target, const char *name)
{
  Object *source = reinterpret_cast<Object *>(node.id);
  ModifierData *md = source ? source->modifiers.first() : nullptr;
  ModifierData *old = BKE_modifiers_findby_name(&target, name);
  if (!md || !old || md->type != old->type) {
    return false;
  }
  ModifierData *copy = BKE_modifier_copy_ex(md, 0);
  STRNCPY_UTF8(copy->name, old->name);
  copy->persistent_uid = old->persistent_uid;
  BLI_insertlinkbefore(&target.modifiers, old, copy);
  BLI_remlink(&target.modifiers, old);
  BKE_modifier_free(old);
  DEG_id_tag_update(&target.id, ID_RECALC_GEOMETRY);
  DEG_relations_tag_update(&bmain);
  return true;
}

namespace nodes::node_task_modifier_settings_cc {
static void declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Custom>("Settings"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Modifier settings edited with the original modifier panel");
}
static void init(bNodeTree *, bNode *node)
{
  node->custom1 = eModifierType_Subsurf;
  node->width = 340;
}
static void init_api(const bContext *C, PointerRNA *ptr)
{
  /* node.cc acquires the initial ID user after initfunc_api. */
  bNode &node = *ptr->data_as<bNode>();
  task_modifier_settings_ensure(*CTX_data_main(C), node);
  id_us_min(node.id);
}
static void copy_node(bNodeTree *, bNode *dst, const bNode *src)
{
  if (src->id) {
    dst->id = BKE_id_copy(G_MAIN, src->id);
    if (dst->id) {
      id_us_min(dst->id);
    }
  }
}
static int child_panel_count(const PanelType &type)
{
  int count = 0;
  for (const LinkData &link : type.children) {
    const PanelType &child = *static_cast<PanelType *>(link.data);
    count += 1 + child_panel_count(child);
  }
  return count;
}
static void draw_panel(const bContext *C,
                       ui::Layout &layout,
                       PanelType &type,
                       PointerRNA &modifier,
                       PointerRNA &node,
                       int &index)
{
  Panel panel{};
  Panel_Runtime runtime{};
  panel.runtime = &runtime;
  panel.type = &type;
  panel.layout = &layout;
  runtime.custom_data_ptr = &modifier;
  if (type.draw) {
    type.draw(C, &panel);
  }
  for (LinkData &link : type.children) {
    PanelType &child = *static_cast<PanelType *>(link.data);
    if (index >= 16) {
      break;
    }
    const std::string property = "panel_" + std::to_string(index++);
    const bool is_open = RNA_boolean_get(&node, property.c_str());

    /* Node button layouts have no root Panel (`block->panel == nullptr`), so draw a flat
     * left-aligned Blender-style collapsible header. */
    layout.separator(0.35f);
    ui::Layout &header = layout.row(true);
    header.use_property_split_set(false);
    header.alignment_set(ui::LayoutAlign::Left);
    if (child.draw_header) {
      ui::Layout &arrow_row = header.row(true);
      arrow_row.emboss_set(ui::EmbossType::None);
      arrow_row.prop(
          &node, property, UI_ITEM_NONE, "", is_open ? ICON_DOWNARROW_HLT : ICON_RIGHTARROW);
      Panel header_panel{};
      Panel_Runtime header_runtime{};
      header_panel.runtime = &header_runtime;
      header_panel.type = &child;
      header_panel.layout = &header;
      header_runtime.custom_data_ptr = &modifier;
      child.draw_header(C, &header_panel);
      if (child.label[0] != '\0') {
        header.label(CTX_IFACE_(child.translation_context, child.label), ICON_NONE);
      }
    }
    else {
      header.emboss_set(ui::EmbossType::None);
      header.prop(&node,
                  property,
                  UI_ITEM_NONE,
                  child.label[0] != '\0' ? CTX_IFACE_(child.translation_context, child.label) : "",
                  is_open ? ICON_DOWNARROW_HLT : ICON_RIGHTARROW);
    }

    if (is_open) {
      ui::Layout &body = layout.column(false);
      body.use_property_split_set(true);
      body.use_property_decorate_set(false);
      draw_panel(C, body, child, modifier, node, index);
    }
    else {
      index += child_panel_count(child);
    }
  }
}
static void layout(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode &node = *ptr->data_as<bNode>();
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "modifier_type", UI_ITEM_NONE, "", ICON_NONE);
  Object *object = reinterpret_cast<Object *>(node.id);
  ModifierData *md = object ? object->modifiers.first() : nullptr;
  if (!md) {
    layout.label(IFACE_("Select a modifier type to initialize settings"), ICON_INFO);
    return;
  }
  PointerRNA object_ptr = RNA_pointer_create_discrete(&object->id, RNA_Object, object);
  PointerRNA md_ptr = RNA_pointer_create_discrete(&object->id, RNA_Modifier, md);
  layout.context_ptr_set("object", &object_ptr);
  layout.context_ptr_set("active_object", &object_ptr);
  layout.context_ptr_set("modifier", &md_ptr);
  SpaceType *space = BKE_spacetype_from_id(SPACE_PROPERTIES);
  ARegionType *region = space ? BKE_regiontype_from_id(space, RGN_TYPE_WINDOW) : nullptr;
  char panel_id[64];
  BKE_modifier_type_panel_id(ModifierType(md->type), panel_id);
  if (region) {
    for (PanelType &type : region->paneltypes) {
      if (STREQ(type.idname, panel_id)) {
        int index = 0;
        draw_panel(C, layout, type, md_ptr, *ptr, index);
        return;
      }
    }
  }
  layout.label(IFACE_("Modifier panel is unavailable"), ICON_INFO);
}
static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeModifierSettings"_ustr);
  ntype.ui_name = "Modifier Settings";
  ntype.ui_description = "Edit modifier parameters with the original modifier panel and output a settings bundle";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = declare;
  ntype.initfunc = init;
  ntype.initfunc_api = init_api;
  ntype.copyfunc = copy_node;
  ntype.draw_buttons = layout;
  ntype.gather_link_search_ops = nullptr;  /* Compatibility only; new graphs use Settings. */
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)
 }  // namespace nodes::node_task_modifier_settings_cc

void task_modifier_settings_draw(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  nodes::node_task_modifier_settings_cc::layout(layout, C, ptr);
}
}  // namespace blender
