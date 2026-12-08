/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_vector.hh"
#include "BLT_translation.hh"

#include "DNA_modifier_types.h"
#include "BKE_node_runtime.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"
#include "RNA_types.hh"

#include "node_task_util.hh"
#include "ED_node.hh"

namespace blender::nodes::node_task_modify_modifiers_cc {

static const EnumPropertyItem operation_items[] = {
    {0, "ADD", 0, "ADD", "Add a modifier"},
    {1, "CONFIGURE", 0, "CONFIGURE", "Configure an existing modifier"},
    {2, "APPLY", 0, "APPLY", "Apply an existing modifier"},
    {3, "REMOVE", 0, "REMOVE", "Remove an existing modifier"},
    {0, nullptr, 0, nullptr, nullptr},
};

/**
 * Build a static null-terminated EnumPropertyItem array from rna_enum_object_modifier_type_items
 * using each modifier's unique uppercase RNA identifier (e.g. "SUBSURF", "BEVEL", "NODES") as
 * the menu item name so Python default_value strings are unambiguous and match modifiers.new().
 */
static const EnumPropertyItem *get_modifier_type_menu_items()
{
  static const Vector<EnumPropertyItem> items = []() {
    Vector<EnumPropertyItem> vec;
    for (const EnumPropertyItem *it = rna_enum_object_modifier_type_items; it && it->identifier;
         ++it)
    {
      if (it->identifier[0] == '\0') {
        continue;
      }
      EnumPropertyItem entry = *it;
      entry.name = it->identifier;
      entry.description = it->description ? it->description : "";
      vec.append(entry);
    }
    vec.append({0, nullptr, 0, nullptr, nullptr});
    return vec;
  }();
  return items.data();
}

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Target objects whose modifier stacks will be modified");
  b.add_input<decl::Menu>("Operation"_ustr)
      .static_items(operation_items)
      .default_value(MenuValue(0))
      .description("Modifier stack action to perform (Add, Configure, Apply, or Remove)");
  b.add_input<decl::String>("Modifier Name"_ustr)
      .default_value("")
      .optional_label()
      .description("Name of the modifier to create, configure, apply, or remove")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (params.socket.is_directly_linked()) {
          params.layout.label(IFACE_("Modifier Name"), ICON_NONE);
        }
        else {
          ed::space_node::node_task_add_string_search_button(params.node, params.socket_ptr,
              "default_value", "task_modifier_name", params.layout, IFACE_("Modifier Name"));
        }
      });
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Typed modifier type and properties from a Settings (Modifier) node");
  b.add_input<decl::Bool>("Show Viewport"_ustr)
      .default_value(true)
      .description("Enable or disable the modifier in the 3D Viewport");
  b.add_input<decl::Bool>("Show Render"_ustr)
      .default_value(true)
      .description("Enable or disable the modifier during rendering");

  add_exec_output(b, "Then"_ustr);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = 1;
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeModifyModifiers"_ustr);
  ntype.ui_name = "Modify Modifiers";
  ntype.ui_description = "Add, configure, apply, or remove modifiers on objects";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_modify_modifiers_cc
