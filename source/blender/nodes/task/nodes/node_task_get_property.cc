/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "BKE_node_runtime.hh"

#include "RNA_access.hh"
#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"
#include "ED_node.hh"

namespace blender::nodes::node_task_get_property_cc {

static const EnumPropertyItem target_type_items[] = {
    {0, "OBJECT", 0, "OBJECT", "Read property from an Object"},
    {1, "SCENE", 0, "SCENE", "Read property from the active Scene"},
    {2, "MATERIAL", 0, "MATERIAL", "Read property from a Material"},
    {3, "COLLECTION", 0, "COLLECTION", "Read property from a Collection"},
    {4, "IMAGE", 0, "IMAGE", "Read property from an Image"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem value_type_items[] = {
    {0, "FLOAT", 0, "FLOAT", "Output property value as a Float"},
    {1, "INT", 0, "INT", "Output property value as an Integer"},
    {2, "BOOL", 0, "BOOL", "Output property value as a Boolean"},
    {3, "STRING", 0, "STRING", "Output property value as a String"},
    {4, "VECTOR", 0, "VECTOR", "Output property value as a 3D Vector"},
    {5, "OBJECT", 0, "OBJECT", "Output property value as an Object reference"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Target Type"_ustr)
      .static_items(target_type_items)
      .default_value(MenuValue(0))
      .description("Kind of Blender datablock to read the RNA property from");
  b.add_input<decl::Object>("Object"_ustr)
      .usage_by_menu("Target Type"_ustr, 0)
      .description("Target Object datablock to inspect");
  b.add_input<decl::Material>("Material"_ustr)
      .usage_by_menu("Target Type"_ustr, 2)
      .description("Target Material datablock to inspect");
  b.add_input<decl::Collection>("Collection"_ustr)
      .usage_by_menu("Target Type"_ustr, 3)
      .description("Target Collection datablock to inspect");
  b.add_input<decl::Image>("Image"_ustr)
      .usage_by_menu("Target Type"_ustr, 4)
      .description("Target Image datablock to inspect");
  b.add_input<decl::String>("Data Path"_ustr)
      .default_value("location")
      .optional_label()
      .description("RNA property path on the target datablock with live search autocomplete")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (params.socket.is_directly_linked()) {
          params.layout.label(IFACE_("Data Path"), ICON_NONE);
        }
        else {
          ed::space_node::node_task_add_property_search_button(params.node, params.socket_ptr, params.layout);
        }
      });
  b.add_input<decl::Menu>("Value Type"_ustr)
      .static_items(value_type_items)
      .default_value(MenuValue(4))
      .description("Select which typed output socket is exposed for the read property value");
  b.add_input<decl::String>("Fallback"_ustr)
      .default_value("")
      .description("Fallback value returned if the property path cannot be resolved");

  b.add_output<decl::String>("String"_ustr).description("Property value formatted as a string");
  b.add_output<decl::Float>("Float"_ustr).description("Property value converted to a float");
  b.add_output<decl::Int>("Int"_ustr).description("Property value converted to an integer");
  b.add_output<decl::Bool>("Bool"_ustr).description("Property value converted to a boolean");
  b.add_output<decl::Vector>("Vector"_ustr).description("Property value converted to a 3D vector");
  b.add_output<decl::Object>("Object"_ustr).description("Property value when referencing an Object");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeGetProperty"_ustr);
  ntype.ui_name = "Get Property";
  ntype.ui_description = "Read an RNA property value from a Blender datablock by data path";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_get_property_cc
