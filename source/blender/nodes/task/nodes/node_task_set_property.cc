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

namespace blender::nodes::node_task_set_property_cc {

static const EnumPropertyItem target_type_items[] = {
    {0, "OBJECT", 0, "OBJECT", "Write property on Objects"},
    {1, "SCENE", 0, "SCENE", "Write property on the active Scene"},
    {2, "MATERIAL", 0, "MATERIAL", "Write property on a Material"},
    {3, "COLLECTION", 0, "COLLECTION", "Write property on a Collection"},
    {4, "IMAGE", 0, "IMAGE", "Write property on an Image"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem value_type_items[] = {
    {0, "FLOAT", 0, "FLOAT", "Float value"},
    {1, "INT", 0, "INT", "Integer value"},
    {2, "BOOL", 0, "BOOL", "Boolean value"},
    {3, "STRING", 0, "STRING", "String value"},
    {4, "VECTOR", 0, "VECTOR", "3D Vector value"},
    {5, "OBJECT", 0, "OBJECT", "Object pointer value"},
    {6, "PYTHON_LITERAL", 0, "PYTHON_LITERAL", "Python literal expression parsed from String"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Target Type"_ustr)
      .static_items(target_type_items)
      .default_value(MenuValue(0))
      .description("Kind of Blender datablock to write the RNA property on");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .usage_by_menu("Target Type"_ustr, 0)
      .description("Target Objects to modify");
  b.add_input<decl::Material>("Material"_ustr)
      .usage_by_menu("Target Type"_ustr, 2)
      .description("Target Material datablock to modify");
  b.add_input<decl::Collection>("Collection"_ustr)
      .usage_by_menu("Target Type"_ustr, 3)
      .description("Target Collection datablock to modify");
  b.add_input<decl::Image>("Image"_ustr)
      .usage_by_menu("Target Type"_ustr, 4)
      .description("Target Image datablock to modify");
  b.add_input<decl::String>("Data Path"_ustr)
      .default_value("location")
      .optional_label()
      .description("Writable RNA property path on the target datablock with live search autocomplete")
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
      .description("Data type of the value to assign to the RNA property");
  b.add_input<decl::Float>("Float"_ustr)
      .usage_by_menu("Value Type"_ustr, 0)
      .description("Floating-point value to write");
  b.add_input<decl::Int>("Int"_ustr)
      .usage_by_menu("Value Type"_ustr, 1)
      .description("Integer value to write");
  b.add_input<decl::Bool>("Bool"_ustr)
      .usage_by_menu("Value Type"_ustr, 2)
      .description("Boolean value to write");
  b.add_input<decl::String>("String"_ustr)
      .usage_by_menu("Value Type"_ustr, {3, 6})
      .description("String or Python literal expression to write");
  b.add_input<decl::Vector>("Vector"_ustr)
      .usage_by_menu("Value Type"_ustr, 4)
      .description("3D vector value to write");
  b.add_input<decl::Object>("Value Object"_ustr)
      .usage_by_menu("Value Type"_ustr, 5)
      .description("Object reference to assign to an object pointer property");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSetProperty"_ustr);
  ntype.ui_name = "Set Property";
  ntype.ui_description = "Write an RNA property value on one or more Blender datablocks";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_set_property_cc
