/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_manage_collection_cc {

static const EnumPropertyItem operation_items[] = {
    {0, "CREATE", 0, "CREATE", "Create or reuse a collection under Parent Collection"},
    {1, "MOVE_OBJECTS", 0, "MOVE_OBJECTS", "Move Objects exclusively into Collection"},
    {2, "LINK_OBJECTS", 0, "LINK_OBJECTS", "Link Objects into Collection"},
    {3, "UNLINK_OBJECTS", 0, "UNLINK_OBJECTS", "Unlink Objects from Collection"},
    {4, "SET_VISIBILITY", 0, "SET_VISIBILITY", "Set viewport and render visibility on Collection"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Operation"_ustr)
      .static_items(operation_items)
      .default_value(MenuValue(0))
      .description("Collection management action to perform");
  b.add_input<decl::Collection>("Collection"_ustr)
      .description("Target collection to link, unlink, move objects into, or configure");
  b.add_input<decl::String>("Collection Name"_ustr)
      .default_value("New Collection")
      .description("Name of the collection to create or reuse");
  b.add_input<decl::Collection>("Parent Collection"_ustr)
      .description("Optional parent collection (uses the active scene collection when empty)");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Objects to move, link, or unlink");
  b.add_input<decl::Bool>("Hide Viewport"_ustr)
      .default_value(false)
      .description("Hide the collection in the 3D Viewport");
  b.add_input<decl::Bool>("Hide Render"_ustr)
      .default_value(false)
      .description("Disable the collection during rendering");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Collection>("Collection"_ustr)
      .description("Created or modified Blender Collection datablock");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeManageCollection"_ustr);
  ntype.ui_name = "Manage Collection";
  ntype.ui_description = "Create collections, organize object links, or toggle collection visibility";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_manage_collection_cc
