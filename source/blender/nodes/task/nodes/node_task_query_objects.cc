/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_query_objects_cc {

static const EnumPropertyItem object_type_items[] = {
    {0, "ANY", 0, "ANY", "Match any object type"},
    {1, "MESH", 0, "MESH", "Match Mesh objects"},
    {2, "CURVE", 0, "CURVE", "Match Curve objects"},
    {3, "EMPTY", 0, "EMPTY", "Match Empty objects"},
    {4, "CAMERA", 0, "CAMERA", "Match Camera objects"},
    {5, "LIGHT", 0, "LIGHT", "Match Light objects"},
    {6, "ARMATURE", 0, "ARMATURE", "Match Armature objects"},
    {7, "POINTCLOUD", 0, "POINTCLOUD", "Match Point Cloud objects"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Collection>("Collection"_ustr)
      .description("Optional collection to restrict the search (queries entire scene when empty)");
  b.add_input<decl::String>("Name Pattern"_ustr)
      .default_value("*")
      .description("Glob wildcard pattern matched against object names");
  b.add_input<decl::Menu>("Object Type"_ustr)
      .static_items(object_type_items)
      .default_value(MenuValue(0))
      .description("Filter results to a specific Blender object type");
  b.add_input<decl::Bool>("Selected Only"_ustr)
      .default_value(false)
      .description("Only return objects that are currently selected");
  b.add_input<decl::Bool>("Recursive"_ustr)
      .default_value(true)
      .description("Include objects inside nested child collections");

  b.add_output<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("List of scene objects matching the filter criteria");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeQueryObjects"_ustr);
  ntype.ui_name = "Query Objects";
  ntype.ui_description = "Filter scene or collection objects by name pattern, type, and selection";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_query_objects_cc
