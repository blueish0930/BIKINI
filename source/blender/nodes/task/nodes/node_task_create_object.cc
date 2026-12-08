/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector_types.hh"

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_create_object_cc {

static const EnumPropertyItem object_type_items[] = {
    {0, "MESH", 0, "MESH", "Create a Mesh object"},
    {1, "CURVE", 0, "CURVE", "Create a Curve object"},
    {2, "EMPTY", 0, "EMPTY", "Create an Empty object"},
    {3, "CAMERA", 0, "CAMERA", "Create a Camera object"},
    {4, "LIGHT", 0, "LIGHT", "Create a Light object"},
    {5, "ARMATURE", 0, "ARMATURE", "Create an Armature object"},
    {6, "POINTCLOUD", 0, "POINTCLOUD", "Create an empty Point Cloud object"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(object_type_items)
      .default_value(MenuValue(0))
      .description("Type of Blender object datablock to create");
  b.add_input<decl::String>("Name"_ustr)
      .default_value("Object")
      .description("Name assigned to the newly created object");
  b.add_input<decl::Collection>("Collection"_ustr)
      .description("Target collection to link the object into (uses active scene collection if empty)");
  b.add_input<decl::Vector>("Location"_ustr)
      .subtype(PROP_TRANSLATION)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .description("Initial world-space location of the new object");
  b.add_input<decl::Bool>("Make Active"_ustr)
      .default_value(true)
      .description("Set the newly created object as the active selected object");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Object>("Object"_ustr).description("Newly created scene object");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeCreateObject"_ustr);
  ntype.ui_name = "Create Object";
  ntype.ui_description = "Create a new scene object and link it to a collection";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_create_object_cc
