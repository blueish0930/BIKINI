/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector_types.hh"

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_transform_object_cc {

static const EnumPropertyItem mode_items[] = {
    {0, "SET", 0, "SET", "Assign absolute Location, Rotation, and Scale"},
    {1, "DELTA", 0, "DELTA", "Add Location/Rotation offsets and multiply Scale"},
    {2, "APPLY", 0, "APPLY", "Apply object transforms into object data"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Target objects whose transforms will be modified or applied");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(0))
      .description("Transform operation mode (Set, Delta offset, or Apply)");
  b.add_input<decl::Vector>("Location"_ustr)
      .subtype(PROP_TRANSLATION)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .description("Absolute location in Set mode or additive translation in Delta mode");
  b.add_input<decl::Vector>("Rotation"_ustr)
      .subtype(PROP_EULER)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .description("Absolute Euler rotation in Set mode or additive Euler offset in Delta mode");
  b.add_input<decl::Vector>("Scale"_ustr)
      .subtype(PROP_XYZ)
      .default_value(float3(1.0f, 1.0f, 1.0f))
      .description("Absolute scale in Set mode or per-axis multiplier in Delta mode");
  b.add_input<decl::Bool>("Apply Location"_ustr)
      .default_value(false)
      .description("Bake object location into object data when Mode is Apply");
  b.add_input<decl::Bool>("Apply Rotation"_ustr)
      .default_value(true)
      .description("Bake object rotation into object data when Mode is Apply");
  b.add_input<decl::Bool>("Apply Scale"_ustr)
      .default_value(true)
      .description("Bake object scale into object data when Mode is Apply");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeTransformObject"_ustr);
  ntype.ui_name = "Transform Object";
  ntype.ui_description = "Set, offset, or apply Location, Rotation, and Scale on scene objects";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_transform_object_cc
