/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_assign_material_cc {

static const EnumPropertyItem operation_items[] = {
    {0, "ASSIGN", 0, "ASSIGN", "Assign Material to a slot on each object"},
    {1, "REPLACE", 0, "REPLACE", "Replace Target Material with Material on matching slots"},
    {2, "CLEAR", 0, "CLEAR", "Clear all material slots from each object"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Target objects whose material slots will be updated");
  b.add_input<decl::Menu>("Operation"_ustr)
      .static_items(operation_items)
      .default_value(MenuValue(0))
      .description("Material slot action to perform (Assign, Replace, or Clear)");
  b.add_input<decl::Material>("Material"_ustr)
      .description("Material datablock to assign or use as replacement");
  b.add_input<decl::Material>("Target Material"_ustr)
      .description("Existing material to replace (replaces empty slots when unassigned)");
  b.add_input<decl::Int>("Slot Index"_ustr)
      .default_value(-1)
      .min(-1)
      .description("Target slot index (-1 assigns to slot 0 and updates all face material indices)");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeAssignMaterial"_ustr);
  ntype.ui_name = "Assign Material";
  ntype.ui_description = "Assign, replace, or clear materials on one or more scene objects";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_assign_material_cc
