/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "RNA_access.hh"
#include "RNA_types.hh"
#include "BKE_node_runtime.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_run_operator_cc {

static const EnumPropertyItem context_mode_items[] = {
    {0, "DEFAULT", 0, "DEFAULT", "Run operator using current context"},
    {1,
     "OVERRIDE_OBJECTS",
     0,
     "OVERRIDE_OBJECTS",
     "Override active and selected objects in Object Mode from Objects input"},
    {2,
     "EDIT_MESH",
     0,
     "EDIT_MESH",
     "Enter Edit Mode on target Mesh objects, select all geometry, run mesh.* operator, then restore mode"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Context Mode"_ustr)
      .static_items(context_mode_items)
      .default_value(MenuValue(0))
      .description("Choose current context, Object Mode override, or Edit Mesh mode");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Target objects for Object Mode override or Edit Mesh mode");
  b.add_input<decl::Bool>("Fail On Cancel"_ustr)
      .default_value(true)
      .description("Raise a task error if the operator returns CANCELLED");
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Operator selection and typed parameters from a Settings (Operator) node");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("Result"_ustr)
      .description("Operator return status string such as FINISHED or CANCELLED");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeRunOperator"_ustr);
  ntype.ui_name = "Run Operator";
  ntype.ui_description = "Invoke any bpy.ops operator with optional arguments and context override";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_run_operator_cc
