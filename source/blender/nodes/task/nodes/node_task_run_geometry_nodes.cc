/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_run_geometry_nodes_cc {

static const EnumPropertyItem mode_items[] = {
    {0, "APPLY", 0, "APPLY", "Evaluate and apply the Geometry Nodes modifier"},
    {1, "KEEP", 0, "KEEP", "Keep the Geometry Nodes modifier on the object"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Target objects on which the Geometry Node Tree is executed");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(0))
      .description("Choose whether to apply the Geometry Nodes modifier or keep it on the object");
  b.add_input<decl::String>("Modifier Name"_ustr)
      .default_value("TaskGeometryNodes")
      .description("Name of the Geometry Nodes modifier created on each target object");

  if (const bNode *node = b.node_or_null()) {
    if (node->id != nullptr) {
      const auto *geo_tree = reinterpret_cast<const bNodeTree *>(node->id);
      if (geo_tree->type == NTREE_GEOMETRY) {
        declare_reflected_tree_inputs(b, *geo_tree, true);
      }
    }
  }

  add_exec_output(b, "Then"_ustr);
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  ui::Layout &row = layout.row(true);
  row.prop(ptr, "node_tree", UI_ITEM_NONE, "", ICON_NONE);
  row.op("node.task_sync_sockets", "", ICON_FILE_REFRESH);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeRunGeometryNodes"_ustr);
  ntype.ui_name = "Run Geometry Nodes";
  ntype.ui_description = "Run a Geometry Node Tree on target objects with reflected inputs";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_layout;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_run_geometry_nodes_cc
