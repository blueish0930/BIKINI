/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_run_image_nodes_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  if (const bNode *node = b.node_or_null()) {
    if (node->id != nullptr) {
      const auto *img_tree = reinterpret_cast<const bNodeTree *>(node->id);
      if (img_tree->type == NTREE_IMAGE) {
        declare_reflected_tree_inputs(b, *img_tree, true);
      }
    }
  }

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Image>("Images"_ustr).structure_type(StructureType::List)
      .description("All named Blender images written by Image Output nodes during this evaluation");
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
  task_node_type_base(&ntype, "TaskNodeRunImageNodes"_ustr);
  ntype.ui_name = "Run Image Nodes";
  ntype.ui_description = "Evaluate an Image Node Tree once, using its internally named image outputs";
  ntype.nclass = NODE_CLASS_SCRIPT;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_layout;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_run_image_nodes_cc
