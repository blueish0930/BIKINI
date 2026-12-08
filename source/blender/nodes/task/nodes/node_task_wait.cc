/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_util.hh"

namespace blender::nodes::node_task_wait_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Float>("Seconds"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .description("Duration in seconds to wait before continuing execution");
  b.add_input<decl::Bool>("Redraw Viewport"_ustr)
      .default_value(true)
      .description("Trigger a Blender UI redraw while yielding");

  add_exec_output(b, "Then"_ustr);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeWait"_ustr);
  ntype.ui_name = "Wait / Delay";
  ntype.ui_description = "Wait for a duration or yield to redraw the viewport";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_wait_cc
