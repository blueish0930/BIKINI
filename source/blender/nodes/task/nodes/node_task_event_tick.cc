/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_util.hh"
namespace blender::nodes::node_task_event_tick_cc {
static void declare(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Exec"_ustr).description("Execute once per frame while this tree's Event Tick is enabled");
  b.add_output<decl::Float>("Delta Seconds"_ustr).description("Elapsed timeline seconds since the previous tick");
  b.add_output<decl::Int>("Frame"_ustr).description("Current scene frame");
  b.add_output<decl::Float>("Time"_ustr).description("Current timeline time in seconds");
}
static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeEventTick"_ustr);
  ntype.ui_name = "Event Tick";
  ntype.ui_description = "Run this event once per frame after enabling Tick for the task tree";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node)
}
