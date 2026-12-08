/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_scene_info_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::String>("Blend Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Full filesystem path of the currently open .blend file");
  b.add_output<decl::String>("Blend Directory"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Directory containing the currently open .blend file");
  b.add_output<decl::String>("Blend Name"_ustr)
      .description("Filename stem of the currently open .blend file");
  b.add_output<decl::String>("Scene Name"_ustr).description("Name of the active Blender Scene");
  b.add_output<decl::Int>("Frame Current"_ustr).description("Current timeline frame number");
  b.add_output<decl::Int>("Frame Start"_ustr).description("Start frame of the active scene range");
  b.add_output<decl::Int>("Frame End"_ustr).description("End frame of the active scene range");
  b.add_output<decl::Object>("Active Camera"_ustr)
      .description("Camera object currently active in the scene");
  b.add_output<decl::Object>("Active Object"_ustr)
      .description("Currently active object in the view layer");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSceneInfo"_ustr);
  ntype.ui_name = "Scene Info";
  ntype.ui_description = "Read current .blend file path, frame range, and active scene context";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_scene_info_cc
