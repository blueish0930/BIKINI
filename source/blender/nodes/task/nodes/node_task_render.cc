/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_render_cc {

static const EnumPropertyItem mode_items[] = {
    {0, "STILL", 0, "STILL", "Render a single frame"},
    {1, "ANIMATION", 0, "ANIMATION", "Render animation frame range"},
    {2, "OPENGL", 0, "OPENGL", "Render viewport OpenGL"},
    {3, "SCENE_STILL", 0, "SCENE_STILL", "Render the current frame using the scene camera and output settings"},
    {4, "SCENE_ANIMATION", 0, "SCENE_ANIMATION", "Render the scene frame range using the scene cameras and output settings"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem engine_items[] = {
    {0, "KEEP", 0, "KEEP", "Use current scene render engine"},
    {1, "BLENDER_EEVEE", 0, "BLENDER_EEVEE", "EEVEE"},
    {2, "CYCLES", 0, "CYCLES", "Cycles"},
    {3, "BLENDER_WORKBENCH", 0, "BLENDER_WORKBENCH", "Workbench"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("//render/render.png")
      .optional_label()
      .description("Destination file path or directory for rendered output");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(0))
      .description("Choose a render with node overrides, or use the scene settings for a still or animation");
  b.add_input<decl::Menu>("Engine"_ustr)
      .static_items(engine_items)
      .default_value(MenuValue(0))
      .description("Render engine override (Keep uses the current scene engine)");
  b.add_input<decl::Object>("Camera"_ustr)
      .description("Optional camera object override for this render");
  b.add_input<decl::Int>("Resolution X"_ustr)
      .default_value(0)
      .min(0)
      .description("Horizontal resolution override in pixels (0 keeps current scene setting)");
  b.add_input<decl::Int>("Resolution Y"_ustr)
      .default_value(0)
      .min(0)
      .description("Vertical resolution override in pixels (0 keeps current scene setting)");
  b.add_input<decl::Int>("Frame"_ustr)
      .default_value(-1)
      .description("Frame number to render (-1 uses the current scene frame)");
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Typed parameters from a Settings (Render) node");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved output path. Scene Animation returns the movie or last frame path");
  b.add_output<decl::Image>("Image"_ustr)
      .description("Loaded Blender Image datablock of the rendered frame");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeRender"_ustr);
  ntype.ui_name = "Render";
  ntype.ui_description = "Render a frame or animation with optional camera/resolution overrides";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_render_cc
