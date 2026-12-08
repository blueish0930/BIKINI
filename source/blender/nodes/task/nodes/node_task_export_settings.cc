/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_export_settings_cc {

static const EnumPropertyItem format_items[] = {
    {0, "GLTF", 0, "GLTF", "glTF 2.0 (.glb / .gltf)"},
    {1, "FBX", 0, "FBX", "Autodesk FBX (.fbx)"},
    {2, "OBJ", 0, "OBJ", "Wavefront OBJ (.obj)"},
    {3, "USD", 0, "USD", "Universal Scene Description (.usd / .usdc / .usda)"},
    {4, "ALEMBIC", 0, "ALEMBIC", "Alembic (.abc)"},
    {5, "STL", 0, "STL", "STL mesh (.stl)"},
    {6, "PLY", 0, "PLY", "Stanford PLY (.ply)"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem gltf_format_items[] = {
    {0, "GLB", 0, "GLB", "Single binary .glb file with embedded buffers and textures"},
    {1, "GLTF_SEPARATE", 0, "GLTF_SEPARATE", "Separate .gltf, .bin, and texture files"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem forward_axis_items[] = {
    {0, "NEGATIVE_Z", 0, "NEGATIVE_Z", "Negative Z forward axis"},
    {1, "Z", 0, "Z", "Positive Z forward axis"},
    {2, "NEGATIVE_Y", 0, "NEGATIVE_Y", "Negative Y forward axis"},
    {3, "Y", 0, "Y", "Positive Y forward axis"},
    {4, "NEGATIVE_X", 0, "NEGATIVE_X", "Negative X forward axis"},
    {5, "X", 0, "X", "Positive X forward axis"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem up_axis_items[] = {
    {0, "Y", 0, "Y", "Positive Y up axis"},
    {1, "Z", 0, "Z", "Positive Z up axis"},
    {2, "X", 0, "X", "Positive X up axis"},
    {3, "NEGATIVE_Y", 0, "NEGATIVE_Y", "Negative Y up axis"},
    {4, "NEGATIVE_Z", 0, "NEGATIVE_Z", "Negative Z up axis"},
    {5, "NEGATIVE_X", 0, "NEGATIVE_X", "Negative X up axis"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Format"_ustr)
      .static_items(format_items)
      .default_value(MenuValue(0))
      .description("Target 3D file format whose export options are configured");
  b.add_input<decl::Menu>("GLTF Format"_ustr)
      .static_items(gltf_format_items)
      .default_value(MenuValue(0))
      .description("Output container format for glTF 2.0 exports");
  b.add_input<decl::Bool>("Selected Only"_ustr)
      .default_value(true)
      .description("Export only the selected or input objects instead of the whole scene");
  b.add_input<decl::Bool>("Apply Modifiers"_ustr)
      .default_value(true)
      .description("Evaluate and apply modifiers to exported meshes");
  b.add_input<decl::Bool>("Export Materials"_ustr)
      .default_value(true)
      .description("Include materials in the exported asset");
  b.add_input<decl::Bool>("Export UVs"_ustr)
      .default_value(true)
      .description("Include UV texture coordinates in exported meshes");
  b.add_input<decl::Bool>("Export Normals"_ustr)
      .default_value(true)
      .description("Include vertex or loop normals in exported meshes");
  b.add_input<decl::Bool>("Export Animations"_ustr)
      .default_value(true)
      .description("Include object and armature animations in the exported asset");
  b.add_input<decl::Bool>("Triangulate"_ustr)
      .default_value(false)
      .description("Convert polygon faces into triangles during export");
  b.add_input<decl::Bool>("ASCII Format"_ustr)
      .default_value(false)
      .description("Write human-readable ASCII output instead of compact binary");
  b.add_input<decl::Float>("Global Scale"_ustr)
      .default_value(1.0f)
      .min(0.0001f)
      .description("Uniform scale multiplier applied to exported geometry");
  b.add_input<decl::Menu>("Forward Axis"_ustr)
      .static_items(forward_axis_items)
      .default_value(MenuValue(0))
      .description("Coordinate axis pointing forward in the exported file");
  b.add_input<decl::Menu>("Up Axis"_ustr)
      .static_items(up_axis_items)
      .default_value(MenuValue(0))
      .description("Coordinate axis pointing upward in the exported file");
  b.add_input<decl::Int>("Frame Start"_ustr)
      .default_value(1)
      .description("Start frame for Alembic animation cache export");
  b.add_input<decl::Int>("Frame End"_ustr)
      .default_value(250)
      .description("End frame for Alembic animation cache export");

  b.add_output<decl::Custom>("Settings"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Format-specific export settings Bundle for Export Asset");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeExportSettings"_ustr);
  ntype.ui_name = "Export Settings";
  ntype.ui_description = "Configure typed format-specific export options as a Settings Bundle";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.gather_link_search_ops = nullptr;  /* Compatibility only; new graphs use Settings. */
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_export_settings_cc
