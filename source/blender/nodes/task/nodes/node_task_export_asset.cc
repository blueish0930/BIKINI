/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_export_asset_cc {

static const EnumPropertyItem format_items[] = {
    {0, "AUTO", 0, "AUTO", "Detect format from file extension"},
    {1, "OBJ", 0, "OBJ", "Wavefront OBJ"},
    {2, "FBX", 0, "FBX", "Autodesk FBX"},
    {3, "GLTF", 0, "GLTF", "glTF / GLB"},
    {4, "USD", 0, "USD", "Universal Scene Description (USD)"},
    {5, "ALEMBIC", 0, "ALEMBIC", "Alembic (.abc)"},
    {6, "STL", 0, "STL", "STL mesh"},
    {7, "PLY", 0, "PLY", "Stanford PLY"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .optional_label()
      .description("Destination file path for the exported 3D asset");
  b.add_input<decl::Menu>("Format"_ustr)
      .static_items(format_items)
      .default_value(MenuValue(0))
      .description("Exporter format (Auto detects from the File Path extension)");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Objects to export (exports the full scene when empty)");
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Typed exporter options from a Settings (Export) node");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved file path written by the exporter");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = 1;
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeExportAsset"_ustr);
  ntype.ui_name = "Export Asset";
  ntype.ui_description = "Export objects or scene to OBJ/FBX/glTF/USD/Alembic/STL/PLY";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_export_asset_cc
