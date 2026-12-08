/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_import_asset_cc {

static const EnumPropertyItem format_items[] = {
    {0, "AUTO", 0, "AUTO", "Detect format from file extension"},
    {1, "OBJ", 0, "OBJ", "Wavefront OBJ"},
    {2, "FBX", 0, "FBX", "Autodesk FBX"},
    {3, "GLTF", 0, "GLTF", "glTF / GLB"},
    {4, "USD", 0, "USD", "Universal Scene Description (USD)"},
    {5, "ALEMBIC", 0, "ALEMBIC", "Alembic (.abc)"},
    {6, "STL", 0, "STL", "STL mesh"},
    {7, "PLY", 0, "PLY", "Stanford PLY"},
    {8, "BLEND_OBJECTS", 0, "BLEND_OBJECTS", "Append objects from another .blend file"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("")
      .optional_label()
      .description("Path to the 3D asset or .blend file to import");
  b.add_input<decl::Menu>("Format"_ustr)
      .static_items(format_items)
      .default_value(MenuValue(0))
      .description("Importer format (Auto detects from the file extension)");
  b.add_input<decl::Collection>("Collection"_ustr)
      .description("Optional target collection where imported objects are linked");
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Typed parameters from a Settings (Import) node");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .description("List of newly imported objects");
  b.add_output<decl::Int>("Count"_ustr)
      .description("Number of imported objects");
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeImportAsset"_ustr);
  ntype.ui_name = "Import Asset";
  ntype.ui_description = "Import 3D assets (OBJ/FBX/glTF/USD/Alembic/STL/PLY/Blend) into scene";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_import_asset_cc
