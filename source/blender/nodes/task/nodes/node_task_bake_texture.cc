/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_types.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_bake_texture_cc {

static const EnumPropertyItem bake_type_items[] = {
    {0, "NORMAL", 0, "NORMAL", "Bake tangent-space or object-space normal map"},
    {1, "AO", 0, "AO", "Bake ambient occlusion map"},
    {2, "COMBINED", 0, "COMBINED", "Bake full combined lighting pass"},
    {3, "DIFFUSE", 0, "DIFFUSE", "Bake diffuse color and lighting pass"},
    {4, "ROUGHNESS", 0, "ROUGHNESS", "Bake surface roughness map"},
    {5, "EMIT", 0, "EMIT", "Bake emission pass"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Target Object"_ustr)
      .description("Low-poly or target UV-mapped mesh object receiving the baked texture");
  b.add_input<decl::Menu>("Bake Type"_ustr)
      .static_items(bake_type_items)
      .default_value(MenuValue(0))
      .description("Cycles bake pass type to compute");
  b.add_input<decl::Bool>("Selected To Active"_ustr)
      .default_value(false)
      .description("Bake shading and detail from High Poly Objects onto Target Object");
  b.add_input<decl::Object>("High Poly Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Source high-poly objects baked onto Target Object when Selected To Active is enabled");
  b.add_input<decl::Float>("Extrusion"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .description("Ray cast cage extrusion distance for Selected To Active baking");
  b.add_input<decl::Int>("Resolution X"_ustr)
      .default_value(1024)
      .min(4)
      .description("Horizontal resolution in pixels of the baked image");
  b.add_input<decl::Int>("Resolution Y"_ustr)
      .default_value(1024)
      .min(4)
      .description("Vertical resolution in pixels of the baked image");
  b.add_input<decl::Int>("Margin"_ustr)
      .default_value(16)
      .min(0)
      .description("UV island edge dilation margin in pixels");
  b.add_input<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("//bake/baked_map.png")
      .optional_label()
      .description("Optional output file path where the baked image is saved");
  b.add_input<decl::Custom>("Settings"_ustr, "Settings Bundle"_ustr).idname("NodeSocketTaskSettings"_ustr)
      .description("Typed bake operator options from a Settings (Bake) node");

  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Image>("Image"_ustr)
      .description("Resulting Blender Image datablock containing the baked map");
  b.add_output<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .description("Resolved disk path where the baked texture was saved");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = 1;
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeBakeTexture"_ustr);
  ntype.ui_name = "Bake Texture";
  ntype.ui_description = "Bake Normal, AO, Combined, Diffuse, Roughness, or Emit textures using Cycles";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_bake_texture_cc
