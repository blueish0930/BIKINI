/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "node_shader_util.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender {

namespace nodes::node_shader_material_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Shader>("Surface"_ustr)
      .description("Surface shader output of the referenced material");
  b.add_output<decl::Shader>("Volume"_ustr)
      .translation_context(BLT_I18NCONTEXT_ID_ID)
      .description("Volume shader output of the referenced material");
  b.add_output<decl::Vector>("Displacement"_ustr)
      .description("Displacement vector output of the referenced material");
  b.add_output<decl::Float>("Thickness"_ustr)
      .description("Thickness output of the referenced material");
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "material", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
}

}  // namespace nodes::node_shader_material_cc

void register_node_type_sh_material()
{
  namespace file_ns = nodes::node_shader_material_cc;

  static bke::bNodeType ntype;

  sh_node_type_base(&ntype, "ShaderNodeMaterial"_ustr);
  ntype.ui_name = "Material";
  ntype.ui_description =
      "Evaluate another material's shader node tree and output its surface, volume, displacement, "
      "and thickness";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = file_ns::node_declare;
  ntype.draw_buttons = file_ns::node_layout;

  bke::node_register_type(ntype);
}

}  // namespace blender
