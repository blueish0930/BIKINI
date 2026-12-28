/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "node_shader_util.hh"

#include "BLI_color_types.hh"
#include "BLI_math_vector_c.hh"
#include "FN_multi_function_builder.hh"
#include "NOD_multi_function.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender {

namespace nodes::node_shader_rgb_cc {

static bool input_is_live_linked(const bNode &node)
{
  const bNodeSocket *in = node.inputs.first();
  if (!in) {
    return false;
  }
  if (bke::node_tree_runtime::topology_cache_is_available(*in)) {
    return in->is_logically_linked();
  }
  return in->link != nullptr && (in->link->flag & NODE_LINK_MUTED) == 0 &&
         in->link->fromsock != nullptr;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .hide_value()
      .optional_label()
      .description("Input color value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        bNodeSocket *out_sock = params.node.outputs.first();
        if (!out_sock) {
          return;
        }
        PointerRNA out_ptr = RNA_pointer_create_discrete(
            &params.tree.id, RNA_NodeSocket, out_sock);
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &col = params.layout.column(false);
        template_color_picker(&col, &out_ptr, "default_value", true, false, false, false);
        col.prop(&out_ptr, "default_value", ui::ITEM_R_SLIDER, "", ICON_NONE);
      });
  b.add_output<decl::Color>("Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .optional_label()
      .align_with_previous()
      .description("Color value from the linked input or color picker");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  bNodeSocket *out = node->outputs.first();
  if (in && out && !input_is_live_linked(*node) && in->default_value && out->default_value) {
    copy_v4_v4(in->default_value_typed<bNodeSocketValueRGBA>()->value,
               out->default_value_typed<bNodeSocketValueRGBA>()->value);
  }
}

static int gpu_shader_rgb(GPUMaterial *mat,
                          bNode *node,
                          bNodeExecData * /*execdata*/,
                          GPUNodeStack *in,
                          GPUNodeStack *out)
{
  if (input_is_live_linked(*node) && in && in[0].link) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat), node, "set_rgba", in, out);
  }
  const bNodeSocket *socket = node->outputs.first();
  const float *value = static_cast<bNodeSocketValueRGBA *>(socket->default_value)->value;
  return GPU_node_graph_link(
      GPU_material_node_graph(*mat), "set_rgba", {GPU_uniform(float4(value))}, {&out->link});
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<ColorGeometry4f, ColorGeometry4f>(
        "RGB Passthrough", [](const ColorGeometry4f &color) { return color; });
    builder.set_matching_fn(fn);
    return;
  }
  const bNodeSocket *bsocket = bnode.outputs.first();
  const float *v = static_cast<const bNodeSocketValueRGBA *>(bsocket->default_value)->value;
  const ColorGeometry4f col(v[0], v[1], v[2], v[3]);
  builder.construct_and_set_matching_fn_cb([col]() {
    return mf::build::SI1_SO<ColorGeometry4f, ColorGeometry4f>(
        "RGB Constant", [col](const ColorGeometry4f & /*ignored*/) { return col; });
  });
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem color = get_output_default("Color", NodeItem::Type::Color3);
  return create_node("constant", NodeItem::Type::Color3, {{"value", color}});
}
#endif
NODE_SHADER_MATERIALX_END

}  // namespace nodes::node_shader_rgb_cc

void register_node_type_sh_rgb()
{
  namespace file_ns = nodes::node_shader_rgb_cc;

  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "ShaderNodeRGB"_ustr, SH_NODE_RGB);
  ntype.ui_name = "Color";
  ntype.ui_description = "A color picker";
  ntype.enum_name_legacy = "RGB";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = file_ns::node_declare;
  ntype.updatefunc = file_ns::node_update;
  ntype.gpu_fn = file_ns::gpu_shader_rgb;
  ntype.build_multi_function = file_ns::node_build_multi_function;
  ntype.materialx_fn = file_ns::node_shader_materialx;
  ntype.deduplicate_equal = bke::node_equal_common;
  ntype.deduplicate_hash = bke::node_hash_common;

  bke::node_register_type(ntype);
}

}  // namespace blender
