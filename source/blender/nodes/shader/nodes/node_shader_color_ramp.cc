/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "DNA_texture_types.h"

#include "BKE_colorband.hh"

#include "BLI_color_types.hh"

#include "NOD_multi_function.hh"

#include "node_shader_util.hh"
#include "node_util.hh"

namespace blender {

namespace nodes::node_shader_color_ramp_cc {

static void sh_node_valtorgb_declare(NodeDeclarationBuilder &b)
{
  b.is_function_node();
  /* Socket only. The ramp editor stays in the node body until this input is linked. */
  b.add_input<decl::ColorRamp>("Color Ramp"_ustr)
      .hide_value()
      .description(
          "Color ramp to sample. When unconnected, the ramp on this node is used. Connect a Color "
          "Ramp node or a node group Color Ramp interface to drive it");
  b.add_input<decl::Float>("Factor"_ustr, "Fac"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "The value used to map onto the color gradient. 0.0 results in the leftmost color, "
          "while 1.0 results in the rightmost");
  b.add_output<decl::Color>("Color"_ustr);
  b.add_output<decl::Float>("Alpha"_ustr);
}

/** Ramp from a linked socket, including one passed in through a node group. */
static const ColorBand *color_band_from_node_input(const bNode &node,
                                                   GPUNodeStack *in,
                                                   const ColorBand *fallback)
{
  int index = 0;
  for (const bNodeSocket *sock : node.input_sockets()) {
    if (sock->type == SOCK_COLOR_RAMP) {
      const bool linked = sock->link != nullptr && (sock->link->flag & NODE_LINK_MUTED) == 0 &&
                          sock->link->fromsock != nullptr;
      if (linked) {
        /* Do not trust the GPU stack first. It is often the data node's unused output ramp. */
        if (const ColorBand *resolved = bke::node_socket_color_band_resolved(*sock)) {
          return resolved;
        }
        if (in != nullptr && in[index].link != nullptr) {
          return reinterpret_cast<const ColorBand *>(in[index].link);
        }
      }
      return fallback;
    }
    index++;
  }
  return fallback;
}

static void node_shader_init_valtorgb(bNodeTree * /*ntree*/, bNode *node)
{
  node->storage = BKE_colorband_add(true);
}

static int gpu_shader_valtorgb(GPUMaterial *mat,
                               bNode *node,
                               bNodeExecData * /*execdata*/,
                               GPUNodeStack *in,
                               GPUNodeStack *out)
{
  const ColorBand *coba = color_band_from_node_input(
      *node, in, static_cast<const ColorBand *>(node->storage));
  float *array, layer;
  int size;

  /* Common / easy case optimization. */
  if (coba->tot == 1) {
    return GPU_node_graph_link(GPU_material_node_graph(*mat),
                               "set_rgba",
                               {GPU_uniform(float4(&coba->data[0].r))},
                               {&out[0].link});
  }
  if ((coba->tot == 2) && (coba->color_mode == COLBAND_BLEND_RGB)) {
    float mul_bias[2];
    switch (coba->ipotype) {
      case COLBAND_INTERP_LINEAR:
        mul_bias[0] = 1.0f / (coba->data[1].pos - coba->data[0].pos);
        mul_bias[1] = -mul_bias[0] * coba->data[0].pos;
        return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                         node,
                                         "valtorgb_opti_linear",
                                         in,
                                         out,
                                         {GPU_uniform(float2(mul_bias)),
                                          GPU_uniform(float4(&coba->data[0].r)),
                                          GPU_uniform(float4(&coba->data[1].r))});
      case COLBAND_INTERP_CONSTANT:
        mul_bias[1] = max_ff(coba->data[0].pos, coba->data[1].pos);
        return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                         node,
                                         "valtorgb_opti_constant",
                                         in,
                                         out,
                                         {GPU_uniform(mul_bias[1]),
                                          GPU_uniform(float4(&coba->data[0].r)),
                                          GPU_uniform(float4(&coba->data[1].r))});
      case COLBAND_INTERP_EASE:
        mul_bias[0] = 1.0f / (coba->data[1].pos - coba->data[0].pos);
        mul_bias[1] = -mul_bias[0] * coba->data[0].pos;
        return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                         node,
                                         "valtorgb_opti_ease",
                                         in,
                                         out,
                                         {GPU_uniform(float2(mul_bias)),
                                          GPU_uniform(float4(&coba->data[0].r)),
                                          GPU_uniform(float4(&coba->data[1].r))});
      default:
        break;
    }
  }

  BKE_colorband_evaluate_table_rgba(coba, &array, &size);
  GPUNodeLink *tex = GPU_color_band(mat, size, array, &layer);

  if (coba->ipotype == COLBAND_INTERP_CONSTANT) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                     node,
                                     "valtorgb_nearest",
                                     in,
                                     out,
                                     {tex, GPU_constant(layer)});
  }

  return GPU_node_graph_stack_link(
      GPU_material_node_graph(*mat), node, "valtorgb", in, out, {tex, GPU_constant(layer)});
}

class ColorBandFunction : public mf::MultiFunction {
 private:
  /** Take ownership of the tree because it contains the color ramp. */
  std::shared_ptr<const bNodeTree> tree_;
  const ColorBand &color_band_;

 public:
  ColorBandFunction(const ColorBand &color_band, std::shared_ptr<const bNodeTree> tree)
      : tree_(tree), color_band_(color_band)
  {
    static const mf::Signature signature = []() {
      mf::Signature signature;
      mf::SignatureBuilder builder{"Color Band", signature};
      builder.single_input<ColorBand *>("Color Ramp");
      builder.single_input<float>("Value");
      builder.single_output<ColorGeometry4f>("Color");
      builder.single_output<float>("Alpha");
      return signature;
    }();
    this->set_signature(&signature);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<ColorBand *> &bands = params.readonly_single_input<ColorBand *>(0, "Color Ramp");
    const VArray<float> &values = params.readonly_single_input<float>(1, "Value");
    MutableSpan<ColorGeometry4f> colors = params.uninitialized_single_output<ColorGeometry4f>(
        2, "Color");
    MutableSpan<float> alphas = params.uninitialized_single_output<float>(3, "Alpha");
    const ColorBand *band = &color_band_;
    if (bands.is_single() && bands.get_internal_single() != nullptr) {
      band = bands.get_internal_single();
    }

    mask.foreach_index([&](const int64_t i) {
      ColorGeometry4f color;
      BKE_colorband_evaluate(band, values[i], color);
      colors[i] = color;
      alphas[i] = color.a;
    });
  }

  void hash_unique(UniqueHashBytes &hash) const override
  {
    static constexpr int8_t id = 0;
    hash.add(&id);
    hash.add(&color_band_);
  }
};

static void sh_node_valtorgb_build_multi_function(nodes::NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  const ColorBand *color_band = color_band_from_node_input(
      bnode, nullptr, static_cast<const ColorBand *>(bnode.storage));
  builder.construct_and_set_matching_fn<ColorBandFunction>(*color_band, builder.shared_tree());
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  /* TODO: Implement */
  NodeItem res = empty();
  return res;
}
#endif
NODE_SHADER_MATERIALX_END

}  // namespace nodes::node_shader_color_ramp_cc

void register_node_type_sh_valtorgb()
{
  namespace file_ns = nodes::node_shader_color_ramp_cc;

  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "ShaderNodeValToRGB"_ustr, SH_NODE_VALTORGB);
  ntype.ui_name = "Color Ramp";
  ntype.ui_description = "Map values to colors with the use of a gradient";
  ntype.enum_name_legacy = "VALTORGB";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = file_ns::sh_node_valtorgb_declare;
  ntype.initfunc = file_ns::node_shader_init_valtorgb;
  ntype.default_width = bke::NodeWidth::_240;
  bke::node_type_storage(ntype,
                         "ColorBand",
                         node_free_standard_storage<ColorBand>,
                         node_copy_standard_storage<ColorBand>);
  ntype.gpu_fn = file_ns::gpu_shader_valtorgb;
  ntype.build_multi_function = file_ns::sh_node_valtorgb_build_multi_function;
  ntype.materialx_fn = file_ns::node_shader_materialx;

  bke::node_register_type(ntype);
}

}  // namespace blender
