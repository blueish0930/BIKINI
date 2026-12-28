/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector_c.hh"

#include "DNA_node_types.h"

#include "GPU_context.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_composite_util.hh"

namespace blender::nodes::node_composite_color_cc {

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
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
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
        col.prop(&out_ptr,
                 "default_value",
                 ui::ITEM_R_SLIDER | ui::ITEM_R_SPLIT_EMPTY_NAME,
                 "",
                 ICON_NONE);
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
  if (in && out && !input_is_live_linked(*node) && in->default_value && out->default_value &&
      in->type == SOCK_RGBA && out->type == SOCK_RGBA)
  {
    copy_v4_v4(in->default_value_typed<bNodeSocketValueRGBA>()->value,
               out->default_value_typed<bNodeSocketValueRGBA>()->value);
  }
}

using namespace blender::compositor;

class RGBOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    Result &result = get_result("Color"_ustr);
    Color color(0.5f, 0.5f, 0.5f, 1.0f);
    if (input_is_live_linked(this->node())) {
      const Result &input = this->get_input("Color"_ustr);
      if (!this->context().is_image_process() || !input.is_single_value()) {
        result.share_data(input);
        return;
      }
      color = input.get_single_value<Color>();
    }
    else {
      /* default_value != nullptr is not enough: a sentinel like 0x230 crashes in Color(). */
      const bNodeSocket *socket = this->node().outputs.first();
      if (socket != nullptr && intptr_t(socket) >= 4096 && socket->type == SOCK_RGBA &&
          intptr_t(socket->default_value) >= 4096)
      {
        color = Color(static_cast<const bNodeSocketValueRGBA *>(socket->default_value)->value);
      }
    }

    /* Image Process: always emit a full texture at the editor texture resolution.
     * Do not use owner_tree().type (null tree -> read at offset ~0x230) or the texture pool
     * (null GPUContext -> same offset on texture_pool). */
    if (this->context().is_image_process()) {
      const Domain domain = this->context().get_compositing_domain();
      const bool can_gpu = this->context().use_gpu() && GPU_context_active_get() != nullptr;
      if (can_gpu) {
        result.allocate_texture(domain, false, ResultStorageType::GPUImage);
        if (gpu::Texture *tex = result.gpu_texture()) {
          GPU_texture_clear(tex, GPU_DATA_FLOAT, color);
          return;
        }
        result.reset();
      }
      result.allocate_texture(domain, false, ResultStorageType::CPUImage);
      parallel_for(domain.data_size, [&](const int2 texel) { result.store_pixel(texel, color); });
      return;
    }
    result.allocate_single_value();
    result.set_single_value(color);
  }

  bool uses_asynchronous_execution() const override
  {
    return false;
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RGBOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeRGB"_ustr, CMP_NODE_RGB);
  ntype.ui_name = "Color";
  ntype.ui_description = "A color picker";
  ntype.enum_name_legacy = "RGB";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_color_cc
