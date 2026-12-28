/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* IMAGE_NODES_MVP: GPU Texture Editor Viewer (active writes backdrop; all preview on-node). */

#include <optional>

#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_space_types.h"

#include "BKE_context.hh"
#include "BKE_image.hh"
#include "BKE_node.hh"
#include "BKE_node_tree_zones.hh"

#include "GPU_texture.hh"
#include "IMB_imbuf.hh"

#include "NOD_eval_log.hh"
#include "NOD_image_preview.hh"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "COM_algorithm_compute_preview.hh"
#include "COM_node_operation.hh"
#include "COM_realize_on_domain_operation.hh"
#include "COM_undefined_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_viewer_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description("Image shown as the node-editor backdrop and as a thumbnail on this node");
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Match the GTE Python add-on: on-node thumbnail, toggleable via the header preview icon. */
  node->flag |= NODE_PREVIEW;
  node->custom2 = 0; /* Canvas Size */
}

static bool image_viewer_should_reserve_preview(const bContext *C, const bNode *node)
{
  if (node == nullptr || !(node->flag & NODE_PREVIEW)) {
    return false;
  }
  const SpaceNode *snode = CTX_wm_space_node(C);
  if (snode == nullptr) {
    return true;
  }
  if (!(snode->overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) ||
      !(snode->overlay.flag & SN_OVERLAY_SHOW_PREVIEWS))
  {
    return false;
  }
  return true;
}

static void node_layout(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  layout.prop(ptr, "preview_mode", UI_ITEM_NONE, "", ICON_NONE);
  const bNode *node = static_cast<const bNode *>(ptr->data);
  if (!image_viewer_should_reserve_preview(C, node)) {
    return;
  }
  /* Same reserved body as GTENodeViewer (box.scale_y = 6.4 -> ~128px thumbnail). */
  ui::Layout &box = layout.box();
  box.scale_y_set(6.4f);
  box.label("", ICON_NONE);
}

using namespace blender::compositor;

static bool viewer_matches_repeat_inspection(const bNode &node)
{
  const bke::bNodeTreeZones *zones = node.owner_tree().zones();
  if (!zones) {
    return true;
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
  while (zone != nullptr) {
    if (zone->output_node_id && zone->output_node()->is_type("GeometryNodeRepeatOutput"_ustr)) {
      const auto *storage = static_cast<const NodeGeometryRepeatOutput *>(
          zone->output_node()->storage);
      const int target_iter = storage ? math::max(0, storage->inspection_index) : 0;
      if (image_process_get_repeat_iteration() != target_iter) {
        return false;
      }
    }
    zone = zone->parent_zone;
  }
  return true;
}

class ViewerOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    /* Only the active Viewer updates the shared "Viewer Node" backdrop image. */
    const ComputeContext *active_context = this->context().viewer_compute_context();
    if (!(this->node().flag & NODE_DO_OUTPUT) || !active_context ||
        !viewer_matches_repeat_inspection(this->node()))
    {
      return;
    }
    /* A Viewer inside a Repeat or Simulation zone is logged under that zone's context. */
    for (const ComputeContext *context = &this->get_compute_context(); context;
         context = context->parent())
    {
      if (context->hash() == active_context->hash()) {
        this->context().write_viewer(this->get_input("Image"_ustr));
        break;
      }
    }
  }

  void log_data() override
  {
    Context &context = this->context();
    if (!context.is_image_process()) {
      NodeOperation::log_data();
      return;
    }
    eval_log::NodesEvalLog *log = context.nodes_evaluation_log();
    if (!log || !is_node_preview_needed(this->node()) ||
        !flag_is_set(context.needed_side_effect_output_types(), SideEffectOutputTypes::NodePreviews))
    {
      return;
    }

    const Result &input = this->get_input("Image"_ustr);
    const auto mode = ImagePreviewMode(this->node().custom2);
    const Domain canvas = context.get_compositing_domain();
    Domain preview_domain = canvas;
    std::optional<Domain> placed_input;
    ImBuf *preview = nullptr;

    if (input.is_single_value()) {
      int2 solid_size = int2(16, 16);
      if (mode == ImagePreviewMode::CanvasSize && canvas.data_size.x > 0 &&
          canvas.data_size.y > 0)
      {
        const float aspect = float(canvas.data_size.x) / float(canvas.data_size.y);
        solid_size = (aspect >= 1.0f) ?
                         int2(64, math::max(1, int(math::round(64.0f / aspect)))) :
                         int2(math::max(1, int(math::round(64.0f * aspect))), 64);
      }
      const Color col = input.get_single_value_default<Color>();
      Result solid = context.create_result(ResultType::Color);
      if (context.use_gpu()) {
        solid.allocate_texture(Domain(solid_size), false, ResultStorageType::GPUImage);
        if (gpu::Texture *tex = solid.gpu_texture()) {
          GPU_texture_clear(tex, GPU_DATA_FLOAT, col);
          preview = compute_preview(context, solid);
        }
      }
      else {
        solid.allocate_texture(Domain(solid_size), false, ResultStorageType::CPUImage);
        parallel_for(solid_size, [&](const int2 p) { solid.store_pixel(p, col); });
        preview = compute_preview(context, solid);
      }
      solid.reset();
    }
    else if (input.is_allocated()) {
      const Result *result_to_preview = &input;
      SimpleOperation *realize_op = nullptr;
      Result realize_input = context.create_result(input.type(), input.precision());

      if (mode == ImagePreviewMode::CanvasSize) {
        /* Canvas Size: frame on the editor canvas resolution, matching write_viewer(). */
        placed_input = image_preview_canvas_input(input.domain(), canvas, mode);
        if (!Domain::is_equal(input.domain(), canvas)) {
          realize_input.share_data(input);
          Domain &input_domain = realize_input.domain();
          input_domain = *placed_input;
          if (input_domain.realization_options.interpolation != Interpolation::Nearest) {
            const int2 parity = int2(input_domain.data_size.x ^ canvas.data_size.x,
                                     input_domain.data_size.y ^ canvas.data_size.y);
            input_domain.transformation = math::translate(
                input_domain.transformation, float2(parity.x & 1, parity.y & 1) * 0.5f);
          }
          const InputDescriptor descriptor = {input.type(), InputRealizationMode::OperationDomain};
          realize_op = RealizeOnDomainOperation::construct_if_needed(
              context, realize_input, descriptor, canvas);
          if (realize_op) {
            realize_op->map_input_to_result(&realize_input);
            realize_op->evaluate();
            result_to_preview = &realize_op->get_result();
          }
          else {
            realize_input.reset();
          }
        }
      }
      else {
        /* Stretch / Fit: preview input's native resolution (bake any lazy domain transform). */
        const Domain native_domain = Domain(input.domain().data_size);
        preview_domain = native_domain;
        placed_input = input.domain();
        if (!Domain::is_equal(input.domain(), native_domain)) {
          realize_input.share_data(input);
          const InputDescriptor descriptor = {input.type(), InputRealizationMode::OperationDomain};
          realize_op = RealizeOnDomainOperation::construct_if_needed(
              context, realize_input, descriptor, native_domain);
          if (realize_op) {
            realize_op->map_input_to_result(&realize_input);
            realize_op->evaluate();
            result_to_preview = &realize_op->get_result();
          }
          else {
            realize_input.reset();
          }
        }
      }

      if (context.use_gpu() && result_to_preview->gpu_texture() == nullptr) {
        Result uploaded = result_to_preview->upload_to_gpu(true);
        if (uploaded.gpu_texture() != nullptr) {
          preview = compute_preview(context, uploaded);
        }
        uploaded.reset();
      }
      else {
        preview = compute_preview(context, *result_to_preview);
      }
      if (realize_op) {
        realize_op->get_result().reset();
        delete realize_op;
      }
    }

    if (preview) {
      image_preview_set_outline(*preview, placed_input ? &*placed_input : nullptr, preview_domain);
      eval_log::NodeTreeLogger &tree_logger = log->get_local_tree_logger(
          this->get_compute_context());
      tree_logger.node_image_previews.append(*tree_logger.allocator,
                                             {this->node().identifier, preview});
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ViewerOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeViewer"_ustr);
  ntype.ui_name = "Viewer";
  ntype.ui_description =
      "Visualize data from the image node graph as a node editor backdrop and as a thumbnail on "
      "the node";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons = node_layout;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.no_muting = true;
  ntype.flag |= NODE_PREVIEW;
  ntype.default_width = bke::NodeWidth::_180;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_viewer_cc
