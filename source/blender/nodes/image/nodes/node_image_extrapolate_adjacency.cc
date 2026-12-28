/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Extrapolate with Adjacency — topology-aware seam padding that pulls neighbor
 * pixels across paired UV seams using an Adjacency Bundle. */

#include "BLI_math_base.hh"

#include "COM_bundle_item.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_socket_declarations.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_extrapolate_adjacency_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Dynamic)
      .description("UV-mapped image to extrapolate across UV seams");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Topology-aware seam-extrapolated image");

  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .structure_type(StructureType::Single)
      .description("Adjacency Bundle from Geometry to Adjacency");

  b.add_input<decl::Bool>("Fill Unpaired"_ustr)
      .default_value(true)
      .structure_type(StructureType::Single)
      .description("Also extrapolate open mesh boundaries by clamping to the nearest island edge");
}

static std::optional<Result> lookup_bundle_result(Context &ctx,
                                                  const Result &bundle_in,
                                                  const StringRef name)
{
  if (bundle_in.type() != ResultType::Bundle || !bundle_in.is_allocated()) {
    return std::nullopt;
  }
  const BundlePtr bundle = bundle_in.get_single_value<BundlePtr>();
  if (!bundle) {
    return std::nullopt;
  }
  const std::optional<BundleKey> key = BundleKey::from_str(name);
  if (!key) {
    return std::nullopt;
  }
  const BundleItemValue *item = bundle->lookup(*key);
  if (!item) {
    return std::nullopt;
  }
  Result r = BundleItem::get_result(ctx, *item);
  if (!r.is_allocated()) {
    r.reset();
    return std::nullopt;
  }
  return r;
}

class ExtrapolateAdjacencyOperation : public NodeOperation {
 public:
  ExtrapolateAdjacencyOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &adj_desc = this->get_input_descriptor("Adjacency"_ustr);
    adj_desc.skip_type_conversion = true;
    adj_desc.expects_single_value = true;
    adj_desc.realization_mode = InputRealizationMode::None;
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const Result &image_in = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    if (!this->is_result_needed("Image"_ustr)) {
      return;
    }

    std::optional<Result> adj_uv = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "AdjacencyUV");
    std::optional<Result> mask_res = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "Mask");
    std::optional<Result> seam_res = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "SeamMask");
    auto release_bundle_res = [&]() {
      if (adj_uv) {
        adj_uv->reset();
      }
      if (mask_res) {
        mask_res->reset();
      }
      if (seam_res) {
        seam_res->reset();
      }
    };

    if (!adj_uv || !mask_res || !seam_res || !this->context().use_gpu()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    gpu::Shader *shader = this->context().get_shader("compositor_uv_adjacency_extrapolate");
    if (!shader) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    const Domain domain = this->context().get_compositing_domain();
    const bool fill_unpaired = this->get_input("Fill Unpaired"_ustr).get_single_value_default<bool>();

    if (!image_in.is_allocated()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    output.allocate_texture(domain);
    GPU_shader_bind(shader);
    GPU_shader_uniform_1i(shader, "u_fill_unpaired", fill_unpaired ? 1 : 0);

    gpu::Texture *img_tmp = image_in.bind_as_texture_or_single_value(shader, "image_tx");
    gpu::Texture *adj_tmp = adj_uv->bind_as_texture_or_single_value(shader, "adjacency_tx");
    gpu::Texture *msk_tmp = mask_res->bind_as_texture_or_single_value(shader, "mask_tx");
    gpu::Texture *sem_tmp = seam_res->bind_as_texture_or_single_value(shader, "seam_mask_tx");
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    image_in.unbind_as_texture_or_single_value(img_tmp);
    adj_uv->unbind_as_texture_or_single_value(adj_tmp);
    mask_res->unbind_as_texture_or_single_value(msk_tmp);
    seam_res->unbind_as_texture_or_single_value(sem_tmp);
    output.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    release_bundle_res();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ExtrapolateAdjacencyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeExtrapolateAdjacency"_ustr);
  ntype.ui_name = "Extrapolate with Adjacency";
  ntype.ui_description =
      "Extrapolate UV island margins across paired UV seams using an Adjacency Bundle";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_extrapolate_adjacency_cc
