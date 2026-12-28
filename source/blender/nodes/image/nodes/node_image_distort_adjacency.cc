/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Distort with Adjacency — advects/distorts an image by a 2D vector field while
 * crossing UV seams seamlessly and rotating the vector across seam tangent frames. */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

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

namespace blender::nodes::node_image_distort_adjacency_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Dynamic)
      .description("Image to distort across UV seams");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Seam-aware distorted image");

  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .structure_type(StructureType::Single)
      .description("Adjacency Bundle from Geometry to Adjacency");

  b.add_input<decl::Vector>("Vector"_ustr)
      .dimensions(3)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .structure_type(StructureType::Dynamic)
      .description("2D/3D distortion vector field (XY used, rotated across UV seams)");

  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(0.05f)
      .structure_type(StructureType::Single)
      .description("Distortion strength in UV units");

  b.add_input<decl::Int>("Steps"_ustr)
      .default_value(4)
      .min(1)
      .max(32)
      .structure_type(StructureType::Single)
      .description("Number of advection substeps for smooth seam crossing");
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

class DistortAdjacencyOperation : public NodeOperation {
 public:
  DistortAdjacencyOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    const Result &vector_in = this->get_input("Vector"_ustr);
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
    std::optional<Result> angle_res = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "SeamAngle");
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
      if (angle_res) {
        angle_res->reset();
      }
    };
    if (!adj_uv || !mask_res || !seam_res || !angle_res || !this->context().use_gpu()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    gpu::Shader *shader = this->context().get_shader("compositor_uv_adjacency_distort");
    if (!shader) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    const Domain domain = this->context().get_compositing_domain();
    const float scale = this->get_input("Scale"_ustr).get_single_value_default<float>();
    const int steps = math::clamp(
        this->get_input("Steps"_ustr).get_single_value_default<int>(), 1, 32);

    if (!image_in.is_allocated() || !vector_in.is_allocated()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    output.allocate_texture(domain);
    GPU_shader_bind(shader);
    GPU_shader_uniform_1f(shader, "u_scale", scale);
    GPU_shader_uniform_1i(shader, "u_steps", steps);

    gpu::Texture *img_tmp = image_in.bind_as_texture_or_single_value(shader, "image_tx");
    gpu::Texture *adj_tmp = adj_uv->bind_as_texture_or_single_value(shader, "adjacency_tx");
    gpu::Texture *vec_tmp = vector_in.bind_as_texture_or_single_value(shader, "vector_tx");
    gpu::Texture *msk_tmp = mask_res->bind_as_texture_or_single_value(shader, "mask_tx");
    gpu::Texture *sem_tmp = seam_res->bind_as_texture_or_single_value(shader, "seam_mask_tx");
    gpu::Texture *ang_tmp = angle_res->bind_as_texture_or_single_value(shader, "seam_angle_tx");
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    image_in.unbind_as_texture_or_single_value(img_tmp);
    adj_uv->unbind_as_texture_or_single_value(adj_tmp);
    vector_in.unbind_as_texture_or_single_value(vec_tmp);
    mask_res->unbind_as_texture_or_single_value(msk_tmp);
    seam_res->unbind_as_texture_or_single_value(sem_tmp);
    angle_res->unbind_as_texture_or_single_value(ang_tmp);
    output.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    release_bundle_res();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DistortAdjacencyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeDistortAdjacency"_ustr);
  ntype.ui_name = "Distort with Adjacency";
  ntype.ui_description =
      "Distort an image by a vector field across UV seams, rotating the vector across seam "
      "tangent frames";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_distort_adjacency_cc
