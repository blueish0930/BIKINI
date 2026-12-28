/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Blur with Adjacency — samples/blurs an image layer across UV seams using an
 * Adjacency Bundle produced by Geometry to Adjacency. */

#include <array>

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

namespace blender::nodes::node_image_attr_sample_adjacency_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Dynamic)
      .description("Image or attribute layer to blur across UV seams");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Seam-aware blurred image");

  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .structure_type(StructureType::Single)
      .description("Adjacency Bundle from Geometry to Adjacency");

  b.add_input<decl::Vector>("Offset"_ustr)
      .dimensions(2)
      .default_value(float2(0.0f, 0.0f))
      .structure_type(StructureType::Single)
      .description("UV offset applied before cross-seam lookup");

  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(64.0f)
      .structure_type(StructureType::Single)
      .description("Cross-seam Gaussian blur radius in pixels (0 = single lookup)");

  b.add_input<decl::Int>("Samples"_ustr)
      .default_value(8)
      .min(1)
      .max(64)
      .structure_type(StructureType::Single)
      .description("Filter sample count per pass when Radius > 0");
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

class AttrSampleAdjacencyOperation : public NodeOperation {
 public:
  AttrSampleAdjacencyOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    std::optional<Result> seam_angle_res = lookup_bundle_result(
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
      if (seam_angle_res) {
        seam_angle_res->reset();
      }
    };
    if (!adj_uv || !mask_res || !seam_res || !this->context().use_gpu()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }
    if (!seam_angle_res) {
      Result fallback = this->context().create_result(ResultType::Float, ResultPrecision::Full);
      fallback.allocate_single_value();
      fallback.set_single_value(0.0f);
      seam_angle_res.emplace(std::move(fallback));
    }

    gpu::Shader *shader = this->context().get_shader("compositor_uv_adjacency_sample");
    if (!shader) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    const Domain domain = this->context().get_compositing_domain();
    const float2 offset = this->get_input("Offset"_ustr).get_single_value_default<float2>();
    const float radius = math::clamp(
        this->get_input("Radius"_ustr).get_single_value_default<float>(), 0.0f, 64.0f);
    const int samples = math::clamp(
        this->get_input("Samples"_ustr).get_single_value_default<int>(), 1, 64);

    if (!image_in.is_allocated()) {
      release_bundle_res();
      output.share_data(image_in);
      return;
    }

    output.allocate_texture(domain);

    auto run_pass = [&](const Result &src_res,
                        Result &dst_res,
                        const float2 pass_offset,
                        const float pass_radius,
                        const int pass_samples,
                        const float pass_phase) {
      if (!src_res.is_single_value() && src_res.is_stored_on_gpu() && src_res.gpu_texture()) {
        GPU_texture_filter_mode(src_res.gpu_texture(), true);
        GPU_texture_extend_mode(src_res.gpu_texture(), GPU_SAMPLER_EXTEND_MODE_EXTEND);
      }
      GPU_shader_bind(shader);
      GPU_shader_uniform_2fv(shader, "u_offset", &pass_offset.x);
      GPU_shader_uniform_1f(shader, "u_radius", pass_radius);
      GPU_shader_uniform_1i(shader, "u_samples", pass_samples);
      GPU_shader_uniform_1f(shader, "u_phase", pass_phase);

      gpu::Texture *img_tmp = src_res.bind_as_texture_or_single_value(shader, "image_tx");
      gpu::Texture *adj_tmp = adj_uv->bind_as_texture_or_single_value(shader, "adjacency_tx");
      gpu::Texture *msk_tmp = mask_res->bind_as_texture_or_single_value(shader, "mask_tx");
      gpu::Texture *sem_tmp = seam_res->bind_as_texture_or_single_value(shader, "seam_mask_tx");
      gpu::Texture *ang_tmp = seam_angle_res->bind_as_texture_or_single_value(
          shader, "seam_angle_tx");
      dst_res.bind_as_image(shader, "output_img");

      compute_dispatch_threads_at_least(shader, domain.data_size);

      src_res.unbind_as_texture_or_single_value(img_tmp);
      adj_uv->unbind_as_texture_or_single_value(adj_tmp);
      mask_res->unbind_as_texture_or_single_value(msk_tmp);
      seam_res->unbind_as_texture_or_single_value(sem_tmp);
      seam_angle_res->unbind_as_texture_or_single_value(ang_tmp);
      dst_res.unbind_as_image();
      GPU_shader_unbind();
      GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
    };

    if (radius <= 1e-4f || samples <= 1) {
      run_pass(image_in, output, offset, 0.0f, 1, 0.0f);
    }
    else if (radius <= 4.0f) {
      const int taps = math::clamp(samples * 3, 16, 64);
      run_pass(image_in, output, offset, radius, taps, 0.0f);
    }
    else {
      /* Progressive multi-pass isotropic Gaussian Vogel disk so even large radii with low sample
       * counts stay smooth and completely free of concentric ring banding artifacts. */
      const int taps_per_pass = math::clamp(samples + 16, 24, 56);
      static constexpr std::array<float, 3> fracs_3 = {0.25f, 0.50f, 0.83f};
      static constexpr std::array<float, 4> fracs_4 = {0.09f, 0.21f, 0.44f, 0.86f};
      const bool use_4 = (radius > 16.0f);
      const int num_passes = use_4 ? 4 : 3;

      Result tmp_a = this->context().create_result(ResultType::Color, ResultPrecision::Full);
      Result tmp_b = this->context().create_result(ResultType::Color, ResultPrecision::Full);
      tmp_a.allocate_texture(domain);
      tmp_b.allocate_texture(domain);

      const Result *cur_src = &image_in;
      for (int p = 0; p < num_passes; p++) {
        const float frac = use_4 ? fracs_4[p] : fracs_3[p];
        const bool is_last = (p == num_passes - 1);
        Result *dst = is_last ? &output : ((p % 2 == 0) ? &tmp_a : &tmp_b);
        const float2 pass_off = is_last ? offset : float2(0.0f);
        run_pass(*cur_src, *dst, pass_off, radius * frac, taps_per_pass, float(p) * 0.37f);
        cur_src = dst;
      }

      tmp_a.reset();
      tmp_b.reset();
    }

    release_bundle_res();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new AttrSampleAdjacencyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeAttrSampleAdjacency"_ustr);
  ntype.ui_name = "Blur with Adjacency";
  ntype.ui_description =
      "Smoothly blur an image/attribute layer across UV seams using an Adjacency Bundle";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_attr_sample_adjacency_cc
