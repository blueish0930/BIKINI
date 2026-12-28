/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_denoise_tvd_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Noisy input image to denoise");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .optional_label()
      .description("Edge-preserving Total Variation denoised image");

  b.add_input<decl::Float>("Weight"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Denoising regularization strength (lambda)");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(20)
      .min(1)
      .max(256)
      .structure_type(StructureType::Single)
      .description("Number of Chambolle-ROF dual projection iterations");
}

using namespace blender::compositor;

class DenoiseTVDOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Image"_ustr);
    if (!src.is_single_value() && src.is_allocated()) {
      return src.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &output = this->get_result("Image"_ustr);
    if (!this->is_result_needed("Image"_ustr)) {
      return;
    }

    const Result &src = this->get_input("Image"_ustr);
    const float weight = math::max(this->get_input("Weight"_ustr).get_single_value_default<float>(),
                                   0.0f);
    if (src.is_single_value() || weight <= 1e-6f) {
      output.share_data(src);
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const float lambda = math::max(this->get_input("Weight"_ustr).get_single_value_default<float>(),
                                   1e-5f);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 256);
    const float tau = 0.248f;
    const float step_ratio = tau / lambda;

    gpu::Shader *primal_shader = this->context().get_shader("compositor_denoise_tvd_primal");
    gpu::Shader *dual_shader = this->context().get_shader("compositor_denoise_tvd_dual");

    const Result &src = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    Result dual_rg_a = this->context().create_result(ResultType::Color);
    Result dual_rg_b = this->context().create_result(ResultType::Color);
    Result dual_b_a = this->context().create_result(ResultType::Color);
    Result dual_b_b = this->context().create_result(ResultType::Color);
    dual_rg_a.allocate_texture(domain);
    dual_rg_b.allocate_texture(domain);
    dual_b_a.allocate_texture(domain);
    dual_b_b.allocate_texture(domain);

    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    GPU_texture_clear(dual_rg_a, GPU_DATA_FLOAT, zero);
    GPU_texture_clear(dual_b_a, GPU_DATA_FLOAT, zero);

    Result *rg_cur = &dual_rg_a;
    Result *rg_nxt = &dual_rg_b;
    Result *b_cur = &dual_b_a;
    Result *b_nxt = &dual_b_b;

    for (int iter = 0; iter < iterations; iter++) {
      /* 1. Primal step: u = f + lambda * div(p). */
      GPU_shader_bind(primal_shader);
      GPU_shader_uniform_2iv(primal_shader, "output_size", size);
      GPU_shader_uniform_1f(primal_shader, "lambda_weight", lambda);
      src.bind_as_texture(primal_shader, "source_tx");
      rg_cur->bind_as_texture(primal_shader, "dual_rg_tx");
      b_cur->bind_as_texture(primal_shader, "dual_b_tx");
      output.bind_as_image(primal_shader, "primal_img");

      compute_dispatch_threads_at_least(primal_shader, size);

      src.unbind_as_texture();
      rg_cur->unbind_as_texture();
      b_cur->unbind_as_texture();
      output.unbind_as_image();
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

      /* 2. Dual step (skip after last iteration). */
      if (iter + 1 < iterations) {
        GPU_shader_bind(dual_shader);
        GPU_shader_uniform_2iv(dual_shader, "output_size", size);
        GPU_shader_uniform_1f(dual_shader, "step_ratio", step_ratio);
        output.bind_as_texture(dual_shader, "primal_tx");
        rg_cur->bind_as_texture(dual_shader, "dual_rg_tx");
        b_cur->bind_as_texture(dual_shader, "dual_b_tx");
        rg_nxt->bind_as_image(dual_shader, "dual_rg_out");
        b_nxt->bind_as_image(dual_shader, "dual_b_out");

        compute_dispatch_threads_at_least(dual_shader, size);

        output.unbind_as_texture();
        rg_cur->unbind_as_texture();
        b_cur->unbind_as_texture();
        rg_nxt->unbind_as_image();
        b_nxt->unbind_as_image();
        GPU_shader_unbind();
        GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

        std::swap(rg_cur, rg_nxt);
        std::swap(b_cur, b_nxt);
      }
    }

    dual_rg_a.reset();
    dual_rg_b.reset();
    dual_b_a.reset();
    dual_b_b.reset();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int64_t count = int64_t(size.x) * int64_t(size.y);
    const float lambda = math::max(this->get_input("Weight"_ustr).get_single_value_default<float>(),
                                   1e-5f);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 256);
    const float step_ratio = 0.248f / lambda;

    const Result &src = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    Vector<float2> px_r(count, float2(0.0f));
    Vector<float2> px_g(count, float2(0.0f));
    Vector<float2> px_b(count, float2(0.0f));
    Vector<float3> primal(count, float3(0.0f));

    auto idx = [&](int x, int y) -> int64_t { return int64_t(y) * int64_t(size.x) + int64_t(x); };

    for (int iter = 0; iter < iterations; iter++) {
      parallel_for(size, [&](const int2 texel) {
        const int64_t i = idx(texel.x, texel.y);
        const Color orig = src.load_pixel<Color>(texel);
        auto div_comp = [&](const Vector<float2> &p) {
          const float vx = (texel.x < size.x - 1) ? p[i].x : 0.0f;
          const float vy = (texel.y < size.y - 1) ? p[i].y : 0.0f;
          const float vxl = (texel.x > 0) ? p[idx(texel.x - 1, texel.y)].x : 0.0f;
          const float vyd = (texel.y > 0) ? p[idx(texel.x, texel.y - 1)].y : 0.0f;
          return (vx - vxl) + (vy - vyd);
        };
        primal[i] = float3(orig.r, orig.g, orig.b) +
                    lambda * float3(div_comp(px_r), div_comp(px_g), div_comp(px_b));
      });

      if (iter + 1 < iterations) {
        parallel_for(size, [&](const int2 texel) {
          const int64_t i = idx(texel.x, texel.y);
          const float3 u = primal[i];
          const float3 ur = (texel.x < size.x - 1) ? primal[idx(texel.x + 1, texel.y)] : u;
          const float3 uu = (texel.y < size.y - 1) ? primal[idx(texel.x, texel.y + 1)] : u;
          auto update = [&](float2 &p, float gx, float gy) {
            const float2 g(gx, gy);
            p = (p + step_ratio * g) / (1.0f + step_ratio * math::length(g));
          };
          update(px_r[i], ur.x - u.x, uu.x - u.x);
          update(px_g[i], ur.y - u.y, uu.y - u.y);
          update(px_b[i], ur.z - u.z, uu.z - u.z);
        });
      }
    }

    parallel_for(size, [&](const int2 texel) {
      const float3 u = primal[idx(texel.x, texel.y)];
      const float a = src.load_pixel<Color>(texel).a;
      output.store_pixel(texel, Color(u.x, u.y, u.z, a));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DenoiseTVDOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeDenoiseTVD"_ustr);
  ntype.ui_name = "Denoise TVD";
  ntype.ui_description = "Edge-preserving Chambolle-ROF Total Variation Denoising on GPU";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_denoise_tvd_cc
