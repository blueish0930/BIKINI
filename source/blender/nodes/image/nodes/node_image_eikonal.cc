/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_eikonal_cc {

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Float>("Source Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic)
      .description("Zero-distance source mask (> 0.5 pixels have distance 0)");
  b.add_output<decl::Float>("Distance"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Solved Eikonal arrival time / geodesic distance field");

  b.add_input<decl::Float>("Speed Field"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .max(1000.0f)
      .structure_type(StructureType::Dynamic)
      .description("Local propagation speed F(x, y) in |grad(T)| = 1 / F");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(128)
      .min(1)
      .max(1024)
      .structure_type(StructureType::Single)
      .description("Number of upwind Eikonal relaxation iterations");
}

using namespace blender::compositor;

class EikonalOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Source Mask"_ustr);
    if (!src.is_single_value()) {
      return src.domain();
    }
    const Result &spd = this->get_input("Speed Field"_ustr);
    if (!spd.is_single_value()) {
      return spd.domain();
    }
    return this->context().get_compositing_domain();
  }

  static void gpu_barrier()
  {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                       GPU_BARRIER_TEXTURE_UPDATE);
  }

  void execute() override
  {
    Result &output = this->get_result("Distance"_ustr);
    if (!this->is_result_needed("Distance"_ustr)) {
      return;
    }

    const Result &src = this->get_input("Source Mask"_ustr);
    if (src.is_single_value()) {
      output.allocate_single_value();
      output.set_single_value(0.0f);
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_eikonal") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_eikonal",
                                                       ResultPrecision::Full);
      if (shader != nullptr) {
        this->execute_gpu(shader);
        return;
      }
    }
    this->execute_cpu();
  }

  void execute_gpu(gpu::Shader *shader)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;

    const Result &src_in = this->get_input("Source Mask"_ustr);
    const Result &spd_in = this->get_input("Speed Field"_ustr);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);

    Result dummy_spd = this->context().create_result(ResultType::Float, ResultPrecision::Full);
    const Result *spd_tex = &spd_in;
    if (spd_in.is_single_value()) {
      dummy_spd.allocate_texture(Domain(int2(1)));
      const float s = math::max(spd_in.get_single_value_default<float>(), 1e-4f);
      GPU_texture_clear(dummy_spd, GPU_DATA_FLOAT, &s);
      spd_tex = &dummy_spd;
    }

    Result buf0 = this->context().create_result(ResultType::Float, ResultPrecision::Full);
    Result buf1 = this->context().create_result(ResultType::Float, ResultPrecision::Full);
    buf0.allocate_texture(domain);
    buf1.allocate_texture(domain);
    Result *cur = &buf0;
    Result *nxt = &buf1;

    auto dispatch = [&](const int pass_mode, const Result &d_in, Result &d_out) {
      GPU_shader_bind(shader);
      GPU_shader_uniform_2iv(shader, "domain_size", size);
      GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);

      d_in.bind_as_texture(shader, "dist_tx");
      src_in.bind_as_texture(shader, "source_tx");
      spd_tex->bind_as_texture(shader, "speed_tx");
      d_out.bind_as_image(shader, "output_img");

      compute_dispatch_threads_at_least(shader, size);

      d_in.unbind_as_texture();
      src_in.unbind_as_texture();
      spd_tex->unbind_as_texture();
      d_out.unbind_as_image();
      GPU_shader_unbind();
      gpu_barrier();
    };

    /* Pass 0: Init. */
    dispatch(0, *nxt, *cur);

    /* Pass 1: Upwind iterations. */
    for (int i = 0; i < iterations; i++) {
      dispatch(1, *cur, *nxt);
      std::swap(cur, nxt);
    }

    /* Pass 2: Finalize. */
    dispatch(2, *cur, *nxt);

    Result &output = this->get_result("Distance"_ustr);
    output.share_data(*nxt);

    buf0.reset();
    buf1.reset();
    if (spd_in.is_single_value()) {
      dummy_spd.reset();
    }
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &src_in = this->get_input("Source Mask"_ustr);
    const Result &spd_in = this->get_input("Speed Field"_ustr);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);

    std::vector<float> t_a(count, 1.0e6f), t_b(count, 1.0e6f);
    std::vector<uint8_t> is_src(count, 0);
    std::vector<float> inv_spd(count, 1.0f);

    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        const int idx = y * size.x + x;
        const int2 p(x, y);
        if (src_in.load_pixel_extended<float>(p) > 0.5f) {
          is_src[idx] = 1;
          t_a[idx] = 0.0f;
        }
        const float s = math::max(spd_in.load_pixel_extended<float>(p), 1e-4f);
        inv_spd[idx] = 1.0f / s;
      }
    }

    for (int it = 0; it < iterations; it++) {
      parallel_for(size, [&](const int2 p) {
        const int idx = p.y * size.x + p.x;
        if (is_src[idx]) {
          t_b[idx] = 0.0f;
          return;
        }
        const int xl = math::max(p.x - 1, 0);
        const int xr = math::min(p.x + 1, size.x - 1);
        const int yd = math::max(p.y - 1, 0);
        const int yu = math::min(p.y + 1, size.y - 1);
        const float tx = math::min(t_a[p.y * size.x + xl], t_a[p.y * size.x + xr]);
        const float ty = math::min(t_a[yd * size.x + p.x], t_a[yu * size.x + p.x]);
        const float a = math::min(tx, ty);
        const float b = math::max(tx, ty);
        const float f = inv_spd[idx];
        const float t_new = (b - a >= f) ?
                                (a + f) :
                                0.5f * (a + b + std::sqrt(math::max(0.0f, 2.0f * f * f - (a - b) * (a - b))));
        t_b[idx] = math::min(t_a[idx], t_new);
      });
      std::swap(t_a, t_b);
    }

    Result &output = this->get_result("Distance"_ustr);
    output.allocate_texture(domain);
    parallel_for(size, [&](const int2 p) {
      const float v = t_a[p.y * size.x + p.x];
      output.store_pixel(p, v > 5.0e5f ? 0.0f : v);
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new EikonalOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeEikonal"_ustr);
  ntype.ui_name = "Eikonal";
  ntype.ui_description =
      "Compute a variable-speed Eikonal distance field (|grad(T)| = 1 / Speed) from a source mask";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_eikonal_cc
