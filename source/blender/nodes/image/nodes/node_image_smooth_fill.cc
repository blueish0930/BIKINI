/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <memory>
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

namespace blender::nodes::node_image_smooth_fill_cc {

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image with holes to fill smoothly");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Harmonically inpainted image");

  b.add_input<decl::Float>("Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic)
      .description("Hole mask (> 0.5 regions are filled smoothly from surrounding pixels)");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(64)
      .min(1)
      .max(1024)
      .structure_type(StructureType::Single)
      .description("Number of harmonic relaxation iterations");
  b.add_input<decl::Bool>("Multigrid"_ustr)
      .default_value(true)
      .structure_type(StructureType::Single)
      .description("Use coarse-to-fine pyramid initialization before relaxation for large holes");
}

using namespace blender::compositor;

class SmoothFillOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &img = this->get_input("Image"_ustr);
    if (!img.is_single_value()) {
      return img.domain();
    }
    const Result &mask = this->get_input("Mask"_ustr);
    if (!mask.is_single_value()) {
      return mask.domain();
    }
    return this->context().get_compositing_domain();
  }

  static void gpu_barrier()
  {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                       GPU_BARRIER_TEXTURE_UPDATE);
  }

  void dispatch_pass(gpu::Shader *shader,
                     const int2 domain_size,
                     const int2 aux_size,
                     const int pass_mode,
                     const int rb_phase,
                     const float omega,
                     const Result &src_in,
                     const Result &mask_in,
                     const Result &coarse_in,
                     Result &out_col,
                     Result &out_valid)
  {
    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "domain_size", domain_size);
    GPU_shader_uniform_2iv(shader, "aux_size", aux_size);
    GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);
    GPU_shader_uniform_1i(shader, "rb_phase", rb_phase);
    GPU_shader_uniform_1f(shader, "omega", omega);

    src_in.bind_as_texture(shader, "src_tx");
    mask_in.bind_as_texture(shader, "mask_tx");
    coarse_in.bind_as_texture(shader, "coarse_tx");
    out_col.bind_as_image(shader, "output_img");
    out_valid.bind_as_image(shader, "valid_out_img");

    compute_dispatch_threads_at_least(shader, domain_size);

    src_in.unbind_as_texture();
    mask_in.unbind_as_texture();
    coarse_in.unbind_as_texture();
    out_col.unbind_as_image();
    out_valid.unbind_as_image();
    GPU_shader_unbind();
    gpu_barrier();
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    const Result &img = this->get_input("Image"_ustr);
    const Result &mask = this->get_input("Mask"_ustr);

    if (img.is_single_value()) {
      output.share_data(img);
      return;
    }
    if (mask.is_single_value() && mask.get_single_value_default<float>() <= 0.5f) {
      output.share_data(img);
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_smooth_fill") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_smooth_fill");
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

    const Result &img_in = this->get_input("Image"_ustr);
    const Result &mask_in = this->get_input("Mask"_ustr);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);
    const bool use_multigrid = this->get_input("Multigrid"_ustr).get_single_value_default<bool>();

    Result dummy_mask = this->context().create_result(ResultType::Float);
    const Result *mask_tex = &mask_in;
    if (mask_in.is_single_value()) {
      dummy_mask.allocate_texture(Domain(int2(1)));
      const float m = mask_in.get_single_value_default<float>();
      GPU_texture_clear(dummy_mask, GPU_DATA_FLOAT, &m);
      mask_tex = &dummy_mask;
    }

    Result dummy_float_out = this->context().create_result(ResultType::Float);
    dummy_float_out.allocate_texture(Domain(int2(1)));

    Result u_buf0 = this->context().create_result(ResultType::Color);
    Result u_buf1 = this->context().create_result(ResultType::Color);
    Result valid_0 = this->context().create_result(ResultType::Float);
    u_buf0.allocate_texture(domain);
    u_buf1.allocate_texture(domain);
    valid_0.allocate_texture(domain);
    Result *u_a = &u_buf0;
    Result *u_b = &u_buf1;

    /* Pass 0: prepare level 0 color & validity. */
    this->dispatch_pass(
        shader, size, size, 0, 0, 1.0f, img_in, *mask_tex, img_in, *u_a, valid_0);

    if (use_multigrid && math::min(size.x, size.y) >= 4) {
      struct PyrLevel {
        int2 size;
        Result col_a;
        Result col_b;
        Result valid_a;
        Result valid_b;
        Result *col;
        Result *valid;

        PyrLevel(Context &ctx, const int2 sz)
            : size(sz),
              col_a(ctx.create_result(ResultType::Color)),
              col_b(ctx.create_result(ResultType::Color)),
              valid_a(ctx.create_result(ResultType::Float)),
              valid_b(ctx.create_result(ResultType::Float)),
              col(&col_a),
              valid(&valid_a)
        {
          const Domain d(sz);
          col_a.allocate_texture(d);
          col_b.allocate_texture(d);
          valid_a.allocate_texture(d);
          valid_b.allocate_texture(d);
        }

        void release()
        {
          col_a.reset();
          col_b.reset();
          valid_a.reset();
          valid_b.reset();
        }
      };

      std::vector<std::unique_ptr<PyrLevel>> pyr;
      int2 cur = size;
      while (math::max(cur.x, cur.y) > 1 && pyr.size() < 12) {
        int2 nxt(math::max((cur.x + 1) / 2, 1), math::max((cur.y + 1) / 2, 1));
        pyr.push_back(std::make_unique<PyrLevel>(this->context(), nxt));
        cur = nxt;
      }

      /* Pull down. */
      for (size_t l = 0; l < pyr.size(); l++) {
        const Result &src_c = (l == 0) ? *u_a : *pyr[l - 1]->col;
        const Result &src_v = (l == 0) ? valid_0 : *pyr[l - 1]->valid;
        const int2 src_sz = (l == 0) ? size : pyr[l - 1]->size;
        this->dispatch_pass(shader,
                            pyr[l]->size,
                            src_sz,
                            1,
                            0,
                            1.0f,
                            src_c,
                            src_v,
                            src_c,
                            *pyr[l]->col,
                            *pyr[l]->valid);
      }

      /* Push up. */
      for (int l = int(pyr.size()) - 2; l >= 0; l--) {
        PyrLevel &lvl = *pyr[l];
        Result *dst_c = (lvl.col == &lvl.col_a) ? &lvl.col_b : &lvl.col_a;
        Result *dst_v = (lvl.valid == &lvl.valid_a) ? &lvl.valid_b : &lvl.valid_a;
        this->dispatch_pass(shader,
                            lvl.size,
                            pyr[l + 1]->size,
                            2,
                            0,
                            1.0f,
                            *lvl.col,
                            *lvl.valid,
                            *pyr[l + 1]->col,
                            *dst_c,
                            *dst_v);
        lvl.col = dst_c;
        lvl.valid = dst_v;
      }

      /* Push coarse level 0 into finest grid u_b -> swap into u_a. */
      this->dispatch_pass(shader,
                          size,
                          pyr[0]->size,
                          2,
                          0,
                          1.0f,
                          *u_a,
                          valid_0,
                          *pyr[0]->col,
                          *u_b,
                          dummy_float_out);
      std::swap(u_a, u_b);

      for (std::unique_ptr<PyrLevel> &lvl : pyr) {
        lvl->release();
      }
    }

    /* Harmonic Red-Black SOR relaxation. */
    const float omega = 1.6f;
    for (int i = 0; i < iterations; i++) {
      this->dispatch_pass(
          shader, size, size, 3, 1, omega, *u_a, valid_0, *u_a, *u_b, dummy_float_out);
      this->dispatch_pass(
          shader, size, size, 3, 2, omega, *u_b, valid_0, *u_b, *u_a, dummy_float_out);
    }

    Result &output = this->get_result("Result"_ustr);
    output.share_data(*u_a);

    u_buf0.reset();
    u_buf1.reset();
    valid_0.reset();
    dummy_float_out.reset();
    if (mask_in.is_single_value()) {
      dummy_mask.reset();
    }
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &img = this->get_input("Image"_ustr);
    const Result &mask = this->get_input("Mask"_ustr);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);

    std::vector<float4> u(count);
    std::vector<uint8_t> hole(count, 0);
    float4 mean_valid(0.0f);
    int valid_count = 0;

    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        const int idx = y * size.x + x;
        const int2 p(x, y);
        u[idx] = float4(img.load_pixel_extended<Color>(p));
        if (mask.load_pixel_extended<float>(p) > 0.5f) {
          hole[idx] = 1;
        }
        else {
          mean_valid += u[idx];
          valid_count++;
        }
      }
    }

    if (valid_count > 0) {
      mean_valid /= float(valid_count);
      for (int i = 0; i < count; i++) {
        if (hole[i]) {
          u[i] = mean_valid;
        }
      }
    }

    const float omega = 1.5f;
    for (int it = 0; it < iterations; it++) {
      for (int color = 0; color < 2; color++) {
        for (int y = 0; y < size.y; y++) {
          for (int x = (y + color) & 1; x < size.x; x += 2) {
            const int idx = y * size.x + x;
            if (!hole[idx]) {
              continue;
            }
            const int xl = math::max(x - 1, 0);
            const int xr = math::min(x + 1, size.x - 1);
            const int yd = math::max(y - 1, 0);
            const int yu = math::min(y + 1, size.y - 1);
            const float4 avg = 0.25f * (u[y * size.x + xl] + u[y * size.x + xr] +
                                        u[yd * size.x + x] + u[yu * size.x + x]);
            u[idx] = math::interpolate(u[idx], avg, omega);
          }
        }
      }
    }

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    parallel_for(size, [&](const int2 texel) {
      output.store_pixel(texel, Color(u[texel.y * size.x + texel.x]));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SmoothFillOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeSmoothFill"_ustr);
  ntype.ui_name = "Smooth Fill";
  ntype.ui_description =
      "Fill masked holes smoothly by solving the harmonic equation with optional multigrid";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_smooth_fill_cc
